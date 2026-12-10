"""Low-latency audio stream controller shared by XY Pad live performance and Sustain A/B preview."""

from __future__ import annotations

import threading
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from audiosearch.audition.sink import _close_stream, resolve_output_device
from audiosearch.pad.mixer import PadMixer

LAB_BLOCKSIZE = 512


class _BufferPreviewSource:
    """Lock-free in-memory float32 buffer player supporting sample-accurate seamless looping."""

    def __init__(
        self,
        audio: np.ndarray,
        *,
        loop: bool,
        start_frame: int = 0,
        gain: float = 1.0,
    ) -> None:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        if arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] > 2:
            arr = arr[:, :2]
        self.audio = np.ascontiguousarray(arr, dtype=np.float32)
        self.total_frames = int(self.audio.shape[0])
        self.loop = bool(loop)
        self.gain = float(gain)
        self.pos = max(0, min(int(start_frame), max(0, self.total_frames - 1)))
        self.finished = self.total_frames <= 0

    def pull(self, frames: int) -> np.ndarray:
        n = max(1, int(frames))
        if self.finished or self.total_frames <= 0:
            return np.zeros((n, 2), dtype=np.float32)

        if not self.loop:
            rem = self.total_frames - self.pos
            if rem <= 0:
                self.finished = True
                return np.zeros((n, 2), dtype=np.float32)
            take = min(n, rem)
            out = np.zeros((n, 2), dtype=np.float32)
            out[:take] = self.audio[self.pos : self.pos + take] * self.gain
            self.pos += take
            if self.pos >= self.total_frames:
                self.finished = True
            return out

        # Sample-accurate wrap-around loop without gaps.
        out = np.empty((n, 2), dtype=np.float32)
        written = 0
        while written < n:
            rem = self.total_frames - self.pos
            take = min(n - written, rem)
            out[written : written + take] = self.audio[self.pos : self.pos + take]
            self.pos = (self.pos + take) % self.total_frames
            written += take
        if abs(self.gain - 1.0) > 1e-5:
            out *= self.gain
        return out


class SoundLabAudioController(QObject):
    """Manage a dedicated 512-frame low-latency WASAPI stream for Pad Lab & Sustain preview.

    Kept strictly separate from ``AuditionController``'s 2048-frame high-stability browser stream
    so normal file browsing never incurs low-latency callback overhead.
    """

    previewPositionChanged = Signal(str, float, bool)  # (tag, seconds, is_playing)
    padTelemetryUpdated = Signal(float, float, float, float, float)  # (x, y, z, speed, peak)
    padVisualStateUpdated = Signal(object, object, int, int)
    performanceActiveChanged = Signal(bool)  # True during live Pad gesture / recording
    deviceErrorOccurred = Signal(str)

    def __init__(
        self,
        *,
        device_name: str = "",
        on_will_start_audio: Callable[[], None] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_will_start_audio = on_will_start_audio
        self._requested_device = str(device_name or "").strip()
        dev_idx, _name, rate, _matched = resolve_output_device(self._requested_device)
        self._device_idx: int | None = dev_idx
        self._rate = max(8000, int(rate))

        self.mixer = PadMixer(self._rate)

        self._lock = threading.Lock()
        self._stream = None
        self._mode: str = "idle"  # idle | pad | preview
        self._preview: _BufferPreviewSource | None = None
        self._preview_tag: str = ""
        self._volume_gain: float = 1.0
        self._closed = False
        self._perf_active = False

        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(30)
        self._ui_timer.timeout.connect(self._on_ui_tick)

        self._idle_perf_timer = QTimer(self)
        self._idle_perf_timer.setSingleShot(True)
        self._idle_perf_timer.setInterval(2800)
        self._idle_perf_timer.timeout.connect(self._clear_performance_active)

    @property
    def sample_rate(self) -> int:
        return self._rate

    @property
    def active_mode(self) -> str:
        return self._mode

    @property
    def preview_tag(self) -> str:
        return self._preview_tag

    def is_preview_playing(self, tag: str | None = None) -> bool:
        with self._lock:
            if self._mode != "preview" or self._preview is None or self._preview.finished:
                return False
            return True if tag is None else (self._preview_tag == tag)

    def set_volume_db(self, db: float) -> None:
        gain = 0.0 if db <= -48.0 else float(10.0 ** (db / 20.0))
        with self._lock:
            self._volume_gain = gain
            if self._preview is not None:
                self._preview.gain = gain

    def set_output_device(self, device_name: str | None) -> None:
        self.stop_all(close_stream=True)
        self._requested_device = str(device_name or "").strip()
        dev_idx, _name, rate, _matched = resolve_output_device(self._requested_device)
        self._device_idx = dev_idx
        self._rate = max(8000, int(rate))
        self.mixer.set_sample_rate(self._rate)

    def _mark_performance_active(self) -> None:
        self._idle_perf_timer.start()
        if not self._perf_active:
            self._perf_active = True
            self.performanceActiveChanged.emit(True)

    def _clear_performance_active(self) -> None:
        if self._mode == "pad" and (
            self.mixer.kinematics.effective_gate
            or self.mixer.looper.is_playing
            or self.mixer.is_capturing
        ):
            self._idle_perf_timer.start()
            return
        if self._perf_active:
            self._perf_active = False
            self.performanceActiveChanged.emit(False)

    def _ensure_stream_open(self) -> bool:
        if self._closed:
            return False
        with self._lock:
            if self._stream is not None and bool(getattr(self._stream, "active", True)):
                return True
            stale, self._stream = self._stream, None
        _close_stream(stale)

        try:
            import sounddevice as sd

            candidates = (self._device_idx, None) if self._device_idx is not None else (None,)
            last_exc: Exception | None = None
            opened = None
            for cand in candidates:
                try:
                    s = sd.OutputStream(
                        samplerate=self._rate,
                        channels=2,
                        dtype="float32",
                        blocksize=LAB_BLOCKSIZE,
                        latency="low",
                        device=cand,
                        callback=self._audio_callback,
                    )
                    s.start()
                    opened = s
                    break
                except Exception as exc:
                    last_exc = exc
            if opened is None:
                if last_exc is not None:
                    raise last_exc
                return False
        except Exception as exc:
            self.deviceErrorOccurred.emit(f"无法打开低延迟声卡流：{exc}")
            return False

        with self._lock:
            self._stream = opened
        return True

    def activate_pad_stream(self) -> bool:
        """Ensure low-latency Pad mixer output is live and pause main browser audition."""
        if self._closed:
            return False
        if self._on_will_start_audio is not None:
            self._on_will_start_audio()
        if not self._ensure_stream_open():
            return False
        prev_tag = ""
        with self._lock:
            if self._mode == "preview":
                prev_tag = self._preview_tag
                self._preview = None
                self._preview_tag = ""
            self._mode = "pad"
        if prev_tag:
            self.previewPositionChanged.emit(prev_tag, 0.0, False)
        self._mark_performance_active()
        if not self._ui_timer.isActive():
            self._ui_timer.start()
        return True

    def play_buffer_preview(
        self,
        tag: str,
        audio: np.ndarray,
        sample_rate: int,
        *,
        loop: bool,
        start_sec: float = 0.0,
    ) -> bool:
        """Play an in-memory buffer (Sustain A/B or Bounced Take) with optional seamless loop."""
        if self._closed or audio.size == 0:
            return False
        if self._on_will_start_audio is not None:
            self._on_will_start_audio()

        arr = audio
        if int(sample_rate) != self._rate and int(sample_rate) > 0:
            from audiosearch.audioio.resample import resample

            arr = resample(arr, int(sample_rate), self._rate)

        if not self._ensure_stream_open():
            return False

        start_frame = max(0, int(round(float(start_sec) * self._rate)))
        old_tag = ""
        with self._lock:
            if self._mode == "preview" and self._preview_tag and self._preview_tag != tag:
                old_tag = self._preview_tag
            self._preview = _BufferPreviewSource(
                arr, loop=loop, start_frame=start_frame, gain=self._volume_gain
            )
            self._preview_tag = str(tag)
            self._mode = "preview"

        if old_tag:
            self.previewPositionChanged.emit(old_tag, 0.0, False)
        self.previewPositionChanged.emit(tag, start_frame / self._rate, True)
        if not self._ui_timer.isActive():
            self._ui_timer.start()
        return True

    def stop_preview(self, tag: str | None = None) -> None:
        stopped_tag = ""
        with self._lock:
            if self._mode != "preview":
                return
            if tag is not None and self._preview_tag != tag:
                return
            stopped_tag = self._preview_tag
            self._preview = None
            self._preview_tag = ""
            self._mode = "idle"
        if stopped_tag:
            self.previewPositionChanged.emit(stopped_tag, 0.0, False)

    def stop_pad(self) -> None:
        self.mixer.silence_immediately()
        with self._lock:
            if self._mode == "pad":
                self._mode = "idle"
        self.padVisualStateUpdated.emit([], {}, -1, 0)
        self._clear_performance_active()

    def stop_all(self, *, close_stream: bool = False) -> None:
        stopped_tag = ""
        stream_to_close = None
        with self._lock:
            if self._mode == "preview":
                stopped_tag = self._preview_tag
            self._preview = None
            self._preview_tag = ""
            self._mode = "idle"
            if close_stream:
                stream_to_close, self._stream = self._stream, None
        self.mixer.silence_immediately()
        self._ui_timer.stop()
        self._idle_perf_timer.stop()
        if self._perf_active:
            self._perf_active = False
            self.performanceActiveChanged.emit(False)
        if stopped_tag:
            self.previewPositionChanged.emit(stopped_tag, 0.0, False)
        self.padVisualStateUpdated.emit([], {}, -1, 0)
        if stream_to_close is not None:
            _close_stream(stream_to_close)

    def close(self) -> None:
        self._closed = True
        self.stop_all(close_stream=True)

    # ----------------------------------------------------------------- Callback & UI Tick
    def _audio_callback(self, outdata, frames: int, _time, _status) -> None:  # noqa: ANN001
        mode = self._mode
        if mode == "pad":
            try:
                blk = self.mixer.pull_audio(frames)
                gain = self._volume_gain
                if abs(gain - 1.0) > 1e-5:
                    outdata[:] = blk * gain
                else:
                    outdata[:] = blk
            except Exception:
                outdata.fill(0.0)
            return

        if mode == "preview":
            src = self._preview
            if src is not None:
                try:
                    outdata[:] = src.pull(frames)
                    return
                except Exception:
                    pass
        outdata.fill(0.0)

    def _on_ui_tick(self) -> None:
        mode = self._mode
        if mode == "pad":
            x, y, z, spd, gate = self.mixer.kinematics.current_readout
            peak = self.mixer.last_peak
            self.padTelemetryUpdated.emit(x, y, z, spd, peak)
            layer_vis, pool_pos, last_idx, trig_seq = self.mixer.visual_telemetry()
            self.padVisualStateUpdated.emit(layer_vis, pool_pos, last_idx, trig_seq)
            if gate or self.mixer.looper.is_playing or self.mixer.is_capturing:
                self._mark_performance_active()
            return

        if mode == "preview":
            with self._lock:
                src = self._preview
                tag = self._preview_tag
            if src is None:
                return
            pos_sec = src.pos / max(1, self._rate)
            if src.finished:
                self.stop_preview(tag)
            else:
                self.previewPositionChanged.emit(tag, pos_sec, True)
            return

        self._ui_timer.stop()
