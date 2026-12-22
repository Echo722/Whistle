"""Persistent WASAPI/PortAudio output sink for local audition.

Why one persistent stereo stream instead of opening/closing per clip:
repeatedly tearing down and re-creating Windows audio streams (especially across
mono/stereo channel-count switches) stalls drivers and can leave a device
silently muted while the callback keeps advancing frames. Keeping one stream
open at the device's own sample rate and switching the pull source to ``None``
on pause/stop gives instant, glitch-free switching.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

# Large enough to ride out Qt repaints and Python GIL pauses without xruns,
# while staying ~42 ms at 48 kHz for crisp play/pause responsiveness.
DEFAULT_BLOCKSIZE = 2048
_SQRT1_2 = math.sqrt(0.5)


@dataclass(frozen=True, slots=True)
class OutputDeviceInfo:
    """Selectable local audio output endpoint metadata."""

    index: int
    name: str
    hostapi_name: str
    default_samplerate: int
    max_output_channels: int
    is_default: bool = False


def list_output_devices() -> list[OutputDeviceInfo]:
    """Return available output devices, preferring Windows WASAPI shared endpoints."""
    try:
        import sounddevice as sd

        hostapis = list(sd.query_hostapis())
        devices = list(sd.query_devices())
    except Exception:
        return []

    target_host_idx: int | None = None
    for idx, host in enumerate(hostapis):
        if "wasapi" in str(host.get("name", "")).lower():
            target_host_idx = idx
            break
    if target_host_idx is None:
        try:
            target_host_idx = int(sd.default.hostapi)
        except Exception:
            target_host_idx = 0 if hostapis else None

    default_out_idx = -1
    if target_host_idx is not None and 0 <= target_host_idx < len(hostapis):
        default_out_idx = int(hostapis[target_host_idx].get("default_output_device", -1))

    collected: dict[str, OutputDeviceInfo] = {}
    for dev_idx, dev in enumerate(devices):
        max_ch = int(dev.get("max_output_channels", 0) or 0)
        if max_ch < 1:
            continue
        dev_host = int(dev.get("hostapi", -1))
        if target_host_idx is not None and dev_host != target_host_idx:
            continue
        name = str(dev.get("name", "") or f"Output #{dev_idx}").strip()
        host_name = (
            str(hostapis[dev_host].get("name", ""))
            if 0 <= dev_host < len(hostapis)
            else ""
        )
        raw_rate = int(round(float(dev.get("default_samplerate") or 48000)))
        rate = raw_rate if raw_rate > 0 else 48000
        is_def = dev_idx == default_out_idx
        info = OutputDeviceInfo(
            index=dev_idx,
            name=name,
            hostapi_name=host_name,
            default_samplerate=rate,
            max_output_channels=max_ch,
            is_default=is_def,
        )
        prev = collected.get(name)
        if prev is None or (info.is_default and not prev.is_default) or (
            not prev.is_default and info.max_output_channels > prev.max_output_channels
        ):
            collected[name] = info

    if not collected and target_host_idx is not None:
        for dev_idx, dev in enumerate(devices):
            max_ch = int(dev.get("max_output_channels", 0) or 0)
            if max_ch < 1:
                continue
            dev_host = int(dev.get("hostapi", -1))
            name = str(dev.get("name", "") or f"Output #{dev_idx}").strip()
            host_name = (
                str(hostapis[dev_host].get("name", ""))
                if 0 <= dev_host < len(hostapis)
                else ""
            )
            raw_rate = int(round(float(dev.get("default_samplerate") or 48000)))
            rate = raw_rate if raw_rate > 0 else 48000
            if name not in collected:
                collected[name] = OutputDeviceInfo(
                    index=dev_idx,
                    name=name,
                    hostapi_name=host_name,
                    default_samplerate=rate,
                    max_output_channels=max_ch,
                    is_default=False,
                )

    items = list(collected.values())
    items.sort(key=lambda d: (0 if d.is_default else 1, d.index))
    return items


def resolve_output_device(
    device_name: str | None = None, *, fallback_rate: int = 48000
) -> tuple[int | None, str, int, bool]:
    """Resolve ``(device_index, resolved_name, samplerate, matched)`` for ``device_name``."""
    target = str(device_name or "").strip()
    devices = list_output_devices()
    default_dev = next((d for d in devices if d.is_default), devices[0] if devices else None)

    if target:
        for dev in devices:
            if dev.name == target:
                return dev.index, dev.name, dev.default_samplerate, True
        target_cf = target.casefold()
        for dev in devices:
            if dev.name.casefold() == target_cf:
                return dev.index, dev.name, dev.default_samplerate, True
        if default_dev is not None:
            return default_dev.index, default_dev.name, default_dev.default_samplerate, False
        idx, rate = _preferred_output_device(fallback_rate)
        return idx, "", rate, False

    if default_dev is not None:
        return default_dev.index, default_dev.name, default_dev.default_samplerate, True
    idx, rate = _preferred_output_device(fallback_rate)
    return idx, "", rate, True


def _preferred_output_device(fallback_rate: int = 48000) -> tuple[int | None, int]:
    """Return ``(device_index, default_samplerate)``, preferring WASAPI shared output."""
    try:
        import sounddevice as sd

        for host in sd.query_hostapis():
            if "wasapi" not in str(host.get("name", "")).lower():
                continue
            index = int(host.get("default_output_device", -1))
            if index < 0:
                continue
            info = sd.query_devices(index)
            if int(info.get("max_output_channels", 0)) >= 1:
                rate = int(info.get("default_samplerate") or fallback_rate)
                return index, (rate if rate > 0 else fallback_rate)
        default_info = sd.query_devices(kind="output")
        if int(default_info.get("max_output_channels", 0)) >= 1:
            rate = int(default_info.get("default_samplerate") or fallback_rate)
            return None, (rate if rate > 0 else fallback_rate)
    except Exception:
        pass
    return None, fallback_rate


def default_output_rate(fallback: int = 48000) -> int:
    """The preferred output device's own rate, avoiding runtime resampling."""
    _, rate = _preferred_output_device(fallback)
    return rate


def _close_stream(stream: object | None) -> None:
    if stream is None:
        return
    try:
        abort = getattr(stream, "abort", None)
        if callable(abort):
            abort()
        else:
            stream.stop()  # type: ignore[attr-defined]
        stream.close()  # type: ignore[attr-defined]
    except Exception:  # a stream already torn down by the device
        pass


def _downmix_to_output(block: np.ndarray, outdata: np.ndarray, written: int) -> None:
    """Copy or downmix ``block[:written]`` into ``outdata[:written]`` safely."""
    src_ch = int(block.shape[1])
    dst_ch = int(outdata.shape[1])
    if written <= 0 or src_ch <= 0 or dst_ch <= 0:
        return
    src = block[:written]
    if dst_ch == 1:
        outdata[:written, 0] = src[:, 0] if src_ch == 1 else src.mean(axis=1)
        return
    if src_ch == 1:
        mono = src[:, 0]
        outdata[:written, 0] = mono
        outdata[:written, 1] = mono
        return
    if src_ch == 2:
        outdata[:written, :2] = src
        return
    # Safe normalized stereo downmix preserving center, LFE, and surround channels.
    if src_ch == 3:
        inv_w = 1.0 / (1.0 + _SQRT1_2)
        outdata[:written, 0] = (src[:, 0] + _SQRT1_2 * src[:, 2]) * inv_w
        outdata[:written, 1] = (src[:, 1] + _SQRT1_2 * src[:, 2]) * inv_w
        return
    if src_ch == 4:
        outdata[:written, 0] = 0.5 * (src[:, 0] + src[:, 2])
        outdata[:written, 1] = 0.5 * (src[:, 1] + src[:, 3])
        return
    if src_ch == 6:
        inv_w = 1.0 / (1.0 + _SQRT1_2 + 0.5 + _SQRT1_2)
        center_lfe = _SQRT1_2 * src[:, 2] + 0.5 * src[:, 3]
        outdata[:written, 0] = (src[:, 0] + center_lfe + _SQRT1_2 * src[:, 4]) * inv_w
        outdata[:written, 1] = (src[:, 1] + center_lfe + _SQRT1_2 * src[:, 5]) * inv_w
        return
    if src_ch == 8:
        inv_w = 1.0 / (1.0 + 3.0 * _SQRT1_2 + 0.5)
        center_lfe = _SQRT1_2 * src[:, 2] + 0.5 * src[:, 3]
        outdata[:written, 0] = (
            src[:, 0] + center_lfe + _SQRT1_2 * (src[:, 4] + src[:, 6])
        ) * inv_w
        outdata[:written, 1] = (
            src[:, 1] + center_lfe + _SQRT1_2 * (src[:, 5] + src[:, 7])
        ) * inv_w
        return
    outdata[:written, 0] = src[:, 0::2].mean(axis=1)
    outdata[:written, 1] = src[:, 1::2].mean(axis=1)


class SoundDeviceSink:
    def __init__(
        self, sample_rate_hz: int, channel_count: int = 2, *, device: int | None = None
    ) -> None:
        self.sample_rate_hz = sample_rate_hz
        self.channel_count = max(1, min(channel_count, 2))
        self.device_error: str | None = None
        self.last_warning: str | None = None
        self.fallback_used: bool = False
        self._device = device
        self._lock = threading.Lock()
        self._stream = None
        self._pull: Callable[[int], np.ndarray] | None = None
        self._config_gen = 0
        self._opening = 0
        self._closed = False
        self._active_channels = self.channel_count

    # ------------------------------------------------------------------ probe
    def available(self) -> bool:
        """Whether PortAudio can see an output device at all."""
        try:
            import sounddevice as sd

            devices = list(sd.query_devices())
        except Exception as exc:  # missing dependency, absent PortAudio
            self.device_error = f"音频输出不可用：{exc}"
            return False
        has_output = any(int(d.get("max_output_channels", 0)) > 0 for d in devices)
        if not has_output:
            self.device_error = "没有可用的音频输出设备"
            return False
        self.device_error = None
        if self._device is not None:
            dev_ok = (
                0 <= self._device < len(devices)
                and int(devices[self._device].get("max_output_channels", 0)) > 0
            )
            if not dev_ok:
                try:
                    default_info = sd.query_devices(kind="output")
                    if isinstance(default_info, dict):
                        def_rate = int(
                            round(float(default_info.get("default_samplerate") or 0))
                        )
                        if def_rate > 0:
                            self.sample_rate_hz = def_rate
                except Exception:
                    pass
                self.fallback_used = True
        return True

    # ---------------------------------------------------------------- transport
    def start(self, pull: Callable[[int], np.ndarray], _channel_count: int = 2) -> bool:
        with self._lock:
            if self._closed:
                self._pull = None
                return False
            self._pull = pull
            stream = self._stream
            is_active = False
            if stream is not None:
                try:
                    is_active = bool(getattr(stream, "active", True))
                except Exception:
                    is_active = False
            if stream is not None and is_active:
                self.device_error = None
                return True
            dead, self._stream = self._stream, None
            gen = self._config_gen
            device = self._device
            rate = self.sample_rate_hz
            channels = self.channel_count
            self._opening += 1
        _close_stream(dead)

        try:
            stream, opened_rate, opened_ch, warning = self._open_stream_spec(
                device, rate, channels
            )
        except Exception as exc:
            with self._lock:
                self._opening = max(0, self._opening - 1)
                if self._config_gen == gen:
                    self._pull = None
                    self._stream = None
                    self.device_error = f"无法打开音频输出：{exc}"
            return False

        stale = None
        with self._lock:
            self._opening = max(0, self._opening - 1)
            if self._closed or self._config_gen != gen or self._pull is not pull:
                stale = stream
                ok = False
            else:
                self._stream = stream
                self.sample_rate_hz = opened_rate
                self._active_channels = opened_ch
                self.device_error = None
                self.fallback_used = bool(warning and "回退默认设备" in warning)
                if warning:
                    self.last_warning = warning
                ok = True
        if stale is not None:
            _close_stream(stale)
        return ok

    def stop(self) -> None:
        """Silence playback immediately while keeping the persistent stream open."""
        with self._lock:
            self._pull = None

    def close(self) -> None:
        """Stop and close the underlying PortAudio stream (call on window shutdown)."""
        with self._lock:
            self._closed = True
            self._config_gen += 1
            self._pull = None
            stream, self._stream = self._stream, None
        _close_stream(stream)

    def reconfigure(self, sample_rate_hz: int, *, device: int | None = None) -> None:
        """Switch target output device / rate cleanly by closing any active stream."""
        with self._lock:
            self._closed = False
            self._config_gen += 1
            self._pull = None
            stream, self._stream = self._stream, None
            self.sample_rate_hz = max(8000, int(sample_rate_hz))
            self._device = device
            self.device_error = None
            self.last_warning = None
            self.fallback_used = False
        _close_stream(stream)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ internals
    def _open_stream(self, device: int | None):
        stream, _rate, _ch, _warn = self._open_stream_spec(
            device, self.sample_rate_hz, self.channel_count
        )
        return stream

    def _open_stream_spec(
        self, device: int | None, sample_rate_hz: int, requested_channels: int
    ) -> tuple[object, int, int, str | None]:
        import sounddevice as sd

        candidates = (device, None) if device is not None else (None,)
        last_exc: Exception | None = None
        for idx, candidate in enumerate(candidates):
            max_out = 0
            dev_rate = 0
            try:
                dev_info = (
                    sd.query_devices(candidate)
                    if candidate is not None
                    else sd.query_devices(kind="output")
                )
                if isinstance(dev_info, dict):
                    max_out = int(dev_info.get("max_output_channels", 0) or 0)
                    dev_rate = int(round(float(dev_info.get("default_samplerate") or 0)))
            except Exception:
                pass

            pref_ch = requested_channels
            if max_out >= 1:
                pref_ch = min(requested_channels, max_out)
            ch_options = [pref_ch] if pref_ch == 1 else [pref_ch, 1]
            rate_options = [sample_rate_hz]
            if dev_rate > 0 and dev_rate != sample_rate_hz:
                rate_options.append(dev_rate)

            for try_rate in rate_options:
                for try_ch in ch_options:
                    stream = None
                    try:
                        stream = sd.OutputStream(
                            samplerate=try_rate,
                            channels=try_ch,
                            dtype="float32",
                            blocksize=DEFAULT_BLOCKSIZE,
                            latency="high",
                            device=candidate,
                            callback=self._stream_callback,
                        )
                        stream.start()
                        opened_rate = (
                            int(round(float(getattr(stream, "samplerate", 0) or 0)))
                            or try_rate
                        )
                        if idx > 0:
                            warn = (
                                "指定输出设备打开失败，已回退默认设备"
                                f"（{opened_rate} Hz / {try_ch}ch）"
                            )
                        elif opened_rate != sample_rate_hz:
                            warn = (
                                f"输出设备不支持 {sample_rate_hz} Hz，已切换至 "
                                f"{opened_rate} Hz（{try_ch}ch）"
                            )
                        else:
                            warn = None
                        return stream, opened_rate, try_ch, warn
                    except Exception as exc:
                        _close_stream(stream)
                        last_exc = exc
        assert last_exc is not None
        raise last_exc

    def _stream_callback(self, outdata, frames, _time, status) -> None:  # noqa: ANN001 - PortAudio API
        try:
            pull = self._pull
            if pull is None or self._opening > 0:
                outdata.fill(0.0)
                return
            eof = self._fill_outdata(pull, outdata, frames, status)
            if eof and self._pull is pull:
                self._pull = None
        except Exception as exc:
            try:
                outdata.fill(0.0)
            except Exception:
                pass
            self.last_warning = f"音频回调异常：{exc}"

    def _fill_outdata(
        self, pull: Callable[[int], np.ndarray], outdata, frames, status  # noqa: ANN001
    ) -> bool:
        try:
            block = pull(frames)
            block = np.asarray(block, dtype=np.float32)
            if block.ndim == 1:
                block = block[:, np.newaxis]
            outdata.fill(0.0)
            if block.shape[0] == 0 and frames > 0:
                if status:
                    self.last_warning = f"音频输出异常：{status}"
                return True
            if block.size > 0 and not np.all(np.isfinite(block)):
                block = np.nan_to_num(block, nan=0.0, posinf=1.0, neginf=-1.0)
            written = min(int(block.shape[0]), int(frames))
            if written > 0:
                _downmix_to_output(block, outdata, written)
                np.clip(outdata[:written], -1.0, 1.0, out=outdata[:written])
            if status:  # under/overflow: transient warning, never fatal device_error
                self.last_warning = f"音频输出异常：{status}"
            return False
        except Exception as exc:
            try:
                outdata.fill(0.0)
            except Exception:
                pass
            self.last_warning = f"音频回调异常：{exc}"
            return False

    def _callback(self, pull: Callable[[int], np.ndarray]):
        def callback(outdata, frames, _time, status) -> None:  # noqa: ANN001 - PortAudio API
            self._fill_outdata(pull, outdata, frames, status)

        return callback


__all__ = [
    "DEFAULT_BLOCKSIZE",
    "OutputDeviceInfo",
    "SoundDeviceSink",
    "_preferred_output_device",
    "default_output_rate",
    "list_output_devices",
    "resolve_output_device",
]
