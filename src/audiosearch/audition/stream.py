"""Low-latency streaming decoder with polyphase/cubic resampling, loop, and volume."""

from __future__ import annotations

import contextlib
import math
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from audiosearch.audioio.decode import open_audio_file
from audiosearch.audioio.resample import _design, _ratio
from audiosearch.audition.player import AudioSink

STREAM_ZERO_CROSSINGS = 12
STREAM_KAISER_BETA = 6.0
FIRST_CHUNK_SECONDS = 0.06
CHUNK_SECONDS = 0.04
MAX_BUFFERED_SECONDS = 0.16


def _filter_window(
    window_src: np.ndarray,
    up: int,
    down: int,
    bank: np.ndarray,
    out_frames: int,
) -> np.ndarray:
    """Apply polyphase ``bank`` over a pre-padded ``(past + in + future, channels)`` buffer."""
    rows = bank.shape[0]
    channels = window_src.shape[1]
    budget = max(1, (32 << 20) // max(1, rows * channels * 8))
    block = max(1, min(1 << 17, budget, out_frames))
    offsets = np.arange(rows, dtype=np.int64)
    src = window_src.astype(np.float64, copy=False)
    out = np.zeros((out_frames, channels), dtype=np.float64)
    for start in range(0, out_frames, block):
        stop = min(out_frames, start + block)
        positions = np.arange(start, stop, dtype=np.int64) * down
        base = positions // up
        phase = positions - base * up
        window = src[base[:, np.newaxis] + offsets[np.newaxis, :]]
        taps = bank[:, phase].astype(np.float64).T
        out[start:stop] = np.einsum("brc,br->bc", window, taps, optimize=True)
    return out.astype(np.float32)


class StreamingResampler:
    """Block-wise polyphase resampler with overlap-save state (zero boundary clicks)."""

    def __init__(
        self,
        src_rate: int,
        dst_rate: int,
        channels: int,
        *,
        zero_crossings: int = STREAM_ZERO_CROSSINGS,
        beta: float = STREAM_KAISER_BETA,
    ) -> None:
        if src_rate <= 0 or dst_rate <= 0 or channels <= 0:
            raise ValueError("rates and channels must be positive")
        self.src_rate = src_rate
        self.dst_rate = dst_rate
        self.channels = channels
        self.passthrough = src_rate == dst_rate
        if not self.passthrough:
            self._up, self._down = _ratio(src_rate, dst_rate)
            self._bank, self._past, self._future = _design(
                self._up, self._down, zero_crossings, beta
            )
            self._history = np.zeros((self._past, channels), dtype=np.float32)
            self._pending = np.zeros((0, channels), dtype=np.float32)
        else:
            self._up = self._down = 1
            self._past = self._future = 0

    def process(self, block: np.ndarray, *, eof: bool = False) -> np.ndarray:
        """Resample ``block`` ``(frames, channels)`` float32; flush tail when ``eof=True``."""
        data = np.asarray(block, dtype=np.float32)
        if data.ndim == 1:
            data = data[:, np.newaxis]
        if self.passthrough:
            return np.ascontiguousarray(data, dtype=np.float32)

        if data.shape[0] > 0:
            self._pending = (
                data if self._pending.shape[0] == 0 else np.concatenate([self._pending, data], axis=0)
            )

        outputs: list[np.ndarray] = []
        avail = self._pending.shape[0]
        if avail >= self._down + self._future:
            steps = (avail - self._future) // self._down
            in_consume = steps * self._down
            out_frames = steps * self._up
            window_src = np.concatenate(
                [self._history, self._pending[: in_consume + self._future]], axis=0
            )
            outputs.append(
                _filter_window(window_src, self._up, self._down, self._bank, out_frames)
            )
            if self._past > 0:
                self._history = window_src[in_consume : in_consume + self._past].copy()
            self._pending = self._pending[in_consume:]

        if eof and self._pending.shape[0] > 0:
            rem = self._pending.shape[0]
            out_frames = int(math.ceil(rem * self._up / self._down))
            pad_tail = np.zeros((self._future, self.channels), dtype=np.float32)
            window_src = np.concatenate([self._history, self._pending, pad_tail], axis=0)
            outputs.append(
                _filter_window(window_src, self._up, self._down, self._bank, out_frames)
            )
            self._pending = np.zeros((0, self.channels), dtype=np.float32)
            self._history = np.zeros((self._past, self.channels), dtype=np.float32)

        if not outputs:
            return np.zeros((0, self.channels), dtype=np.float32)
        if len(outputs) == 1:
            return np.ascontiguousarray(outputs[0], dtype=np.float32)
        return np.ascontiguousarray(np.concatenate(outputs, axis=0), dtype=np.float32)


class FractionalResampler:
    """Streaming 4-point Catmull-Rom cubic varispeed resampler for pitch/rate audition."""

    def __init__(
        self,
        src_rate: int,
        dst_rate: int,
        channels: int,
        *,
        speed: float = 1.0,
    ) -> None:
        if src_rate <= 0 or dst_rate <= 0 or channels <= 0 or speed <= 0:
            raise ValueError("rates, channels, and speed must be positive")
        self.src_rate = src_rate
        self.dst_rate = dst_rate
        self.channels = channels
        self.speed = float(speed)
        self._step = (src_rate / dst_rate) * self.speed
        # Seed with 1 zero sample at index 0 so index 1 corresponds to input sample 0.
        self._buf = np.zeros((1, channels), dtype=np.float32)
        self._pos = 1.0

    @property
    def is_idle(self) -> bool:
        return self._buf.shape[0] <= 1 and abs(self._pos - 1.0) < 1e-9

    def seed_last_sample(self, block: np.ndarray) -> None:
        """Keep the last passthrough frame seeded so live varispeed switches start seamlessly."""
        if block.shape[0] > 0:
            self._buf = np.ascontiguousarray(block[-1:], dtype=np.float32).copy()
            self._pos = 1.0

    def set_speed(self, speed: float) -> None:
        """Update playback speed ratio in-place without dropping buffered state."""
        clamped = max(0.0625, min(float(speed), 16.0))
        self.speed = clamped
        self._step = (self.src_rate / self.dst_rate) * clamped

    def process(self, block: np.ndarray, *, eof: bool = False) -> np.ndarray:
        data = np.asarray(block, dtype=np.float32)
        if data.ndim == 1:
            data = data[:, np.newaxis]
        if data.shape[0] > 0:
            self._buf = np.concatenate([self._buf, data], axis=0)

        if eof:
            # Pad 2 zero samples at tail so p2/p3 stay valid up to the last input frame.
            pad = np.zeros((2, self.channels), dtype=np.float32)
            work = np.concatenate([self._buf, pad], axis=0)
            max_pos = float(work.shape[0] - 3)
        else:
            work = self._buf
            max_pos = float(work.shape[0] - 3)

        if max_pos < self._pos or work.shape[0] < 4:
            if eof:
                self._buf = np.zeros((1, self.channels), dtype=np.float32)
                self._pos = 1.0
            return np.zeros((0, self.channels), dtype=np.float32)

        n_out = int(math.floor((max_pos - self._pos) / self._step)) + 1
        if n_out <= 0:
            return np.zeros((0, self.channels), dtype=np.float32)

        positions = self._pos + np.arange(n_out, dtype=np.float64) * self._step
        idx = np.floor(positions).astype(np.int64)
        t = (positions - idx)[:, np.newaxis]
        t2 = t * t
        t3 = t2 * t

        p0 = work[idx - 1].astype(np.float64)
        p1 = work[idx].astype(np.float64)
        p2 = work[idx + 1].astype(np.float64)
        p3 = work[idx + 2].astype(np.float64)

        out = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )

        self._pos = self._pos + n_out * self._step
        if eof:
            self._buf = np.zeros((1, self.channels), dtype=np.float32)
            self._pos = 1.0
        else:
            drop = max(int(math.floor(self._pos)) - 1, 0)
            if drop > 0:
                actual_drop = min(drop, self._buf.shape[0])
                self._buf = self._buf[actual_drop:]
                self._pos -= actual_drop

        return np.ascontiguousarray(out, dtype=np.float32)


class StreamingWSOLA:
    """Low-latency pure-NumPy streaming WSOLA time-scaler with 50% periodic Hann COLA."""

    def __init__(
        self,
        sample_rate: int,
        channels: int,
        win_ms: float = 36.0,
        search_ms: float = 10.0,
    ) -> None:
        if sample_rate <= 0 or channels <= 0:
            raise ValueError("sample_rate and channels must be positive")
        self.sr = int(sample_rate)
        self.ch = int(channels)
        self.win = max(64, int(round(self.sr * win_ms / 1000.0)) // 2 * 2)
        self.hop_out = self.win // 2
        self.search = max(16, int(round(self.sr * search_ms / 1000.0)))
        # Periodic Hann sums to exactly 1.0 at 50% overlap.
        idx = np.arange(self.win, dtype=np.float32)
        self.hann = (0.5 * (1.0 - np.cos(2.0 * np.pi * idx / self.win))).astype(np.float32)[:, None]
        self._buf = np.zeros((0, self.ch), dtype=np.float32)
        self._read_pos = 0.0
        self._ola_tail = np.zeros((self.hop_out, self.ch), dtype=np.float32)
        self._ref_tail = np.zeros((self.hop_out,), dtype=np.float32)
        self._started = False

    @property
    def started(self) -> bool:
        return self._started

    @property
    def has_pending(self) -> bool:
        return self._started or self._buf.shape[0] > 0

    def reset(self) -> None:
        self._buf = np.zeros((0, self.ch), dtype=np.float32)
        self._read_pos = 0.0
        self._ola_tail.fill(0.0)
        self._ref_tail.fill(0.0)
        self._started = False

    def _emit_ready(self, stretch_factor: float, *, final: bool = False) -> np.ndarray:
        hop_in = max(1.0, self.hop_out * max(0.0625, min(float(stretch_factor), 16.0)))
        real_len = self._buf.shape[0]
        if final and not self._started and 0 < real_len < self.win:
            # Preserve ultra-short transient clips verbatim rather than zeroing frame 0 with Hann.
            out = np.ascontiguousarray(self._buf[:real_len], dtype=np.float32).copy()
            self.reset()
            return out
        chunks: list[np.ndarray] = []

        while True:
            base = int(round(self._read_pos))
            lo = max(0, base - self.search)
            hi = base + self.search
            if not final and hi + self.win > real_len:
                break
            if final:
                if base >= real_len:
                    break
                hi = min(hi, max(lo, real_len - 1))
                need = max(hi, base) + self.win - self._buf.shape[0]
                if need > 0:
                    self._buf = np.concatenate(
                        [self._buf, np.zeros((need, self.ch), dtype=np.float32)], axis=0
                    )

            if not self._started or final:
                best = base
                self._started = True
            else:
                seg = self._buf[lo : hi + self.hop_out].mean(axis=1)
                n_cand = hi - lo + 1
                if n_cand > 1 and np.any(self._ref_tail):
                    seg2 = seg[::2]
                    ref2 = self._ref_tail[::2]
                    m = len(ref2)
                    if len(seg2) >= m:
                        wins = np.lib.stride_tricks.sliding_window_view(seg2, m)
                        dots = wins @ ref2
                        norms = np.sqrt(np.sum(wins * wins, axis=1) + 1e-12)
                        coarse = int(np.argmax(dots / norms)) * 2
                        r_lo = max(0, coarse - 2)
                        r_hi = min(n_cand - 1, coarse + 2)
                        sub = np.lib.stride_tricks.sliding_window_view(
                            seg[r_lo : r_hi + self.hop_out], self.hop_out
                        )
                        s_dots = sub @ self._ref_tail
                        s_norms = np.sqrt(np.sum(sub * sub, axis=1) + 1e-12)
                        best = lo + r_lo + int(np.argmax(s_dots / s_norms))
                    else:
                        best = base
                else:
                    best = base

            frame = self._buf[best : best + self.win]
            windowed = frame * self.hann
            out = self._ola_tail + windowed[: self.hop_out]
            chunks.append(out)
            self._ola_tail = windowed[self.hop_out :].copy()

            nat = best + self.hop_out
            if nat + self.hop_out <= self._buf.shape[0]:
                self._ref_tail = self._buf[nat : nat + self.hop_out].mean(axis=1).copy()
            else:
                self._ref_tail = frame[self.hop_out :].mean(axis=1).copy()

            self._read_pos += hop_in
            if not final:
                drop = max(0, int(self._read_pos) - self.search - self.win)
                if drop > 8192:
                    self._buf = self._buf[drop:]
                    self._read_pos -= drop
                    real_len = self._buf.shape[0]

        if final:
            if self._started and np.any(self._ola_tail):
                chunks.append(self._ola_tail.copy())
            self.reset()

        if not chunks:
            return np.zeros((0, self.ch), dtype=np.float32)
        return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)

    def process(self, frames: np.ndarray, stretch_factor: float) -> np.ndarray:
        data = np.asarray(frames, dtype=np.float32)
        if data.ndim == 1:
            data = data[:, np.newaxis]
        if data.shape[0] > 0:
            self._buf = (
                data if self._buf.shape[0] == 0 else np.concatenate([self._buf, data], axis=0)
            )
        return self._emit_ready(stretch_factor, final=False)

    def flush(self, stretch_factor: float) -> np.ndarray:
        return self._emit_ready(stretch_factor, final=True)


def _norm_path_key(path: Path | str) -> str:
    """Normalize a filesystem path for cross-worker comparison on Windows/POSIX."""
    p = path if isinstance(path, Path) else Path(path)
    try:
        text = str(p.resolve())
    except (OSError, ValueError):
        try:
            text = os.path.abspath(str(p))
        except (OSError, ValueError):
            text = str(p)
    text = os.path.normpath(text)
    if os.name == "nt":
        return text.casefold()
    return text


@dataclass(slots=True)
class _QueuedChunk:
    samples: np.ndarray
    orig_start_sec: float
    orig_sec_per_frame: float


class StreamingPlayer:
    """Streams decoded PCM chunks from disk with loop, selection, volume, pitch & rate."""

    def __init__(self, sink: AudioSink, target_rate_hz: int) -> None:
        self._sink = sink
        self._target_rate = target_rate_hz
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        # Serializes sink.start() and stale-start cleanup across workers/resume;
        # NEVER acquired by stop()/pause()/load_and_play()/close() so UI stays non-blocking.
        self._sink_start_lock = threading.Lock()
        self._chunks: deque[_QueuedChunk] = deque()
        self._buffered_frames = 0
        self._max_buffer_frames = int(MAX_BUFFERED_SECONDS * target_rate_hz)
        self._decode_eof = False
        self._loading = False
        self._paused_by_user = False
        self._channels = 2
        self._state = "empty"  # empty | playing | paused | finished
        self._position_seconds = 0.0
        self._generation = 0
        self._path: Path | None = None
        self._end_seconds: float | None = None
        self._selection: tuple[float, float] | None = None
        self._selection_rev = 0
        self._loop = False
        self._volume_gain = 1.0
        self._pitch_semitones = 0.0
        self._rate = 1.0
        self._preserve_pitch = False
        self._stop_event: threading.Event | None = None
        self._worker_thread: threading.Thread | None = None
        self._active_workers: dict[threading.Thread, Path] = {}
        self._active_stop_events: dict[threading.Thread, threading.Event] = {}
        self._sink_token = 0
        self._sink_wanted = False
        self._closed = False
        self._callbacks: tuple[
            Callable[[int, float], None] | None,
            Callable[[int, str], None] | None,
            Callable[[int], None] | None,
        ] = (None, None, None)

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def position_seconds(self) -> float:
        with self._lock:
            return self._position_seconds

    @property
    def volume_gain(self) -> float:
        with self._lock:
            return self._volume_gain

    @property
    def loop(self) -> bool:
        with self._lock:
            return self._loop

    @property
    def pitch_semitones(self) -> float:
        with self._lock:
            return self._pitch_semitones

    @property
    def rate(self) -> float:
        with self._lock:
            return self._rate

    @property
    def preserve_pitch(self) -> bool:
        with self._lock:
            return self._preserve_pitch

    @property
    def has_buffered_audio(self) -> bool:
        with self._lock:
            return self._buffered_frames > 0 or (not self._decode_eof and not self._loading)

    @property
    def is_loading(self) -> bool:
        with self._lock:
            return self._loading and not self._paused_by_user

    @property
    def is_paused_while_loading(self) -> bool:
        with self._lock:
            return self._loading and self._paused_by_user

    @property
    def selection(self) -> tuple[float, float] | None:
        with self._lock:
            return self._selection

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def set_volume_gain(self, gain: float) -> None:
        with self._lock:
            self._volume_gain = max(0.0, min(float(gain), 4.0))

    def set_loop(self, enabled: bool) -> None:
        with self._cond:
            self._loop = bool(enabled)
            self._cond.notify_all()

    def set_selection(self, selection: tuple[float, float] | None) -> None:
        with self._cond:
            self._selection = selection
            self._end_seconds = None
            self._selection_rev += 1
            self._cond.notify_all()

    def set_preserve_pitch(self, enabled: bool) -> None:
        """Toggle independent Pitch/Rate mode in real time without restarting decoder."""
        with self._lock:
            self._preserve_pitch = bool(enabled)

    def set_pitch_rate(self, pitch_semitones: float, rate: float) -> None:
        """Update pitch (semitones) and rate in real time without restarting decoder."""
        with self._lock:
            self._pitch_semitones = max(-24.0, min(float(pitch_semitones), 24.0))
            self._rate = max(0.25, min(float(rate), 4.0))

    def _effective_speed(self) -> float:
        with self._lock:
            return self._rate * (2.0 ** (self._pitch_semitones / 12.0))

    def _start_sink(
        self, pull: Callable[[int], np.ndarray], channels: int
    ) -> bool:
        """Start sink without holding playback locks; returns False on failure."""
        try:
            res = self._sink.start(pull, channels)
        except Exception:
            return False
        if res is False:
            return False
        if getattr(self._sink, "device_error", None):
            return False
        return True

    def _make_pull(self, gen: int) -> Callable[[int], np.ndarray]:
        """Bind a pull callback to generation ``gen`` so stale callbacks stay silent."""

        def _pull_for_gen(frames: int) -> np.ndarray:
            return self._pull(frames, expected_gen=gen)

        return _pull_for_gen

    def _join_worker(self, timeout: float = 2.0) -> bool:
        cur = threading.current_thread()
        with self._lock:
            threads = [th for th in self._active_workers if th is not cur]
            if (
                self._worker_thread is not None
                and self._worker_thread is not cur
                and self._worker_thread not in threads
            ):
                threads.append(self._worker_thread)
        deadline = time.monotonic() + max(0.0, float(timeout))
        all_done = True
        for th in threads:
            if not th.is_alive():
                continue
            rem = deadline - time.monotonic()
            if rem > 0.0:
                th.join(timeout=rem)
            if th.is_alive():
                all_done = False
        return all_done

    def wait_for_all_workers(self, timeout: float = 3.0) -> bool:
        """Synchronously wait for all active/stopping decoder workers to exit."""
        return self._join_worker(timeout=timeout)

    def wait_for_workers(self, timeout: float = 2.0) -> bool:
        """Synchronously wait for all active/stopping decoder workers to exit."""
        return self._join_worker(timeout=timeout)

    def is_current_path_in(self, paths: Iterable[Path | str]) -> bool:
        """Return True if the active/current playback stream targets one of ``paths``."""
        target_keys = {_norm_path_key(p) for p in paths}
        if not target_keys:
            return False
        with self._lock:
            if self._path is None or _norm_path_key(self._path) not in target_keys:
                return False
            cur_worker = self._worker_thread
            return (
                self._state == "playing"
                or self._loading
                or (cur_worker is not None and cur_worker.is_alive())
            )

    def wait_for_paths(
        self, paths: Iterable[Path | str] | None, timeout: float = 3.0
    ) -> bool:
        """Wait for active/stopping decoder workers touching ``paths`` (or all if ``None``)."""
        if paths is None:
            return self.wait_for_all_workers(timeout=timeout)
        target_keys = {_norm_path_key(p) for p in paths}
        if not target_keys:
            return True
        cur = threading.current_thread()
        with self._lock:
            matches = [
                th
                for th, wpath in list(self._active_workers.items())
                if th is not cur and _norm_path_key(wpath) in target_keys
            ]
        if not matches:
            return True
        deadline = time.monotonic() + max(0.0, float(timeout))
        all_done = True
        for th in matches:
            if not th.is_alive():
                continue
            rem = deadline - time.monotonic()
            if rem > 0.0:
                th.join(timeout=rem)
            if th.is_alive():
                all_done = False
        return all_done

    def load_and_play(
        self,
        path: Path,
        start_seconds: float = 0.0,
        *,
        end_seconds: float | None = None,
        on_ready: Callable[[int, float], None] | None = None,
        on_error: Callable[[int, str], None] | None = None,
        on_finished: Callable[[int], None] | None = None,
    ) -> int:
        """Cancel any active stream and start streaming ``path`` from ``start_seconds``."""
        with self._cond:
            for ev in self._active_stop_events.values():
                ev.set()
            if self._stop_event is not None:
                self._stop_event.set()
            self._generation += 1
            gen = self._generation
            self._sink_token += 1
            self._sink_wanted = False
            self._chunks.clear()
            self._buffered_frames = 0
            self._decode_eof = False
            self._loading = True
            self._paused_by_user = False
            self._path = path
            self._end_seconds = end_seconds
            self._position_seconds = max(0.0, start_seconds)
            self._state = "paused"
            self._callbacks = (on_ready, on_error, on_finished)
            stop_event = threading.Event()
            self._stop_event = stop_event
            init_sel_rev = self._selection_rev
            thread = threading.Thread(
                target=self._decode_worker,
                args=(
                    gen,
                    path,
                    max(0.0, start_seconds),
                    end_seconds,
                    init_sel_rev,
                    stop_event,
                    on_ready,
                    on_error,
                    on_finished,
                ),
                daemon=True,
            )
            self._worker_thread = thread
            self._active_workers[thread] = Path(path)
            self._active_stop_events[thread] = stop_event
            self._cond.notify_all()

        self._sink.stop()
        try:
            thread.start()
        except Exception:
            with self._cond:
                self._active_workers.pop(thread, None)
                self._active_stop_events.pop(thread, None)
                if self._worker_thread is thread:
                    self._worker_thread = None
            raise
        return gen

    def pause(self) -> None:
        with self._cond:
            if self._state != "playing" and not self._loading:
                return
            self._paused_by_user = True
            self._state = "paused"
            self._sink_token += 1
            self._sink_wanted = False
            self._cond.notify_all()
        self._sink.stop()

    def resume(
        self,
        *,
        on_ready: Callable[[int, float], None] | None = None,
        on_error: Callable[[int, str], None] | None = None,
        on_finished: Callable[[int], None] | None = None,
    ) -> bool:
        """Resume from current cursor, or replay from selection/0 if already finished."""
        replay_args: tuple[Path, float, float | None] | None = None
        cb_ready = on_ready
        cb_error = on_error
        cb_finished = on_finished
        need_start_sink = False
        with self._cond:
            state = self._state
            path = self._path
            sel = self._selection
            if cb_ready is None:
                cb_ready = self._callbacks[0]
            if cb_error is None:
                cb_error = self._callbacks[1]
            if cb_finished is None:
                cb_finished = self._callbacks[2]
            if state == "paused" and self._loading and self._paused_by_user:
                self._paused_by_user = False
                self._cond.notify_all()
                return True
            has_audio = self._buffered_frames > 0 or (
                not self._decode_eof and not self._loading
            )
            if state == "paused" and has_audio:
                need_start_sink = True
            elif (
                state == "finished" or (state == "paused" and not has_audio)
            ) and path is not None:
                start = sel[0] if sel is not None else 0.0
                end = sel[1] if sel is not None else None
                replay_args = (path, start, end)

        start_failed = False
        if need_start_sink:
            with self._sink_start_lock:
                my_token = 0
                pull_fn: Callable[[int], np.ndarray] | None = None
                gen = 0
                channels = 2
                path = None
                with self._cond:
                    state = self._state
                    path = self._path
                    sel = self._selection
                    gen = self._generation
                    channels = self._channels
                    if state == "paused" and self._loading and self._paused_by_user:
                        self._paused_by_user = False
                        self._cond.notify_all()
                        return True
                    has_audio = self._buffered_frames > 0 or (
                        not self._decode_eof and not self._loading
                    )
                    if state == "paused" and has_audio and not self._closed:
                        self._paused_by_user = False
                        self._sink_token += 1
                        my_token = self._sink_token
                        self._sink_wanted = True
                        pull_fn = self._make_pull(gen)
                        self._cond.notify_all()
                    elif (
                        (state == "finished" or (state == "paused" and not has_audio))
                        and path is not None
                        and not self._closed
                    ):
                        start = sel[0] if sel is not None else 0.0
                        end = sel[1] if sel is not None else None
                        replay_args = (path, start, end)

                if pull_fn is not None:
                    if self._start_sink(pull_fn, channels):
                        actual_rate = int(
                            getattr(self._sink, "sample_rate_hz", 0) or 0
                        )
                        need_stop_sink = False
                        resumed_ok = False
                        with self._cond:
                            if (
                                my_token == self._sink_token
                                and gen == self._generation
                                and not self._closed
                                and not self._paused_by_user
                            ):
                                if actual_rate > 0 and actual_rate != self._target_rate:
                                    self._target_rate = actual_rate
                                    self._max_buffer_frames = int(
                                        MAX_BUFFERED_SECONDS * actual_rate
                                    )
                                    self._chunks.clear()
                                    self._buffered_frames = 0
                                    self._decode_eof = True
                                    self._loading = False
                                    self._state = "paused"
                                    self._sink_token += 1
                                    self._sink_wanted = False
                                    cur_sel = self._selection
                                    resume_end = (
                                        cur_sel[1]
                                        if cur_sel is not None
                                        else self._end_seconds
                                    )
                                    resume_pos = max(0.0, self._position_seconds)
                                    if path is not None:
                                        replay_args = (path, resume_pos, resume_end)
                                    need_stop_sink = True
                                    self._cond.notify_all()
                                else:
                                    self._state = "playing"
                                    resumed_ok = True
                                    self._cond.notify_all()
                            else:
                                # Holding _sink_start_lock guarantees no newer start() ran.
                                need_stop_sink = True
                        if need_stop_sink:
                            self._sink.stop()
                        if resumed_ok:
                            return True
                    else:
                        with self._cond:
                            if (
                                my_token == self._sink_token
                                and gen == self._generation
                                and not self._closed
                            ):
                                self._state = "paused"
                                self._sink_wanted = False
                                self._cond.notify_all()
                                start_failed = True

        if start_failed:
            self.stop()
            return False

        if replay_args is not None:
            r_path, r_start, r_end = replay_args
            self.load_and_play(
                r_path,
                r_start,
                end_seconds=r_end,
                on_ready=cb_ready,
                on_error=cb_error,
                on_finished=cb_finished,
            )
            return True
        return False

    def stop(self) -> None:
        """Immediately stop playback and invalidate active workers without blocking UI."""
        with self._cond:
            for ev in self._active_stop_events.values():
                ev.set()
            if self._stop_event is not None:
                self._stop_event.set()
            self._generation += 1
            self._sink_token += 1
            self._sink_wanted = False
            self._chunks.clear()
            self._buffered_frames = 0
            self._decode_eof = True
            self._loading = False
            self._paused_by_user = False
            self._end_seconds = None
            self._position_seconds = 0.0
            self._state = "paused" if self._path is not None else "empty"
            self._cond.notify_all()
        self._sink.stop()

    def close(self) -> None:
        with self._cond:
            self._closed = True
        self.stop()
        self._join_worker(timeout=2.0)
        self._sink.close()

    def set_target_rate(self, target_rate_hz: int) -> None:
        """Update playback target sample rate when switching output audio devices."""
        self.stop()
        with self._cond:
            self._target_rate = max(8000, int(target_rate_hz))
            self._max_buffer_frames = int(MAX_BUFFERED_SECONDS * self._target_rate)

    def _pull(
        self, frames: int, *, expected_gen: int | None = None
    ) -> np.ndarray:
        """Audio callback: reads only pre-decoded chunks from memory, never blocks."""
        need = max(frames, 0)
        if need == 0:
            return np.zeros((0, 2), dtype=np.float32)

        parts: list[np.ndarray] = []
        finished_now = False
        playing = False
        gain = 1.0
        with self._cond:
            if self._state == "playing" and (
                expected_gen is None or expected_gen == self._generation
            ):
                playing = True
                gain = self._volume_gain
                got = 0
                while got < need and self._chunks:
                    head = self._chunks[0]
                    avail = head.samples.shape[0]
                    take = min(need - got, avail)
                    parts.append(head.samples[:take])
                    self._position_seconds = head.orig_start_sec + take * head.orig_sec_per_frame
                    if take == avail:
                        self._chunks.popleft()
                    else:
                        head.samples = head.samples[take:]
                        head.orig_start_sec = self._position_seconds
                    self._buffered_frames -= take
                    got += take

                finished_now = got < need and self._decode_eof and not self._chunks
                if finished_now:
                    self._state = "finished"
                if got > 0 or finished_now:
                    self._cond.notify_all()

        if not playing:
            return np.zeros((need, 2), dtype=np.float32)
        if not parts:
            return np.zeros((0 if finished_now else need, 2), dtype=np.float32)
        out = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
        if gain != 1.0:
            out = out * gain
        if not np.all(np.isfinite(out)):
            out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
        return out

    def _enqueue_chunk(
        self,
        gen: int,
        stop_event: threading.Event,
        samples: np.ndarray,
        chunk_orig_start: float,
        orig_sec_per_out_frame: float,
    ) -> bool:
        if samples.shape[0] <= 0:
            return True
        with self._cond:
            while (
                self._buffered_frames >= self._max_buffer_frames
                and not stop_event.is_set()
                and not self._closed
                and gen == self._generation
            ):
                self._cond.wait(timeout=0.05)
            if stop_event.is_set() or self._closed or gen != self._generation:
                return False
            self._chunks.append(
                _QueuedChunk(samples, chunk_orig_start, orig_sec_per_out_frame)
            )
            self._buffered_frames += samples.shape[0]
            return True

    def _decode_worker(
        self,
        gen: int,
        path: Path,
        start_seconds: float,
        end_seconds: float | None,
        init_sel_rev: int,
        stop_event: threading.Event,
        on_ready: Callable[[int, float], None] | None,
        on_error: Callable[[int, str], None] | None,
        on_finished: Callable[[int], None] | None,
    ) -> None:
        sink_err_msg: str | None = None
        cur_thread = threading.current_thread()

        def _detach_worker() -> None:
            with self._lock:
                self._active_workers.pop(cur_thread, None)
                self._active_stop_events.pop(cur_thread, None)
                if self._worker_thread is cur_thread:
                    self._worker_thread = None

        try:
            with self._lock:
                if stop_event.is_set() or self._closed or gen != self._generation:
                    return
            with contextlib.ExitStack() as stack:
                handle = stack.enter_context(open_audio_file(path))
                src_rate = int(handle.samplerate)
                total_frames = int(handle.frames)
                channels = max(int(handle.channels), 1)
                if src_rate <= 0 or total_frames <= 0:
                    raise ValueError("音频没有可播放的采样")

                with self._lock:
                    if gen != self._generation:
                        return
                    self._channels = channels
                    target_rate = self._target_rate

                init_frame = min(
                    int(round(start_seconds * src_rate)), max(total_frames - 1, 0)
                )
                init_sec = init_frame / src_rate
                cur_frame = init_frame
                if cur_frame > 0:
                    handle.seek(cur_frame)

                resampler = FractionalResampler(
                    src_rate, target_rate, channels, speed=1.0
                )
                wsola = StreamingWSOLA(target_rate, channels)

                started_output = False
                rate_rebuilt = False
                is_first_chunk = True
                pass_orig_sec = init_sec
                last_stretch = 1.0
                last_wsola_rate = 1.0
                pass_frames_read = 0

                def _bound_end_sec(
                    sel: tuple[float, float] | None, sel_rev: int
                ) -> float:
                    if sel is not None:
                        return sel[1]
                    if sel_rev == init_sel_rev and end_seconds is not None:
                        return end_seconds
                    return total_frames / src_rate

                while not stop_event.is_set() and not self._closed:
                    with self._lock:
                        if gen != self._generation:
                            return
                        sel = self._selection
                        sel_rev = self._selection_rev
                        pitch = self._pitch_semitones
                        rate = self._rate
                        preserve_pitch = self._preserve_pitch

                    pitch_ratio = 2.0 ** (pitch / 12.0)
                    eff_speed = rate * pitch_ratio
                    stretch_factor = rate / pitch_ratio
                    consume_rate = rate if preserve_pitch else eff_speed
                    target_sec = FIRST_CHUNK_SECONDS if is_first_chunk else CHUNK_SECONDS
                    read_budget = max(
                        256,
                        min(
                            int(src_rate * 0.5),
                            int(round(src_rate * target_sec * max(1.0, consume_rate))),
                        ),
                    )
                    if is_first_chunk:
                        read_budget = max(read_budget, 1024)
                    is_first_chunk = False

                    bound_end_sec = _bound_end_sec(sel, sel_rev)
                    end_frame = min(
                        total_frames, max(cur_frame + 1, int(round(bound_end_sec * src_rate)))
                    )
                    remaining = max(0, end_frame - cur_frame)
                    to_read = min(read_budget, remaining) if remaining > 0 else 0

                    raw = (
                        handle.read(frames=to_read, dtype="float32", always_2d=True)
                        if to_read > 0
                        else np.zeros((0, channels), dtype=np.float32)
                    )
                    if raw.shape[0] > 0 and not np.all(np.isfinite(raw)):
                        raw = np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=-1.0)
                    cur_frame += raw.shape[0]
                    pass_frames_read += int(raw.shape[0])
                    reached_file_eof = raw.shape[0] < to_read or cur_frame >= total_frames
                    hit_bound = cur_frame >= end_frame or reached_file_eof

                    if not preserve_pitch:
                        if wsola.has_pending:
                            tail = wsola.flush(last_stretch)
                            if tail.shape[0] > 0:
                                tail_rate = last_wsola_rate / target_rate
                                if not np.all(np.isfinite(tail)):
                                    tail = np.nan_to_num(
                                        tail, nan=0.0, posinf=1.0, neginf=-1.0
                                    )
                                if not self._enqueue_chunk(
                                    gen, stop_event, tail, pass_orig_sec, tail_rate
                                ):
                                    return
                                pass_orig_sec += tail.shape[0] * tail_rate
                        if (
                            src_rate == target_rate
                            and abs(eff_speed - 1.0) < 1e-6
                            and resampler.is_idle
                        ):
                            out = np.ascontiguousarray(raw, dtype=np.float32)
                            if out.shape[0] > 0:
                                resampler.seed_last_sample(out)
                            orig_sec_per_frame = 1.0 / target_rate
                        else:
                            resampler.set_speed(eff_speed)
                            out = resampler.process(raw, eof=hit_bound)
                            orig_sec_per_frame = eff_speed / target_rate
                    else:
                        resampler.set_speed(pitch_ratio)
                        mid = resampler.process(raw, eof=hit_bound)
                        orig_sec_per_frame = rate / target_rate
                        if not wsola.has_pending and abs(stretch_factor - 1.0) < 1e-4:
                            out = mid
                        else:
                            out = wsola.process(mid, stretch_factor)
                            last_stretch = stretch_factor
                            last_wsola_rate = rate
                            if hit_bound and wsola.has_pending:
                                tail = wsola.flush(stretch_factor)
                                if tail.shape[0] > 0:
                                    out = (
                                        tail
                                        if out.shape[0] == 0
                                        else np.concatenate([out, tail], axis=0)
                                    )

                    if out.shape[0] > 0:
                        if not np.all(np.isfinite(out)):
                            out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
                        if not self._enqueue_chunk(
                            gen, stop_event, out, pass_orig_sec, orig_sec_per_frame
                        ):
                            return
                        pass_orig_sec += out.shape[0] * orig_sec_per_frame

                    if not started_output and (out.shape[0] > 0 or hit_bound):
                        started_output = True
                        if out.shape[0] == 0 and hit_bound:
                            with self._cond:
                                if stop_event.is_set() or self._closed or gen != self._generation:
                                    return
                                self._loading = False
                                self._decode_eof = True
                                if not self._paused_by_user:
                                    self._state = "finished"
                                self._cond.notify_all()
                            break
                        emit_ready = False
                        rebuilt_rate = 0
                        with self._sink_start_lock:
                            while True:
                                my_token = 0
                                pull_fn: Callable[[int], np.ndarray] | None = None
                                with self._cond:
                                    if (
                                        stop_event.is_set()
                                        or self._closed
                                        or gen != self._generation
                                    ):
                                        return
                                    paused_before_ready = self._paused_by_user
                                    if paused_before_ready:
                                        self._loading = False
                                        self._cond.notify_all()
                                    else:
                                        self._sink_token += 1
                                        my_token = self._sink_token
                                        self._sink_wanted = True
                                        pull_fn = self._make_pull(gen)
                                if paused_before_ready or pull_fn is None:
                                    break
                                started = self._start_sink(pull_fn, channels)
                                if not started:
                                    retry_start = False
                                    with self._cond:
                                        if (
                                            stop_event.is_set()
                                            or self._closed
                                            or gen != self._generation
                                        ):
                                            return
                                        if my_token == self._sink_token:
                                            self._loading = False
                                            self._state = "paused"
                                            self._decode_eof = True
                                            self._sink_wanted = False
                                            self._chunks.clear()
                                            self._buffered_frames = 0
                                            self._cond.notify_all()
                                            sink_err_msg = (
                                                getattr(
                                                    self._sink, "device_error", None
                                                )
                                                or "无法打开音频输出"
                                            )
                                        elif self._paused_by_user:
                                            self._loading = False
                                            self._cond.notify_all()
                                        else:
                                            retry_start = True
                                    if retry_start:
                                        continue
                                    break

                                actual_rate = int(
                                    getattr(self._sink, "sample_rate_hz", target_rate)
                                    or target_rate
                                )
                                need_stop_sink = False
                                retry_start = False
                                exited_gen = False
                                with self._cond:
                                    if (
                                        stop_event.is_set()
                                        or self._closed
                                        or gen != self._generation
                                    ):
                                        need_stop_sink = True
                                        exited_gen = True
                                    elif (
                                        my_token != self._sink_token
                                        or self._paused_by_user
                                    ):
                                        need_stop_sink = True
                                        if self._paused_by_user:
                                            self._loading = False
                                            self._cond.notify_all()
                                        else:
                                            retry_start = True
                                    elif (
                                        not rate_rebuilt
                                        and actual_rate > 0
                                        and actual_rate != target_rate
                                    ):
                                        self._sink_token += 1
                                        self._sink_wanted = False
                                        need_stop_sink = True
                                        self._target_rate = actual_rate
                                        self._max_buffer_frames = int(
                                            MAX_BUFFERED_SECONDS * actual_rate
                                        )
                                        self._chunks.clear()
                                        self._buffered_frames = 0
                                        self._decode_eof = False
                                        self._position_seconds = init_sec
                                        self._loading = True
                                        self._state = "paused"
                                        self._cond.notify_all()
                                        rebuilt_rate = actual_rate
                                    else:
                                        self._loading = False
                                        self._state = "playing"
                                        emit_ready = True
                                        self._cond.notify_all()
                                if need_stop_sink:
                                    self._sink.stop()
                                if exited_gen:
                                    return
                                if retry_start:
                                    continue
                                break
                        if sink_err_msg is not None:
                            break
                        if rebuilt_rate > 0:
                            if stop_event.is_set() or self._closed:
                                return
                            target_rate = rebuilt_rate
                            resampler = FractionalResampler(
                                src_rate, target_rate, channels, speed=1.0
                            )
                            wsola = StreamingWSOLA(target_rate, channels)
                            try:
                                handle.seek(init_frame)
                            except Exception:
                                stack.close()
                                if stop_event.is_set() or self._closed:
                                    return
                                handle = stack.enter_context(open_audio_file(path))
                                if init_frame > 0:
                                    handle.seek(init_frame)
                            cur_frame = init_frame
                            pass_orig_sec = init_sec
                            pass_frames_read = 0
                            last_stretch = 1.0
                            last_wsola_rate = 1.0
                            is_first_chunk = True
                            started_output = False
                            rate_rebuilt = True
                            continue
                        if emit_ready and on_ready is not None:
                            on_ready(gen, start_seconds)

                    if hit_bound:
                        loop_now = False
                        sel_now: tuple[float, float] | None = None
                        with self._cond:
                            if gen != self._generation:
                                return
                            loop_now = self._loop
                            sel_now = self._selection
                            if loop_now and pass_frames_read <= 0:
                                # Guard against 0-frame tight-loop seeking (e.g. truncated track).
                                loop_now = False
                            if not loop_now:
                                self._decode_eof = True
                                if self._buffered_frames <= 0 and self._state == "playing":
                                    self._state = "finished"
                                    self._cond.notify_all()
                        if loop_now:
                            loop_start_sec = sel_now[0] if sel_now is not None else 0.0
                            cur_frame = min(
                                max(int(round(loop_start_sec * src_rate)), 0),
                                max(total_frames - 1, 0),
                            )
                            handle.seek(cur_frame)
                            resampler = FractionalResampler(
                                src_rate, target_rate, channels, speed=1.0
                            )
                            wsola.reset()
                            pass_orig_sec = cur_frame / src_rate
                            is_first_chunk = True
                            pass_frames_read = 0
                            continue
                        # Wait until playback finishes, user enables Loop, or selection expands.
                        restarted_loop = False
                        extended_selection = False
                        sel_restart: tuple[float, float] | None = None
                        while not stop_event.is_set() and not self._closed:
                            with self._cond:
                                if gen != self._generation or self._state == "finished":
                                    break
                                if self._loop and pass_frames_read > 0:
                                    sel_restart = self._selection
                                    self._decode_eof = False
                                    restarted_loop = True
                                    break
                                if not reached_file_eof:
                                    new_end = _bound_end_sec(
                                        self._selection, self._selection_rev
                                    )
                                    new_end_frame = min(
                                        total_frames, int(round(new_end * src_rate))
                                    )
                                    if new_end_frame > cur_frame:
                                        self._decode_eof = False
                                        extended_selection = True
                                        break
                                self._cond.wait(timeout=0.05)
                        if restarted_loop:
                            loop_start_sec = (
                                sel_restart[0] if sel_restart is not None else 0.0
                            )
                            cur_frame = min(
                                max(int(round(loop_start_sec * src_rate)), 0),
                                max(total_frames - 1, 0),
                            )
                            handle.seek(cur_frame)
                            if stop_event.is_set() or self._closed:
                                return
                            resampler = FractionalResampler(
                                src_rate, target_rate, channels, speed=1.0
                            )
                            wsola.reset()
                            pass_orig_sec = cur_frame / src_rate
                            is_first_chunk = True
                            pass_frames_read = 0
                            continue
                        if extended_selection:
                            resampler = FractionalResampler(
                                src_rate, target_rate, channels, speed=1.0
                            )
                            wsola.reset()
                            pass_orig_sec = cur_frame / src_rate
                            continue
                        break

            _detach_worker()
            if sink_err_msg is not None:
                if not stop_event.is_set() and not self._closed and on_error is not None:
                    on_error(gen, sink_err_msg)
                return

            should_finish = False
            if not stop_event.is_set() and not self._closed:
                with self._lock:
                    should_finish = (
                        gen == self._generation
                        and self._state == "finished"
                        and on_finished is not None
                    )
            if should_finish and on_finished is not None:
                on_finished(gen)
        except Exception as exc:
            _detach_worker()
            with self._cond:
                if gen == self._generation:
                    self._loading = False
                    self._decode_eof = True
                    if self._state == "playing":
                        self._state = "paused"
                    self._cond.notify_all()
            if not stop_event.is_set() and not self._closed and on_error is not None:
                on_error(gen, str(exc))
        finally:
            _detach_worker()
