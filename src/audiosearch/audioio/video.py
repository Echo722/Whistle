"""Read-only video probing, audio-track decoding, and frame extraction powered by PyAV."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from audiosearch.fs_paths import to_fs_path

from .errors import DecodeError, UnsupportedFormatError

VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"})
VIDEO_EXT_NAMES = frozenset(ext.lstrip(".") for ext in VIDEO_EXTENSIONS)


def is_video_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def is_video_ext(ext: str | None) -> bool:
    return str(ext or "").strip().lower().lstrip(".") in VIDEO_EXT_NAMES


@dataclass(frozen=True, slots=True)
class VideoProbeInfo:
    """Technical metadata and optional container tags probed from a video file."""

    duration_sec: float
    width: int
    height: int
    fps: float
    video_codec: str
    has_audio: bool
    audio_sample_rate: int
    audio_channels: int
    audio_codec: str
    title: str
    comment: str
    tags: dict[str, str]


def _import_av():
    try:
        import av

        return av
    except ImportError as exc:
        raise UnsupportedFormatError("未安装 PyAV 视频解码组件，无法读取视频文件") from exc


def _own_stream_duration_sec(stream: Any) -> float:
    if (
        stream is not None
        and getattr(stream, "duration", None)
        and getattr(stream, "time_base", None)
    ):
        dur = float(stream.duration * stream.time_base)
        if math.isfinite(dur) and dur > 0.0:
            return dur
    return 0.0


def _container_duration_sec(container: Any, av: Any) -> float:
    if getattr(container, "duration", None):
        dur = float(container.duration) / float(av.time_base)
        if math.isfinite(dur) and dur > 0.0:
            return dur
    return 0.0


def _stream_duration_sec(container: Any, stream: Any, av: Any) -> float:
    own = _own_stream_duration_sec(stream)
    if own > 0.0:
        return own
    return _container_duration_sec(container, av)


def _own_stream_start_sec(stream: Any) -> float | None:
    if stream is not None:
        st = getattr(stream, "start_time", None)
        tb = getattr(stream, "time_base", None)
        if st is not None and tb is not None:
            sec = float(st * tb)
            if math.isfinite(sec):
                return sec
    return None


def _stream_start_sec(container: Any, stream: Any, av: Any) -> float:
    own = _own_stream_start_sec(stream)
    if own is not None:
        return own
    cst = getattr(container, "start_time", None)
    if cst is not None:
        sec = float(cst) / float(av.time_base)
        if math.isfinite(sec):
            return sec
    return 0.0


def _container_origin_sec(container: Any, av: Any) -> float:
    """Shared timeline origin (seconds) across primary video and audio streams."""
    starts: list[float] = []
    missing_stream_start = False
    streams = getattr(container, "streams", None)
    if streams is not None:
        for group_name in ("video", "audio"):
            group = getattr(streams, group_name, None) or ()
            if not group:
                continue
            own = _own_stream_start_sec(group[0])
            if own is not None:
                starts.append(own)
            else:
                missing_stream_start = True
    if not starts or missing_stream_start:
        cst = getattr(container, "start_time", None)
        if cst is not None:
            sec = float(cst) / float(av.time_base)
            if math.isfinite(sec):
                starts.append(sec)
    return min(starts) if starts else 0.0


def _probe_total_duration_sec(
    container: Any, vstream: Any, astream: Any, av: Any
) -> float:
    origin = _container_origin_sec(container, av)
    candidates: list[float] = []
    c_dur = _container_duration_sec(container, av)
    if c_dur > 0.0:
        candidates.append(c_dur)
    for stream in (vstream, astream):
        own_dur = _own_stream_duration_sec(stream)
        if own_dur > 0.0:
            own_start = _own_stream_start_sec(stream)
            offset = max(0.0, own_start - origin) if own_start is not None else 0.0
            candidates.append(offset + own_dur)
    return max(candidates) if candidates else 0.0


def probe_video(path: str | Path) -> VideoProbeInfo:
    """Inspect video resolution, fps, audio stream specs, and container tags without modifying disk."""
    av = _import_av()
    file_path = Path(path)
    try:
        container = av.open(to_fs_path(file_path), mode="r")
    except Exception as exc:
        raise DecodeError(f"无法打开视频文件：{file_path.name}") from exc

    try:
        vstream = container.streams.video[0] if container.streams.video else None
        astream = container.streams.audio[0] if container.streams.audio else None
        duration = _probe_total_duration_sec(container, vstream, astream, av)

        width = int(getattr(vstream, "width", 0) or 0)
        height = int(getattr(vstream, "height", 0) or 0)
        fps = 0.0
        if vstream is not None:
            rate = getattr(vstream, "average_rate", None) or getattr(vstream, "guessed_rate", None)
            if rate is not None:
                try:
                    fps = float(rate)
                except Exception:
                    fps = 0.0
        video_codec = (
            str(getattr(vstream.codec_context, "name", "") or "")
            if vstream is not None
            else ""
        )

        has_audio = astream is not None
        audio_sr = (
            int(getattr(astream.codec_context, "sample_rate", 0) or 0)
            if astream is not None
            else 0
        )
        audio_ch = (
            int(getattr(astream.codec_context, "channels", 0) or 0)
            if astream is not None
            else 0
        )
        audio_codec = (
            str(getattr(astream.codec_context, "name", "") or "")
            if astream is not None
            else ""
        )

        raw_tags = dict(getattr(container, "metadata", {}) or {})
        tags = {str(k): str(v) for k, v in raw_tags.items() if v is not None and str(v).strip()}
        tags_lc = {k.lower(): v.strip() for k, v in tags.items()}
        title = tags_lc.get("title", "")
        comment = tags_lc.get("description") or tags_lc.get("comment") or ""

        return VideoProbeInfo(
            duration_sec=duration,
            width=width,
            height=height,
            fps=fps,
            video_codec=video_codec,
            has_audio=has_audio,
            audio_sample_rate=audio_sr,
            audio_channels=audio_ch,
            audio_codec=audio_codec,
            title=title,
            comment=comment,
            tags=tags,
        )
    finally:
        container.close()


class PyAvAudioReader:
    """Read-only SoundFile-compatible audio stream facade for video containers."""

    def __init__(self, path: str | Path) -> None:
        av = _import_av()
        self._av = av
        self._path = Path(path)
        try:
            self._container = av.open(to_fs_path(self._path), mode="r")
        except Exception as exc:
            raise DecodeError(f"无法打开视频音轨：{self._path.name}") from exc

        try:
            if not self._container.streams.audio:
                raise UnsupportedFormatError("视频文件不含音轨")

            self._astream = self._container.streams.audio[0]
            self._samplerate = max(
                1, int(getattr(self._astream.codec_context, "sample_rate", 0) or 48000)
            )
            self._channels = max(
                1, int(getattr(self._astream.codec_context, "channels", 0) or 2)
            )
            self._subtype = str(getattr(self._astream.codec_context, "name", "") or "AAC").upper()
            self._start_sec = _container_origin_sec(self._container, av)
            own_dur = _own_stream_duration_sec(self._astream)
            if own_dur > 0.0:
                audio_start = _stream_start_sec(self._container, self._astream, av)
                dur_sec = max(0.0, audio_start - self._start_sec) + own_dur
            else:
                dur_sec = _container_duration_sec(self._container, av)
            self._frames = max(0, int(round(dur_sec * self._samplerate)))

            self._resampler = self._make_resampler()
            self._packet_iter = self._container.demux(self._astream)
            self._queue: deque[np.ndarray] = deque()
            self._queued_frames = 0
            self._pending_silence_frames = 0
            self._pos = 0
            self._eof = False
            self._trim_until_sec: float | None = 0.0
            self._last_rel_end_sec: float | None = None
        except Exception:
            self.close()
            raise

    def _make_resampler(self):
        return self._av.AudioResampler(
            format="fltp",
            layout=self._astream.layout,
            rate=self._samplerate,
        )

    @property
    def samplerate(self) -> int:
        return self._samplerate

    @property
    def frames(self) -> int:
        return self._frames

    @property
    def channels(self) -> int:
        return self._channels

    @property
    def subtype(self) -> str:
        return self._subtype

    def __len__(self) -> int:
        return self._frames

    def seekable(self) -> bool:
        return True

    def seek(self, frame: int) -> int:
        target = max(0, int(frame))
        if self._frames > 0:
            target = min(target, self._frames)
        self._pos = target
        self._queue.clear()
        self._queued_frames = 0
        self._pending_silence_frames = 0
        self._eof = False
        target_sec = target / float(self._samplerate)
        self._trim_until_sec = target_sec
        self._last_rel_end_sec = None
        self._resampler = self._make_resampler()
        try:
            abs_target_sec = self._start_sec + target_sec
            tb = getattr(self._astream, "time_base", None)
            tb_val = float(tb) if tb is not None else 0.0
            if tb is not None and tb_val > 0.0:
                seek_ts = int(round(abs_target_sec / tb_val))
                stream_start = getattr(self._astream, "start_time", None)
                if stream_start is not None:
                    seek_ts = max(seek_ts, int(stream_start))
                self._container.seek(
                    seek_ts,
                    stream=self._astream,
                    any_frame=False,
                    backward=True,
                )
            else:
                self._container.seek(
                    int(round(abs_target_sec * float(self._av.time_base))),
                    any_frame=False,
                    backward=True,
                )
            try:
                self._astream.codec_context.flush_buffers()
            except Exception:
                pass
            self._packet_iter = self._container.demux(self._astream)
        except Exception as exc:
            self._eof = True
            raise DecodeError(f"视频音轨定位失败：{exc}") from exc
        return self._pos

    def _convert_resampled(
        self,
        resampled: Any,
        *,
        fallback_pts: int | None = None,
        fallback_tb: Any = None,
        is_flush: bool = False,
    ) -> np.ndarray:
        if not resampled:
            return np.zeros((0, self._channels), dtype=np.float32)
        items = resampled if isinstance(resampled, list) else [resampled]
        parts: list[np.ndarray] = []
        for rf in items:
            nd = rf.to_ndarray()
            if nd.size == 0:
                continue
            if getattr(rf.format, "is_planar", False):
                arr = np.ascontiguousarray(nd.T, dtype=np.float32)
            else:
                arr = np.ascontiguousarray(nd.reshape(-1, self._channels), dtype=np.float32)
            pts_val = getattr(rf, "pts", None)
            tb = getattr(rf, "time_base", None)
            if pts_val is None and fallback_pts is not None:
                pts_val = fallback_pts
                tb = fallback_tb
            if tb is None:
                tb = getattr(self._astream, "time_base", None)

            f_start: float | None = None
            if pts_val is not None and tb is not None:
                f_start = float(pts_val * tb) - self._start_sec
            elif is_flush and self._last_rel_end_sec is not None:
                f_start = self._last_rel_end_sec

            if f_start is not None:
                f_end = f_start + arr.shape[0] / float(self._samplerate)
                self._last_rel_end_sec = f_end
                if self._trim_until_sec is not None:
                    if f_end <= self._trim_until_sec:
                        continue
                    if f_start < self._trim_until_sec:
                        drop = min(
                            arr.shape[0],
                            max(
                                0,
                                int(round((self._trim_until_sec - f_start) * self._samplerate)),
                            ),
                        )
                        arr = arr[drop:]
                    elif f_start > self._trim_until_sec:
                        gap_frames = int(
                            round((f_start - self._trim_until_sec) * self._samplerate)
                        )
                        if gap_frames > 0:
                            self._pending_silence_frames += gap_frames
                    self._trim_until_sec = None
            elif self._trim_until_sec is not None and not is_flush:
                self._trim_until_sec = None

            if arr.shape[0] > 0:
                parts.append(arr)
        if not parts:
            return np.zeros((0, self._channels), dtype=np.float32)
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)

    def _convert_frame(self, aframe: Any) -> np.ndarray:
        resampled = self._resampler.resample(aframe)
        return self._convert_resampled(
            resampled,
            fallback_pts=getattr(aframe, "pts", None),
            fallback_tb=getattr(aframe, "time_base", None),
        )

    def _fill_until(self, needed: int) -> None:
        while (self._pending_silence_frames + self._queued_frames) < needed and not self._eof:
            try:
                packet = next(self._packet_iter)
            except StopIteration:
                # Flush buffered resampler tail using the same trim rules.
                tail = self._resampler.resample(None)
                arr = self._convert_resampled(tail, is_flush=True)
                if arr.shape[0] > 0:
                    self._queue.append(arr)
                    self._queued_frames += int(arr.shape[0])
                self._eof = True
                break

            try:
                decoded = packet.decode()
            except Exception:
                continue
            for frame in decoded:
                arr = self._convert_frame(frame)
                if arr.shape[0] > 0:
                    self._queue.append(arr)
                    self._queued_frames += int(arr.shape[0])

    def read(
        self,
        frames: int = -1,
        dtype: str = "float32",
        always_2d: bool = True,
    ) -> np.ndarray:
        if frames < 0:
            self._fill_until(1 << 30)
            want = self._pending_silence_frames + self._queued_frames
        else:
            want = max(0, int(frames))
            if want > 0:
                self._fill_until(want)

        total_avail = self._pending_silence_frames + self._queued_frames
        if want <= 0 or total_avail <= 0:
            out = np.zeros((0, self._channels), dtype=dtype)
            return out[:, 0] if (not always_2d and self._channels == 1) else out

        take = min(want, total_avail)
        chunks: list[np.ndarray] = []
        rem = take
        if self._pending_silence_frames > 0:
            sil_take = min(rem, self._pending_silence_frames)
            chunks.append(np.zeros((sil_take, self._channels), dtype=np.float32))
            self._pending_silence_frames -= sil_take
            rem -= sil_take
        while rem > 0 and self._queue:
            head = self._queue[0]
            avail = int(head.shape[0])
            if avail <= rem:
                chunks.append(self._queue.popleft())
                self._queued_frames -= avail
                rem -= avail
            else:
                chunks.append(head[:rem])
                self._queue[0] = head[rem:]
                self._queued_frames -= rem
                rem = 0

        arr = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
        self._pos += int(arr.shape[0])
        if dtype != "float32":
            arr = arr.astype(dtype, copy=False)
        if not always_2d and self._channels == 1:
            return arr[:, 0]
        return np.ascontiguousarray(arr)

    def close(self) -> None:
        try:
            self._container.close()
        except Exception:
            pass

    def __enter__(self) -> PyAvAudioReader:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()


def open_video_audio(path: str | Path) -> PyAvAudioReader:
    """Open the first audio stream inside a video file for streaming PCM reads."""
    return PyAvAudioReader(path)


def fit_even_size(src_w: int, src_h: int, max_w: int, max_h: int) -> tuple[int, int]:
    """Scale ``(src_w, src_h)`` proportionally within ``(max_w, max_h)``, rounding to even >= 2."""
    sw = max(2, int(src_w))
    sh = max(2, int(src_h))
    mw = max(2, int(max_w))
    mh = max(2, int(max_h))
    ratio = min(float(mw) / float(sw), float(mh) / float(sh), 1.0)
    out_w = max(2, int(round(sw * ratio)) & ~1)
    out_h = max(2, int(round(sh * ratio)) & ~1)
    return min(mw, out_w), min(mh, out_h)


def frame_to_rgb24(frame: Any, max_w: int, max_h: int) -> tuple[bytes, int, int]:
    """Convert an ``av.VideoFrame`` to tightly packed RGB24 bytes scaled inside ``(max_w, max_h)``."""
    out_w, out_h = fit_even_size(frame.width, frame.height, max_w, max_h)
    rgb = frame.reformat(width=out_w, height=out_h, format="rgb24")
    plane = bytes(rgb.planes[0])
    stride = rgb.planes[0].line_size
    expected_stride = out_w * 3
    if stride == expected_stride:
        return plane[: out_h * expected_stride], out_w, out_h
    arr = np.frombuffer(plane, dtype=np.uint8).reshape((out_h, stride))[:, :expected_stride]
    return np.ascontiguousarray(arr).tobytes(), out_w, out_h


__all__ = [
    "PyAvAudioReader",
    "VIDEO_EXTENSIONS",
    "VIDEO_EXT_NAMES",
    "VideoProbeInfo",
    "fit_even_size",
    "frame_to_rgb24",
    "is_video_ext",
    "is_video_path",
    "open_video_audio",
    "probe_video",
]
