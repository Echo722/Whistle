"""Behavioral regression tests for Phase 4A playback, PyAV video, RF64, covers, and peaks."""

from __future__ import annotations

import base64
import io
import os
import sqlite3
import struct
import sys
import threading
import time
import types
import warnings
import wave
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication

from audiosearch.audioio.decode import (
    _SoundFilePedalboardFallback,
    open_audio_file,
    open_wav,
)
from audiosearch.audioio.errors import AudioError, SourceRangeError
from audiosearch.audioio.video import PyAvAudioReader, open_video_audio
from audiosearch.audioio.wav import parse_wav
from audiosearch.audition.buffer import (
    PlaybackBuffer,
    TooLongError,
    UnsupportedFormatError,
    _decode_soundfile,
)
from audiosearch.audition.covers import (
    CoverResolver,
    _picture_from_flac,
    _picture_from_id3,
    _picture_via_mutagen,
    embedded_picture,
)
from audiosearch.audition.player import PlayerCore
from audiosearch.audition.render import prune_render_dir, render_range
from audiosearch.audition.sink import SoundDeviceSink
from audiosearch.audition.stream import (
    FractionalResampler,
    StreamingPlayer,
    StreamingWSOLA,
)
from audiosearch.browser.audition_controller import AuditionController
from audiosearch.browser.video_preview import VideoFrameWorker
from audiosearch.browser.waveform_delegate import ThumbnailManager, WaveformItemDelegate
from audiosearch.library.peaks import (
    _HEADER_FMT,
    analyze_spectral_frames,
    compute_file_peaks,
    compute_thumbnail_peaks,
    compute_thumbnail_with_spectral,
    deserialize_peaks,
    encode_thumbnail_amplitudes,
    thumbnail_width_fraction,
)
from audiosearch.library.store import LibraryStore

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PNG = b"\x89PNG\r\n\x1a\n" + b"P" * 24
JPG = b"\xff\xd8\xff\xe0" + b"J" * 24


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _wait_qt(cond, timeout: float = 4.0) -> None:
    app = _ensure_qapp()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if cond():
            return
        time.sleep(0.01)
    app.processEvents()
    assert cond(), "Timed out waiting for Qt condition"


def _write_pcm16_wav(
    path: Path, samples: np.ndarray, *, rate: int = 48000
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    pcm = np.clip(np.rint(arr * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(arr.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return path


def _write_synthetic_video(
    path: Path,
    *,
    width: int = 320,
    height: int = 180,
    fps: int = 30,
    video_sec: float = 4.0,
    audio_sec: float | None = None,
    codec: str = "mpeg4",
    fmt: str | None = None,
    start_sec: float = 0.0,
    gop_size: int | None = None,
    max_b_frames: int | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    open_kwargs = {"format": fmt} if fmt else {}
    container = av.open(str(path), mode="w", **open_kwargs)
    try:
        vstream = container.add_stream(codec, rate=fps)
        vstream.width = width
        vstream.height = height
        vstream.pix_fmt = "yuv420p"
        if gop_size is not None:
            vstream.gop_size = gop_size
        if max_b_frames is not None:
            vstream.max_b_frames = max_b_frames

        astream = None
        if audio_sec is None:
            audio_sec = video_sec
        if audio_sec > 0.0:
            astream = container.add_stream("aac", rate=44100)
            astream.layout = "stereo"

        n_frames = max(1, int(round(fps * video_sec)))
        v_offset = int(round(start_sec * fps))
        for idx in range(n_frames):
            rgb = np.zeros((height, width, 3), dtype=np.uint8)
            rgb[:, :, 0] = min(255, int(idx * 255 / max(1, n_frames - 1)))
            rgb[:, :, 1] = 60
            rgb[:, :, 2] = 180
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = v_offset + idx
            frame.time_base = Fraction(1, fps)
            for pkt in vstream.encode(frame):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)

        if astream is not None:
            sr = 44100
            total_samples = int(round(sr * audio_sec))
            a_offset = int(round(start_sec * sr))
            cursor = 0
            while cursor < total_samples:
                take = min(1024, total_samples - cursor)
                t = np.arange(cursor, cursor + take, dtype=np.float64) / sr
                freq = 440.0 if (cursor / sr) < (audio_sec * 0.5) else 1320.0
                wave_f = (0.5 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
                stereo = np.stack([wave_f, wave_f], axis=0)
                aframe = av.AudioFrame.from_ndarray(stereo, format="fltp", layout="stereo")
                aframe.sample_rate = sr
                aframe.pts = a_offset + cursor
                aframe.time_base = Fraction(1, sr)
                for pkt in astream.encode(aframe):
                    container.mux(pkt)
                cursor += take
            for pkt in astream.encode():
                container.mux(pkt)
    finally:
        container.close()
    return path


class _FakeSink:
    def __init__(self, *, fail_start: bool = False) -> None:
        self.pull = None
        self.starts = 0
        self.stops = 0
        self.closed = False
        self.fail_start = fail_start
        self.device_error: str | None = None

    def available(self) -> bool:
        return not self.fail_start

    def start(self, pull, _channel_count: int = 2) -> bool:
        self.starts += 1
        if self.fail_start:
            self.device_error = "无法打开音频输出：no device"
            return False
        self.pull = pull
        self.device_error = None
        return True

    def stop(self) -> None:
        self.stops += 1
        self.pull = None

    def close(self) -> None:
        self.closed = True
        self.pull = None


# ---------------------------------------------------------------------------
# 1. Video preview & audioio decoding (R2-AUD-1/2/5/7/15, AUD-10/11/12/16/18/19)
# ---------------------------------------------------------------------------


def test_video_worker_seek_time_base_and_popout_upscale(tmp_path: Path) -> None:
    """R2-AUD-1 + AUD-11: seek uses vstream.time_base; enlarged size re-renders sharper frame."""
    _ensure_qapp()
    mp4 = _write_synthetic_video(
        tmp_path / "seek_test.mp4",
        width=640,
        height=360,
        fps=30,
        video_sec=5.0,
        audio_sec=0.0,
        gop_size=15,
    )
    worker = VideoFrameWorker()
    frames: list[tuple[int, float, int, int]] = []
    errors: list[str] = []
    worker.frameReady.connect(
        lambda g, pts, img: frames.append((g, pts, img.width(), img.height()))
    )
    worker.videoFailed.connect(lambda _g, msg: errors.append(msg))
    try:
        gen = worker.load_video(mp4, max_w=240, max_h=160)
        _wait_qt(lambda: len(frames) >= 1)
        assert not errors
        assert frames[0][1] < 0.2
        small_w = frames[0][2]
        assert small_w <= 240

        # AUD-11: enlarge target size at same timestamp -> must emit higher-res frame.
        worker.set_max_size(640, 360)
        worker.request_time(gen, frames[0][1])
        _wait_qt(lambda: len(frames) >= 2)
        assert frames[1][2] > small_w
        assert frames[1][2] >= 600

        # R2-AUD-1: seek to 2.0s must land near 2.0s, NOT jump 10x-1000x to end (~4.8s).
        worker.request_time(gen, 2.0)
        _wait_qt(lambda: len(frames) >= 3)
        assert 1.6 <= frames[2][1] <= 2.4

        # Backward seek to 0.6s must also land accurately.
        worker.request_time(gen, 0.6)
        _wait_qt(lambda: len(frames) >= 4)
        assert 0.3 <= frames[3][1] <= 0.9
    finally:
        worker.shutdown()


def test_video_worker_survives_decode_error_and_restarts_dead_thread(
    tmp_path: Path, monkeypatch
) -> None:
    """R2-AUD-2: exception inside _decode_until emits videoFailed without killing worker."""
    _ensure_qapp()
    mp4 = _write_synthetic_video(
        tmp_path / "recover.mp4",
        width=320,
        height=180,
        fps=15,
        video_sec=2.0,
        audio_sec=0.0,
    )
    worker = VideoFrameWorker()
    frames: list[tuple[int, float]] = []
    errors: list[tuple[int, str]] = []
    worker.frameReady.connect(lambda g, pts, _img: frames.append((g, pts)))
    worker.videoFailed.connect(lambda g, msg: errors.append((g, msg)))

    real_open = av.open
    fail_once = {"armed": True}

    class _ExplodingDemuxContainer:
        def __init__(self, inner) -> None:
            self._inner = inner
            self.streams = inner.streams
            self.start_time = inner.start_time
            self.duration = inner.duration
            self._calls = 0

        def seek(self, *args, **kwargs):
            return self._inner.seek(*args, **kwargs)

        def demux(self, stream):
            self._calls += 1
            if self._calls >= 2 and fail_once["armed"]:
                fail_once["armed"] = False

                def _bad_gen():
                    raise RuntimeError("transient external drive disconnect")
                    yield  # pragma: no cover

                return _bad_gen()
            return self._inner.demux(stream)

        def close(self) -> None:
            self._inner.close()

    def _wrapped_open(p, mode="r", **kw):
        c = real_open(p, mode=mode, **kw)
        if mode == "r" and fail_once["armed"]:
            return _ExplodingDemuxContainer(c)
        return c

    try:
        monkeypatch.setattr(av, "open", _wrapped_open)
        gen1 = worker.load_video(mp4)
        _wait_qt(lambda: len(frames) >= 1)
        # Trigger time_req seek -> demux raises -> must emit videoFailed, thread stays alive.
        worker.request_time(gen1, 1.5)
        _wait_qt(lambda: len(errors) >= 1)
        assert "disconnect" in errors[0][1]
        assert worker._thread is not None and worker._thread.is_alive()

        # Subsequent load succeeds cleanly on the same worker.
        gen2 = worker.load_video(mp4)
        _wait_qt(lambda: any(g == gen2 for g, _ in frames))

        # Even if a thread died unexpectedly, _ensure_thread_locked spawns a fresh one.
        worker._thread = threading.Thread(target=lambda: None)
        worker._thread.start()
        worker._thread.join()
        assert not worker._thread.is_alive()
        gen3 = worker.load_video(mp4)
        _wait_qt(lambda: any(g == gen3 for g, _ in frames))
    finally:
        worker.shutdown()


def test_bframe_flush_nonzero_start_time_and_audio_duration(tmp_path: Path, monkeypatch) -> None:
    """AUD-10 + R2-AUD-7 + AUD-19: B-frame EOF flush, non-zero start_time, track duration."""
    _ensure_qapp()

    # 1. H.264 with B-frames: EOF flush packet must not drop tail frames.
    h264 = _write_synthetic_video(
        tmp_path / "bframes.mp4",
        width=160,
        height=120,
        fps=10,
        video_sec=1.0,
        audio_sec=0.0,
        codec="libx264",
        max_b_frames=2,
    )
    worker = VideoFrameWorker()
    pts_list: list[float] = []
    worker.frameReady.connect(lambda _g, pts, _img: pts_list.append(pts))
    try:
        gen = worker.load_video(h264)
        _wait_qt(lambda: len(pts_list) >= 1)
        worker.request_time(gen, 0.95)
        _wait_qt(lambda: any(p >= 0.85 for p in pts_list))
    finally:
        worker.shutdown()

    # 2. MPEG-TS with non-zero start_time (~10.0s): audio seek + video relative PTS.
    ts_path = _write_synthetic_video(
        tmp_path / "offset_10s.ts",
        width=160,
        height=120,
        fps=25,
        video_sec=2.0,
        audio_sec=2.0,
        codec="mpeg2video",
        fmt="mpegts",
        start_sec=10.0,
    )
    with open_video_audio(ts_path) as reader:
        assert reader._start_sec >= 9.5
        reader.seek(int(1.2 * reader.samplerate))
        seg = reader.read(8192)
        assert seg.shape[0] > 2048
        # Second half of the synthetic audio is 1320 Hz (first half is 440 Hz).
        freqs = np.fft.rfftfreq(seg.shape[0], 1.0 / reader.samplerate)
        peak_hz = float(freqs[int(np.argmax(np.abs(np.fft.rfft(seg[:, 0]))))])
        assert abs(peak_hz - 1320.0) < 80.0

    worker2 = VideoFrameWorker()
    v_pts: list[float] = []
    worker2.frameReady.connect(lambda _g, pts, _img: v_pts.append(pts))
    try:
        gen = worker2.load_video(ts_path)
        _wait_qt(lambda: len(v_pts) >= 1)
        # Relative PTS must start near 0.0s, not 10.0s.
        assert v_pts[0] < 0.3
        worker2.request_time(gen, 1.0)
        _wait_qt(lambda: len(v_pts) >= 2)
        assert 0.7 <= v_pts[-1] <= 1.4
    finally:
        worker2.shutdown()

    # 3. Video longer than audio track (2.0s video, 0.25s audio): use audio stream duration.
    short_aud_mp4 = _write_synthetic_video(
        tmp_path / "short_audio.mp4",
        width=160,
        height=120,
        fps=15,
        video_sec=2.0,
        audio_sec=0.25,
    )
    with open_video_audio(short_aud_mp4) as reader:
        dur = reader.frames / float(reader.samplerate)
        assert 0.15 <= dur <= 0.50

    # 4. AUD-19: __init__ exception closes container so Windows can rename file immediately.
    monkeypatch.setattr(
        PyAvAudioReader,
        "_make_resampler",
        lambda _self: (_ for _ in ()).throw(RuntimeError("resampler boom")),
    )
    with pytest.raises(RuntimeError, match="resampler boom"):
        PyAvAudioReader(short_aud_mp4)
    renamed = tmp_path / "short_audio_renamed.mp4"
    os.rename(short_aud_mp4, renamed)
    assert renamed.exists()


def test_video_worker_handles_missing_pts_with_cap(tmp_path: Path, monkeypatch) -> None:
    """AUD-12: frames with pts=None estimate time by frame_index/fps and honor decode cap."""
    _ensure_qapp()
    dummy_path = tmp_path / "no_pts.avi"
    dummy_path.write_bytes(b"RIFF")

    decoded_count = {"n": 0}

    class _FakeFrame:
        pts = None
        dts = None
        width = 160
        height = 120

    class _FakePacket:
        def decode(self):
            decoded_count["n"] += 1
            return [_FakeFrame()]

    class _FakeContainer:
        def __init__(self) -> None:
            vstream = types.SimpleNamespace(
                time_base=Fraction(1, 1000),
                start_time=None,
                average_rate=Fraction(30, 1),
                guessed_rate=Fraction(30, 1),
                codec_context=types.SimpleNamespace(flush_buffers=lambda: None),
            )
            self.streams = types.SimpleNamespace(video=[vstream])
            self.start_time = None
            self.duration = None

        def seek(self, *args, **kwargs):
            return None

        def demux(self, _stream):
            for _ in range(2000):
                yield _FakePacket()

        def close(self) -> None:
            pass

    from audiosearch.audioio.video import VideoProbeInfo

    monkeypatch.setattr(
        "audiosearch.browser.video_preview.probe_video",
        lambda _p: VideoProbeInfo(
            duration_sec=60.0,
            width=160,
            height=120,
            fps=30.0,
            video_codec="raw",
            has_audio=False,
            audio_sample_rate=0,
            audio_channels=0,
            audio_codec="",
            title="",
            comment="",
            tags={},
        ),
    )
    monkeypatch.setattr(av, "open", lambda *_a, **_kw: _FakeContainer())
    monkeypatch.setattr(
        "audiosearch.browser.video_preview.frame_to_rgb24",
        lambda _f, w, h: (bytes(w * h * 3), w, h),
    )

    worker = VideoFrameWorker()
    pts_list: list[float] = []
    worker.frameReady.connect(lambda _g, pts, _img: pts_list.append(pts))
    try:
        gen = worker.load_video(dummy_path)
        _wait_qt(lambda: len(pts_list) >= 1)
        assert decoded_count["n"] < 10

        worker.request_time(gen, 0.5)
        _wait_qt(lambda: len(pts_list) >= 2)
        assert 0.45 <= pts_list[1] <= 0.60
        assert decoded_count["n"] < 40

        # Requesting far beyond cap stops cleanly instead of decoding all 2000 frames.
        before = decoded_count["n"]
        worker.request_time(gen, 500.0)
        _wait_qt(lambda: len(pts_list) >= 3)
        assert decoded_count["n"] - before <= 605
    finally:
        worker.shutdown()


def test_rf64_data_before_fmt_zero_frame_wav_and_decode_guards(tmp_path: Path) -> None:
    """R2-AUD-5 + AUD-16 + AUD-18 + R2-AUD-15: RF64 step, 0-frame WAV, fmt cap, negative frame."""
    # 1. R2-AUD-5: RF64 with chunk order ds64 -> data(0xFFFFFFFF) -> fmt .
    pcm = (np.linspace(-0.5, 0.5, 100, dtype=np.float32) * 32767.0).astype("<i2").tobytes()
    ds64_body = struct.pack("<QQQI", 256, len(pcm), 100, 0)
    ds64_chunk = b"ds64" + struct.pack("<I", len(ds64_body)) + ds64_body
    data_chunk = b"data" + struct.pack("<I", 0xFFFFFFFF) + pcm
    fmt_body = struct.pack("<HHIIHH", 1, 1, 48000, 96000, 2, 16)
    fmt_chunk = b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body
    rf64_path = tmp_path / "rf64_data_first.wav"
    rf64_path.write_bytes(
        b"RF64" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE" + ds64_chunk + data_chunk + fmt_chunk
    )
    with open_wav(rf64_path) as wav:
        assert wav.info.frames == 100
        assert wav.info.data_bytes == len(pcm)
        arr = wav.read_frames(0, 100)
        assert arr.shape == (100, 1)
        assert float(np.max(np.abs(arr))) > 0.45

        # AUD-18: negative start_frame raises SourceRangeError.
        with pytest.raises(SourceRangeError):
            wav.read_frames(-5, 10)

        # R2-AUD-15: read_range_mono forwards block_frames to iter_frames.
        seen_blocks: list[int] = []
        orig_iter = wav.iter_frames

        def _spy_iter(first, last, *, block_frames=65536):
            seen_blocks.append(block_frames)
            return orig_iter(first, last, block_frames=block_frames)

        wav.iter_frames = _spy_iter  # type: ignore[method-assign]
        mono = wav.read_range_mono(0.0, 100 / 48000.0, block_frames=16)
        assert mono.shape == (100,)
        assert seen_blocks == [16]

    # 2. AUD-16: valid 0-frame WAV followed by LIST metadata must report 0 frames.
    list_body = b"INFOISFT" + struct.pack("<I", 8) + b"whistle\x00"
    list_chunk = b"LIST" + struct.pack("<I", len(list_body)) + list_body
    body = b"WAVE" + fmt_chunk + b"data" + struct.pack("<I", 0) + list_chunk
    zero_wav = b"RIFF" + struct.pack("<I", len(body)) + body
    info_zero = parse_wav(io.BytesIO(zero_wav))
    assert info_zero.frames == 0
    assert info_zero.data_bytes == 0

    # Streaming placeholder WAV (riff_size=0, data_size=0) still reads trailing PCM.
    stream_wav = b"RIFF" + struct.pack("<I", 0) + b"WAVE" + fmt_chunk + b"data" + struct.pack(
        "<I", 0
    ) + pcm
    info_stream = parse_wav(io.BytesIO(stream_wav))
    assert info_stream.frames == 100

    # Oversized corrupt fmt chunk_size is clamped and never tries to allocate 2 GiB.
    corrupt_fmt = (
        b"RIFF"
        + struct.pack("<I", 100)
        + b"WAVE"
        + b"fmt "
        + struct.pack("<I", 0x7FFFFFFF)
        + fmt_body
    )
    with pytest.raises(AudioError):
        parse_wav(io.BytesIO(corrupt_fmt))

    # 3. R2-AUD-15: _SoundFilePedalboardFallback closes audio_file on init failure.
    closed_flag = {"closed": False}

    class _BadPedalboardFile:
        samplerate = 48000

        @property
        def frames(self) -> int:
            raise RuntimeError("corrupt header")

        def close(self) -> None:
            closed_flag["closed"] = True

    with pytest.raises(RuntimeError, match="corrupt header"):
        _SoundFilePedalboardFallback(_BadPedalboardFile())
    assert closed_flag["closed"] is True


# ---------------------------------------------------------------------------
# 2. Sink, PlayerCore, StreamingPlayer, Controller, Render
# ---------------------------------------------------------------------------


def test_sink_concurrency_stream_leak_downmix_mono_and_underflow(monkeypatch) -> None:
    """AUD-3 + R2-AUD-6 + AUD-6 + AUD-8 + AUD-9 + AUD-13 + AUD-22."""
    # 1. AUD-3: concurrent close() while _open_stream_spec blocks closes stale stream.
    entered = threading.Event()
    release = threading.Event()
    stale_closed = {"v": False}

    class _TrackedStream:
        active = True

        def abort(self) -> None:
            pass

        def close(self) -> None:
            stale_closed["v"] = True

    sink = SoundDeviceSink(48000, 2)

    def _blocking_open(_dev, rate, ch):
        entered.set()
        release.wait(timeout=3.0)
        return _TrackedStream(), rate, ch, None

    monkeypatch.setattr(sink, "_open_stream_spec", _blocking_open)
    start_result: list[bool] = []
    t = threading.Thread(
        target=lambda: start_result.append(sink.start(lambda n: np.zeros((n, 2), dtype=np.float32)))
    )
    t.start()
    assert entered.wait(timeout=2.0)
    sink.close()
    release.set()
    t.join(timeout=2.0)
    assert start_result == [False]
    assert sink._stream is None
    assert stale_closed["v"] is True

    # 2. R2-AUD-6: stream.start() raising closes every opened OutputStream (no handle leak).
    created_streams: list[object] = []

    class _FailStartStream:
        def __init__(self, **_kw) -> None:
            self.closed = False
            created_streams.append(self)

        def start(self) -> None:
            raise RuntimeError("WASAPI exclusive error")

        def abort(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    fake_sd = types.SimpleNamespace(
        OutputStream=_FailStartStream,
        query_devices=lambda *_a, **_kw: {"max_output_channels": 2, "default_samplerate": 48000},
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)
    sink2 = SoundDeviceSink(48000, 2, device=3)
    assert sink2.start(lambda n: np.zeros((n, 2), dtype=np.float32)) is False
    assert len(created_streams) >= 2
    assert all(getattr(s, "closed", False) for s in created_streams)
    assert sink2.device_error is not None

    # 3. AUD-22: 1ch mono-only output device opens with channels=1; active exception reopens.
    opened_ch: list[int] = []

    class _MonoOnlyStream:
        def __init__(self, **kw) -> None:
            if kw["channels"] > 1:
                raise RuntimeError("only mono supported")
            opened_ch.append(kw["channels"])
            self.closed = False
            self.fail_active = False

        @property
        def active(self) -> bool:
            if self.fail_active:
                raise RuntimeError("device unplugged")
            return True

        def start(self) -> None:
            pass

        def abort(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    fake_sd_mono = types.SimpleNamespace(
        OutputStream=_MonoOnlyStream,
        query_devices=lambda *_a, **_kw: {"max_output_channels": 1, "default_samplerate": 48000},
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd_mono)
    sink3 = SoundDeviceSink(48000, 2)
    assert sink3.start(lambda n: np.zeros((n, 2), dtype=np.float32)) is True
    assert opened_ch == [1]
    sink3._stream.fail_active = True
    assert sink3.start(lambda n: np.zeros((n, 2), dtype=np.float32)) is True
    assert len(opened_ch) == 2
    sink3.close()

    # 4. AUD-9: 5.1 center/LFE/surround downmix preserves center energy.
    sink4 = SoundDeviceSink(48000, 2)
    six_ch = np.zeros((32, 6), dtype=np.float32)
    six_ch[:, 2] = 0.9  # Center channel only
    out2 = np.zeros((32, 2), dtype=np.float32)
    sink4._callback(lambda _n: six_ch)(out2, 32, None, None)
    assert float(np.max(np.abs(out2[:, 0]))) > 0.18
    assert float(np.max(np.abs(out2[:, 1]))) > 0.18

    # 5. AUD-6 + AUD-8 + AUD-13: underflow doesn't pollute device_error; NaN cleaned; error caught.
    nan_block = np.array([[np.nan, np.inf], [-np.inf, 0.5]], dtype=np.float32)
    out_clean = np.ones((2, 2), dtype=np.float32)
    sink4._fill_outdata(lambda _n: nan_block, out_clean, 2, "output underflow")
    assert sink4.device_error is None
    assert sink4.last_warning is not None and "underflow" in sink4.last_warning
    assert np.all(np.isfinite(out_clean))
    assert out_clean[0, 0] == 0.0 and out_clean[1, 1] == 0.5

    out_err = np.ones((8, 2), dtype=np.float32)
    sink4._pull = lambda _n: (_ for _ in ()).throw(RuntimeError("callback boom"))
    sink4._stream_callback(out_err, 8, None, None)
    assert not out_err.any()


def test_fractional_resampler_high_step_and_wsola_ultra_short() -> None:
    """AUD-4 + AUD-20: step>4 chunking equals whole-file; ultra-short WSOLA keeps transient."""
    # AUD-4: 96k -> 48k @ 2.5x (step=5.0) and 48k -> 48k @ 16.0x (step=16.0)
    rng = np.random.default_rng(123)
    for src_sr, dst_sr, speed, chunk_sz in [(96000, 48000, 2.5, 99), (48000, 48000, 16.0, 50)]:
        sig = (rng.standard_normal((1000, 2)) * 0.4).astype(np.float32)
        expected = FractionalResampler(src_sr, dst_sr, 2, speed=speed).process(sig, eof=True)
        fr = FractionalResampler(src_sr, dst_sr, 2, speed=speed)
        chunks = [
            fr.process(sig[i : i + chunk_sz], eof=(i + chunk_sz >= len(sig)))
            for i in range(0, len(sig), chunk_sz)
        ]
        actual = np.concatenate([c for c in chunks if len(c)], axis=0)
        assert actual.shape == expected.shape
        assert np.allclose(actual, expected, atol=1e-5)

    # AUD-20: 10-frame unit impulse survives StreamingWSOLA without being zeroed by hann[0].
    impulse = np.zeros((10, 1), dtype=np.float32)
    impulse[0, 0] = 1.0
    wsola = StreamingWSOLA(48000, 1)
    p1 = wsola.process(impulse, 1.5)
    p2 = wsola.flush(1.5)
    merged = np.concatenate([p1, p2], axis=0) if len(p1) else p2
    assert merged.shape[0] == 10
    assert float(np.max(np.abs(merged))) == pytest.approx(1.0)


def test_streaming_player_zero_frame_loop_deadlock_pause_and_selection_extend(
    tmp_path: Path, monkeypatch
) -> None:
    """AUD-1 + AUD-2 + AUD-5 + R2-AUD-4 + R2-AUD-10."""
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    sine = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wav_path = _write_pcm16_wav(tmp_path / "tone2s.wav", sine, rate=sr)

    # 1. AUD-2: loop=True with 0 readable frames must NOT tight-loop seek.
    seek_calls = {"n": 0}

    class _EmptyTrackHandle:
        samplerate = 48000
        frames = 48000
        channels = 1

        def seek(self, _f: int) -> int:
            seek_calls["n"] += 1
            return 0

        def read(self, frames: int = -1, dtype: str = "float32", always_2d: bool = True):
            return np.zeros((0, 1), dtype=np.float32)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

    monkeypatch.setattr(
        "audiosearch.audition.stream.open_audio_file", lambda _p: _EmptyTrackHandle()
    )
    sink_loop = _FakeSink()
    player_loop = StreamingPlayer(sink_loop, sr)
    done_ev = threading.Event()
    try:
        player_loop.set_loop(True)
        player_loop.set_selection((0.5, 0.8))
        player_loop.load_and_play(
            wav_path, 0.5, end_seconds=0.8, on_finished=lambda _g: done_ev.set()
        )
        assert done_ev.wait(timeout=2.0)
        assert seek_calls["n"] <= 2
        assert player_loop.state == "finished"
    finally:
        player_loop.close()

    monkeypatch.setattr("audiosearch.audition.stream.open_audio_file", open_audio_file)

    # 2. R2-AUD-4: on_finished callback reading player.state & calling stop() must NOT deadlock.
    short_wav = _write_pcm16_wav(tmp_path / "short.wav", sine[:2400], rate=sr)
    sink_fin = _FakeSink()
    player_fin = StreamingPlayer(sink_fin, sr)
    ready_ev = threading.Event()
    cb_done = threading.Event()
    cb_state: list[str] = []

    def _on_fin(_g: int) -> None:
        cb_state.append(player_fin.state)
        player_fin.stop()
        cb_done.set()

    try:
        player_fin.load_and_play(
            short_wav,
            0.0,
            on_ready=lambda _g, _s: ready_ev.set(),
            on_finished=_on_fin,
        )
        assert ready_ev.wait(timeout=2.0)
        for _ in range(10):
            pull_fn = sink_fin.pull
            if pull_fn is None or cb_done.is_set():
                break
            pull_fn(1024)
            time.sleep(0.01)
        assert cb_done.wait(timeout=2.0)
        assert cb_state == ["finished"]
    finally:
        player_fin.close()

    # 3. AUD-5: pause() before first chunk completes prevents worker from auto-starting sink.
    open_entered = threading.Event()
    open_release = threading.Event()

    def _slow_open(p):
        open_entered.set()
        open_release.wait(timeout=3.0)
        return open_audio_file(p)

    monkeypatch.setattr("audiosearch.audition.stream.open_audio_file", _slow_open)
    sink_pause = _FakeSink()
    player_pause = StreamingPlayer(sink_pause, sr)
    try:
        player_pause.load_and_play(wav_path, 0.0)
        assert open_entered.wait(timeout=2.0)
        player_pause.pause()
        open_release.set()
        time.sleep(0.15)
        assert player_pause.state == "paused"
        assert sink_pause.starts == 0
        # Now resume starts playback cleanly from buffered first chunk.
        assert player_pause.resume() is True
        assert player_pause.state == "playing"
        assert sink_pause.starts == 1
    finally:
        player_pause.close()

    monkeypatch.setattr("audiosearch.audition.stream.open_audio_file", open_audio_file)

    # 4. R2-AUD-10: clearing selection during EOF wait extends playback past old selection end.
    sink_ext = _FakeSink()
    player_ext = StreamingPlayer(sink_ext, sr)
    ready_ext = threading.Event()
    try:
        player_ext.set_selection((0.0, 0.05))
        player_ext.load_and_play(
            wav_path, 0.0, end_seconds=0.05, on_ready=lambda _g, _s: ready_ext.set()
        )
        assert ready_ext.wait(timeout=2.0)
        # Let worker finish reading 0.05s and enter EOF wait while audio is still buffered.
        time.sleep(0.08)
        player_ext.set_selection(None)
        total_pulled = 0
        for _ in range(30):
            blk = sink_ext.pull(1024)
            total_pulled += int(blk.shape[0])
            time.sleep(0.01)
            if total_pulled > 12000:
                break
        assert total_pulled > 12000
    finally:
        player_ext.close()
        # AUD-1: close() joined worker thread cleanly.
        assert player_ext._worker_thread is None or not player_ext._worker_thread.is_alive()


def test_audition_controller_failed_sink_releases_handle_and_dedups_short_sfx(
    tmp_path: Path, monkeypatch
) -> None:
    """R2-AUD-3 + AUD-15 + R2-AUD-13: sink failure unlocks Windows file; short SFX dedups state."""
    _ensure_qapp()
    sr = 48000
    wav_path = _write_pcm16_wav(
        tmp_path / "lock_check.wav", np.full(sr, 0.3, dtype=np.float32), rate=sr
    )

    # 1. R2-AUD-3: no audio device -> controller stops player & releases file handle on Windows.
    ctrl = AuditionController(rate=sr)
    monkeypatch.setattr(ctrl._sink, "_open_stream_spec", lambda *_a: (_ for _ in ()).throw(
        RuntimeError("no audio output device")
    ))
    errs: list[str] = []
    states: list[str] = []
    ctrl.failed.connect(errs.append)
    ctrl.stateChanged.connect(states.append)
    try:
        ctrl.play_file(1, wav_path, 0.0)
        _wait_qt(lambda: len(errs) >= 1)
        assert ctrl.state == "paused"
        assert ctrl._player._worker_thread is None or not ctrl._player._worker_thread.is_alive()
        # On Windows an open file handle would raise PermissionError here.
        renamed = tmp_path / "lock_check_renamed.wav"
        os.rename(wav_path, renamed)
        assert renamed.exists()
    finally:
        ctrl.close()

    # 2. R2-AUD-13 + AUD-15: short 20ms SFX emits deduped states & resume aligns _active_gen.
    short_wav = _write_pcm16_wav(
        tmp_path / "short_20ms.wav", np.full(int(sr * 0.02), 0.3, dtype=np.float32), rate=sr
    )
    ctrl2 = AuditionController(rate=sr)
    fake_sink = _FakeSink()
    ctrl2._sink = fake_sink
    ctrl2._player._sink = fake_sink
    states2: list[str] = []
    ctrl2.stateChanged.connect(states2.append)
    try:
        ctrl2.play_file(2, short_wav, 0.0)
        _wait_qt(lambda: fake_sink.pull is not None and ctrl2.state == "playing")
        # Pull all frames immediately so playback finishes before/around Qt ready delivery.
        for _ in range(5):
            if fake_sink.pull is not None:
                fake_sink.pull(2048)
        _wait_qt(lambda: "finished" in states2)
        assert states2.count("finished") == 1
        assert states2 != ["finished", "playing", "finished"]

        # AUD-15: simulate paused with buffer drained just before resume() -> _active_gen syncs.
        ctrl2._player._state = "paused"
        ctrl2._player._decode_eof = True
        ctrl2._player._buffered_frames = 0
        # Force the paused-with-buffer branch to exercise resume() fallback to load_and_play().
        monkeypatch.setattr(
            type(ctrl2._player), "has_buffered_audio", property(lambda _self: True)
        )
        old_gen = ctrl2._active_gen
        ctrl2.toggle_pause_resume()
        assert ctrl2._player.generation > old_gen
        assert ctrl2._active_gen == ctrl2._player.generation

        # AUD-1: set_output_device(refresh_portaudio=True) joins worker before terminate/init.
        pa_events: list[str] = []
        fake_sd = types.SimpleNamespace(
            _terminate=lambda: pa_events.append("terminate"),
            _initialize=lambda: pa_events.append("initialize"),
            query_hostapis=lambda: [{"name": "WASAPI", "default_output_device": 0}],
            query_devices=lambda *_a, **_kw: [
                {
                    "name": "Speakers",
                    "hostapi": 0,
                    "max_output_channels": 2,
                    "default_samplerate": 48000.0,
                }
            ],
            default=types.SimpleNamespace(hostapi=0),
        )
        monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)
        ctrl2._sink = SoundDeviceSink(48000)
        ctrl2._player._sink = ctrl2._sink
        matched, active_name = ctrl2.set_output_device("Speakers", refresh_portaudio=True)
        assert matched is True and active_name == "Speakers"
        assert pa_events == ["terminate", "initialize"]
        assert (
            ctrl2._player._worker_thread is None
            or not ctrl2._player._worker_thread.is_alive()
        )
    finally:
        ctrl2.close()


def test_player_core_start_failure_rollback_and_eof_detach() -> None:
    """AUD-14 + AUD-13: PlayerCore rolls back state on start failure and detaches pull at EOF."""
    buf = PlaybackBuffer(
        samples=np.full((128, 2), 0.25, dtype=np.float32),
        sample_rate_hz=48000,
        duration_seconds=128 / 48000.0,
        source_sample_rate_hz=48000,
        resampled=False,
    )
    bad_sink = _FakeSink(fail_start=True)
    core = PlayerCore(bad_sink)
    core.load(buf)
    core.play(0.0)
    assert core.state == "paused"
    assert core.wait_finished(timeout=0.05) is True

    # Real SoundDeviceSink callback detaches _pull once PlayerCore reaches finished.
    sink = SoundDeviceSink(48000, 2)
    core2 = PlayerCore(sink)
    core2.load(buf)
    sink._pull = core2._pull
    core2._state = "playing"
    out = np.zeros((128, 2), dtype=np.float32)
    sink._stream_callback(out, 128, None, None)
    assert core2.state == "finished"
    sink._stream_callback(out, 128, None, None)
    assert sink._pull is None


def test_render_range_collision_nan_zero_frames_subtype_and_prune(
    tmp_path: Path, monkeypatch
) -> None:
    """AUD-7 + AUD-8 + R2-AUD-11."""
    sr = 48000
    dir_a = tmp_path / "packA"
    dir_b = tmp_path / "packB"
    src_a = _write_pcm16_wav(dir_a / "hit.wav", np.full((sr // 5, 1), 0.2, dtype=np.float32))
    src_b = _write_pcm16_wav(dir_b / "hit.wav", np.full((sr // 5, 1), 0.8, dtype=np.float32))
    out_dir = tmp_path / "renders"

    # AUD-7: same filename from different directories & different fade_ms do not collide.
    r_a = render_range(src_a, start_seconds=0.0, end_seconds=0.1, out_dir=out_dir)
    r_b = render_range(src_b, start_seconds=0.0, end_seconds=0.1, out_dir=out_dir)
    assert r_a != r_b
    d_a, _ = sf.read(str(r_a), dtype="float32")
    d_b, _ = sf.read(str(r_b), dtype="float32")
    assert float(np.max(np.abs(d_a))) == pytest.approx(0.2, abs=0.02)
    assert float(np.max(np.abs(d_b))) == pytest.approx(0.8, abs=0.02)

    r_f5 = render_range(src_a, start_seconds=0.0, end_seconds=0.1, out_dir=out_dir, fade_ms=5.0)
    r_f20 = render_range(src_a, start_seconds=0.0, end_seconds=0.1, out_dir=out_dir, fade_ms=20.0)
    assert r_f5 != r_f20
    assert r_f5.name.endswith("_fade.wav")
    assert r_f20.name.endswith("_fade.wav")

    # end_seconds > duration is clamped to actual duration in filename.
    r_clamp = render_range(src_a, start_seconds=0.0, end_seconds=999.0, out_dir=out_dir)
    assert "999000" not in r_clamp.name

    # AUD-8 + R2-AUD-11: NaN float WAV cleaned (no -1.0 full-scale pop); NaN params rejected.
    nan_src = tmp_path / "nan_float.wav"
    nan_samples = np.array([[np.nan, 0.5], [np.inf, -0.5]] * 200, dtype=np.float32)
    sf.write(str(nan_src), nan_samples, sr, subtype="FLOAT", format="WAV")
    r_nan = render_range(nan_src, out_dir=out_dir)
    clean_out, _ = sf.read(str(r_nan), dtype="float32")
    assert np.all(np.isfinite(clean_out))
    assert float(clean_out[0, 0]) == pytest.approx(0.0, abs=1e-4)

    with pytest.raises(ValueError):
        render_range(src_a, out_dir=out_dir, pitch_semitones=float("nan"))
    with pytest.raises(ValueError):
        render_range(src_a, out_dir=out_dir, rate=float("inf"))

    # 10-frame clip producing 0 frames under extreme time_stretch raises ValueError.
    tiny = _write_pcm16_wav(tmp_path / "tiny10.wav", np.full((10, 1), 0.4, dtype=np.float32))
    with pytest.raises(ValueError):
        render_range(tiny, out_dir=out_dir, pitch_semitones=24.0, rate=4.0, preserve_pitch=True)

    # Lowercase subtype ('int24') preserves PCM_24 instead of downgrading to PCM_16.
    class _LowerInt24Reader:
        samplerate = 48000
        frames = 480
        channels = 1
        subtype = "int24"

        def seek(self, _f: int) -> int:
            return 0

        def read(self, frames: int = -1, dtype: str = "float32", always_2d: bool = True):
            return np.full((480, 1), 0.25, dtype=np.float32)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

    monkeypatch.setattr(
        "audiosearch.audition.render.open_audio_file", lambda _p: _LowerInt24Reader()
    )
    r_24 = render_range(src_a, out_dir=out_dir)
    with sf.SoundFile(str(r_24)) as rendered:
        assert rendered.subtype == "PCM_24"
    monkeypatch.setattr("audiosearch.audition.render.open_audio_file", open_audio_file)

    # prune_render_dir survives stat() OSError on vanished file.
    prune_dir = tmp_path / "prune_test"
    prune_dir.mkdir()
    for idx in range(3):
        (prune_dir / f"f{idx}.wav").write_bytes(b"RIFF")
    orig_stat = Path.stat

    def _flaky_stat(self: Path, *args, **kwargs):
        if self.name == "f1.wav":
            raise FileNotFoundError("vanished concurrently")
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", _flaky_stat)
    assert prune_render_dir(prune_dir, max_files=1) == 1


# ---------------------------------------------------------------------------
# 3. Covers, Buffer, Peaks, and ThumbnailManager
# ---------------------------------------------------------------------------


def _syncsafe(n: int) -> bytes:
    return bytes(((n >> 21) & 0x7F, (n >> 14) & 0x7F, (n >> 7) & 0x7F, n & 0x7F))


def _flac_picture_block(mime: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", 3)
        + struct.pack(">I", len(mime))
        + mime
        + struct.pack(">I", 0)
        + struct.pack(">IIII", 0, 0, 0, 0)
        + struct.pack(">I", len(data))
        + data
    )


def test_covers_id3_flac_bw64_size_cap_and_same_stem_cache(tmp_path: Path, monkeypatch) -> None:
    """AUD-17 + R2-AUD-9 + AUD-21."""
    # 1. ID3v2.4 tag-level unsync (flags=0x80, frame fflags=0) restores JPEG bytes.
    unsync_jpg = b"\xff\x00\xd8\xff\x00\xe0" + b"J" * 16
    apic_v4 = b"\x00image/jpeg\x00\x03\x00" + unsync_jpg
    frame_v4 = b"APIC" + _syncsafe(len(apic_v4)) + b"\x00\x00" + apic_v4
    tag_v4 = b"ID3\x04\x00\x80" + _syncsafe(len(frame_v4)) + frame_v4
    res_v4 = _picture_from_id3(tag_v4)
    assert res_v4 is not None and res_v4[0] == b"\xff\xd8\xff\xe0" + b"J" * 16

    # 2. ID3v2.2 tag-level unsync + flags=0x40 (compression bit, NOT extended header).
    raw_jpg = b"\xff\xd8\xff\xe0" + b"J" * 16
    raw_pic_v2 = b"\x00JPG\x03\x00" + raw_jpg
    raw_frame_v2 = b"PIC" + len(raw_pic_v2).to_bytes(3, "big") + raw_pic_v2
    unsync_body_v2 = raw_frame_v2.replace(b"\xff", b"\xff\x00")
    tag_v2 = b"ID3\x02\x00\xc0" + _syncsafe(len(unsync_body_v2)) + unsync_body_v2
    res_v2 = _picture_from_id3(tag_v2)
    assert res_v2 is not None and res_v2[0] == raw_jpg

    # 3. Multiple APIC frames: first is URL ('-->'), second is valid PNG -> returns second.
    bad_apic = b"\x00-->\x00\x03\x00https://example.com/a.png"
    good_apic = b"\x00image/png\x00\x03\x00" + PNG
    body_multi = (
        b"APIC" + struct.pack(">I", len(bad_apic)) + b"\x00\x00" + bad_apic
        + b"APIC" + struct.pack(">I", len(good_apic)) + b"\x00\x00" + good_apic
    )
    tag_multi = b"ID3\x03\x00\x00" + _syncsafe(len(body_multi)) + body_multi
    res_multi = _picture_from_id3(tag_multi)
    assert res_multi == (PNG, "image/png")

    # 4. FLAC PICTURE: rejects 0-byte picture; skips URL/empty block to find next valid PNG.
    blk_empty = _flac_picture_block(b"image/png", b"")
    blk_good = _flac_picture_block(b"image/png", PNG)
    flac_only_empty = b"fLaC" + bytes([0x86]) + len(blk_empty).to_bytes(3, "big") + blk_empty
    assert _picture_from_flac(flac_only_empty) is None
    flac_two = (
        b"fLaC"
        + bytes([0x06]) + len(blk_empty).to_bytes(3, "big") + blk_empty
        + bytes([0x86]) + len(blk_good).to_bytes(3, "big") + blk_good
    )
    assert _picture_from_flac(flac_two) == (PNG, "image/png")

    # 5. BW64 WAV with embedded ID3 chunk extracts artwork.
    pcm = b"\x00\x00" * 64
    fmt_b = struct.pack("<HHIIHH", 1, 1, 48000, 96000, 2, 16)
    ds64_b = struct.pack("<QQQI", 256, len(pcm), 64, 0)
    id3_tag = b"ID3\x03\x00\x00" + _syncsafe(len(good_apic) + 10) + b"APIC" + struct.pack(
        ">I", len(good_apic)
    ) + b"\x00\x00" + good_apic
    id3_chunk = (
        b"ID3 " + struct.pack("<I", len(id3_tag)) + id3_tag + (b"\x00" if len(id3_tag) % 2 else b"")
    )
    bw64 = tmp_path / "bw64_art.wav"
    bw64.write_bytes(
        b"BW64"
        + struct.pack("<I", 0xFFFFFFFF)
        + b"WAVE"
        + b"ds64" + struct.pack("<I", len(ds64_b)) + ds64_b
        + b"fmt " + struct.pack("<I", len(fmt_b)) + fmt_b
        + b"data" + struct.pack("<I", 0xFFFFFFFF) + pcm
        + id3_chunk
    )
    assert embedded_picture(bw64) == (PNG, "image/png")

    # 6. AUD-21: same-stem cover does NOT pollute directory shared cache.
    pack = tmp_path / "SameStemPack"
    kick = _write_pcm16_wav(pack / "kick.wav", np.zeros(100, dtype=np.float32))
    snare = _write_pcm16_wav(pack / "snare.wav", np.zeros(100, dtype=np.float32))
    (pack / "kick.png").write_bytes(PNG)
    (pack / "snare.png").write_bytes(JPG)
    resolver = CoverResolver()
    c_kick = resolver.resolve(kick)
    c_snare = resolver.resolve(snare)
    assert c_kick is not None and c_kick.source_path == pack / "kick.png"
    assert c_snare is not None and c_snare.source_path == pack / "snare.png"

    # peek_folder_image must stay pure in-memory zero-I/O on UI main thread.
    loose_pack = tmp_path / "LoosePack"
    loose_wav = _write_pcm16_wav(loose_pack / "other.wav", np.zeros(100, dtype=np.float32))
    (loose_pack / "random.png").write_bytes(PNG)
    assert resolver.resolve(loose_wav) is not None
    io_calls = {"n": 0}
    orig_is_file = Path.is_file

    def _spy_is_file(self: Path, *a, **kw) -> bool:
        io_calls["n"] += 1
        return orig_is_file(self, *a, **kw)

    monkeypatch.setattr(Path, "is_file", _spy_is_file)
    peek = resolver.peek_folder_image(loose_pack / "snare.wav")
    monkeypatch.setattr(Path, "is_file", orig_is_file)
    assert peek is not None and peek[1] is False
    assert io_calls["n"] == 0

    # 7. AUD-17: oversized directory image & oversized Base64 metadata_block_picture rejected.
    huge_img = pack / "cover.png"
    huge_img.write_bytes(PNG)
    orig_stat = Path.stat
    monkeypatch.setattr(
        Path,
        "stat",
        lambda self, *a, **kw: types.SimpleNamespace(st_size=40 * 1024 * 1024)
        if self == huge_img
        else orig_stat(self, *a, **kw),
    )
    assert CoverResolver._image_file(huge_img, "folder-named") is None
    monkeypatch.setattr(Path, "stat", orig_stat)

    huge_b64 = "A" * (45 * 1024 * 1024)
    fake_mutagen = types.SimpleNamespace(
        File=lambda _p: types.SimpleNamespace(tags={"metadata_block_picture": [huge_b64]})
    )
    monkeypatch.setitem(sys.modules, "mutagen", fake_mutagen)
    assert _picture_via_mutagen(kick) is None
    # Valid base64 picture still works.
    good_b64 = base64.b64encode(blk_good).decode("ascii")
    fake_mutagen_ok = types.SimpleNamespace(
        File=lambda _p: types.SimpleNamespace(tags={"metadata_block_picture": [good_b64]})
    )
    monkeypatch.setitem(sys.modules, "mutagen", fake_mutagen_ok)
    assert _picture_via_mutagen(kick) == (PNG, "image/png")


def test_buffer_decode_bounds_and_actual_duration() -> None:
    """R2-AUD-14: enforce bounded read, reject 0 decoded frames, compute actual duration."""
    class _FakeHandle:
        def __init__(self, header_frames: int, actual_frames: int, sr: int = 48000) -> None:
            self.samplerate = sr
            self.frames = header_frames
            self._actual = actual_frames
            self.last_read_frames: int | None = None

        def read(self, frames: int = -1, dtype: str = "float32", always_2d: bool = True):
            self.last_read_frames = frames
            take = self._actual if frames < 0 else min(self._actual, frames)
            return np.full((take, 1), 0.1, dtype=np.float32)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

    # Under-reported header cannot bypass max_seconds memory cap.
    h_over = _FakeHandle(header_frames=100, actual_frames=48000 * 5)
    with pytest.raises(TooLongError):
        _decode_soundfile(h_over, target_rate=48000, max_seconds=0.5)
    assert h_over.last_read_frames == 24001

    # Zero decoded frames rejected.
    with pytest.raises(UnsupportedFormatError):
        _decode_soundfile(
            _FakeHandle(header_frames=4800, actual_frames=0),
            target_rate=48000,
            max_seconds=5.0,
        )

    # Over-reported header reports true decoded duration.
    buf = _decode_soundfile(
        _FakeHandle(header_frames=96000, actual_frames=4800), target_rate=48000, max_seconds=5.0
    )
    assert buf.duration_seconds == pytest.approx(0.1)


def test_peaks_nan_sanitization_deserialize_reopen_and_thumbnail_manager(
    tmp_path: Path, monkeypatch
) -> None:
    """R2-AUD-12 + LIB-15 + R2-LIB-13 + R2-AUD-8 + AUD-24."""
    _ensure_qapp()

    # 1. R2-AUD-12 + LIB-15: NaN/Inf duration & waveform_rect never crash.
    assert thumbnail_width_fraction(float("nan")) == 1.0
    assert thumbnail_width_fraction(float("inf")) == 1.0
    rect = WaveformItemDelegate.waveform_rect(QRect(0, 0, 200, 32), float("nan"))
    assert rect.isValid() and rect.width() > 0

    # 2. LIB-15: NaN/Inf/huge-finite audio sanitized without RuntimeWarning.
    bad_win = np.zeros((2, 1024), dtype=np.float32)
    bad_win[0, 10] = np.nan
    bad_win[0, 20] = np.inf
    bad_win[1, :] = 1e30
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        spec = analyze_spectral_frames(bad_win, 48000)
        enc = encode_thumbnail_amplitudes(
            np.array([np.nan, np.inf, -np.inf, 0.5], dtype=np.float32)
        )
    assert spec.shape == (2, 2)
    assert len(enc) == 4 and enc[0] == 0 and enc[1] == 255
    assert not caught

    nan_wav = tmp_path / "nan_peaks.wav"
    arr = np.full((4800, 1), 0.4, dtype=np.float32)
    arr[100, 0] = np.nan
    arr[200, 0] = np.inf
    sf.write(str(nan_wav), arr, 48000, subtype="FLOAT", format="WAV")
    pk = compute_file_peaks(nan_wav, points=64)
    assert np.all(np.isfinite(pk.peaks))
    assert float(np.max(np.abs(pk.peaks))) >= 0.4

    # deserialize_peaks rejects 0 channels/points/rate and NaN timestamps.
    zero_blob = struct.pack(_HEADER_FMT, 1.0, 0.0, 1.0, 48000, 0, 10)
    with pytest.raises(ValueError):
        deserialize_peaks(zero_blob)
    nan_blob = struct.pack(_HEADER_FMT, float("nan"), 0.0, 1.0, 48000, 1, 1) + b"\x00" * 8
    with pytest.raises(ValueError):
        deserialize_peaks(nan_blob)

    # 3. R2-LIB-13: non-seekable long compressed stream reopens on seek(0) failure.
    open_calls = {"n": 0}

    class _NonSeekableLongHandle:
        samplerate = 8000
        frames = 8000 * 50  # 50s > LARGE_COMPRESSED_SECONDS (45s)
        channels = 1

        def __init__(self) -> None:
            open_calls["n"] += 1
            self._pos = 0

        def seekable(self) -> bool:
            return True

        def seek(self, _frame: int) -> int:
            raise OSError("stream is not actually seekable")

        def read(self, frames: int = -1, dtype: str = "float32", always_2d: bool = True):
            rem = self.frames - self._pos
            take = min(rem, frames if frames > 0 else rem)
            self._pos += take
            return np.full((take, 1), 0.3, dtype=np.float32)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

    fake_ogg = tmp_path / "streamed.ogg"
    fake_ogg.write_bytes(b"OggS")
    monkeypatch.setattr(
        "audiosearch.library.peaks.open_audio_file", lambda _p: _NonSeekableLongHandle()
    )
    thumb_only = compute_thumbnail_peaks(fake_ogg, points=32)
    assert len(thumb_only) == 32 and open_calls["n"] == 2
    open_calls["n"] = 0
    thumb_s, spec_s = compute_thumbnail_with_spectral(fake_ogg, points=32)
    assert len(thumb_s) == 32 and len(spec_s) == 64 and open_calls["n"] == 2
    monkeypatch.setattr("audiosearch.library.peaks.open_audio_file", open_audio_file)

    # 4. R2-AUD-8 + AUD-24: ThumbnailManager offline/locked resilience & non-spectral dedup.
    db_path = tmp_path / "thumbs_mgr.sqlite3"
    store = LibraryStore(db_path)
    mgr = ThumbnailManager(store, max_threads=1)
    try:
        sfx_dir = tmp_path / "sfx"
        wav_file = _write_pcm16_wav(sfx_dir / "a.wav", np.full(4800, 0.5, dtype=np.float32))
        root = store.add_root(sfx_dir)
        st = wav_file.stat()
        with store._conn():
            cur = store._conn().execute(
                """
                INSERT INTO files(
                    root_id, folder_id, rel_path, filename, ext, size_bytes, mtime_ns,
                    duration_sec, sample_rate, channels, bit_depth, is_available
                ) VALUES (?, NULL, 'a.wav', 'a.wav', 'wav', ?, ?, 0.1, 48000, 1, 16, 1)
                """,
                (root.id, st.st_size, st.st_mtime_ns),
            )
            fid = int(cur.lastrowid)

        # (a) Transient DB lock error does NOT permanently blacklist key.
        lock_once = {"armed": True}
        lock_hit = threading.Event()
        orig_get = store.get_cached_thumbnail_entry_with_status

        def _locked_once(*a, **kw):
            if lock_once["armed"]:
                lock_once["armed"] = False
                lock_hit.set()
                raise sqlite3.OperationalError("database is locked")
            return orig_get(*a, **kw)

        monkeypatch.setattr(store, "get_cached_thumbnail_entry_with_status", _locked_once)
        mgr.request_visible([(fid, st.st_mtime_ns, wav_file)])
        assert lock_hit.wait(timeout=3.0)
        assert mgr.wait_for_files([fid], timeout=3.0)
        assert (fid, st.st_mtime_ns) not in mgr._failed_keys

        # Retry succeeds immediately after transient lock clears.
        mgr.request_visible([(fid, st.st_mtime_ns, wav_file)])
        _wait_qt(lambda: mgr.get_cached(fid, st.st_mtime_ns) is not None)
        assert mgr.wait_for_files([fid], timeout=3.0)

        # (b) Offline file with DB non-spectral entry is NOT re-queued infinitely under spectral.
        offline_path = sfx_dir / "offline_missing.wav"
        with store._conn():
            cur2 = store._conn().execute(
                """
                INSERT INTO files(
                    root_id, folder_id, rel_path, filename, ext, size_bytes, mtime_ns,
                    duration_sec, sample_rate, channels, bit_depth, is_available
                ) VALUES (?, NULL, 'offline_missing.wav', 'offline_missing.wav', 'wav',
                          100, 777, 0.1, 48000, 1, 16, 0)
                """,
                (root.id,),
            )
            fid2 = int(cur2.lastrowid)
        legacy_blob = b"\x40" * 32
        store.save_cached_thumbnails([(fid2, 777, legacy_blob)])

        db_queries = {"n": 0}

        def _count_get(*a, **kw):
            db_queries["n"] += 1
            return orig_get(*a, **kw)

        monkeypatch.setattr(store, "get_cached_thumbnail_entry_with_status", _count_get)
        mgr.request_visible([(fid2, 777, offline_path)], require_spectral=True)
        _wait_qt(lambda: mgr.get_cached(fid2, 777) == legacy_blob)
        assert mgr.wait_for_files([fid2], timeout=2.0)
        # Three additional viewport refreshes must NOT re-queue or hit DB again.
        for _ in range(3):
            mgr.request_visible([(fid2, 777, offline_path)], require_spectral=True)
            time.sleep(0.03)
        assert db_queries["n"] == 1
        assert mgr.get_cached(fid2, 777) == legacy_blob

        # (c) Offline file without cache is NOT permanently failed; recovers once file appears.
        later_path = sfx_dir / "remounted.wav"
        offline_checked = threading.Event()

        def _spy_get_offline(*a, **kw):
            if a and a[0] == 9999:
                offline_checked.set()
            return orig_get(*a, **kw)

        monkeypatch.setattr(store, "get_cached_thumbnail_entry_with_status", _spy_get_offline)
        mgr.request_visible([(9999, 1234, later_path)], require_spectral=False)
        assert offline_checked.wait(timeout=3.0)
        assert mgr.wait_for_files([9999], timeout=2.0)
        assert (9999, 1234) not in mgr._failed_keys
        _write_pcm16_wav(later_path, np.full(4800, 0.6, dtype=np.float32))
        mgr.request_visible([(9999, 1234, later_path)], require_spectral=False)
        _wait_qt(lambda: mgr.get_cached(9999, 1234) is not None)

        # (d) AUD-24: in-flight non-spectral job auto-requeues when require_spectral turns on.
        up_path = _write_pcm16_wav(sfx_dir / "upgrade.wav", np.full(4800, 0.5, dtype=np.float32))
        up_st = up_path.stat()
        with store._conn():
            cur3 = store._conn().execute(
                """
                INSERT INTO files(
                    root_id, folder_id, rel_path, filename, ext, size_bytes, mtime_ns,
                    duration_sec, sample_rate, channels, bit_depth, is_available
                ) VALUES (?, NULL, 'upgrade.wav', 'upgrade.wav', 'wav', ?, ?, 0.1, 48000, 1, 16, 1)
                """,
                (root.id, up_st.st_size, up_st.st_mtime_ns),
            )
            fid3 = int(cur3.lastrowid)
        store.save_cached_thumbnails([(fid3, up_st.st_mtime_ns, legacy_blob)])

        in_flight_ev = threading.Event()
        release_ev = threading.Event()

        def _slow_first_get(*a, **kw):
            if a and a[0] == fid3 and not in_flight_ev.is_set():
                in_flight_ev.set()
                release_ev.wait(timeout=3.0)
            return orig_get(*a, **kw)

        monkeypatch.setattr(store, "get_cached_thumbnail_entry_with_status", _slow_first_get)
        mgr.request_visible([(fid3, up_st.st_mtime_ns, up_path)], require_spectral=False)
        assert in_flight_ev.wait(timeout=3.0)
        mgr.request_visible([(fid3, up_st.st_mtime_ns, up_path)], require_spectral=True)
        release_ev.set()
        _wait_qt(lambda: mgr.get_cached_spectral(fid3, up_st.st_mtime_ns) is not None)
    finally:
        mgr.shutdown()
        store.close()


# ---------------------------------------------------------------------------
# 4. Phase 4 polish regressions (cross-track state, 96k->48k fallback, A->B lock)
# ---------------------------------------------------------------------------


def test_audition_controller_cross_track_state_signals_and_short_sfx_dedup(
    tmp_path: Path,
) -> None:
    """Cross-track playing/finished signals emit per generation; same-track dedup holds."""
    _ensure_qapp()
    sr = 48000
    t_long = np.arange(sr // 2, dtype=np.float64) / sr
    tone_a = (0.3 * np.sin(2.0 * np.pi * 440.0 * t_long)).astype(np.float32)
    tone_b = (0.3 * np.sin(2.0 * np.pi * 880.0 * t_long)).astype(np.float32)
    track_101 = _write_pcm16_wav(tmp_path / "track_101.wav", tone_a, rate=sr)
    track_202 = _write_pcm16_wav(tmp_path / "track_202.wav", tone_b, rate=sr)
    short_101 = _write_pcm16_wav(
        tmp_path / "short_101.wav", np.full(int(sr * 0.012), 0.3, dtype=np.float32), rate=sr
    )
    short_202 = _write_pcm16_wav(
        tmp_path / "short_202.wav", np.full(int(sr * 0.012), 0.3, dtype=np.float32), rate=sr
    )

    ctrl = AuditionController(rate=sr)
    fake_sink = _FakeSink()
    ctrl._sink = fake_sink
    ctrl._player._sink = fake_sink
    events: list[tuple[int | None, str]] = []
    ctrl.stateChanged.connect(lambda st: events.append((ctrl.current_file_id, st)))
    try:
        # 1. Playing 101 -> direct switch to 202 must emit (202, "playing").
        ctrl.play_file(101, track_101, 0.0)
        _wait_qt(lambda: (101, "playing") in events)
        ctrl.play_file(202, track_202, 0.0)
        _wait_qt(lambda: (202, "playing") in events)
        assert events[:2] == [(101, "playing"), (202, "playing")]

        # 2. Same-track playing -> paused -> playing still emits normally.
        ctrl.toggle_pause_resume()
        assert events[-1] == (202, "paused")
        ctrl.toggle_pause_resume()
        assert events[-1] == (202, "playing")

        # 3. Same-generation duplicate ready/state emits stay strictly deduplicated.
        count_before = len(events)
        ctrl._on_ready(ctrl._active_gen, 0.0)
        ctrl._emit_state("playing")
        assert len(events) == count_before

        # 4. Finished 101 followed by <20ms 202 finishing before _on_ready emits finished.
        events.clear()
        ctrl.play_file(101, short_101, 0.0)
        _wait_qt(lambda: fake_sink.pull is not None and ctrl.state == "playing")
        for _ in range(5):
            if fake_sink.pull is not None:
                fake_sink.pull(2048)
        _wait_qt(lambda: (101, "finished") in events)
        assert events.count((101, "finished")) == 1

        ctrl.play_file(202, short_202, 0.0)
        _wait_qt(lambda: fake_sink.pull is not None and ctrl.state == "playing")
        for _ in range(5):
            if fake_sink.pull is not None:
                fake_sink.pull(2048)
        _wait_qt(lambda: (202, "finished") in events)
        assert events.count((202, "finished")) == 1
    finally:
        ctrl.close()


def test_sink_rate_fallback_96k_to_48k_hot_rebuilds_resampler_without_pitch_drift(
    tmp_path: Path, monkeypatch
) -> None:
    """96 kHz preferred device falling back to 48 kHz default keeps exact pitch & duration."""
    _ensure_qapp()
    src_sr = 48000
    dur_sec = 0.5
    n_src = int(src_sr * dur_sec)
    t = np.arange(n_src, dtype=np.float64) / src_sr
    sine_440 = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wav_path = _write_pcm16_wav(tmp_path / "sine_440_48k.wav", sine_440, rate=src_sr)

    dev_default = {
        "name": "Speakers (48k)",
        "hostapi": 0,
        "max_output_channels": 2,
        "default_samplerate": 48000.0,
    }
    dev_96k = {
        "name": "Focusrite (96k)",
        "hostapi": 0,
        "max_output_channels": 2,
        "default_samplerate": 96000.0,
    }
    created_streams: list[object] = []

    class _Fallback48kStream:
        def __init__(self, **kw) -> None:
            if kw.get("device") == 1:
                raise RuntimeError("Focusrite exclusive/disconnected")
            if int(round(float(kw["samplerate"]))) != 48000:
                raise RuntimeError("48kHz only on default WASAPI mix")
            self.samplerate = 48000.0
            self.channels = int(kw["channels"])
            self.callback = kw["callback"]
            self.active = False
            self.closed = False
            created_streams.append(self)

        def start(self) -> None:
            self.active = True

        def abort(self) -> None:
            self.active = False

        def close(self) -> None:
            self.active = False
            self.closed = True

    def _query_devices(device=None, kind=None):
        if kind == "output":
            return dev_default
        if device is None:
            return [dev_default, dev_96k]
        return [dev_default, dev_96k][int(device)]

    fake_sd = types.SimpleNamespace(
        OutputStream=_Fallback48kStream,
        query_hostapis=lambda: [{"name": "Windows WASAPI", "default_output_device": 0}],
        query_devices=_query_devices,
        default=types.SimpleNamespace(hostapi=0),
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

    ctrl = AuditionController(device_name="Focusrite (96k)")
    states: list[str] = []
    ctrl.stateChanged.connect(states.append)
    try:
        assert ctrl.output_rate_hz == 96000
        assert ctrl._player._target_rate == 96000
        assert ctrl.device_fallback is False

        ctrl.play_file(1, wav_path, 0.0)
        _wait_qt(lambda: "playing" in states and len(created_streams) == 1)

        assert ctrl.output_rate_hz == 48000
        assert ctrl._rate == 48000
        assert ctrl._player._target_rate == 48000
        assert ctrl.device_fallback is True

        # Pull entire clip through the 48 kHz stream callback until playback finishes.
        stream = created_streams[0]
        captured: list[np.ndarray] = []
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and ctrl.state != "finished":
            out = np.zeros((1024, 2), dtype=np.float32)
            stream.callback(out, 1024, None, None)
            captured.append(out.copy())
            _ensure_qapp().processEvents()
            time.sleep(0.002)
        _wait_qt(lambda: "finished" in states)

        merged = np.concatenate(captured, axis=0)
        nz = np.flatnonzero(np.max(np.abs(merged), axis=1) > 1e-4)
        assert len(nz) > 0
        active_sig = merged[nz[0] : nz[-1] + 1, 0]
        # Exact duration at 48 kHz (~24000 frames), never half-speed (~48000 frames).
        assert abs(active_sig.shape[0] - n_src) <= 64
        freqs = np.fft.rfftfreq(active_sig.shape[0], 1.0 / 48000.0)
        peak_hz = float(freqs[int(np.argmax(np.abs(np.fft.rfft(active_sig))))])
        assert abs(peak_hz - 440.0) < 4.0

        # Also verify non-48k source (44.1 kHz) rebuilds FractionalResampler(44100 -> 48000).
        sr_441 = 44100
        t441 = np.arange(int(sr_441 * dur_sec), dtype=np.float64) / sr_441
        sine_441 = (0.5 * np.sin(2.0 * np.pi * 440.0 * t441)).astype(np.float32)
        wav_441 = _write_pcm16_wav(tmp_path / "sine_440_44100.wav", sine_441, rate=sr_441)
        before_streams = len(created_streams)
        sink_441 = SoundDeviceSink(96000, device=1)
        player_441 = StreamingPlayer(sink_441, 96000)
        ready_441 = threading.Event()
        fin_441 = threading.Event()
        try:
            player_441.load_and_play(
                wav_441,
                0.0,
                on_ready=lambda _g, _s: ready_441.set(),
                on_finished=lambda _g: fin_441.set(),
            )
            assert ready_441.wait(timeout=3.0)
            assert player_441._target_rate == 48000
            stream_441 = created_streams[before_streams]
            cap_441: list[np.ndarray] = []
            dl_441 = time.monotonic() + 4.0
            while time.monotonic() < dl_441 and not fin_441.is_set():
                buf_441 = np.zeros((1024, 2), dtype=np.float32)
                stream_441.callback(buf_441, 1024, None, None)
                cap_441.append(buf_441.copy())
                time.sleep(0.002)
            assert fin_441.wait(timeout=2.0)
            merged_441 = np.concatenate(cap_441, axis=0)
            nz_441 = np.flatnonzero(np.max(np.abs(merged_441), axis=1) > 1e-4)
            sig_441 = merged_441[nz_441[0] : nz_441[-1] + 1, 0]
            assert abs(sig_441.shape[0] - n_src) <= 128
            f_441 = np.fft.rfftfreq(sig_441.shape[0], 1.0 / 48000.0)
            peak_441 = float(f_441[int(np.argmax(np.abs(np.fft.rfft(sig_441))))])
            assert abs(peak_441 - 440.0) < 4.0
        finally:
            player_441.close()

        # Non-seekable stream during 96k->48k rebuild reopens cleanly from frame 0.
        reopen_count = {"n": 0}
        real_open = open_audio_file

        class _NoSeekHandle:
            def __init__(self, inner) -> None:
                self._inner = inner
                self.samplerate = inner.samplerate
                self.frames = inner.frames
                self.channels = inner.channels

            def seek(self, _frame: int) -> int:
                raise OSError("seek unsupported")

            def read(self, frames: int = -1, dtype: str = "float32", always_2d: bool = True):
                return self._inner.read(frames=frames, dtype=dtype, always_2d=always_2d)

            def __enter__(self):
                self._inner.__enter__()
                return self

            def __exit__(self, *args):
                return self._inner.__exit__(*args)

        def _counting_open(p):
            reopen_count["n"] += 1
            return _NoSeekHandle(real_open(p))

        monkeypatch.setattr("audiosearch.audition.stream.open_audio_file", _counting_open)
        sink_reopen = SoundDeviceSink(96000, device=1)
        player_reopen = StreamingPlayer(sink_reopen, 96000)
        ready_ev = threading.Event()
        try:
            player_reopen.load_and_play(
                wav_path, 0.0, on_ready=lambda _g, _s: ready_ev.set()
            )
            assert ready_ev.wait(timeout=3.0)
            assert reopen_count["n"] == 2
            assert player_reopen._target_rate == 48000
        finally:
            player_reopen.close()
        monkeypatch.setattr("audiosearch.audition.stream.open_audio_file", real_open)

        # set_output_device() syncs _rate, player target rate & fallback if available() shifts.
        def _vanish_on_available(self_sink):
            self_sink.sample_rate_hz = 48000
            self_sink.fallback_used = True
            return True

        monkeypatch.setattr(SoundDeviceSink, "available", _vanish_on_available)
        matched, _name = ctrl.set_output_device("Focusrite (96k)")
        assert matched is False
        assert ctrl.output_rate_hz == 48000
        assert ctrl._rate == 48000
        assert ctrl._player._target_rate == 48000
        assert ctrl.device_fallback is True
    finally:
        ctrl.close()


def test_rapid_track_switch_wait_for_paths_releases_a_handle_without_stopping_b(
    tmp_path: Path, monkeypatch
) -> None:
    """Rapid A->B switch + wait_for_paths([A]) releases A's Windows lock without stopping B."""
    _ensure_qapp()
    sr = 48000
    wav_a = _write_pcm16_wav(
        tmp_path / "slow_a.wav", np.full(sr, 0.25, dtype=np.float32), rate=sr
    )
    wav_b = _write_pcm16_wav(
        tmp_path / "active_b.wav", np.full(sr, 0.5, dtype=np.float32), rate=sr
    )

    real_open = open_audio_file
    a_opened = threading.Event()
    a_exiting = threading.Event()
    allow_a_close = threading.Event()

    class _SlowCloseHandle:
        def __init__(self, inner) -> None:
            self._inner = inner
            self.samplerate = inner.samplerate
            self.frames = inner.frames
            self.channels = inner.channels

        def seek(self, frame: int) -> int:
            return self._inner.seek(frame)

        def read(self, frames: int = -1, dtype: str = "float32", always_2d: bool = True):
            return self._inner.read(frames=frames, dtype=dtype, always_2d=always_2d)

        def __enter__(self):
            self._inner.__enter__()
            a_opened.set()
            return self

        def __exit__(self, *args):
            a_exiting.set()
            allow_a_close.wait(timeout=3.0)
            return self._inner.__exit__(*args)

    def _wrapped_open(p):
        inner = real_open(p)
        if Path(p).name.casefold() == "slow_a.wav":
            return _SlowCloseHandle(inner)
        return inner

    monkeypatch.setattr("audiosearch.audition.stream.open_audio_file", _wrapped_open)
    ctrl = AuditionController(rate=sr)
    fake_sink = _FakeSink()
    ctrl._sink = fake_sink
    ctrl._player._sink = fake_sink
    states: list[tuple[int | None, str]] = []
    ctrl.stateChanged.connect(lambda st: states.append((ctrl.current_file_id, st)))
    try:
        ctrl.play_file(1, wav_a, 0.0)
        assert a_opened.wait(timeout=3.0)

        # Rapidly switch from A to B while A is still slow-closing its file handle.
        ctrl.play_file(2, wav_b, 0.0)
        assert a_exiting.wait(timeout=3.0)
        _wait_qt(lambda: (2, "playing") in states)

        # Release A's close slightly after wait_for_paths starts blocking.
        def _release_soon() -> None:
            time.sleep(0.08)
            allow_a_close.set()

        releaser = threading.Thread(target=_release_soon, daemon=True)
        releaser.start()
        # Use swapped-case path on Windows to exercise casefold() path matching.
        query_a = Path(str(wav_a).upper()) if os.name == "nt" else wav_a
        assert ctrl.wait_for_paths([query_a], timeout=3.0) is True
        releaser.join(timeout=1.0)

        # File B must still be playing uninterrupted and pulling non-zero audio.
        assert ctrl.current_file_id == 2
        assert ctrl.state == "playing"
        assert fake_sink.pull is not None
        blk = fake_sink.pull(512)
        assert float(np.max(np.abs(blk))) > 0.4

        # Real Windows lock verification: renaming A succeeds immediately with zero WinError 32.
        renamed_a = tmp_path / "slow_a_renamed.wav"
        os.rename(wav_a, renamed_a)
        assert renamed_a.exists()
        # NUL-byte path in wait_for_paths must not raise ValueError.
        assert ctrl.wait_for_paths(["invalid\x00path.wav"], timeout=0.2) is True
    finally:
        allow_a_close.set()
        ctrl.close()


def test_resume_rate_fallback_pause_while_loading_and_unplug_reopen(
    tmp_path: Path, monkeypatch
) -> None:
    """resume() handles 96k->48k fallback on both pause-while-loading and unplug reopen."""
    _ensure_qapp()
    src_sr = 48000
    dur_sec = 0.5
    n_src = int(src_sr * dur_sec)
    t = np.arange(n_src, dtype=np.float64) / src_sr
    sine_440 = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wav_path = _write_pcm16_wav(tmp_path / "resume_440.wav", sine_440, rate=src_sr)

    dev_default = {
        "name": "Speakers (48k)",
        "hostapi": 0,
        "max_output_channels": 2,
        "default_samplerate": 48000.0,
    }
    dev_96k = {
        "name": "Focusrite (96k)",
        "hostapi": 0,
        "max_output_channels": 2,
        "default_samplerate": 96000.0,
    }
    dev_state = {"dev1_online": False}
    streams: list[object] = []

    class _SwitchableStream:
        def __init__(self, **kw) -> None:
            dev = kw.get("device")
            sr_req = int(round(float(kw["samplerate"])))
            if dev == 1:
                if not dev_state["dev1_online"] or sr_req != 96000:
                    raise RuntimeError("Focusrite offline")
            elif sr_req != 48000:
                raise RuntimeError("default device only supports 48kHz")
            self.samplerate = float(sr_req)
            self.channels = int(kw["channels"])
            self.callback = kw["callback"]
            self.active = False
            streams.append(self)

        def start(self) -> None:
            self.active = True

        def abort(self) -> None:
            self.active = False

        def close(self) -> None:
            self.active = False

    def _query_devices(device=None, kind=None):
        if kind == "output":
            return dev_default
        if device is None:
            return [dev_default, dev_96k]
        return [dev_default, dev_96k][int(device)]

    fake_sd = types.SimpleNamespace(
        OutputStream=_SwitchableStream,
        query_hostapis=lambda: [{"name": "Windows WASAPI", "default_output_device": 0}],
        query_devices=_query_devices,
        default=types.SimpleNamespace(hostapi=0),
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

    # (a) Pause while loading -> first chunk buffered at 96k -> resume() falls back to 48k.
    real_open = open_audio_file
    entered = threading.Event()
    release = threading.Event()

    def _slow_first_open(p):
        if not entered.is_set():
            entered.set()
            release.wait(timeout=3.0)
        return real_open(p)

    monkeypatch.setattr("audiosearch.audition.stream.open_audio_file", _slow_first_open)
    ctrl_a = AuditionController(device_name="Focusrite (96k)")
    states_a: list[str] = []
    ctrl_a.stateChanged.connect(states_a.append)
    try:
        ctrl_a.play_file(1, wav_path, 0.0)
        assert entered.wait(timeout=2.0)
        ctrl_a.toggle_pause_resume()  # pause while loading
        release.set()
        _wait_qt(lambda: not ctrl_a._player._loading and ctrl_a._player.has_buffered_audio)
        assert len(streams) == 0

        ctrl_a.toggle_pause_resume()  # resume opens sink -> 96k->48k fallback & re-decode
        _wait_qt(lambda: "playing" in states_a and ctrl_a.state == "playing")
        assert ctrl_a.output_rate_hz == 48000
        assert ctrl_a._player._target_rate == 48000
        assert ctrl_a.device_fallback is True

        st_a = streams[-1]
        cap_a: list[np.ndarray] = []
        dl = time.monotonic() + 4.0
        while time.monotonic() < dl and ctrl_a.state != "finished":
            buf = np.zeros((1024, 2), dtype=np.float32)
            st_a.callback(buf, 1024, None, None)
            cap_a.append(buf.copy())
            _ensure_qapp().processEvents()
            time.sleep(0.002)
        _wait_qt(lambda: "finished" in states_a)
        merged_a = np.concatenate(cap_a, axis=0)
        nz_a = np.flatnonzero(np.max(np.abs(merged_a), axis=1) > 1e-4)
        sig_a = merged_a[nz_a[0] : nz_a[-1] + 1, 0]
        assert abs(sig_a.shape[0] - n_src) <= 96
        freqs_a = np.fft.rfftfreq(sig_a.shape[0], 1.0 / 48000.0)
        peak_a = float(freqs_a[int(np.argmax(np.abs(np.fft.rfft(sig_a))))])
        assert abs(peak_a - 440.0) < 4.0
    finally:
        release.set()
        ctrl_a.close()
        monkeypatch.setattr("audiosearch.audition.stream.open_audio_file", real_open)

    # (b) Playing at 96k -> pause mid-clip -> unplug 96k device -> resume() falls back to 48k.
    dev_state["dev1_online"] = True
    ctrl_b = AuditionController(device_name="Focusrite (96k)")
    states_b: list[str] = []
    ctrl_b.stateChanged.connect(states_b.append)
    try:
        ctrl_b.play_file(2, wav_path, 0.0)
        _wait_qt(lambda: "playing" in states_b)
        assert ctrl_b.output_rate_hz == 96000
        st_96 = streams[-1]
        # Advance ~0.2s (~19200 frames at 96 kHz), then pause.
        for _ in range(19):
            tmp_buf = np.zeros((1024, 2), dtype=np.float32)
            st_96.callback(tmp_buf, 1024, None, None)
            time.sleep(0.002)
        ctrl_b.toggle_pause_resume()
        assert ctrl_b.state == "paused"
        paused_pos = ctrl_b.position_seconds
        assert 0.12 <= paused_pos <= 0.30

        # Simulate 96 kHz external interface unplugged while paused.
        st_96.active = False
        dev_state["dev1_online"] = False
        states_b.clear()

        ctrl_b.toggle_pause_resume()
        _wait_qt(lambda: "playing" in states_b and ctrl_b.state == "playing")
        assert ctrl_b.output_rate_hz == 48000
        assert ctrl_b._player._target_rate == 48000
        assert ctrl_b.device_fallback is True

        st_48 = streams[-1]
        cap_b: list[np.ndarray] = []
        dl_b = time.monotonic() + 4.0
        while time.monotonic() < dl_b and ctrl_b.state != "finished":
            buf_b = np.zeros((1024, 2), dtype=np.float32)
            st_48.callback(buf_b, 1024, None, None)
            cap_b.append(buf_b.copy())
            _ensure_qapp().processEvents()
            time.sleep(0.002)
        _wait_qt(lambda: "finished" in states_b)
        merged_b = np.concatenate(cap_b, axis=0)
        nz_b = np.flatnonzero(np.max(np.abs(merged_b), axis=1) > 1e-4)
        sig_b = merged_b[nz_b[0] : nz_b[-1] + 1, 0]
        expected_rem = int(round((dur_sec - paused_pos) * 48000))
        assert abs(sig_b.shape[0] - expected_rem) <= 2048
        freqs_b = np.fft.rfftfreq(sig_b.shape[0], 1.0 / 48000.0)
        peak_b = float(freqs_b[int(np.argmax(np.abs(np.fft.rfft(sig_b))))])
        assert abs(peak_b - 440.0) < 6.0
    finally:
        ctrl_b.close()


def test_same_device_rate_switch_no_false_fallback_and_zero_early_callback_leak(
    tmp_path: Path, monkeypatch
) -> None:
    """Online idx==0 rate switch keeps device_fallback=False; early callbacks leak 0.0."""
    _ensure_qapp()
    src_sr = 48000
    dur_sec = 0.4
    n_src = int(src_sr * dur_sec)
    t = np.arange(n_src, dtype=np.float64) / src_sr
    sine_440 = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wav_path = _write_pcm16_wav(tmp_path / "same_dev_440.wav", sine_440, rate=src_sr)

    dev_default = {
        "name": "Speakers (48k)",
        "hostapi": 0,
        "max_output_channels": 2,
        "default_samplerate": 48000.0,
    }
    dev_named = {
        "name": "Focusrite (96k)",
        "hostapi": 0,
        "max_output_channels": 2,
        "default_samplerate": 96000.0,
    }

    # 1. Online named device (idx==0) adapts 96k -> 48k without triggering device_fallback.
    early_peaks: list[float] = []
    opened_streams: list[object] = []

    class _SameDev48kImmediateCbStream:
        def __init__(self, **kw) -> None:
            self.device = kw.get("device")
            self.samplerate = 48000.0
            self.channels = int(kw["channels"])
            self.callback = kw["callback"]
            self.active = False
            opened_streams.append(self)

        def start(self) -> None:
            self.active = True
            # Simulate PortAudio firing _stream_callback immediately inside stream.start()
            # before start() returns and before actual_rate rebuild completes.
            early_out = np.ones((1024, self.channels), dtype=np.float32)
            self.callback(early_out, 1024, None, None)
            early_peaks.append(float(np.max(np.abs(early_out))))

        def abort(self) -> None:
            self.active = False

        def close(self) -> None:
            self.active = False

    def _query_devices(device=None, kind=None):
        if kind == "output":
            return dev_default
        if device is None:
            return [dev_default, dev_named]
        return [dev_default, dev_named][int(device)]

    fake_sd = types.SimpleNamespace(
        OutputStream=_SameDev48kImmediateCbStream,
        query_hostapis=lambda: [{"name": "Windows WASAPI", "default_output_device": 0}],
        query_devices=_query_devices,
        default=types.SimpleNamespace(hostapi=0),
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

    ctrl = AuditionController(device_name="Focusrite (96k)")
    states: list[str] = []
    ctrl.stateChanged.connect(states.append)
    try:
        ctrl.play_file(1, wav_path, 0.0)
        _wait_qt(lambda: "playing" in states)

        # Online device switched rate on idx==0 -> fallback_used & device_fallback stay False.
        assert opened_streams[0].device == 1
        assert ctrl.output_rate_hz == 48000
        assert ctrl._rate == 48000
        assert ctrl._player._target_rate == 48000
        assert ctrl._sink.fallback_used is False
        assert ctrl.device_fallback is False
        # Zero wrong-rate audio leaked during cold-start stream.start() callback!
        assert early_peaks == [0.0]

        # 2. Also verify cold-start fallback (idx>0) leaks 0.0 even on callback right after open.
        post_open_peaks: list[float] = []
        fallback_streams: list[object] = []

        class _FallbackImmediateCbStream:
            def __init__(self, **kw) -> None:
                if kw.get("device") == 1 or int(round(float(kw["samplerate"]))) != 48000:
                    raise RuntimeError("fallback to 48k default")
                self.samplerate = 48000.0
                self.channels = int(kw["channels"])
                self.callback = kw["callback"]
                self.active = False
                fallback_streams.append(self)

            def start(self) -> None:
                self.active = True
                probe = np.ones((1024, self.channels), dtype=np.float32)
                self.callback(probe, 1024, None, None)
                post_open_peaks.append(float(np.max(np.abs(probe))))

            def abort(self) -> None:
                self.active = False

            def close(self) -> None:
                self.active = False

        fake_sd.OutputStream = _FallbackImmediateCbStream
        sink_fb = SoundDeviceSink(96000, device=1)
        orig_sink_start = sink_fb.start

        def _spy_start(pull, ch=2):
            ok = orig_sink_start(pull, ch)
            if ok and fallback_streams and len(post_open_peaks) == 1:
                # Fire callback immediately AFTER SoundDeviceSink.start() returns,
                # right before StreamingPlayer checks actual_rate != target_rate!
                probe2 = np.ones((1024, 2), dtype=np.float32)
                fallback_streams[0].callback(probe2, 1024, None, None)
                post_open_peaks.append(float(np.max(np.abs(probe2))))
            return ok

        monkeypatch.setattr(sink_fb, "start", _spy_start)
        player_fb = StreamingPlayer(sink_fb, 96000)
        ready_fb = threading.Event()
        fin_fb = threading.Event()
        try:
            player_fb.load_and_play(
                wav_path,
                0.0,
                on_ready=lambda _g, _s: ready_fb.set(),
                on_finished=lambda _g: fin_fb.set(),
            )
            assert ready_fb.wait(timeout=3.0)
            # Both inside stream.start() AND right after sink.start() leaked 0.0!
            assert post_open_peaks == [0.0, 0.0]
            assert player_fb._target_rate == 48000
            assert sink_fb.fallback_used is True

            # Full post-ready playback has clean 440 Hz pitch & exact 48 kHz length.
            cap_fb: list[np.ndarray] = []
            dl_fb = time.monotonic() + 4.0
            while time.monotonic() < dl_fb and not fin_fb.is_set():
                buf = np.zeros((1024, 2), dtype=np.float32)
                fallback_streams[0].callback(buf, 1024, None, None)
                cap_fb.append(buf.copy())
                time.sleep(0.002)
            assert fin_fb.wait(timeout=2.0)
            merged_fb = np.concatenate(cap_fb, axis=0)
            nz_fb = np.flatnonzero(np.max(np.abs(merged_fb), axis=1) > 1e-4)
            sig_fb = merged_fb[nz_fb[0] : nz_fb[-1] + 1, 0]
            assert abs(sig_fb.shape[0] - n_src) <= 96
            freqs_fb = np.fft.rfftfreq(sig_fb.shape[0], 1.0 / 48000.0)
            peak_fb = float(freqs_fb[int(np.argmax(np.abs(np.fft.rfft(sig_fb))))])
            assert abs(peak_fb - 440.0) < 5.0
        finally:
            player_fb.close()

        # 3. set_output_device() with online rate change (fallback_used=False) keeps matched=True.
        def _rate_only_available(self_sink):
            self_sink.sample_rate_hz = 48000
            self_sink.fallback_used = False
            return True

        monkeypatch.setattr(SoundDeviceSink, "available", _rate_only_available)
        matched, _name = ctrl.set_output_device("Focusrite (96k)")
        assert matched is True
        assert ctrl.output_rate_hz == 48000
        assert ctrl._player._target_rate == 48000
        assert ctrl.device_fallback is False
    finally:
        ctrl.close()
