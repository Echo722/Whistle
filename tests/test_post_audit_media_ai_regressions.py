"""Permanent behavioral regression tests for Track B post-audit fixes (#9-#16 + UI)."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import stat
import statistics
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import av
import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from audiosearch.agent.search_service import WhistleAgentService
from audiosearch.ai.indexer import (
    VIDEO_AUDIO_END_TOLERANCE_SEC,
    VectorIndexer,
    _load_video_probe_versions,
    _needs_video_audio_reindex,
)
from audiosearch.ai.query_rules import analyze_ai_query
from audiosearch.ai.vector_store import (
    CURRENT_VIDEO_AUDIO_DECODE_VERSION,
    LibraryVectorIndex,
    vector_dir_for_db,
)
from audiosearch.audioio.decode import open_audio_file
from audiosearch.audioio.video import open_video_audio, probe_video
from audiosearch.audition import stream as stream_mod
from audiosearch.audition.render import _fit_target_filename, _utf16_code_units, render_range
from audiosearch.audition.stream import StreamingPlayer
from audiosearch.browser.audition_controller import AuditionController
from audiosearch.browser.main_window import BrowserWindow, create_app
from audiosearch.browser.metadata_dialogs import WriteBackDialog
from audiosearch.browser.metadata_tools_dialogs import BatchRenameDialog
from audiosearch.browser.video_preview import VideoFrameWorker
from audiosearch.library import schema as schema_mod
from audiosearch.library.batch_rename import execute_batch_rename, undo_rename_batch
from audiosearch.library.scanner import LibraryScanner, _ParentScopedCaseIndex
from audiosearch.library.schema import (
    SCHEMA_USER_VERSION,
    VIDEO_CACHE_MIGRATION_KEY,
    VIDEO_PROBE_VERSION,
)
from audiosearch.library.store import LibraryStore
from audiosearch.retrieval.query.interpret import interpret

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _write_tone_wav(
    path: Path, *, frames: int = 8000, sr: int = 8000, freq: float = 440.0
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(frames, dtype=np.float64) / float(sr)
    pcm = (0.35 * np.sin(2.0 * np.pi * freq * t) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _make_video(
    path: Path,
    *,
    video_sec: float,
    audio_sec: float,
    audio_delay_sec: float = 0.0,
    video_start_sec: float = 0.0,
    codec: str = "mpeg4",
    fmt: str | None = None,
    fps: int = 15,
) -> Path:
    sr = 44100
    open_kwargs = {"format": fmt} if fmt else {}
    with av.open(str(path), mode="w", **open_kwargs) as dest:
        video = dest.add_stream(codec, rate=fps)
        video.width, video.height, video.pix_fmt = 64, 64, "yuv420p"
        audio = dest.add_stream("aac", rate=sr)
        audio.layout = "stereo"

        n_vframes = max(1, int(round(fps * video_sec)))
        v_offset = int(round(video_start_sec * fps))
        for idx in range(n_vframes):
            vf = av.VideoFrame.from_ndarray(
                np.zeros((64, 64, 3), dtype="uint8"), format="rgb24"
            )
            vf.pts = v_offset + idx
            vf.time_base = Fraction(1, fps)
            for packet in video.encode(vf):
                dest.mux(packet)
        for packet in video.encode():
            dest.mux(packet)

        total_samples = int(round(audio_sec * sr))
        a_offset = int(round((video_start_sec + audio_delay_sec) * sr))
        for start in range(0, total_samples, 1024):
            take = min(1024, total_samples - start)
            t = np.arange(start, start + take, dtype=np.float64) / float(sr)
            freq = np.where(t < (audio_sec * 0.5), 440.0, 1320.0)
            mono = 0.4 * np.sin(2.0 * np.pi * freq * t)
            af = av.AudioFrame.from_ndarray(
                np.stack([mono, mono]).astype("float32"),
                format="fltp",
                layout="stereo",
            )
            af.sample_rate = sr
            af.time_base = Fraction(1, sr)
            af.pts = a_offset + start
            for packet in audio.encode(af):
                dest.mux(packet)
        for packet in audio.encode():
            dest.mux(packet)
    return path


def _dominant_freq(mono: np.ndarray, sr: int) -> float:
    return float(np.argmax(np.abs(np.fft.rfft(mono))) * sr / len(mono))


def _pump_qt(cond, timeout: float = 4.0) -> None:
    app = QApplication.instance() or create_app([])
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if cond():
            return
        time.sleep(0.01)
    app.processEvents()
    assert cond(), "Timed out waiting for Qt condition"


class _FakeSink:
    def __init__(self) -> None:
        self.pull = None
        self.starts = 0
        self.stops = 0
        self.closed = False
        self.device_error: str | None = None
        self.sample_rate_hz = 48000

    def available(self) -> bool:
        return True

    def start(self, pull, _channel_count: int = 2) -> bool:
        self.starts += 1
        self.pull = pull
        return True

    def stop(self) -> None:
        self.stops += 1
        self.pull = None

    def close(self) -> None:
        self.closed = True
        self.pull = None


# ---------------------------------------------------------------------------
# P2 #9: No-space multi-char "别*" negation cues + Phase 3 boundary guards
# ---------------------------------------------------------------------------


def test_p2_9_no_space_bie_negation_and_compound_protections() -> None:
    q = analyze_ai_query("爆炸别带人声")
    assert q.positive_text_query == "爆炸"
    assert "explosion" in q.audio_prompt.casefold()
    assert "voice" not in q.audio_prompt.casefold()
    assert "vocal" not in q.audio_prompt.casefold()
    assert {"voice", "vocal"} <= set(q.hard_exclusions)

    for query, expected_excl in [
        ("爆炸别要人声", {"voice", "vocal"}),
        ("爆炸别有人声", {"voice", "vocal"}),
        ("爆炸别放金属", {"metal"}),
        ("爆炸别加人声", {"voice", "vocal"}),
        ("爆炸别用金属", {"metal"}),
        ("爆炸别太尖锐", {"sharp"}),
        ("爆炸别带刺耳的人声", {"voice", "vocal"}),
        ("别带人声的爆炸", {"voice", "vocal"}),
        ("别太尖锐的爆炸", {"sharp"}),
    ]:
        plan = analyze_ai_query(query)
        assert plan.positive_text_query == "爆炸", query
        assert "explosion" in plan.audio_prompt.casefold(), query
        assert expected_excl <= set(plan.hard_exclusions), (query, plan.hard_exclusions)

    # Known terms ending with compound-prefix chars (e.g. 级/送) still allow "别带".
    for query, expected_pos, expected_prompt_tok in [
        ("升级别带人声", "升级", "level up"),
        ("传送别带人声", "传送", "teleport"),
    ]:
        plan = analyze_ai_query(query)
        assert plan.positive_text_query == expected_pos, query
        assert expected_prompt_tok in plan.audio_prompt.casefold(), query
        assert "voice" not in plan.audio_prompt.casefold(), query
        assert "vocal" not in plan.audio_prompt.casefold(), query
        assert {"voice", "vocal"} <= set(plan.hard_exclusions), query

    # All Phase 3 benign-compound protections MUST remain intact.
    for benign in (
        "特别响的爆炸",
        "特别带感",
        "爆炸特别带感",
        "特别有力",
        "识别语音",
        "区别",
        "告别",
        "类别",
        "级别",
        "木头 分别 爆炸",
        "别人的声音",
        "别致",
    ):
        assert analyze_ai_query(benign).hard_exclusions == (), benign

    p_exp_feel = analyze_ai_query("爆炸特别带感")
    assert "explosion" in p_exp_feel.audio_prompt.casefold()
    assert "特别带感" in p_exp_feel.positive_text_query

    p_loud = analyze_ai_query("特别响的爆炸")
    assert "explosion" in p_loud.audio_prompt.casefold()
    assert "特别响" in p_loud.positive_text_query

    p_harsh = analyze_ai_query("爆炸 不要刺耳的金属声")
    assert p_harsh.positive_text_query == "爆炸"
    assert "metal" in p_harsh.hard_exclusions
    assert "刺耳" not in p_harsh.hard_exclusions


# ---------------------------------------------------------------------------
# P2 #10: Compound weather/SFX prompts without regressing single-char guards
# ---------------------------------------------------------------------------


def test_p2_10_compound_weather_and_sfx_prompts_without_adhesion_regression() -> None:
    q_tr = analyze_ai_query("雷雨")
    prompt = q_tr.audio_prompt.casefold()
    assert "thunder" in prompt and "rain" in prompt
    assert q_tr.translation_coverage == 1.0

    for query, required in [
        ("风雨", ("wind", "rain")),
        ("暴风雨", ("storm", "wind", "rain")),
        ("雷电", ("thunder", "lightning")),
        ("风雪", ("wind", "snow")),
        ("冰雹", ("hail", "ice")),
        ("木门", ("wooden", "door")),
        ("铁门", ("metal", "door")),
    ]:
        p = analyze_ai_query(query).audio_prompt.casefold()
        for tok in required:
            assert tok in p, (query, p)

    q_combo = analyze_ai_query("雷雨别带人声")
    assert "thunder" in q_combo.audio_prompt.casefold()
    assert "rain" in q_combo.audio_prompt.casefold()
    assert {"voice", "vocal"} <= set(q_combo.hard_exclusions)

    # Anti-adhesion single-char guards stay intact.
    assert "wind" not in " ".join(interpret("麦克风").audio_descriptions)
    assert "麦克风" in interpret("麦克风").omitted_spans
    assert "gong" not in " ".join(interpret("闹钟").audio_descriptions)
    assert "fire" not in " ".join(interpret("火箭").audio_descriptions)
    assert "arrow" not in " ".join(interpret("火箭").audio_descriptions)
    assert "带" not in interpret("磁带").dropped_fillers
    assert "十八位" in interpret("十八位 爆炸").omitted_spans
    assert interpret("甲冰风乙").omitted_spans == ("甲冰风乙",)


# ---------------------------------------------------------------------------
# P2 #11 & #12: Shared container origin, delayed audio & audio-tail probe
# ---------------------------------------------------------------------------


def test_p2_11_delayed_audio_container_origin_render_read_and_preview_sync(
    tmp_path: Path,
) -> None:
    delayed = _make_video(
        tmp_path / "delayed.mp4",
        video_sec=3.0,
        audio_sec=2.0,
        audio_delay_sec=1.0,
    )

    # Container [1.25, 1.50) lies inside the first 1s of delayed audio -> 440 Hz.
    out_early = render_range(
        delayed, start_seconds=1.25, end_seconds=1.50, out_dir=tmp_path / "r1"
    )
    y1, sr1 = sf.read(out_early, always_2d=True)
    assert abs(_dominant_freq(y1[:, 0], sr1) - 440.0) < 10.0

    # Container [2.25, 2.50) lies inside the second 1s of delayed audio -> 1320 Hz.
    out_late = render_range(
        delayed, start_seconds=2.25, end_seconds=2.50, out_dir=tmp_path / "r2"
    )
    y2, sr2 = sf.read(out_late, always_2d=True)
    assert abs(_dominant_freq(y2[:, 0], sr2) - 1320.0) < 10.0

    # Container [0.0, 0.50) precedes delayed audio -> preserved leading silence.
    out_sil = render_range(
        delayed, start_seconds=0.0, end_seconds=0.50, out_dir=tmp_path / "r3"
    )
    y0, _sr0 = sf.read(out_sil, always_2d=True)
    assert float(np.max(np.abs(y0))) < 1e-4

    # Sequential full read from t=0 preserves leading silence and tone alignment.
    with open_video_audio(delayed) as reader:
        full = reader.read(-1, always_2d=True)
        sr = reader.samplerate
        assert float(np.max(np.abs(full[: int(0.8 * sr), 0]))) < 1e-4
        assert abs(_dominant_freq(full[int(1.2 * sr) : int(1.6 * sr), 0], sr) - 440.0) < 15.0
        assert abs(_dominant_freq(full[int(2.2 * sr) : int(2.6 * sr), 0], sr) - 1320.0) < 15.0

        # Seeking inside the silent lead-in preserves silence before audio onset.
        reader.seek(int(0.25 * sr))
        span = reader.read(int(1.25 * sr), always_2d=True)
        assert float(np.max(np.abs(span[: int(0.55 * sr), 0]))) < 1e-4
        assert abs(_dominant_freq(span[int(0.9 * sr) : int(1.2 * sr), 0], sr) - 440.0) < 15.0

    # Broadcast TS where both video and audio share a 10.0s offset still normalizes to 0s.
    ts_path = _make_video(
        tmp_path / "offset_10s.ts",
        video_sec=2.0,
        audio_sec=2.0,
        video_start_sec=10.0,
        codec="mpeg2video",
        fmt="mpegts",
        fps=25,
    )
    with open_video_audio(ts_path) as ts_reader:
        assert ts_reader._start_sec >= 9.5
        ts_reader.seek(int(1.25 * ts_reader.samplerate))
        seg = ts_reader.read(8192, always_2d=True)
        assert abs(_dominant_freq(seg[:, 0], ts_reader.samplerate) - 1320.0) < 80.0

    # Video preview worker shares the same container origin on delayed-audio MP4.
    worker = VideoFrameWorker()
    pts_seen: list[float] = []
    worker.frameReady.connect(lambda _g, pts, _img: pts_seen.append(pts))
    try:
        gen = worker.load_video(delayed)
        _pump_qt(lambda: len(pts_seen) >= 1)
        assert pts_seen[0] < 0.2
        worker.request_time(gen, 1.25)
        _pump_qt(lambda: len(pts_seen) >= 2)
        assert 1.0 <= pts_seen[-1] <= 1.5
    finally:
        worker.shutdown()


def test_p2_12_probe_video_counts_longer_audio_tail_and_delayed_end(
    tmp_path: Path,
) -> None:
    audio_tail = _make_video(
        tmp_path / "audio_tail.mp4",
        video_sec=1.0,
        audio_sec=2.0,
        audio_delay_sec=0.0,
    )
    assert probe_video(audio_tail).duration_sec == pytest.approx(2.0, abs=0.06)

    delayed_tail = _make_video(
        tmp_path / "delayed_tail.mp4",
        video_sec=1.0,
        audio_sec=2.0,
        audio_delay_sec=1.0,
    )
    assert probe_video(delayed_tail).duration_sec == pytest.approx(3.0, abs=0.06)

    short_aud = _make_video(
        tmp_path / "short_aud.mp4",
        video_sec=2.0,
        audio_sec=0.25,
        audio_delay_sec=0.0,
    )
    assert probe_video(short_aud).duration_sec == pytest.approx(2.0, abs=0.06)
    with open_video_audio(short_aud) as reader:
        dur = reader.frames / float(reader.samplerate)
        assert 0.15 <= dur <= 0.50


# ---------------------------------------------------------------------------
# P2 #13: Long filename baked render uses short temp file & suffix budget
# ---------------------------------------------------------------------------


def test_p2_13_render_range_long_filename_short_temp_and_suffix_budget(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "render"
    src_205 = _write_tone_wav(tmp_path / ("a" * 205 + ".wav"))
    out_205 = render_range(src_205, out_dir=out_dir, pitch_semitones=2.0)
    assert out_205.is_file()
    assert len(out_205.name) <= 240

    # Even near-255 stems with pitch + preserve_pitch + fade stay bounded and distinct.
    src_240_a = _write_tone_wav(tmp_path / ("b" * 238 + "_1.wav"))
    src_240_b = _write_tone_wav(tmp_path / ("b" * 238 + "_2.wav"))
    out_a = render_range(
        src_240_a,
        out_dir=out_dir,
        fade_ms=10.0,
        pitch_semitones=2.0,
        rate=1.25,
        preserve_pitch=True,
    )
    out_b = render_range(
        src_240_b,
        out_dir=out_dir,
        fade_ms=10.0,
        pitch_semitones=2.0,
        rate=1.25,
        preserve_pitch=True,
    )
    assert out_a.is_file() and out_b.is_file()
    assert out_a != out_b
    assert len(out_a.name) <= 240 and len(out_b.name) <= 240
    assert out_a.name.endswith("_10ms_fade.wav")
    assert "_pp" in out_a.stem


# ---------------------------------------------------------------------------
# P2 #14: Vector index cache refreshes when legacy writer omits mutation_rev
# ---------------------------------------------------------------------------


def _legacy_append_audio_and_text(
    vec_dir: Path, *, fid: int, dim: int, vec: np.ndarray
) -> None:
    """Simulate a 092a95a writer: appends binary + SQLite rows without mutation_rev."""
    normed = np.ascontiguousarray(vec.reshape(1, dim), dtype=np.float16).tobytes()
    conn = sqlite3.connect(str(vec_dir / "index.sqlite3"))
    try:
        t_idx = int(
            conn.execute("SELECT COALESCE(MAX(row_idx) + 1, 0) FROM text_rows").fetchone()[0]
        )
        a_idx = int(
            conn.execute("SELECT COALESCE(MAX(row_idx) + 1, 0) FROM audio_rows").fetchone()[0]
        )
        with (vec_dir / "text.f16").open("ab") as fh:
            fh.write(normed)
        with (vec_dir / "audio.f16").open("ab") as fh:
            fh.write(normed)
        with conn:
            conn.execute(
                "INSERT INTO text_rows(row_idx, file_id, mtime_ns, input_hash, active) "
                "VALUES (?, ?, 100, ?, 1)",
                (t_idx, fid, f"h{fid}"),
            )
            conn.execute(
                "INSERT INTO audio_rows(row_idx, file_id, mtime_ns, start_sec, end_sec, active) "
                "VALUES (?, ?, 100, 0.0, 1.0, 1)",
                (a_idx, fid),
            )
            conn.execute("DELETE FROM index_meta WHERE key = 'coverage_cache'")
    finally:
        conn.close()


def test_p2_14_vector_store_cache_refreshes_for_legacy_writer_same_and_cross_thread(
    tmp_path: Path,
) -> None:
    vec_dir = tmp_path / "vectors"
    vec = np.zeros(512, dtype=np.float32)
    vec[0] = 1.0

    reader = LibraryVectorIndex(vec_dir, profile="small")
    try:
        _legacy_append_audio_and_text(vec_dir, fid=1, dim=512, vec=vec)
        assert reader.coverage(3).audio_files == 1
        assert reader.coverage(3).text_files == 1
        assert [fid for fid, _ in reader.search_text(vec, min_score=0.1)] == [1]
        assert [h.file_id for h in reader.search_audio(vec, min_score=0.1)] == [1]

        # Legacy append #2 without bumping mutation_rev -> same-thread reader must refresh.
        _legacy_append_audio_and_text(vec_dir, fid=2, dim=512, vec=vec)
        cov2 = reader.coverage(3)
        assert (cov2.text_files, cov2.audio_files) == (2, 2)
        assert {fid for fid, _ in reader.search_text(vec, min_score=0.1)} == {1, 2}
        assert {h.file_id for h in reader.search_audio(vec, min_score=0.1)} == {1, 2}

        # Legacy append #3 -> brand-new thread (fresh conn with data_version=1) must ALSO refresh.
        _legacy_append_audio_and_text(vec_dir, fid=3, dim=512, vec=vec)
        seen: dict[str, object] = {}

        def _other_thread() -> None:
            try:
                c = reader.coverage(3)
                seen["cov"] = (c.text_files, c.audio_files)
                seen["text"] = {fid for fid, _ in reader.search_text(vec, min_score=0.1)}
                seen["audio"] = {h.file_id for h in reader.search_audio(vec, min_score=0.1)}
            finally:
                reader.close_current_thread()

        th = threading.Thread(target=_other_thread)
        th.start()
        th.join(timeout=5.0)
        assert seen == {"cov": (3, 3), "text": {1, 2, 3}, "audio": {1, 2, 3}}
    finally:
        reader.close()


# ---------------------------------------------------------------------------
# P2 #15: Non-blocking stop(), lock-free sink.start, and wait_for_paths
# ---------------------------------------------------------------------------


def test_p2_15_streaming_player_nonblocking_stop_sink_lock_and_wait_for_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slow_wav = _write_tone_wav(tmp_path / "slow.wav")
    other_wav = _write_tone_wav(tmp_path / "other.wav", freq=880.0)

    # (a) stop() returns immediately while open_audio_file() is blocked; stale callbacks muted.
    opened = threading.Event()
    release = threading.Event()
    callbacks: list[str] = []

    def _slow_open(source: Path):
        if Path(source).name == "slow.wav":
            opened.set()
            release.wait(5.0)
        return open_audio_file(source)

    monkeypatch.setattr(stream_mod, "open_audio_file", _slow_open)
    sink = _FakeSink()
    player = StreamingPlayer(sink, 8000)
    try:
        player.load_and_play(
            slow_wav,
            on_ready=lambda _g, _s: callbacks.append("ready"),
            on_error=lambda _g, msg: callbacks.append(f"error:{msg}"),
            on_finished=lambda _g: callbacks.append("finished"),
        )
        assert opened.wait(timeout=2.0)

        t0 = time.perf_counter()
        player.stop()
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.25

        # Explicit wait_for_paths STILL synchronously waits for the blocked worker to exit.
        def _release_soon() -> None:
            time.sleep(0.06)
            release.set()

        rel_th = threading.Thread(target=_release_soon, daemon=True)
        rel_th.start()
        assert player.wait_for_paths([slow_wav], timeout=3.0) is True
        rel_th.join(timeout=1.0)
        assert callbacks == []

        renamed = tmp_path / "slow_renamed.wav"
        os.rename(slow_wav, renamed)
        assert renamed.is_file()
    finally:
        release.set()
        player.close()

    # (b) Slow sink.start() does NOT block stop()/pause()/load_and_play(), and Race 1A
    # (stale start returning True after row switch) never kills gen2's active sink.
    monkeypatch.setattr(stream_mod, "open_audio_file", open_audio_file)
    short_b = _write_tone_wav(tmp_path / "short_b.wav", frames=1600, sr=8000, freq=880.0)
    sink_entered = threading.Event()
    sink_release = threading.Event()
    block_first = {"armed": True}

    class _SlowFirstStartSink:
        def __init__(self) -> None:
            self.pull = None
            self.device_error = None
            self.sample_rate_hz = 8000
            self.active_stream = True

        def start(self, pull, _channels: int = 2) -> bool:
            if block_first["armed"]:
                block_first["armed"] = False
                sink_entered.set()
                sink_release.wait(5.0)
                self.pull = pull
                return True
            self.pull = pull
            return True

        def stop(self) -> None:
            self.pull = None

        def close(self) -> None:
            self.pull = None

    slow_sink = _SlowFirstStartSink()
    player2 = StreamingPlayer(slow_sink, 8000)
    ready_gens: list[int] = []
    finished_gens: list[int] = []
    ready_ev = threading.Event()
    fin_ev = threading.Event()
    try:
        player2.load_and_play(other_wav)
        assert sink_entered.wait(timeout=2.0)

        # UI stop() and load_and_play() both return immediately while gen1 is in sink.start().
        t0 = time.perf_counter()
        player2.stop()
        assert (time.perf_counter() - t0) < 0.25

        t1 = time.perf_counter()
        gen2 = player2.load_and_play(
            short_b,
            on_ready=lambda g, _s: (ready_gens.append(g), ready_ev.set()),
            on_finished=lambda g: (finished_gens.append(g), fin_ev.set()),
        )
        assert (time.perf_counter() - t1) < 0.25

        # Let gen2 decode and queue on _sink_start_lock, then release gen1's stale start().
        time.sleep(0.05)
        sink_release.set()

        assert ready_ev.wait(timeout=2.0)
        assert ready_gens == [gen2]
        assert player2.state == "playing"
        assert slow_sink.pull is not None
        pulled = []
        for _ in range(16):
            pull_fn = slow_sink.pull
            if pull_fn is None or fin_ev.is_set():
                break
            blk = pull_fn(512)
            if blk.shape[0] > 0:
                pulled.append(blk)
            time.sleep(0.01)
        assert fin_ev.wait(timeout=2.0)
        assert finished_gens == [gen2]
        merged = np.concatenate(pulled, axis=0)
        assert float(np.max(np.abs(merged))) > 0.2

        # (c) Race 1B: gen1 preempted right after first chunk enqueue BEFORE _sink_start_lock;
        # gen2 enters playing on persistent sink, then gen1 resumes and MUST NOT overwrite pull2.
        preempt_hit = threading.Event()
        preempt_release = threading.Event()
        orig_enqueue = player2._enqueue_chunk
        first_gen1 = {"gen": -1, "armed": False}

        def _hooked_enqueue(g, stop_ev, samples, start_sec, step):
            ok = orig_enqueue(g, stop_ev, samples, start_sec, step)
            if first_gen1["armed"] and g == first_gen1["gen"]:
                first_gen1["armed"] = False
                preempt_hit.set()
                preempt_release.wait(timeout=5.0)
            return ok

        monkeypatch.setattr(player2, "_enqueue_chunk", _hooked_enqueue)
        start_log: list[int] = []
        persistent_sink = _SlowFirstStartSink()
        orig_start = persistent_sink.start

        def _tracked_start(pull, ch: int = 2) -> bool:
            start_log.append(1)
            return orig_start(pull, ch)

        persistent_sink.start = _tracked_start  # type: ignore[method-assign]
        player2._sink = persistent_sink

        first_gen1["gen"] = player2.generation + 1
        first_gen1["armed"] = True
        g_stale = player2.load_and_play(other_wav)
        assert g_stale == first_gen1["gen"]
        assert preempt_hit.wait(timeout=2.0)

        ready_b = threading.Event()
        g_new = player2.load_and_play(
            other_wav, on_ready=lambda _g, _s: ready_b.set()
        )
        assert g_new > g_stale
        assert ready_b.wait(timeout=2.0)
        starts_after_new = len(start_log)
        assert player2.state == "playing"

        # Release preempted stale gen1; it must exit without touching persistent_sink.pull.
        preempt_release.set()
        time.sleep(0.08)
        assert len(start_log) == starts_after_new
        assert player2.state == "playing"
        assert persistent_sink.pull is not None
        live_blk = persistent_sink.pull(512)
        assert float(np.max(np.abs(live_blk))) > 0.2
    finally:
        sink_release.set()
        preempt_release.set()
        player2.close()


# ---------------------------------------------------------------------------
# P2 #16: prepare_audition keeps original input_index across exclusions
# ---------------------------------------------------------------------------


def test_p2_16_prepare_audition_preserves_original_input_indices_after_filtering(
    tmp_path: Path,
) -> None:
    root_dir = tmp_path / "lib"
    skip_wav = _write_tone_wav(root_dir / "skip.wav")
    excl_id_wav = _write_tone_wav(root_dir / "excl_id.wav")
    good_wav = _write_tone_wav(tmp_path / "available.wav")
    bad_wav = tmp_path / "offline.wav"

    store = LibraryStore(tmp_path / "lib.sqlite3")
    root = store.add_root(root_dir)
    LibraryScanner(store.db_path).scan_root(root.id)
    by_name = {r.filename: r for r in store.query_page(offset=0, limit=10)}
    skip_rec = by_name[skip_wav.name]
    excl_rec = by_name[excl_id_wav.name]

    service = WhistleAgentService(store.db_path, store=store)
    try:
        # Caller's original dicts must not be mutated.
        item0 = {"file_id": skip_rec.id}
        item1 = {"path": str(bad_wav)}
        item2 = {"path": str(good_wav)}
        res = service.prepare_audition(
            {
                "exclude_roots": [skip_rec.root_id],
                "items": [item0, item1, item2],
            }
        )
        strip = res["strips"][0]
        assert len(strip["errors"]) == 1
        assert strip["errors"][0]["path"] == str(bad_wav)
        assert strip["errors"][0]["input_index"] == 1
        assert strip["errors"][0]["index"] == 1
        assert len(strip["slots"]) == 1
        assert strip["slots"][0]["slot_number"] == 1
        assert strip["slots"][0]["input_index"] == 2
        assert "input_index" not in item0 and "input_index" not in item1
        assert "input_index" not in item2

        # exclude_ids + mixed integer/dict items also retain exact original indices.
        res2 = service.prepare_audition(
            {
                "exclude_ids": [excl_rec.id],
                "items": [excl_rec.id, {"path": str(good_wav)}, {"path": str(bad_wav)}],
            }
        )
        strip2 = res2["strips"][0]
        assert strip2["slots"][0]["slot_number"] == 1
        assert strip2["slots"][0]["input_index"] == 1
        assert strip2["errors"][0]["input_index"] == 2
    finally:
        service.close()
        store.close()


# ---------------------------------------------------------------------------
# Bonus UI check: Pressing Play / Space during initial load pauses, not reloads
# ---------------------------------------------------------------------------


def test_bonus_ui_loading_phase_pause_via_play_button_and_space_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_app([])
    sfx_dir = tmp_path / "sfx"
    wav = _write_tone_wav(sfx_dir / "slow_load.wav", frames=48000, sr=48000)
    db_path = tmp_path / "ui.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    open_entered = threading.Event()
    open_release = threading.Event()
    open_calls = {"n": 0}

    def _blocking_open(source: Path):
        if Path(source).name == wav.name:
            open_calls["n"] += 1
            open_entered.set()
            open_release.wait(timeout=5.0)
        return open_audio_file(source)

    monkeypatch.setattr(stream_mod, "open_audio_file", _blocking_open)

    ctrl = AuditionController(rate=48000)
    fake_sink = _FakeSink()
    ctrl._sink = fake_sink
    ctrl._player._sink = fake_sink

    spot_stub = SimpleNamespace(
        status=lambda: SimpleNamespace(
            connected=False,
            track_name="",
            project_name="",
            cursor_sec=0.0,
            copy_imported_media=None,
            project_miscopts=None,
        )
    )
    win = BrowserWindow(
        db_path, audition=ctrl, spot_client=spot_stub, enable_agent_ipc=False
    )
    try:
        _pump_qt(lambda: win.table_model.rowCount() == 1)
        win.table_view.setCurrentIndex(win.table_model.index(0, 0))
        rec0 = win.table_model.record_at(0)
        assert rec0 is not None
        win._prepare_file_selection(rec0)

        # 1. Real Play button: click 1 loads, click 2 while loading pauses WITHOUT reload.
        win.play_btn.click()
        assert open_entered.wait(timeout=2.0)
        gen1 = ctrl._player.generation
        assert open_calls["n"] == 1
        assert ctrl.is_loading is True

        win.play_btn.click()
        assert open_calls["n"] == 1
        assert ctrl._player.generation == gen1
        assert ctrl.is_loading is False
        assert ctrl.is_paused_while_loading is True
        assert ctrl.can_resume_buffered is True

        open_release.set()
        _pump_qt(lambda: not ctrl._player._loading and ctrl._player.has_buffered_audio)
        assert ctrl.state == "paused"
        assert fake_sink.starts == 0

        # Click 3 resumes buffered audio on the exact same generation without reopening file.
        win.play_btn.click()
        assert ctrl.state == "playing"
        assert fake_sink.starts == 1
        assert open_calls["n"] == 1
        assert ctrl._player.generation == gen1

        # 2. Real Space key: Space 1 loads, Space 2 pauses, Space 3 unpauses while still loading.
        ctrl.stop()
        assert ctrl._player.wait_for_workers(timeout=2.0) is True
        open_calls["n"] = 0
        fake_sink.starts = 0
        open_entered.clear()
        open_release.clear()

        space_ev = QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier
        )
        win.table_view.setFocus()
        assert win._handle_key_press(space_ev, win.table_view) is True
        assert open_entered.wait(timeout=2.0)
        gen2 = ctrl._player.generation
        assert open_calls["n"] == 1
        assert ctrl.is_loading is True

        assert win._handle_key_press(space_ev, win.table_view) is True
        assert open_calls["n"] == 1
        assert ctrl._player.generation == gen2
        assert ctrl.is_paused_while_loading is True

        # Pressing Space a third time before load finishes unpauses the same load.
        assert win._handle_key_press(space_ev, win.table_view) is True
        assert open_calls["n"] == 1
        assert ctrl._player.generation == gen2
        assert ctrl.is_loading is True

        open_release.set()
        _pump_qt(lambda: ctrl.state == "playing" and fake_sink.starts == 1)
        assert open_calls["n"] == 1
        assert ctrl._player.generation == gen2
    finally:
        open_release.set()
        win.close()


# ---------------------------------------------------------------------------
# Follow-up P2 #6: Empty-ID prepare waits for all active workers + timeout + dialog IDs
# ---------------------------------------------------------------------------


def test_followup_p2_6_wait_for_all_workers_timeout_and_empty_prepare_releases_handle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    root = tmp_path / "sfx"
    wav = _write_tone_wav(root / "one.wav")
    store = LibraryStore(tmp_path / "p2_6.sqlite3")
    rid = store.add_root(root).id
    LibraryScanner(store.db_path).scan_root(rid)
    fid = store.query_page(offset=0, limit=10)[0].id

    renamed_res = execute_batch_rename(store, [fid], "renamed_{OrigName}")
    assert renamed_res.status == "committed"
    cur_path = store.get_file(fid).full_path
    assert cur_path.is_file()

    opened = threading.Event()
    release = threading.Event()

    @contextmanager
    def _held_open(file_path: Path):
        with Path(file_path).open("rb"), sf.SoundFile(str(file_path)) as audio:
            opened.set()
            release.wait(5.0)
            yield audio

    monkeypatch.setattr(stream_mod, "open_audio_file", _held_open)
    player = StreamingPlayer(_FakeSink(), 8000)
    status_msgs: list[str] = []
    fake_ui = SimpleNamespace(
        audition=player,
        _current_file=None,
        store=store,
        _stop_silent_video=lambda **kw: None,
        inspector=SimpleNamespace(release_media_handles=lambda: None),
        _peak_worker=SimpleNamespace(cancel_and_wait=lambda fids: None),
        thumbnail_manager=SimpleNamespace(wait_for_files=lambda fids: None),
        statusBar=lambda: SimpleNamespace(showMessage=lambda msg, _ms=0: status_msgs.append(msg)),
    )
    timer = threading.Timer(0.25, release.set)
    try:
        player.load_and_play(cur_path)
        assert opened.wait(timeout=2.0)

        # (a) stop() stays non-blocking while wait_for_all_workers / wait_for_paths(None)
        # return False promptly on timeout without hanging.
        t0 = time.perf_counter()
        player.stop()
        assert (time.perf_counter() - t0) < 0.25

        t1 = time.perf_counter()
        assert player.wait_for_all_workers(timeout=0.04) is False
        assert (time.perf_counter() - t1) < 0.5

        t2 = time.perf_counter()
        assert player.wait_for_paths(None, timeout=0.04) is False
        assert (time.perf_counter() - t2) < 0.5

        # (b) Timeout in _prepare_files_for_disk_write logs a warning & updates status cleanly.
        with caplog.at_level(logging.WARNING, logger="audiosearch.browser.main_window"):
            BrowserWindow._prepare_files_for_disk_write(fake_ui, [], wait_timeout=0.04)
        assert any("Timed out waiting" in rec.message for rec in caplog.records)
        assert any("超时" in msg for msg in status_msgs)

        # (c) Empty file_ids [] waits for active/stopping reader so undo rename succeeds.
        timer.start()
        BrowserWindow._prepare_files_for_disk_write(fake_ui, [], wait_timeout=3.0)
        assert undo_rename_batch(store, renamed_res.batch_id).status == "reverted"
        assert wav.is_file()

        # (d) Unresolvable ID falls back to wait_for_all_workers on AuditionController too.
        create_app([])
        ctrl = AuditionController(rate=8000)
        fake_sink = _FakeSink()
        ctrl._sink = fake_sink
        ctrl._player._sink = fake_sink
        opened.clear()
        release.clear()
        timer2 = threading.Timer(0.2, release.set)
        try:
            ctrl.play_file(fid, wav)
            assert opened.wait(timeout=2.0)
            assert ctrl.wait_for_all_workers(timeout=0.04) is False
            assert ctrl.wait_for_paths(None, timeout=0.04) is False
            fake_ctrl_ui = SimpleNamespace(
                audition=ctrl,
                _current_file=None,
                store=store,
                _stop_silent_video=lambda **kw: None,
                inspector=SimpleNamespace(release_media_handles=lambda: None),
                _peak_worker=SimpleNamespace(cancel_and_wait=lambda fids: None),
                thumbnail_manager=SimpleNamespace(wait_for_files=lambda fids: None),
            )
            timer2.start()
            BrowserWindow._prepare_files_for_disk_write(fake_ctrl_ui, [999999], wait_timeout=3.0)
            assert ctrl.wait_for_all_workers(timeout=0.05) is True
            os.rename(wav, root / "after_ctrl_wait.wav")
            assert (root / "after_ctrl_wait.wav").is_file()
        finally:
            timer2.cancel()
            release.set()
            ctrl.close()
    finally:
        timer.cancel()
        release.set()
        player.close()
        store.close()


def test_followup_p2_6_undo_dialogs_resolve_batch_file_ids_and_fallback(
    tmp_path: Path,
) -> None:
    create_app([])
    root = tmp_path / "sfx_dialogs"
    wav1 = _write_tone_wav(root / "alpha.wav")
    _write_tone_wav(root / "beta.wav")

    store = LibraryStore(tmp_path / "p2_6_dialogs.sqlite3")
    rid = store.add_root(root).id
    LibraryScanner(store.db_path).scan_root(rid)
    recs = {r.filename: r for r in store.query_page(offset=0, limit=10)}
    fid1 = recs["alpha.wav"].id
    fid2 = recs["beta.wav"].id

    try:
        # 1. BatchRenameDialog._on_undo_selected resolves manifest file_ids.
        ren_res = execute_batch_rename(store, [fid1], "ren_{OrigName}")
        assert ren_res.status == "committed"
        seen_rename_ids: list[list[int]] = []
        ren_dlg = BatchRenameDialog(
            store,
            [fid1, fid2],
            before_disk_rename=lambda ids: seen_rename_ids.append(list(ids)),
        )
        try:
            assert ren_dlg.batches_table.rowCount() == 1
            ren_dlg.batches_table.setCurrentCell(0, 0)
            ren_dlg._on_undo_selected()
            assert seen_rename_ids == [[fid1]]
            assert wav1.is_file()
            assert BatchRenameDialog._resolve_batch_file_ids(
                SimpleNamespace(manifest_path=str(tmp_path / "missing_manifest.json"))
            ) == []
        finally:
            ren_dlg.close()

        # 2. WriteBackDialog write->immediate-undo clears worker cleanly & resolves batch IDs.
        store.update_file_metadata(fid1, {"description": "written-desc"}, source="user")
        seen_wb_ids: list[list[int]] = []
        wb_dlg = WriteBackDialog(
            store,
            None,
            before_disk_write=lambda ids: seen_wb_ids.append(list(ids)),
        )
        try:
            assert wb_dlg.preview_table.rowCount() == 1
            wb_dlg._on_execute_write()
            _pump_qt(lambda: wb_dlg.batches_table.rowCount() == 1, timeout=5.0)
            assert wb_dlg._is_operation_running() is False
            assert wb_dlg._worker_thread is None

            # Simulate an interrupted batch having a sibling backup file outside manifest.json.
            batch_rec = store.list_write_batches(limit=1)[0]
            extra_backup = Path(batch_rec.backup_dir) / f"{fid2}.json"
            extra_backup.write_text(json.dumps({"file_id": fid2}), encoding="utf-8")
            assert WriteBackDialog._resolve_batch_file_ids(batch_rec) == [fid1, fid2]
            extra_backup.unlink()

            wb_dlg.batches_table.setCurrentCell(0, 0)
            wb_dlg.batches_table.selectRow(0)
            wb_dlg._on_undo_selected()
            _pump_qt(
                lambda: wb_dlg.batches_table.item(0, 3).text() == "已撤销",
                timeout=5.0,
            )
            assert wb_dlg._is_operation_running() is False
            assert wb_dlg._worker_thread is None
            assert seen_wb_ids == [[fid1], [fid1]]
            assert WriteBackDialog._resolve_batch_file_ids(
                SimpleNamespace(backup_dir=str(tmp_path / "missing_backup_dir"))
            ) == []
        finally:
            wb_dlg.close()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Follow-up P3 #7: Windows UTF-16 code-unit filename budget for render_range
# ---------------------------------------------------------------------------


def test_followup_p3_7_render_utf16_code_unit_budget_and_boundaries(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "renders"

    # (a) Exact 256 UTF-16 unit repro: 192 ASCII + 16 astral emoji + pitch suffix.
    source = _write_tone_wav(tmp_path / ("a" * 192 + "🎵" * 16 + ".wav"))
    target = render_range(source, out_dir=out_dir, pitch_semitones=2.0)
    assert target.is_file()
    encoded = target.name.encode("utf-16-le")
    assert len(encoded) // 2 == _utf16_code_units(target.name) <= 240

    # (b) Near-limit emoji stems with pitch + preserve_pitch + fade remain distinct & valid.
    emoji_a = _write_tone_wav(tmp_path / ("🎵" * 116 + "_1.wav"))
    emoji_b = _write_tone_wav(tmp_path / ("🎵" * 116 + "_2.wav"))
    out_a = render_range(
        emoji_a,
        out_dir=out_dir,
        fade_ms=10.0,
        pitch_semitones=2.0,
        rate=1.25,
        preserve_pitch=True,
    )
    out_b = render_range(
        emoji_b,
        out_dir=out_dir,
        fade_ms=10.0,
        pitch_semitones=2.0,
        rate=1.25,
        preserve_pitch=True,
    )
    assert out_a.is_file() and out_b.is_file()
    assert out_a != out_b
    assert out_a.name.endswith("_10ms_fade.wav") and "_pp" in out_a.stem
    assert len(out_a.name.encode("utf-16-le")) // 2 <= 240
    assert len(out_b.name.encode("utf-16-le")) // 2 <= 240

    # (c) Odd UTF-16 budget boundary never splits astral surrogate pairs & strips trailing dots.
    odd_suffix = "_" + "x" * 28 + ".wav"  # 33 UTF-16 units -> budget 207
    fitted_odd = _fit_target_filename("a" * 192 + "🎵" * 16, odd_suffix)
    assert fitted_odd.endswith(odd_suffix)
    assert len(fitted_odd.encode("utf-16-le")) // 2 == 239 <= 240

    tiny_suffix = "_" + "x" * 234 + ".wav"  # 239 UTF-16 units -> budget 1
    fitted_tiny = _fit_target_filename("🎵" * 10, tiny_suffix)
    assert fitted_tiny == f"c{tiny_suffix}"
    assert len(fitted_tiny.encode("utf-16-le")) // 2 == 240

    dots_only = _fit_target_filename("   ...   " + "🎵" * 20, "_" + "x" * 227 + ".wav")
    assert dots_only == f"clip_{'x' * 227}.wav"
    assert len(dots_only.encode("utf-16-le")) // 2 <= 240

    trail_dots = _fit_target_filename("foo...   " + "🎵" * 20, "_" + "x" * 227 + ".wav")
    assert trail_dots == f"foo_{'x' * 227}.wav"
    assert len(trail_dots.encode("utf-16-le")) // 2 <= 240


# ---------------------------------------------------------------------------
# Recheck P2 #6: Atomic video waveform cache migration & retry after rollback
# ---------------------------------------------------------------------------


def test_recheck_p2_6_video_cache_migration_atomic_rollback_and_retry(
    tmp_path: Path,
) -> None:
    root = tmp_path / "media"
    _write_tone_wav(root / "keep.wav")
    _make_video(root / "clip.mp4", video_sec=1.0, audio_sec=1.0)
    db_path = tmp_path / "mig_retry.sqlite3"

    store = LibraryStore(db_path)
    rid = store.add_root(root).id
    LibraryScanner(db_path).scan_root(rid)
    by_name = {r.filename: r for r in store.query_page(offset=0, limit=10)}
    vid_rec = by_name["clip.mp4"]
    wav_rec = by_name["keep.wav"]

    # Case A: Pre-upgrade DB (no probe_version column) where waveform_thumbs deletion fails.
    conn = store._conn()
    with conn:
        conn.execute("ALTER TABLE files DROP COLUMN probe_version")
        for rec in (vid_rec, wav_rec):
            conn.execute(
                "INSERT INTO waveform_cache VALUES (?, ?, ?, 64)",
                (rec.id, rec.mtime_ns, b"old-peak"),
            )
            conn.execute(
                "INSERT INTO waveform_thumbs VALUES (?, ?, ?, NULL)",
                (rec.id, rec.mtime_ns, b"old-thumb"),
            )
        conn.execute(
            "CREATE TRIGGER fail_thumbs BEFORE DELETE ON waveform_thumbs "
            "BEGIN SELECT RAISE(ABORT, 'simulated thumbs failure'); END"
        )
    store.close()

    with pytest.raises(sqlite3.Error, match="simulated thumbs failure"):
        LibraryStore(db_path)

    # Atomic rollback: probe_version column was NOT left behind & caches remain intact.
    raw = sqlite3.connect(db_path)
    try:
        cols = {str(r[1]) for r in raw.execute("PRAGMA table_info(files)").fetchall()}
        assert "probe_version" not in cols
        assert raw.execute(
            "SELECT COUNT(*) FROM waveform_cache WHERE file_id = ?", (vid_rec.id,)
        ).fetchone()[0] == 1
        assert raw.execute(
            "SELECT COUNT(*) FROM waveform_thumbs WHERE file_id = ?", (vid_rec.id,)
        ).fetchone()[0] == 1
        raw.execute("DROP TRIGGER fail_thumbs")
        raw.commit()
    finally:
        raw.close()

    # Reopen after fault clears -> migration automatically retries & purges ONLY video caches.
    reopened = LibraryStore(db_path)
    try:
        rconn = reopened._conn()
        assert int(rconn.execute("PRAGMA user_version").fetchone()[0]) == SCHEMA_USER_VERSION
        cols_after = {str(r[1]) for r in rconn.execute("PRAGMA table_info(files)").fetchall()}
        assert "probe_version" in cols_after
        mig = rconn.execute(
            "SELECT value FROM schema_migrations WHERE key = ?",
            (VIDEO_CACHE_MIGRATION_KEY,),
        ).fetchone()
        assert mig is not None and str(mig[0]) == "1"
        assert rconn.execute(
            "SELECT COUNT(*) FROM waveform_cache WHERE file_id = ?", (vid_rec.id,)
        ).fetchone()[0] == 0
        assert rconn.execute(
            "SELECT COUNT(*) FROM waveform_thumbs WHERE file_id = ?", (vid_rec.id,)
        ).fetchone()[0] == 0
        assert rconn.execute(
            "SELECT COUNT(*) FROM waveform_cache WHERE file_id = ?", (wav_rec.id,)
        ).fetchone()[0] == 1
        assert rconn.execute(
            "SELECT COUNT(*) FROM waveform_thumbs WHERE file_id = ?", (wav_rec.id,)
        ).fetchone()[0] == 1

        # Case B: Half-migrated DB (probe_version column exists, migration flag missing).
        with rconn:
            rconn.execute(
                "DELETE FROM schema_migrations WHERE key = ?",
                (VIDEO_CACHE_MIGRATION_KEY,),
            )
            rconn.execute(
                "INSERT INTO waveform_cache VALUES (?, ?, ?, 64)",
                (vid_rec.id, vid_rec.mtime_ns, b"stale-half"),
            )
            rconn.execute(
                "INSERT INTO waveform_thumbs VALUES (?, ?, ?, NULL)",
                (vid_rec.id, vid_rec.mtime_ns, b"stale-half"),
            )
            rconn.execute(
                "CREATE TRIGGER fail_thumbs_b BEFORE DELETE ON waveform_thumbs "
                "BEGIN SELECT RAISE(ABORT, 'simulated half failure'); END"
            )
    finally:
        reopened.close()

    with pytest.raises(sqlite3.Error, match="simulated half failure"):
        LibraryStore(db_path)

    raw2 = sqlite3.connect(db_path)
    try:
        assert raw2.execute(
            "SELECT value FROM schema_migrations WHERE key = ?",
            (VIDEO_CACHE_MIGRATION_KEY,),
        ).fetchone() is None
        assert raw2.execute(
            "SELECT COUNT(*) FROM waveform_cache WHERE file_id = ?", (vid_rec.id,)
        ).fetchone()[0] == 1
        raw2.execute("DROP TRIGGER fail_thumbs_b")
        raw2.commit()
    finally:
        raw2.close()

    healed = LibraryStore(db_path)
    try:
        hconn = healed._conn()
        assert hconn.execute(
            "SELECT COUNT(*) FROM waveform_cache WHERE file_id = ?", (vid_rec.id,)
        ).fetchone()[0] == 0
        assert hconn.execute(
            "SELECT COUNT(*) FROM waveform_thumbs WHERE file_id = ?", (vid_rec.id,)
        ).fetchone()[0] == 0
        assert hconn.execute(
            "SELECT value FROM schema_migrations WHERE key = ?",
            (VIDEO_CACHE_MIGRATION_KEY,),
        ).fetchone()[0] == "1"

        # Freshly populated video cache survives subsequent reopens once flag is '1'.
        with hconn:
            hconn.execute(
                "INSERT INTO waveform_cache VALUES (?, ?, ?, 64)",
                (vid_rec.id, vid_rec.mtime_ns, b"fresh-v2"),
            )
            hconn.execute(
                "INSERT INTO waveform_thumbs VALUES (?, ?, ?, NULL)",
                (vid_rec.id, vid_rec.mtime_ns, b"fresh-v2"),
            )
    finally:
        healed.close()

    steady = LibraryStore(db_path)
    try:
        sconn = steady._conn()
        assert sconn.execute(
            "SELECT COUNT(*) FROM waveform_cache WHERE file_id = ?", (vid_rec.id,)
        ).fetchone()[0] == 1
        assert sconn.execute(
            "SELECT COUNT(*) FROM waveform_thumbs WHERE file_id = ?", (vid_rec.id,)
        ).fetchone()[0] == 1
        assert sconn.execute(
            "SELECT COUNT(*) FROM waveform_cache WHERE file_id = ?", (wav_rec.id,)
        ).fetchone()[0] == 1
    finally:
        steady.close()


# ---------------------------------------------------------------------------
# Recheck P2 #7: Upgraded video audio windows re-encode while normal audio reuses
# ---------------------------------------------------------------------------


def test_recheck_p2_7_upgraded_video_audio_reindexes_and_preserves_normal_audio(
    tmp_path: Path,
) -> None:
    root = tmp_path / "media"
    root.mkdir(parents=True, exist_ok=True)
    _make_video(root / "tail.mp4", video_sec=1.0, audio_sec=2.0, audio_delay_sec=0.0)
    _make_video(root / "lag.mp4", video_sec=3.0, audio_sec=2.0, audio_delay_sec=1.0)
    _write_tone_wav(root / "plain.wav", frames=8000, sr=8000, freq=440.0)

    db_path = tmp_path / "lib.sqlite3"
    vec_dir = tmp_path / "vectors"

    store = LibraryStore(db_path)
    rid = store.add_root(root).id
    LibraryScanner(db_path).scan_root(rid)
    by_name = {r.filename: r for r in store.query_page(offset=0, limit=10)}
    tail_rec = by_name["tail.mp4"]
    lag_rec = by_name["lag.mp4"]
    wav_rec = by_name["plain.wav"]

    # Seed legacy f4342b1 vector index: old 1.0s tail window, old 3.0s unaligned lag window,
    # and normal WAV window, all without decode_version column.
    idx = LibraryVectorIndex(vec_dir, profile="small")
    try:
        v = np.zeros((3, 512), dtype=np.float32)
        v[:, 0] = 1.0
        idx.append_audio_batch(
            [(tail_rec.id, tail_rec.mtime_ns), (lag_rec.id, lag_rec.mtime_ns),
             (wav_rec.id, wav_rec.mtime_ns)],
            [
                (tail_rec.id, tail_rec.mtime_ns, 0.0, 1.0),
                (lag_rec.id, lag_rec.mtime_ns, 0.0, 3.0),
                (wav_rec.id, wav_rec.mtime_ns, 0.0, 1.0),
            ],
            v,
        )
    finally:
        idx.close()

    # Strip decode_version column & index_meta marker to mimic exact legacy index.sqlite3.
    vconn = sqlite3.connect(vec_dir / "index.sqlite3")
    try:
        with vconn:
            vconn.execute("ALTER TABLE audio_rows DROP COLUMN decode_version")
            vconn.execute("DELETE FROM index_meta WHERE key = 'video_audio_decode_version'")
    finally:
        vconn.close()

    # Downgrade DB rows to pre-upgrade probe state, then rescan with same mtime_ns.
    with store._conn():
        store._conn().execute(
            "UPDATE files SET duration_sec = 1.0, probe_version = 0 WHERE id = ?",
            (tail_rec.id,),
        )
        store._conn().execute(
            "UPDATE files SET probe_version = 0 WHERE id = ?",
            (lag_rec.id,),
        )
    store.close()

    LibraryScanner(db_path).scan_root(rid)

    store_check = LibraryStore(db_path)
    try:
        refreshed = {r.filename: r for r in store_check.query_page(offset=0, limit=10)}
        assert refreshed["tail.mp4"].duration_sec == pytest.approx(2.0, abs=0.06)
        assert refreshed["tail.mp4"].mtime_ns == tail_rec.mtime_ns
        assert refreshed["lag.mp4"].mtime_ns == lag_rec.mtime_ns
    finally:
        store_check.close()

    encoded_samples: list[tuple[int, int, float]] = []

    class _RecordingAudioEncoder:
        def load(self) -> None:
            return None

        def encode_audio_items(self, items, *, batch_size=None):
            for wav_arr, sr in items:
                lead_peak = float(np.max(np.abs(wav_arr[: int(0.75 * sr)])))
                encoded_samples.append((len(wav_arr), int(sr), lead_peak))
            out = np.zeros((len(items), 512), dtype=np.float32)
            out[:, 0] = 1.0
            return out

    # 1. Incremental run re-encodes BOTH legacy videos (tail + lag) and reuses plain.wav!
    rep1 = VectorIndexer(
        db_path,
        vector_dir=vec_dir,
        profile="small",
        audio_encoder=_RecordingAudioEncoder(),
    ).run(audio_only=True, prefetch_workers=1)
    assert rep1.encoded_audio == 2
    assert rep1.reused_audio == 1

    # Confirm lag.mp4 was re-decoded with preserved leading silence (< 1e-4 in first 0.75s).
    assert any(lead_peak < 1e-4 for _n, _sr, lead_peak in encoded_samples)

    vconn = sqlite3.connect(vec_dir / "index.sqlite3")
    try:
        rows = {
            int(r[0]): (float(r[1]), int(r[2]))
            for r in vconn.execute(
                "SELECT file_id, MAX(end_sec), MIN(decode_version) "
                "FROM audio_rows WHERE active = 1 GROUP BY file_id"
            ).fetchall()
        }
        assert rows[tail_rec.id][0] == pytest.approx(2.0, abs=0.06)
        assert rows[tail_rec.id][1] == CURRENT_VIDEO_AUDIO_DECODE_VERSION
        assert rows[lag_rec.id][0] == pytest.approx(3.0, abs=0.06)
        assert rows[lag_rec.id][1] == CURRENT_VIDEO_AUDIO_DECODE_VERSION
        # Normal audio kept its original row without unnecessary re-encoding.
        assert rows[wav_rec.id][1] == 0
    finally:
        vconn.close()

    # 2. Second incremental run reuses all 3 files cleanly (encoded_audio=0).
    encoded_samples.clear()
    rep2 = VectorIndexer(
        db_path,
        vector_dir=vec_dir,
        profile="small",
        audio_encoder=_RecordingAudioEncoder(),
    ).run(audio_only=True, prefetch_workers=1)
    assert rep2.encoded_audio == 0
    assert rep2.reused_audio == 3
    assert encoded_samples == []

    # 3. Even if decode_version is already v2, duration mismatch (> 0.25s) still re-encodes.
    vconn = sqlite3.connect(vec_dir / "index.sqlite3")
    try:
        with vconn:
            vconn.execute(
                "UPDATE audio_rows SET end_sec = 1.0 WHERE file_id = ? AND active = 1",
                (tail_rec.id,),
            )
    finally:
        vconn.close()
    rep3 = VectorIndexer(
        db_path,
        vector_dir=vec_dir,
        profile="small",
        audio_encoder=_RecordingAudioEncoder(),
    ).run(audio_only=True, prefetch_workers=1)
    assert rep3.encoded_audio == 1
    assert rep3.reused_audio == 2

    # 4. A 10.8s video whose planned window legitimately ends at 10.0s must NOT loop re-encode.
    stub_10_8 = SimpleNamespace(ext="mp4", duration_sec=10.8)
    assert _needs_video_audio_reindex(
        stub_10_8, 10.0, CURRENT_VIDEO_AUDIO_DECODE_VERSION  # type: ignore[arg-type]
    ) is False


def test_recheck_p2_7_readonly_legacy_vector_index_and_legacy_writer_compat(
    tmp_path: Path,
) -> None:
    vec_dir = tmp_path / "ro_legacy_vec"
    vec = np.zeros(512, dtype=np.float32)
    vec[0] = 1.0

    # Seed an index then strip decode_version + video_audio_decode_version to mimic legacy DB.
    writer_idx = LibraryVectorIndex(vec_dir, profile="small")
    try:
        writer_idx.append_text_batch([(1, 100, "h1")], vec[None, :])
        writer_idx.append_audio_batch([(1, 100)], [(1, 100, 0.0, 1.0)], vec[None, :])
    finally:
        writer_idx.close()

    db_file = vec_dir / "index.sqlite3"
    raw = sqlite3.connect(db_file)
    try:
        with raw:
            raw.execute("ALTER TABLE audio_rows DROP COLUMN decode_version")
            raw.execute("DELETE FROM index_meta WHERE key = 'video_audio_decode_version'")
            raw.execute("DELETE FROM index_meta WHERE key = 'coverage_cache'")
    finally:
        raw.close()

    # 1. Explicit read_only=True opens unmigrated DB without altering schema or writing files.
    ro_explicit = LibraryVectorIndex(vec_dir, profile="small", read_only=True)
    try:
        assert ro_explicit.read_only is True
        assert ro_explicit.indexed_audio_coverage_map() == {1: (100, 1.0, 0)}
        cov = ro_explicit.coverage(total_files=1)
        assert (cov.text_files, cov.audio_files, cov.audio_windows) == (1, 1, 1)
        hits = ro_explicit.search_audio(vec, min_score=0.5)
        assert len(hits) == 1 and hits[0].file_id == 1
        assert [fid for fid, _ in ro_explicit.search_text(vec, min_score=0.5)] == [1]
        with pytest.raises(PermissionError):
            ro_explicit.append_audio_batch([(2, 200)], [(2, 200, 0.0, 1.0)], vec[None, :])
    finally:
        ro_explicit.close()

    # 2. chmod 0o444 read-only file opened with default read_only=False degrades cleanly.
    os.chmod(db_file, 0o444)
    try:
        ro_auto = LibraryVectorIndex(vec_dir, profile="small")
        try:
            assert ro_auto.read_only is True
            assert ro_auto.indexed_audio_coverage_map() == {1: (100, 1.0, 0)}
            cov2 = ro_auto.coverage(total_files=1)
            assert (cov2.text_files, cov2.audio_files) == (1, 1)
            assert [h.file_id for h in ro_auto.search_audio(vec, min_score=0.5)] == [1]
            with pytest.raises(PermissionError):
                ro_auto.deactivate_file_ids([1])
        finally:
            ro_auto.close()
    finally:
        os.chmod(db_file, stat.S_IWRITE | stat.S_IREAD)

    # Verify schema was truly left untouched while opened read-only.
    check_raw = sqlite3.connect(db_file)
    try:
        cols_before = {
            str(r[1]) for r in check_raw.execute("PRAGMA table_info(audio_rows)").fetchall()
        }
        assert "decode_version" not in cols_before
    finally:
        check_raw.close()

    # 3. Writable open migrates decode_version, and legacy 092a95a writer append still works.
    rw_idx = LibraryVectorIndex(vec_dir, profile="small")
    try:
        assert rw_idx.read_only is False
        _legacy_append_audio_and_text(vec_dir, fid=2, dim=512, vec=vec)
        cov_map = rw_idx.indexed_audio_coverage_map()
        assert cov_map[1] == (100, 1.0, 0)
        assert cov_map[2] == (100, 1.0, 0)
        assert {h.file_id for h in rw_idx.search_audio(vec, min_score=0.5)} == {1, 2}
    finally:
        rw_idx.close()


# ---------------------------------------------------------------------------
# Recheck Perf: _ParentScopedCaseIndex O(1) add() on 24k sibling folders
# ---------------------------------------------------------------------------


def test_recheck_perf_parent_scoped_case_index_24k_sibling_add_is_linear() -> None:
    siblings = [f"root_pack/sub_{i:05d}" for i in range(24_000)]

    times_ms: list[float] = []
    idx: _ParentScopedCaseIndex | None = None
    for _ in range(3):
        t0 = time.perf_counter()
        cur = _ParentScopedCaseIndex()
        for rel in siblings:
            cur.add(rel)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        idx = cur

    assert idx is not None
    bucket = idx._by_parent["root_pack"]
    assert isinstance(bucket, dict) and len(bucket) == 24_000
    assert statistics.median(times_ms) < 50.0, f"24k sibling add regression: {times_ms}"

    # Duplicate add is O(1) no-op; scalar <-> dict transitions & parent isolation remain exact.
    idx.add("root_pack/sub_00000")
    assert len(bucket) == 24_000

    small = _ParentScopedCaseIndex()
    small.add("\u1c90/x.wav")
    small.add("\u10d0/x.wav")
    assert isinstance(small._by_parent["\u1c90"], str)
    assert isinstance(small._by_parent["\u10d0"], str)
    live = {"\u1c90/x.wav": (1, 0, 0, 1, 10), "\u10d0/x.wav": (2, 0, 0, 1, 20)}
    # Exact parent isolation: looking up under U+10D0 never returns U+1C90/x.wav.
    assert (
        small.pick_unique_candidate("\u10d0", "x.wav", "\u10d0/x.wav", live, set(), set())
        is None
    )
    assert small.pick_unique_candidate(
        "\u1c90", "X.WAV", "\u1c90/X.WAV", live, set(), set()
    ) == "\u1c90/x.wav"

    small.add("\u1c90/y.wav")
    assert isinstance(small._by_parent["\u1c90"], dict)
    small.move_many([("\u1c90/y.wav", "\u1c90/Y.WAV"), ("\u1c90/x.wav", "other/x.wav")])
    assert small._by_parent["\u1c90"] == "\u1c90/Y.WAV"
    assert small._by_parent["other"] == "other/x.wav"


# ---------------------------------------------------------------------------
# R4 Track B #7: Read-only vector index refuses immutable=1 on lock/non-empty WAL
# ---------------------------------------------------------------------------


def test_r4_p2_7_readonly_vector_index_exclusive_wal_lock_and_static_ro_compat(
    tmp_path: Path,
) -> None:
    vec_dir = tmp_path / "vectors"
    vec = np.zeros(512, dtype=np.float32)
    vec[0] = 1.0

    idx = LibraryVectorIndex(vec_dir, profile="small")
    try:
        idx.append_audio_batch([(1, 100)], [(1, 100, 0.0, 1.0)], vec[None, :])
        idx._conn().execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    finally:
        idx.close()

    db_file = vec_dir / "index.sqlite3"

    # (a) Normal locking_mode WAL update (uncheckpointed): read_only=True sees WAL active=0.
    normal_writer = sqlite3.connect(db_file)
    normal_reader: LibraryVectorIndex | None = None
    try:
        normal_writer.execute("PRAGMA journal_mode=WAL")
        with normal_writer:
            normal_writer.execute("UPDATE audio_rows SET active = 0 WHERE file_id = 1")
        assert Path(f"{db_file}-wal").stat().st_size > 0
        normal_reader = LibraryVectorIndex(vec_dir, profile="small", read_only=True)
        assert normal_reader.search_audio(vec, min_score=0.1) == []
        normal_reader.close()
        normal_reader = None
        with normal_writer:
            normal_writer.execute("UPDATE audio_rows SET active = 1 WHERE file_id = 1")
        normal_writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    finally:
        if normal_reader is not None:
            normal_reader.close()
        normal_writer.close()

    # (b) Exclusive WAL lock + non-empty -wal: MUST raise OperationalError, never immutable=1.
    excl_writer = sqlite3.connect(db_file)
    try:
        excl_writer.execute("PRAGMA locking_mode=EXCLUSIVE")
        excl_writer.execute("PRAGMA journal_mode=WAL")
        with excl_writer:
            excl_writer.execute("UPDATE audio_rows SET active = 0 WHERE file_id = 1")
        assert Path(f"{db_file}-wal").stat().st_size > 0

        with pytest.raises(sqlite3.OperationalError) as exc_info:
            LibraryVectorIndex(vec_dir, profile="small", read_only=True)
        err_msg = str(exc_info.value).lower()
        assert "locked" in err_msg or "busy" in err_msg

        with excl_writer:
            excl_writer.execute("UPDATE audio_rows SET active = 1 WHERE file_id = 1")
        excl_writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    finally:
        excl_writer.close()

    # (c) Static RO media where -shm cannot be created: refuse immutable=1 if -wal > 0,
    #     allow immutable=1 once -wal is absent or 0 bytes.
    shm_blocker = Path(f"{db_file}-shm")
    wal_path = Path(f"{db_file}-wal")
    if shm_blocker.exists():
        shm_blocker.unlink()
    shm_blocker.mkdir()
    try:
        wal_path.write_bytes(b"pending-wal-frame-bytes")
        with pytest.raises(sqlite3.OperationalError):
            LibraryVectorIndex(vec_dir, profile="small", read_only=True)

        wal_path.write_bytes(b"")
        ro_static = LibraryVectorIndex(vec_dir, profile="small", read_only=True)
        try:
            hits = ro_static.search_audio(vec, min_score=0.1)
            assert [h.file_id for h in hits] == [1]
        finally:
            ro_static.close()

        wal_path.unlink()
        ro_static_no_wal = LibraryVectorIndex(vec_dir, profile="small", read_only=True)
        try:
            hits2 = ro_static_no_wal.search_audio(vec, min_score=0.1)
            assert [h.file_id for h in hits2] == [1]
        finally:
            ro_static_no_wal.close()
    finally:
        if wal_path.exists():
            wal_path.unlink()
        if shm_blocker.is_dir():
            shm_blocker.rmdir()


# ---------------------------------------------------------------------------
# R4 Track B #8: Removing a root still refreshes GUI when vector index is RO/locked
# ---------------------------------------------------------------------------


def test_r4_p2_8_remove_root_refreshes_ui_when_vector_index_readonly_or_locked(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    create_app([])
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    _write_tone_wav(root_a / "alpha.wav", freq=440.0)
    _write_tone_wav(root_b / "beta.wav", freq=660.0)

    db_path = tmp_path / "remove_ro.sqlite3"
    vec_dir = tmp_path / "vectors"
    store = LibraryStore(db_path)
    rid_a = store.add_root(root_a).id
    rid_b = store.add_root(root_b).id
    LibraryScanner(db_path).scan_root(rid_a)
    LibraryScanner(db_path).scan_root(rid_b)
    recs = {r.filename: r for r in store.query_page(offset=0, limit=10)}
    store.close()

    vec = np.zeros(512, dtype=np.float32)
    vec[0] = 1.0
    rw_idx = LibraryVectorIndex(vec_dir, profile="small")
    try:
        rw_idx.append_audio_batch(
            [(recs["alpha.wav"].id, recs["alpha.wav"].mtime_ns)],
            [(recs["alpha.wav"].id, recs["alpha.wav"].mtime_ns, 0.0, 1.0)],
            vec[None, :],
        )
    finally:
        rw_idx.close()

    ro_idx = LibraryVectorIndex(vec_dir, profile="small", read_only=True)
    ctrl = AuditionController(rate=48000)
    fake_sink = _FakeSink()
    ctrl._sink = fake_sink
    ctrl._player._sink = fake_sink
    spot_stub = SimpleNamespace(
        status=lambda: SimpleNamespace(
            connected=False,
            track_name="",
            project_name="",
            cursor_sec=0.0,
            copy_imported_media=None,
            project_miscopts=None,
        )
    )
    win = BrowserWindow(
        db_path,
        ai_index=ro_idx,
        audition=ctrl,
        spot_client=spot_stub,
        enable_agent_ipc=False,
    )
    try:
        _pump_qt(lambda: win.table_model.rowCount() == 2)
        with caplog.at_level(logging.WARNING, logger="audiosearch.browser.main_window"):
            win._remove_root(rid_a)
        _pump_qt(lambda: win.table_model.rowCount() == 1)

        assert win.store.get_root(rid_a) is None
        assert win.store.get_root(rid_b) is not None
        assert [r.id for r in win.store.list_roots()] == [rid_b]
        assert win.table_model.record_at(0).filename == "beta.wav"
        assert any("Failed to deactivate" in rec.message for rec in caplog.records)
        status_msg = win.statusBar().currentMessage()
        assert "只读" in status_msg and "待" in status_msg

        # (b) Locked vector index raising sqlite3.OperationalError also preserves UI refresh.
        class _LockedVectorIndex:
            read_only = False

            def deactivate_file_ids(self, _ids):
                raise sqlite3.OperationalError("database is locked")

            def coverage(self, _total):
                raise sqlite3.OperationalError("database is locked")

        view = Mock()
        view._current_file = None
        view._active_sidebar = None
        view._location.root_id = None
        view._cancel_scan_for_root.return_value = True
        view._ensure_ai_index.return_value = _LockedVectorIndex()
        view._ai_mode = False
        view.store = win.store
        view._closing = False
        view._refresh_ai_coverage.side_effect = lambda: BrowserWindow._refresh_ai_coverage(view)
        BrowserWindow._remove_root(view, rid_b)
        assert win.store.get_root(rid_b) is None
        view.folder_tree.reload.assert_called_once()
        view._refresh_active_view.assert_called_once()
        view.statusBar.return_value.showMessage.assert_called_once()

        # (c) _schedule_ai_warmup safely returns False when idx.coverage raises RO/lock errors.
        for err in (
            PermissionError("readonly vector index"),
            sqlite3.OperationalError("database is locked"),
        ):
            warmup_view = Mock()
            warmup_view._closing = False
            warmup_view._ai_warmup_on_startup = True
            warmup_view._ai_warmup_started = False
            warmup_view._ai_index_thread = None
            warmup_view._ai_coverage_initialized = False
            warmup_view._last_ai_coverage = None
            warmup_view.store = win.store
            bad_idx = Mock()
            bad_idx.coverage.side_effect = err
            warmup_view._ensure_ai_index.return_value = bad_idx
            with caplog.at_level(logging.WARNING, logger="audiosearch.browser.main_window"):
                assert BrowserWindow._schedule_ai_warmup(warmup_view) is False
    finally:
        win.close()
        ro_idx.close()


# ---------------------------------------------------------------------------
# R4 Track B #9: Concurrent legacy schema migration re-checks under write lock
# ---------------------------------------------------------------------------


def test_r4_p2_9_concurrent_schema_migration_rechecks_under_write_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "media"
    _write_tone_wav(root / "keep.wav")
    _make_video(root / "clip.mp4", video_sec=1.0, audio_sec=1.0)
    db_path = tmp_path / "concurrent_old.sqlite3"

    store = LibraryStore(db_path)
    rid = store.add_root(root).id
    LibraryScanner(db_path).scan_root(rid)
    by_name = {r.filename: r for r in store.query_page(offset=0, limit=10)}
    vid_rec = by_name["clip.mp4"]
    wav_rec = by_name["keep.wav"]
    with store._conn() as conn:
        for rec in (vid_rec, wav_rec):
            conn.execute(
                "INSERT INTO waveform_cache VALUES (?, ?, ?, 64)",
                (rec.id, rec.mtime_ns, b"stale-peak"),
            )
            conn.execute(
                "INSERT INTO waveform_thumbs VALUES (?, ?, ?, NULL)",
                (rec.id, rec.mtime_ns, b"stale-thumb"),
            )
        conn.execute("ALTER TABLE files DROP COLUMN probe_version")
        conn.execute("DELETE FROM schema_migrations")
    store.close()

    barrier = threading.Barrier(2)
    real_migrate = schema_mod._migrate_video_cache_atomic

    def _synchronized_migrate(*args, **kwargs):
        barrier.wait(timeout=10.0)
        return real_migrate(*args, **kwargs)

    monkeypatch.setattr(schema_mod, "_migrate_video_cache_atomic", _synchronized_migrate)

    def _opener(_i: int) -> None:
        s = LibraryStore(db_path)
        s.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(_opener, [0, 1]))

    # Verify schema upgraded cleanly, video caches purged, and WAV cache preserved.
    check = sqlite3.connect(db_path)
    try:
        cols = {str(r[1]) for r in check.execute("PRAGMA table_info(files)").fetchall()}
        assert "probe_version" in cols
        mig = check.execute(
            "SELECT value FROM schema_migrations WHERE key = ?",
            (VIDEO_CACHE_MIGRATION_KEY,),
        ).fetchone()
        assert mig is not None and str(mig[0]) == "1"
        assert check.execute(
            "SELECT COUNT(*) FROM waveform_cache WHERE file_id = ?", (vid_rec.id,)
        ).fetchone()[0] == 0
        assert check.execute(
            "SELECT COUNT(*) FROM waveform_thumbs WHERE file_id = ?", (vid_rec.id,)
        ).fetchone()[0] == 0
        assert check.execute(
            "SELECT COUNT(*) FROM waveform_cache WHERE file_id = ?", (wav_rec.id,)
        ).fetchone()[0] == 1

        # Late caller entering with stale has_probe_col=False must NOT wipe fresh v2 caches.
        with check:
            check.execute(
                "INSERT INTO waveform_cache VALUES (?, ?, ?, 64)",
                (vid_rec.id, vid_rec.mtime_ns, b"fresh-v2-peak"),
            )
        real_migrate(check, has_probe_col=False)
        assert check.execute(
            "SELECT COUNT(*) FROM waveform_cache WHERE file_id = ?", (vid_rec.id,)
        ).fetchone()[0] == 1
    finally:
        check.close()


# ---------------------------------------------------------------------------
# R4 Track B #10: AI index before first rescan must not skip short audio tail
# ---------------------------------------------------------------------------


def test_r4_p2_10_reindex_before_first_rescan_captures_short_audio_tail_and_reuses(
    tmp_path: Path,
) -> None:
    root = tmp_path / "media"
    root.mkdir(parents=True, exist_ok=True)
    _make_video(root / "tail.mp4", video_sec=1.0, audio_sec=1.2)
    _write_tone_wav(root / "plain.wav", frames=8000, sr=8000, freq=440.0)

    db_path = tmp_path / "pre_rescan.sqlite3"
    vec_dir = tmp_path / "vectors"

    store = LibraryStore(db_path)
    rid = store.add_root(root).id
    LibraryScanner(db_path).scan_root(rid)
    by_name = {r.filename: r for r in store.query_page(offset=0, limit=10)}
    tail_rec = by_name["tail.mp4"]
    wav_rec = by_name["plain.wav"]

    # Seed pre-upgrade state: tail.mp4 has old 1.0s video-only duration & probe_version=0;
    # legacy vector index has 1.0s windows and lacks decode_version column.
    idx = LibraryVectorIndex(vec_dir, profile="small")
    try:
        v = np.zeros((2, 512), dtype=np.float32)
        v[:, 0] = 1.0
        idx.append_audio_batch(
            [(tail_rec.id, tail_rec.mtime_ns), (wav_rec.id, wav_rec.mtime_ns)],
            [
                (tail_rec.id, tail_rec.mtime_ns, 0.0, 1.0),
                (wav_rec.id, wav_rec.mtime_ns, 0.0, 1.0),
            ],
            v,
        )
    finally:
        idx.close()

    vconn = sqlite3.connect(vec_dir / "index.sqlite3")
    try:
        with vconn:
            vconn.execute("ALTER TABLE audio_rows DROP COLUMN decode_version")
            vconn.execute("DELETE FROM index_meta WHERE key = 'video_audio_decode_version'")
    finally:
        vconn.close()

    with store._conn():
        store._conn().execute(
            "UPDATE files SET duration_sec = 1.0, probe_version = 0 WHERE id = ?",
            (tail_rec.id,),
        )
    store.close()

    class _ConstAudioEncoder:
        def load(self) -> None:
            return None

        def encode_audio_items(self, items, *, batch_size=None):
            out = np.zeros((len(items), 512), dtype=np.float32)
            out[:, 0] = 1.0
            return out

    def _run_audio_index():
        return VectorIndexer(
            db_path,
            vector_dir=vec_dir,
            profile="small",
            audio_encoder=_ConstAudioEncoder(),
        ).run(audio_only=True, prefetch_workers=1)

    # 1. Index BEFORE rescan: tail.mp4 must NOT be stamped with CURRENT_VIDEO_AUDIO_DECODE_VERSION.
    rep_before_1 = _run_audio_index()
    assert rep_before_1.encoded_audio == 1
    assert rep_before_1.reused_audio == 1

    vconn = sqlite3.connect(vec_dir / "index.sqlite3")
    try:
        dv_before = vconn.execute(
            "SELECT MIN(decode_version), MAX(end_sec) FROM audio_rows "
            "WHERE active = 1 AND file_id = ?",
            (tail_rec.id,),
        ).fetchone()
        assert int(dv_before[0]) < CURRENT_VIDEO_AUDIO_DECODE_VERSION
        assert float(dv_before[1]) == pytest.approx(1.0, abs=0.02)
    finally:
        vconn.close()

    # Running again before rescan should still reuse (no pointless loop).
    rep_before_2 = _run_audio_index()
    assert rep_before_2.encoded_audio == 0
    assert rep_before_2.reused_audio == 2

    # 2. Rescan updates duration_sec -> 1.2s and probe_version -> VIDEO_PROBE_VERSION (same mtime).
    LibraryScanner(db_path).scan_root(rid)
    verify_store = LibraryStore(db_path)
    try:
        refreshed_tail = verify_store.get_file(tail_rec.id)
        assert refreshed_tail is not None
        assert refreshed_tail.duration_sec == pytest.approx(1.2, abs=0.02)
        assert refreshed_tail.mtime_ns == tail_rec.mtime_ns
        pv = verify_store._conn().execute(
            "SELECT probe_version FROM files WHERE id = ?", (tail_rec.id,)
        ).fetchone()[0]
        assert int(pv) == VIDEO_PROBE_VERSION
    finally:
        verify_store.close()

    # 3. Index AFTER rescan re-encodes tail.mp4 to 1.2s and reuses plain.wav.
    rep_after = _run_audio_index()
    assert rep_after.encoded_audio == 1
    assert rep_after.reused_audio == 1

    vconn = sqlite3.connect(vec_dir / "index.sqlite3")
    try:
        rows = {
            int(r[0]): (float(r[1]), int(r[2]))
            for r in vconn.execute(
                "SELECT file_id, MAX(end_sec), MIN(decode_version) "
                "FROM audio_rows WHERE active = 1 GROUP BY file_id"
            ).fetchall()
        }
        assert rows[tail_rec.id][0] == pytest.approx(1.2, abs=0.02)
        assert rows[tail_rec.id][1] == CURRENT_VIDEO_AUDIO_DECODE_VERSION
        assert rows[wav_rec.id][1] == 0
    finally:
        vconn.close()

    # 4. Subsequent index run reuses both files cleanly (zero re-encoding).
    rep_steady = _run_audio_index()
    assert rep_steady.encoded_audio == 0
    assert rep_steady.reused_audio == 2

    # 5. Tightened planned-end tolerance catches short tails (0.05s/0.20s) without looping 10.8s,
    #    and missing probe_version column falls back to 0.
    stub_tail = SimpleNamespace(ext="mp4", duration_sec=1.2)
    assert _needs_video_audio_reindex(
        stub_tail, 1.0, CURRENT_VIDEO_AUDIO_DECODE_VERSION  # type: ignore[arg-type]
    ) is True
    assert _needs_video_audio_reindex(
        stub_tail, 1.15, CURRENT_VIDEO_AUDIO_DECODE_VERSION  # type: ignore[arg-type]
    ) is True
    assert _needs_video_audio_reindex(
        stub_tail, 1.205, CURRENT_VIDEO_AUDIO_DECODE_VERSION  # type: ignore[arg-type]
    ) is False
    stub_10_8 = SimpleNamespace(ext="mp4", duration_sec=10.8)
    assert _needs_video_audio_reindex(
        stub_10_8, 10.0, CURRENT_VIDEO_AUDIO_DECODE_VERSION  # type: ignore[arg-type]
    ) is False

    no_col_conn = sqlite3.connect(":memory:")
    try:
        no_col_conn.execute("CREATE TABLE files (id INTEGER PRIMARY KEY)")
        no_col_conn.execute("INSERT INTO files (id) VALUES (7)")
        fake_store = SimpleNamespace(_conn=lambda: no_col_conn)
        fake_rec = SimpleNamespace(id=7, ext="mp4")
        assert _load_video_probe_versions(
            fake_store, [fake_rec]  # type: ignore[arg-type]
        ) == {7: 0}
    finally:
        no_col_conn.close()


# ---------------------------------------------------------------------------
# R5 Track B #9: Atomic video snapshot during parallel rescan & 5ms tolerance
# ---------------------------------------------------------------------------


def test_r5_p2_9_scan_during_text_or_audio_phase_never_certifies_old_duration(
    tmp_path: Path,
) -> None:
    root = tmp_path / "media"
    root.mkdir(parents=True, exist_ok=True)
    _make_video(root / "tail.mp4", video_sec=1.0, audio_sec=1.015)

    db_path = tmp_path / "parallel_scan.sqlite3"
    vec_dir = tmp_path / "vectors"

    store = LibraryStore(db_path)
    rid = store.add_root(root).id

    def _scan_one():
        LibraryScanner(db_path).scan_root(rid)
        return store.query_page(offset=0, limit=10)[0]

    try:
        probed = _scan_one()
        assert 1.01 < probed.duration_sec < 1.02

        class _ConstEncoder:
            def __init__(self, on_audio_encode=None) -> None:
                self._on_audio_encode = on_audio_encode

            def load(self) -> None:
                return None

            def encode_documents(self, texts, *, batch_size=None):
                return np.ones((len(texts), 512), dtype=np.float32)

            def encode_audio_items(self, items, *, batch_size=None):
                if self._on_audio_encode is not None:
                    self._on_audio_encode()
                return np.ones((len(items), 512), dtype=np.float32)

        # (a) Parallel rescan during Phase 1 (text) refreshes (duration_sec, probe_version)
        #     atomically before Phase 2 so audio encodes the full 1.015s tail immediately.
        with store._conn() as conn:
            conn.execute(
                "UPDATE files SET duration_sec = 1.0, probe_version = 0 WHERE id = ?",
                (probed.id,),
            )

        rescanned_in_text: list[float] = []

        def _rescan_in_text(progress) -> None:
            if not rescanned_in_text and progress.phase == "text":
                rescanned_in_text.append(_scan_one().duration_sec)

        enc_a = _ConstEncoder()
        VectorIndexer(
            db_path,
            vector_dir=vec_dir,
            profile="small",
            text_encoder=enc_a,
            audio_encoder=enc_a,
        ).run(on_progress=_rescan_in_text, prefetch_workers=1)
        assert rescanned_in_text == [probed.duration_sec]

        rep_reuse = VectorIndexer(
            db_path,
            vector_dir=vec_dir,
            profile="small",
            audio_encoder=_ConstEncoder(),
        ).run(audio_only=True, prefetch_workers=1)
        assert rep_reuse.encoded_audio == 0
        assert rep_reuse.reused_audio == 1

        vconn = sqlite3.connect(vec_dir / "index.sqlite3")
        try:
            end_a, dv_a = vconn.execute(
                "SELECT MAX(end_sec), MIN(decode_version) "
                "FROM audio_rows WHERE active = 1 AND file_id = ?",
                (probed.id,),
            ).fetchone()
            assert float(end_a) == pytest.approx(probed.duration_sec, abs=0.001)
            assert int(dv_a) == CURRENT_VIDEO_AUDIO_DECODE_VERSION
        finally:
            vconn.close()

        # (b) Rescan arriving AFTER Phase 2 snapshot (during audio encoding) never stamps
        #     the stale 1.0s window with CURRENT_VIDEO_AUDIO_DECODE_VERSION; next run fixes it.
        vec_dir_b = tmp_path / "vectors_b"
        with store._conn() as conn:
            conn.execute(
                "UPDATE files SET duration_sec = 1.0, probe_version = 0 WHERE id = ?",
                (probed.id,),
            )

        rescanned_in_audio: list[float] = []

        def _rescan_mid_audio() -> None:
            if not rescanned_in_audio:
                rescanned_in_audio.append(_scan_one().duration_sec)

        VectorIndexer(
            db_path,
            vector_dir=vec_dir_b,
            profile="small",
            audio_encoder=_ConstEncoder(on_audio_encode=_rescan_mid_audio),
        ).run(audio_only=True, prefetch_workers=1)
        assert rescanned_in_audio == [probed.duration_sec]

        vconn_b = sqlite3.connect(vec_dir_b / "index.sqlite3")
        try:
            end_mid, dv_mid = vconn_b.execute(
                "SELECT MAX(end_sec), MIN(decode_version) "
                "FROM audio_rows WHERE active = 1 AND file_id = ?",
                (probed.id,),
            ).fetchone()
            assert float(end_mid) == pytest.approx(1.0, abs=0.001)
            assert int(dv_mid) < CURRENT_VIDEO_AUDIO_DECODE_VERSION
        finally:
            vconn_b.close()

        rep_fix = VectorIndexer(
            db_path,
            vector_dir=vec_dir_b,
            profile="small",
            audio_encoder=_ConstEncoder(),
        ).run(audio_only=True, prefetch_workers=1)
        assert rep_fix.encoded_audio == 1

        vconn_b2 = sqlite3.connect(vec_dir_b / "index.sqlite3")
        try:
            end_fixed, dv_fixed = vconn_b2.execute(
                "SELECT MAX(end_sec), MIN(decode_version) "
                "FROM audio_rows WHERE active = 1 AND file_id = ?",
                (probed.id,),
            ).fetchone()
            assert float(end_fixed) == pytest.approx(probed.duration_sec, abs=0.001)
            assert int(dv_fixed) == CURRENT_VIDEO_AUDIO_DECODE_VERSION
        finally:
            vconn_b2.close()

        # (c) Tightened 5ms tolerance catches 1.0 -> 1.015 (15ms) and 1.0 -> 1.006 (6ms),
        #     while still reusing within 5ms rounding noise and normal 10.8s videos.
        assert VIDEO_AUDIO_END_TOLERANCE_SEC == pytest.approx(0.005)
        stub_1015 = SimpleNamespace(ext="mp4", duration_sec=1.015)
        assert _needs_video_audio_reindex(
            stub_1015, 1.0, CURRENT_VIDEO_AUDIO_DECODE_VERSION  # type: ignore[arg-type]
        ) is True
        stub_1006 = SimpleNamespace(ext="mp4", duration_sec=1.006)
        assert _needs_video_audio_reindex(
            stub_1006, 1.0, CURRENT_VIDEO_AUDIO_DECODE_VERSION  # type: ignore[arg-type]
        ) is True
        stub_1004 = SimpleNamespace(ext="mp4", duration_sec=1.004)
        assert _needs_video_audio_reindex(
            stub_1004, 1.0, CURRENT_VIDEO_AUDIO_DECODE_VERSION  # type: ignore[arg-type]
        ) is False
    finally:
        store.close()


# ---------------------------------------------------------------------------
# R5 Track B #10: immutable=1 read-only vector index auto-reconnects on write
# ---------------------------------------------------------------------------


def test_r5_p2_10_immutable_readonly_index_auto_reconnects_when_media_writable(
    tmp_path: Path,
) -> None:
    vec_dir = tmp_path / "vectors"
    vec = np.zeros(512, dtype=np.float32)
    vec[0] = 1.0

    seed = LibraryVectorIndex(vec_dir, profile="small")
    try:
        seed.append_text_batch([(1, 100, "h1")], vec[None, :])
        seed.append_audio_batch([(1, 100)], [(1, 100, 0.0, 1.0)], vec[None, :])
        seed._conn().execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    finally:
        seed.close()

    shm_blocker = vec_dir / "index.sqlite3-shm"
    wal_path = vec_dir / "index.sqlite3-wal"
    shm_blocker.mkdir()
    ro: LibraryVectorIndex | None = None
    try:
        ro = LibraryVectorIndex(vec_dir, profile="small", read_only=True)
        assert ro._is_immutable is True
        # Populate in-memory caches while still in immutable=1 mode.
        assert [fid for fid, _ in ro.search_text(vec, min_score=0.1)] == [1]
        assert [h.file_id for h in ro.search_audio(vec, min_score=0.1)] == [1]
        cov1 = ro.coverage(2)
        assert (cov1.text_files, cov1.audio_files) == (1, 1)
    finally:
        if shm_blocker.is_dir():
            shm_blocker.rmdir()

    assert ro is not None
    try:
        # Media is now writable: writer deactivates ID 1 and appends ID 2.
        rw = LibraryVectorIndex(vec_dir, profile="small")
        try:
            rw.deactivate_file_ids([1])
            rw.append_text_batch([(2, 200, "h2")], vec[None, :])
            rw.append_audio_batch([(2, 200)], [(2, 200, 0.0, 1.0)], vec[None, :])
            assert rw.indexed_audio_map() == {2: 200}

            assert [h.file_id for h in ro.search_audio(vec, min_score=0.1)] == [2]
            assert ro._is_immutable is False
            assert [fid for fid, _ in ro.search_text(vec, min_score=0.1)] == [2]
            cov2 = ro.coverage(2)
            assert (cov2.text_files, cov2.audio_files) == (1, 1)
        finally:
            rw.close()
    finally:
        ro.close()

    # P2 #7 protection remains strict: an immutable=1 reader MUST raise (never return stale
    # data) if a non-empty WAL or exclusive WAL lock appears after opening.
    rw_ckpt = LibraryVectorIndex(vec_dir, profile="small")
    try:
        rw_ckpt._conn().execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    finally:
        rw_ckpt.close()

    shm_blocker.mkdir()
    ro2: LibraryVectorIndex | None = None
    try:
        ro2 = LibraryVectorIndex(vec_dir, profile="small", read_only=True, busy_timeout_ms=150)
        assert ro2._is_immutable is True
        assert [h.file_id for h in ro2.search_audio(vec, min_score=0.1)] == [2]

        # Non-empty WAL while -shm is still blocked -> must raise, never reuse stale immutable.
        wal_path.write_bytes(b"pending-wal-bytes")
        with pytest.raises(sqlite3.OperationalError):
            ro2.search_audio(vec, min_score=0.1)
        wal_path.unlink()

        # Reopen fresh immutable=1, then restore writable dir with an exclusive WAL writer.
        assert [h.file_id for h in ro2.search_audio(vec, min_score=0.1)] == [2]
        assert ro2._is_immutable is True
    finally:
        if wal_path.exists():
            wal_path.unlink()
        if shm_blocker.is_dir():
            shm_blocker.rmdir()

    assert ro2 is not None
    excl = sqlite3.connect(vec_dir / "index.sqlite3")
    try:
        excl.execute("PRAGMA locking_mode=EXCLUSIVE")
        excl.execute("PRAGMA journal_mode=WAL")
        with excl:
            excl.execute("UPDATE audio_rows SET active = 0 WHERE file_id = 2")
        with pytest.raises(sqlite3.OperationalError):
            ro2.search_audio(vec, min_score=0.1)
    finally:
        excl.close()

    # Once exclusive writer closes, ro2 self-heals to normal read-only and sees active=0.
    try:
        assert ro2.search_audio(vec, min_score=0.1) == []
        assert ro2._is_immutable is False
    finally:
        ro2.close()


# ---------------------------------------------------------------------------
# R5 Track B #11: Unopened locked vector index fast-fails without false deps msg
# ---------------------------------------------------------------------------


def test_r5_p2_11_remove_root_fast_fails_when_unopened_vector_index_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    _write_tone_wav(root_a / "alpha.wav", freq=440.0)
    _write_tone_wav(root_b / "beta.wav", freq=660.0)

    db_path = tmp_path / "locked_remove.sqlite3"
    store = LibraryStore(db_path)
    rid_a = store.add_root(root_a).id
    rid_b = store.add_root(root_b).id
    LibraryScanner(db_path).scan_root(rid_a)
    LibraryScanner(db_path).scan_root(rid_b)
    recs = {r.filename: r for r in store.query_page(offset=0, limit=10)}
    rec_a = recs["alpha.wav"]

    vec_dir = vector_dir_for_db(db_path, "small")
    seed = LibraryVectorIndex(vec_dir, profile="small")
    try:
        vec = np.zeros((1, 512), dtype=np.float32)
        vec[0, 0] = 1.0
        seed.append_audio_batch(
            [(rec_a.id, rec_a.mtime_ns)],
            [(rec_a.id, rec_a.mtime_ns, 0.0, 1.0)],
            vec,
        )
    finally:
        seed.close()

    # (a) LibraryVectorIndex(busy_timeout_ms=150) fast-fails on exclusive lock (< 1.0s).
    excl = sqlite3.connect(vec_dir / "index.sqlite3")
    try:
        excl.execute("PRAGMA locking_mode=EXCLUSIVE")
        excl.execute("PRAGMA journal_mode=WAL")
        with excl:
            excl.execute("UPDATE audio_rows SET end_sec = 0.9")

        t0 = time.monotonic()
        with pytest.raises(sqlite3.OperationalError):
            LibraryVectorIndex(vec_dir, profile="small", busy_timeout_ms=150)
        assert (time.monotonic() - t0) < 1.0

        # (b) Partial-mock BrowserWindow._remove_root fast-fails (< 1.5s), warns in status bar,
        #     and never misreports "依赖未安装".
        view = Mock()
        view._current_file = None
        view._active_sidebar = None
        view._ai_index = None
        view._location.root_id = None
        view._closing = False
        view._ai_mode = False
        view._ai_init_lock = threading.Lock()
        view._settings.ai_profile = "small"
        view._cancel_scan_for_root.return_value = True
        view.store = store
        for name in ("_ensure_ai_index", "_refresh_ai_coverage", "_apply_ai_coverage"):
            setattr(view, name, MethodType(getattr(BrowserWindow, name), view))

        t1 = time.monotonic()
        BrowserWindow._remove_root(view, rid_a)
        elapsed = time.monotonic() - t1

        assert elapsed < 1.5, f"_remove_root blocked main thread for {elapsed:.2f}s"
        assert store.get_root(rid_a) is None
        assert store.get_root(rid_b) is not None
        view.folder_tree.reload.assert_called_once()
        view._refresh_active_view.assert_called_once()
        assert view.statusBar.return_value.showMessage.call_count == 1
        warn_text = str(view.statusBar.return_value.showMessage.call_args.args[0])
        assert "占用" in warn_text and "待" in warn_text
        status_text = str(view.status_ai.setText.call_args.args[0])
        assert "占用" in status_text and "依赖未安装" not in status_text
        view.ai_index_btn.setEnabled.assert_called_with(True)
    finally:
        excl.close()
        store.close()

    # (c) Real BrowserWindow: locked unopened index on remove_root warns & stays responsive,
    #     and once the lock clears, coverage refresh auto-prunes the removed root's orphan row.
    db_real = tmp_path / "real_locked_remove.sqlite3"
    store_real = LibraryStore(db_real)
    rr_a = store_real.add_root(root_a).id
    rr_b = store_real.add_root(root_b).id
    LibraryScanner(db_real).scan_root(rr_a)
    LibraryScanner(db_real).scan_root(rr_b)
    real_recs = {r.filename: r for r in store_real.query_page(offset=0, limit=10)}
    real_a = real_recs["alpha.wav"]
    store_real.close()

    vec_dir_real = vector_dir_for_db(db_real, "large")
    seed_real = LibraryVectorIndex(vec_dir_real, profile="large")
    try:
        vec_l = np.zeros((1, 960), dtype=np.float32)
        vec_l[0, 0] = 1.0
        seed_real.append_audio_batch(
            [(real_a.id, real_a.mtime_ns)],
            [(real_a.id, real_a.mtime_ns, 0.0, 1.0)],
            vec_l,
        )
    finally:
        seed_real.close()

    create_app([])
    ctrl = AuditionController(rate=48000)
    fake_sink = _FakeSink()
    ctrl._sink = fake_sink
    ctrl._player._sink = fake_sink
    spot_stub = SimpleNamespace(
        status=lambda: SimpleNamespace(
            connected=False,
            track_name="",
            project_name="",
            cursor_sec=0.0,
            copy_imported_media=None,
            project_miscopts=None,
        )
    )
    excl_real = sqlite3.connect(vec_dir_real / "index.sqlite3")
    win: BrowserWindow | None = None
    try:
        excl_real.execute("PRAGMA locking_mode=EXCLUSIVE")
        excl_real.execute("PRAGMA journal_mode=WAL")
        with excl_real:
            excl_real.execute("UPDATE audio_rows SET end_sec = 0.9")

        win = BrowserWindow(
            db_real,
            audition=ctrl,
            spot_client=spot_stub,
            enable_agent_ipc=False,
        )
        _pump_qt(lambda: win.table_model.rowCount() == 2)

        t2 = time.monotonic()
        win._remove_root(rr_a)
        elapsed_real = time.monotonic() - t2
        assert elapsed_real < 1.5
        _pump_qt(lambda: win.table_model.rowCount() == 1)
        assert win.store.get_root(rr_a) is None
        assert win.table_model.record_at(0).filename == "beta.wav"
        assert "占用" in win.statusBar().currentMessage()
        assert "占用" in win.status_ai.text()
        assert "依赖未安装" not in win.status_ai.text()
        assert win.ai_index_btn.isEnabled() is True

        # Release external lock and expire cooldown -> coverage refresh opens & prunes orphans.
        excl_real.close()
        win._ai_index_retry_after = 0.0
        win._refresh_ai_coverage()
        _pump_qt(
            lambda: win._ai_index is not None
            and win._ai_index.indexed_audio_map() == {}
            and win.status_ai.text() == "AI 索引: 未建库",
            timeout=5.0,
        )

        # (d) Genuine ImportError still reports "依赖未安装" and disables ai_index_btn.
        import builtins

        real_import = builtins.__import__

        def _block_vector_store(name, *args, **kwargs):
            if name == "audiosearch.ai.vector_store":
                raise ImportError("simulated missing ai extra")
            return real_import(name, *args, **kwargs)

        prev_idx = win._ai_index
        win._ai_index = None
        win._ai_index_error_kind = None
        win._ai_index_retry_after = 0.0
        try:
            monkeypatch.setattr(builtins, "__import__", _block_vector_store)
            win._refresh_ai_coverage()
            assert win.status_ai.text() == "AI 索引: 依赖未安装"
            assert win.ai_index_btn.isEnabled() is False
        finally:
            monkeypatch.undo()
            win._ai_index = prev_idx
    finally:
        try:
            excl_real.close()
        except sqlite3.Error:
            pass
        if win is not None:
            win.close()
