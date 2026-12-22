"""Comprehensive isolated behavioral regression tests for Phase 3 hardening.

Covers:
1. Vector store cross-process locking (msvcrt.LK_NBLCK / fcntl), fsync, profile/model_id
   integrity validation, NaN/Inf rejection, batch dedup, mutation_rev cross-thread cache
   coherency, coverage_cache anti-poisoning, and close(skip_thread_ids=...) leak prevention.
2. Foreground-priority yielding InferenceCoordinator, shared encoder reuse, read-only
   loaded_models(), IPC thread connection cleanup, BrowserWindow closing/coverage guards,
   indexer cancellation/prefetch shutdown, EOF window trimming, and iterative OOM/CUDA guards.
3. Full Chinese/English query & negation regression matrix + ASCII word-boundary exclusions.
4. AI metadata enrichment (CN<->EN translation, only_empty, no-op dirty guard, 0-frame
   degradation, door.wav UCS ranking) + Find Similar large-pack pushdown & hidden filtering.
5. `small` AI profile full chain (HF cache probing, refs/main, config.json / settings.json,
   sqlite_fast coverage, worker-daemon --profile, and search_service._get_index reload).
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import wave
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from whistle_cli import cli as whistle_cli_mod
from whistle_cli import installer as installer_mod
from whistle_cli import ipc_client as ipc_client_mod
from whistle_cli.sqlite_fast import query_status_ro

from audiosearch.agent import setup_helper as setup_helper_mod
from audiosearch.agent.ipc_worker import WhistleIpcServer, write_global_cli_config
from audiosearch.agent.search_service import WhistleAgentService
from audiosearch.ai import indexer as indexer_mod
from audiosearch.ai import vector_store as vector_store_mod
from audiosearch.ai.indexer import (
    VectorIndexer,
    _read_windows_from_handle,
    resolve_hf_cache_root,
)
from audiosearch.ai.metadata_enrich import AiMetadataEnricher, translate_sound_text
from audiosearch.ai.query_rules import analyze_ai_query
from audiosearch.ai.search_engine import AiSearchEngine, _matches_exclusions
from audiosearch.ai.vector_store import LibraryVectorIndex, vector_dir_for_db
from audiosearch.inference import runtime as runtime_mod
from audiosearch.inference.clap2_encoder import (
    DEFAULT_CLAP2_MODEL,
    SMALL_CLAP2_MODEL,
    Clap2Encoder,
    Clap2EncoderConfig,
    snapshot_directory,
)
from audiosearch.inference.coordinator import InferenceCoordinator
from audiosearch.inference.qwen3_encoder import (
    DEFAULT_QWEN3_MODEL,
    Qwen3TextEncoder,
    Qwen3TextEncoderConfig,
)
from audiosearch.inference.spaces import EmbeddingSpace, l2_normalize
from audiosearch.library.scanner import LibraryScanner
from audiosearch.library.store import FileRecord, LibraryStore
from audiosearch.retrieval.query.interpret import interpret


def _unit_vec(dim: int, hot_idx: int, val: float = 1.0) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[hot_idx % dim] = val
    return v


def _write_wav(path: Path, seconds: float = 0.5, freq: float = 440.0, sr: int = 16_000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(round(sr * seconds))
    t = np.arange(frames, dtype=np.float32) / float(sr)
    pcm = (np.sin(2.0 * np.pi * freq * t) * 12000.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _make_record(
    filename: str,
    *,
    description: str = "",
    package: str = "",
    rel_path: str = "",
    embedded_text: str = "",
) -> FileRecord:
    return FileRecord(
        id=1,
        root_id=1,
        folder_id=1,
        root_path="C:/fake",
        rel_path=rel_path or filename,
        filename=filename,
        ext=".wav",
        size_bytes=1024,
        mtime_ns=100,
        duration_sec=1.0,
        sample_rate=48_000,
        channels=1,
        bit_depth=16,
        package=package,
        description=description,
        embedded_text=embedded_text,
        bext_json="{}",
        ixml_json="{}",
        is_available=True,
    )


# ---------------------------------------------------------------------------
# 1. Vector store cross-process lock, metadata validation, NaN/Inf, caches
# ---------------------------------------------------------------------------


def test_vector_store_concurrent_two_instances_and_subprocess_lock(tmp_path: Path) -> None:
    vec_dir = tmp_path / "vec_concurrent"
    idx_a = LibraryVectorIndex(vec_dir, profile="small")
    idx_b = LibraryVectorIndex(vec_dir, profile="small")
    try:
        # Part A: Two distinct instances concurrently appending text & audio batches
        errors: list[BaseException] = []

        def _writer(idx: LibraryVectorIndex, start_fid: int, count: int) -> None:
            try:
                for i in range(count):
                    fid = start_fid + i
                    v = _unit_vec(512, fid)
                    idx.append_text_batch([(fid, fid * 10, f"sha256:{fid:064x}")], v[None, :])
                    idx.append_audio_batch(
                        [(fid, fid * 10)],
                        [(fid, fid * 10, 0.0, 1.0)],
                        v[None, :],
                    )
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_writer, args=(idx_a, 1, 25))
        t2 = threading.Thread(target=_writer, args=(idx_b, 1001, 25))
        t1.start()
        t2.start()
        t1.join(timeout=15.0)
        t2.join(timeout=15.0)
        assert not errors
        assert idx_a.lock_path.is_file()
        assert idx_a.lock_path.stat().st_size >= 1
        assert idx_a.text_vec_path.stat().st_size == 50 * 512 * 2
        assert idx_a.audio_vec_path.stat().st_size == 50 * 512 * 2
        cov = idx_a.coverage(total_files=50)
        assert cov.text_files == 50
        assert cov.audio_files == 50

        # Part B: Real cross-process OS lock contention (child holds byte 0 for ~0.25s)
        lock_file = idx_a.lock_path
        ready_file = tmp_path / "lock_ready.flag"
        holder_code = (
            "import os, sys, time\n"
            "p = sys.argv[1]\n"
            "r = sys.argv[2]\n"
            "fh = open(p, 'r+b')\n"
            "fh.seek(0)\n"
            "if os.name == 'nt':\n"
            "    import msvcrt\n"
            "    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)\n"
            "else:\n"
            "    import fcntl\n"
            "    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            "open(r, 'w').write('ok')\n"
            "time.sleep(0.25)\n"
            "if os.name == 'nt':\n"
            "    fh.seek(0)\n"
            "    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)\n"
            "else:\n"
            "    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)\n"
            "fh.close()\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", holder_code, str(lock_file), str(ready_file)]
        )
        try:
            deadline = time.monotonic() + 5.0
            while not ready_file.is_file() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert ready_file.is_file()

            t0 = time.perf_counter()
            idx_a.append_text_batch([(9999, 1, "sha256:" + "f" * 64)], _unit_vec(512, 9)[None, :])
            waited = time.perf_counter() - t0
            assert waited >= 0.15
        finally:
            proc.wait(timeout=5.0)
        assert idx_a.coverage(total_files=51).text_files == 51
    finally:
        idx_a.close()
        idx_b.close()


def test_vector_store_profile_dim_model_id_validation_and_legacy_backfill(tmp_path: Path) -> None:
    vec_dir = tmp_path / "vec_large"
    large_idx = LibraryVectorIndex(vec_dir, profile="large")
    large_idx.append_text_batch([(1, 1, "h1")], _unit_vec(512, 0)[None, :])
    large_idx.close()

    # Opening a `large` (960d audio) directory as `small` (512d) MUST fail fast with ValueError
    with pytest.raises(ValueError, match="Incompatible vector index"):
        LibraryVectorIndex(vec_dir, profile="small")

    # Legacy index missing *_model_id but matching profile/dims is backfilled seamlessly
    legacy_dir = tmp_path / "vec_legacy"
    idx = LibraryVectorIndex(legacy_dir, profile="small")
    conn = idx._conn()
    with conn:
        conn.execute(
            "DELETE FROM index_meta WHERE key IN ('text_model_id', 'audio_model_id')"
        )
    idx.close()

    reopened = LibraryVectorIndex(legacy_dir, profile="small")
    try:
        meta = {
            str(r["key"]): str(r["value"])
            for r in reopened._conn().execute("SELECT key, value FROM index_meta").fetchall()
        }
        assert meta["text_model_id"] == DEFAULT_QWEN3_MODEL
        assert meta["audio_model_id"] == SMALL_CLAP2_MODEL
    finally:
        reopened.close()

    # Tampered model_id triggers mismatch error
    tampered = LibraryVectorIndex(legacy_dir, profile="small")
    with tampered._conn() as conn:
        conn.execute(
            "UPDATE index_meta SET value = 'other/model' WHERE key = 'audio_model_id'"
        )
    tampered.close()
    with pytest.raises(ValueError, match="audio_model_id"):
        LibraryVectorIndex(legacy_dir, profile="small")


def test_nan_inf_rejection_and_batch_dedup(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        l2_normalize(np.array([[1.0, np.nan, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        l2_normalize(np.array([[1.0, np.inf, 0.0]], dtype=np.float32))

    idx = LibraryVectorIndex(tmp_path / "vec_nan", profile="small")
    try:
        bad_nan = np.zeros((1, 512), dtype=np.float32)
        bad_nan[0, 0] = np.nan
        bad_inf = np.zeros((1, 512), dtype=np.float32)
        bad_inf[0, 0] = np.inf

        with pytest.raises(ValueError, match="non-finite"):
            idx.append_text_batch([(1, 1, "h")], bad_nan)
        with pytest.raises(ValueError, match="non-finite"):
            idx.append_audio_batch([(1, 1)], [(1, 1, 0.0, 1.0)], bad_inf)
        assert idx.text_vec_path.stat().st_size == 0
        assert idx.audio_vec_path.stat().st_size == 0

        # Batch dedup keeps LAST vector for duplicate file_id
        v_first = _unit_vec(512, 1)
        v_last = _unit_vec(512, 2)
        written = idx.append_text_batch(
            [(7, 100, "h1"), (8, 100, "h2"), (7, 101, "h3")],
            np.stack([v_first, _unit_vec(512, 3), v_last]),
        )
        assert written == 2
        assert idx.search_text(v_first, min_score=0.5) == []
        hits = idx.search_text(v_last, min_score=0.5)
        assert [fid for fid, _ in hits] == [7]

        # Audio batch preserves legitimate multi-window files while deduplicating repeats
        written_a = idx.append_audio_batch(
            [(7, 100), (7, 101)],
            [
                (7, 100, 0.0, 5.0),
                (7, 101, 0.0, 10.0),
                (7, 101, 10.0, 20.0),
                (7, 101, 10.0, 20.0),
            ],
            np.stack(
                [_unit_vec(512, 0), _unit_vec(512, 4), _unit_vec(512, 5), _unit_vec(512, 6)]
            ),
        )
        assert written_a == 2
        assert idx.search_audio(_unit_vec(512, 0), min_score=0.5) == []
        assert idx.search_audio(_unit_vec(512, 5), min_score=0.5) == []
        assert [m.file_id for m in idx.search_audio(_unit_vec(512, 6), min_score=0.5)] == [7]

        # Interleaved multi-window audio batch must preserve all windows for each file
        written_interleaved = idx.append_audio_batch(
            [(1, 100), (2, 100)],
            [
                (1, 100, 0.0, 10.0),
                (2, 100, 0.0, 10.0),
                (1, 100, 10.0, 20.0),
            ],
            np.stack([_unit_vec(512, 10), _unit_vec(512, 11), _unit_vec(512, 12)]),
        )
        assert written_interleaved == 3
        assert [m.file_id for m in idx.search_audio(_unit_vec(512, 10), min_score=0.5)] == [1]
        assert [m.file_id for m in idx.search_audio(_unit_vec(512, 11), min_score=0.5)] == [2]
        assert [m.file_id for m in idx.search_audio(_unit_vec(512, 12), min_score=0.5)] == [1]
    finally:
        idx.close()


def test_mutation_rev_cross_thread_cache_coverage_anti_poison_and_skip_close(
    tmp_path: Path,
) -> None:
    vec_dir = tmp_path / "vec_rev"
    shared = LibraryVectorIndex(vec_dir, profile="small")
    try:
        # 1. R2-AI-1: Thread A caches empty state (mutation_rev=0)
        assert shared.coverage(10).text_files == 0
        assert shared.search_text(_unit_vec(512, 0), min_score=0.5) == []

        # External writer instance appends 5 files -> bumps mutation_rev
        ext = LibraryVectorIndex(vec_dir, profile="small")
        try:
            ext.append_text_batch(
                [(i + 1, 100, f"h{i}") for i in range(5)],
                np.stack([_unit_vec(512, 0) for _ in range(5)]),
            )
        finally:
            ext.close()

        # Brand-new Thread B (fresh SQLite connection!) must NEVER hit Thread A's stale cache
        seen_b: dict[str, Any] = {}

        def _thread_b() -> None:
            try:
                seen_b["cov"] = shared.coverage(10).text_files
                seen_b["hits"] = len(shared.search_text(_unit_vec(512, 0), min_score=0.5))
            finally:
                shared.close_current_thread()

        tb = threading.Thread(target=_thread_b)
        tb.start()
        tb.join(timeout=5.0)
        assert seen_b == {"cov": 5, "hits": 5}

        # 2. AI-3: Concurrent deactivation during coverage() must NOT poison coverage_cache
        ext2 = LibraryVectorIndex(vec_dir, profile="small")
        try:
            # Force persisted cache miss first
            with shared._conn() as conn:
                shared._clear_persisted_coverage(conn)
            shared._coverage_cache = None

            orig_max_sig = shared._max_row_sig
            deactivated_once = {"done": False}

            def _hooked_max_sig(conn):
                sig = orig_max_sig(conn)
                if not deactivated_once["done"]:
                    deactivated_once["done"] = True
                    # Mutate via external instance mid-coverage()!
                    ext2.deactivate_file_ids([1, 2, 3])
                return sig

            shared._max_row_sig = _hooked_max_sig  # type: ignore[method-assign]
            try:
                _ = shared.coverage(10)
            finally:
                shared._max_row_sig = orig_max_sig  # type: ignore[method-assign]
        finally:
            ext2.close()

        # Reopening fresh instance must report exact active count = 2 (NOT poisoned 5!)
        fresh = LibraryVectorIndex(vec_dir, profile="small")
        try:
            assert fresh.coverage(10).text_files == 2
        finally:
            fresh.close()

        # 3. LIB-4 / AI-22(3): close(skip_thread_ids=...) preserves skipped thread's local conn
        ready_ev = threading.Event()
        proceed_ev = threading.Event()
        result_c: dict[str, Any] = {}

        def _thread_c() -> None:
            result_c["tid"] = threading.get_ident()
            c1 = shared._conn()
            result_c["c1_id"] = id(c1)
            ready_ev.set()
            assert proceed_ev.wait(timeout=5.0)
            c2 = shared._conn()
            result_c["c2_id"] = id(c2)
            result_c["conns_len_while_alive"] = len(shared._conns)
            shared.close_current_thread()
            result_c["conns_len_after_cleanup"] = len(shared._conns)

        tc = threading.Thread(target=_thread_c)
        tc.start()
        assert ready_ev.wait(timeout=5.0)
        shared.close(skip_thread_ids={result_c["tid"]})
        proceed_ev.set()
        tc.join(timeout=5.0)
        assert result_c["c1_id"] == result_c["c2_id"]
        assert result_c["conns_len_while_alive"] == 1
        assert result_c["conns_len_after_cleanup"] == 0
    finally:
        shared.close()


# ---------------------------------------------------------------------------
# 2. Foreground-priority yielding concurrency, indexer cancel, OOM & runtime
# ---------------------------------------------------------------------------


def test_inference_coordinator_foreground_preempts_background_and_shares_encoder(
    tmp_path: Path,
) -> None:
    sfx = tmp_path / "sfx"
    for i in range(6):
        _write_wav(sfx / f"clip_{i:02d}.wav", seconds=0.4)
    db_path = tmp_path / "coord.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx)
    LibraryScanner(db_path).scan_root(root.id)
    recs = next(store.iter_files_for_indexing())

    vec_dir = vector_dir_for_db(db_path, "small")
    seed_idx = LibraryVectorIndex(vec_dir, profile="small")
    seed_idx.append_text_batch(
        [(recs[0].id, recs[0].mtime_ns, "seed_hash")],
        _unit_vec(512, 0)[None, :],
    )

    coord = InferenceCoordinator()
    batch1_entered = threading.Event()
    events: list[str] = []
    guard = threading.Lock()
    active_counter = {"cur": 0, "max": 0, "loads": 0, "bg_batches": 0}

    class _SlowSharedTextEncoder:
        def load(self) -> None:
            with guard:
                active_counter["loads"] += 1

        def encode_documents(self, texts, *, batch_size=None):
            with guard:
                active_counter["cur"] += 1
                active_counter["max"] = max(active_counter["max"], active_counter["cur"])
                active_counter["bg_batches"] += 1
                b_num = active_counter["bg_batches"]
                events.append(f"bg_start_{b_num}")
            if b_num == 1:
                batch1_entered.set()
            try:
                time.sleep(0.05)
                return np.stack([_unit_vec(512, 0) for _ in texts], axis=0)
            finally:
                with guard:
                    active_counter["cur"] -= 1
                    events.append(f"bg_end_{b_num}")

        def encode_queries(self, texts):
            with guard:
                active_counter["cur"] += 1
                active_counter["max"] = max(active_counter["max"], active_counter["cur"])
                events.append("fg_start")
            try:
                time.sleep(0.01)
                return np.stack([_unit_vec(512, 0) for _ in texts], axis=0)
            finally:
                with guard:
                    active_counter["cur"] -= 1
                    events.append("fg_end")

    shared_enc = _SlowSharedTextEncoder()
    # Pre-seed shared encoder in coordinator so both indexer and engine reuse it
    with coord.foreground_slot():
        coord.acquire_text_encoder(
            model_id=DEFAULT_QWEN3_MODEL,
            mrl_dim=512,
            cache_root=None,
            factory=lambda: shared_enc,
        )

    indexer = VectorIndexer(
        db_path,
        profile="small",
        hf_cache_root=None,
        coordinator=coord,
    )
    # Align cache_root key with coordinator registration above
    indexer.hf_cache_root = None

    engine = AiSearchEngine(
        store,
        seed_idx,
        hf_cache_root=None,
        coordinator=coord,
    )
    engine.hf_cache_root = None

    bg_errors: list[BaseException] = []

    def _run_bg() -> None:
        try:
            indexer.run(text_only=True, text_batch_size=1)
        except BaseException as exc:
            bg_errors.append(exc)

    bg_thread = threading.Thread(target=_run_bg, daemon=True)
    bg_thread.start()
    try:
        assert batch1_entered.wait(timeout=3.0)
        t_fg = time.perf_counter()
        resp = engine.search_semantic("boom", text_min_score=0.1)
        fg_elapsed = time.perf_counter() - t_fg

        assert len(resp.hits) >= 1
        assert fg_elapsed < 0.30
        bg_thread.join(timeout=5.0)
        assert not bg_errors
        assert active_counter["max"] == 1
        assert active_counter["loads"] == 1
        # Foreground MUST have preempted before all 6 background batches finished
        fg_idx = events.index("fg_start")
        last_bg_start = events.index("bg_start_6")
        assert fg_idx < last_bg_start
    finally:
        indexer.cancel()
        bg_thread.join(timeout=3.0)
        engine.close()
        coord.close_all()
        seed_idx.close()
        store.close()


def test_agent_loaded_models_read_only_and_ipc_thread_cleanup(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "library.sqlite3"
    store = LibraryStore(db_path)
    calls = {"engine": 0, "index": 0}

    def _boom_engine():
        calls["engine"] += 1
        raise AssertionError("loaded_models must never initialize AI engine")

    def _boom_index():
        calls["index"] += 1
        raise AssertionError("loaded_models must never initialize AI index")

    service = WhistleAgentService(
        db_path,
        store=store,
        engine_getter=_boom_engine,
        index_getter=_boom_index,
        engine_peek=lambda: None,
        index_peek=lambda: None,
        owner="desktop",
    )
    server = WhistleIpcServer(service)
    try:
        assert service.loaded_models() == []
        server.start_background()
        assert server._thread is not None
        ipc_tid = server._thread.ident
        assert calls == {"engine": 0, "index": 0}
        # Force a DB query on the IPC thread via status/ping or direct store use
        req_path = server.ipc_dir / "chk_status.req.json"
        res_path = server.ipc_dir / "chk_status.res.json"
        req_path.write_text(
            json.dumps({"id": "chk_status", "action": "ping"}), encoding="utf-8"
        )
        deadline = time.monotonic() + 3.0
        while not res_path.is_file() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert res_path.is_file()
        assert calls == {"engine": 0, "index": 0}
        server.stop(timeout=2.0)
        # After serve_forever exits, IPC thread's SQLite connection must be closed & untracked
        remaining_tids = {tid for tid, _ in store._conns}
        assert ipc_tid not in remaining_tids

        # When desktop external getters return None (closing/unavailable), never fall through
        # to private index/engine construction without InferenceCoordinator.
        closing_svc = WhistleAgentService(
            db_path,
            store=store,
            engine_getter=lambda: None,
            index_getter=lambda: None,
            engine_peek=lambda: None,
            index_peek=lambda: None,
            owner="desktop",
        )
        with pytest.raises(RuntimeError, match="unavailable or shutting down"):
            closing_svc._get_index()
        with pytest.raises(RuntimeError, match="unavailable or shutting down"):
            closing_svc._get_engine()
        assert closing_svc._index is None
        assert closing_svc._engine is None
    finally:
        server.stop()
        store.close()


def test_browser_window_closing_guards_and_coverage_during_indexing(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QObject, Signal

    from audiosearch.browser.main_window import BrowserWindow, create_app

    class _StubAudition(QObject):
        positionChanged = Signal(int, float)
        stateChanged = Signal(str)
        failed = Signal(str)
        output_rate_hz = 48000
        device_error = None
        state = "empty"
        position_seconds = 0.0
        current_file_id = None

        def set_volume_db(self, _db: float) -> None:
            return None

        def set_loop(self, _e: bool) -> None:
            return None

        def set_selection(self, _s) -> None:
            return None

        def set_pitch_rate(self, _p: float, _r: float) -> None:
            return None

        def set_preserve_pitch(self, _e: bool) -> None:
            return None

        def stop(self) -> None:
            return None

        def close(self) -> None:
            return None

    create_app([])
    db_path = tmp_path / "ui_guards.sqlite3"
    LibraryStore(db_path).close()
    win = BrowserWindow(db_path, audition=_StubAudition(), enable_agent_ipc=False)
    try:
        # Simulate active indexing thread when delayed _on_ai_coverage_ready arrives
        stop_dummy = threading.Event()
        dummy_th = threading.Thread(target=lambda: stop_dummy.wait(2.0), daemon=True)
        dummy_th.start()
        win._ai_index_thread = dummy_th
        win.status_ai.setText("AI 建库中 42%")
        prune_called = {"n": 0}
        win._schedule_ai_orphan_prune = lambda: prune_called.__setitem__(  # type: ignore[method-assign]
            "n", prune_called["n"] + 1
        )
        fake_cov = SimpleNamespace(
            overall_percent=100.0, text_files=99, audio_files=99, audio_windows=99
        )
        win._on_ai_coverage_ready(fake_cov, 10)
        assert win._last_ai_coverage is fake_cov
        assert win.status_ai.text() == "AI 建库中 42%"
        assert prune_called["n"] == 0
        stop_dummy.set()
        dummy_th.join(timeout=2.0)

        # When _closing is True, _ensure_ai_index and _ensure_ai_engine MUST return None
        win._ai_index = None
        win._ai_engine = None
        win._closing = True
        assert win._ensure_ai_index() is None
        assert win._ensure_ai_engine() is None
        win._closing = False
    finally:
        win.close()


def test_indexer_cancel_before_load_waits_for_prefetch_and_eof_window_trimming(
    tmp_path: Path,
) -> None:
    sfx = tmp_path / "sfx"
    for i in range(4):
        _write_wav(sfx / f"a_{i}.wav", seconds=0.5)
    db_path = tmp_path / "idx_cancel.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx)
    LibraryScanner(db_path).scan_root(root.id)
    store.close()

    # 1. Negative limit rejected
    with pytest.raises(ValueError, match="limit"):
        VectorIndexer(db_path, profile="small").run(limit=-1)

    # 2. Pre-cancelled indexer never loads models
    loads = {"text": 0, "audio": 0}

    class _TrackLoadEncoder:
        def __init__(self, kind: str) -> None:
            self.kind = kind

        def load(self) -> None:
            loads[self.kind] += 1

    pre_cancelled = VectorIndexer(
        db_path,
        profile="small",
        text_encoder=_TrackLoadEncoder("text"),
        audio_encoder=_TrackLoadEncoder("audio"),
    )
    pre_cancelled.cancel()
    rep0 = pre_cancelled.run()
    assert rep0.status == "cancelled"
    assert loads == {"text": 0, "audio": 0}

    # 3. Cancelling during audio prefetch waits for workers before closing encoder (AI-6)
    closed_flag = threading.Event()
    prepare_after_close = {"count": 0}
    first_prepare_started = threading.Event()

    class _SlowPrefetchAudioEncoder:
        def load(self) -> None:
            return None

        def prepare_audio_item(self, wav, sr):
            first_prepare_started.set()
            time.sleep(0.06)
            if closed_flag.is_set():
                prepare_after_close["count"] += 1
            return {"patches": np.ones((4, 4), dtype=np.float32)}

        def encode_prepared(self, prepared, *, batch_size=None):
            return np.stack([_unit_vec(512, 0) for _ in prepared], axis=0)

        def close(self) -> None:
            closed_flag.set()

    # Force owns_audio_encoder=True path by monkeypatching Clap2Encoder
    idx_cancel = VectorIndexer(db_path, profile="small")
    orig_clap = indexer_mod.Clap2Encoder
    indexer_mod.Clap2Encoder = lambda _cfg: _SlowPrefetchAudioEncoder()  # type: ignore[assignment]
    try:

        def _cancel_soon() -> None:
            assert first_prepare_started.wait(timeout=20.0)
            idx_cancel.cancel()

        ct = threading.Thread(target=_cancel_soon, daemon=True)
        ct.start()
        rep = idx_cancel.run(audio_only=True, prefetch_workers=2, audio_window_batch_size=1)
        ct.join(timeout=20.0)
        assert rep.status == "cancelled"
        assert closed_flag.is_set()
        assert prepare_after_close["count"] == 0
    finally:
        indexer_mod.Clap2Encoder = orig_clap

    # 4. R2-AI-6: _read_windows_from_handle skips trailing EOF windows without zero-padding
    class _ShortTrackHandle:
        samplerate = 16_000

        def __init__(self) -> None:
            self._pos = 0
            self._real_frames = 5 * 16_000  # real audio is only 5s

        def __len__(self) -> int:
            return 20 * 16_000  # header claims 20s

        def seek(self, frame: int) -> None:
            self._pos = frame

        def read(self, n: int, dtype="float32", always_2d=True) -> np.ndarray:
            if self._pos >= self._real_frames:
                return np.zeros((0, 1), dtype=np.float32)
            avail = min(n, self._real_frames - self._pos)
            self._pos += avail
            return np.full((avail, 1), 0.25, dtype=np.float32)

    wins = [(0.0, 10.0), (5.0, 15.0), (10.0, 20.0)]
    segs, sr = _read_windows_from_handle(_ShortTrackHandle(), wins)
    assert sr == 16_000
    assert len(segs) == 1
    assert wins == [(0.0, 10.0)]
    assert float(np.max(np.abs(segs[0]))) > 0.2

    # First window reading 0 frames raises so decode_audio_windows_mono can fall back
    class _EmptyFirstWindowHandle:
        samplerate = 16_000

        def __len__(self) -> int:
            return 16_000

        def seek(self, _frame: int) -> None:
            return None

        def read(self, _n: int, dtype="float32", always_2d=True) -> np.ndarray:
            return np.zeros((0, 1), dtype=np.float32)

    with pytest.raises(RuntimeError, match="Empty audio read"):
        _read_windows_from_handle(_EmptyFirstWindowHandle(), [(0.0, 1.0)])


def test_oom_iterative_retry_mrl_validation_and_cuda_fallback_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. CLAP2 encode_prepared & encode_texts handle text RuntimeError("out of memory") iteratively
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr
            self.shape = arr.shape

        def to(self, _device, non_blocking=False):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

    empty_calls = {"n": 0}
    text_sizes: list[int] = []
    audio_sizes: list[int] = []

    class _FakeCuda:
        OutOfMemoryError = type("_FakeOom", (RuntimeError,), {})

        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def empty_cache() -> None:
            empty_calls["n"] += 1

    class _FakeModel:
        def parameters(self):
            yield SimpleNamespace(device="cuda:0")

        def encode_audio(self, batch, normalize=True):
            n = batch["patches"].arr.shape[0]
            audio_sizes.append(n)
            if n > 2:
                raise RuntimeError("CUDA out of memory while allocating workspace")
            out = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n, 1))
            return _FakeTensor(out)

        def encode_text(self, tokens, normalize=True):
            n = tokens.arr.shape[0]
            text_sizes.append(n)
            if n > 2:
                raise RuntimeError("RuntimeError: out of memory")
            out = np.tile(np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32), (n, 1))
            return _FakeTensor(out)

    fake_torch = SimpleNamespace(
        cuda=_FakeCuda(),
        inference_mode=nullcontext,
        nn=SimpleNamespace(
            utils=SimpleNamespace(
                rnn=SimpleNamespace(
                    pad_sequence=lambda items, batch_first=True: _FakeTensor(
                        np.stack([it.arr for it in items], axis=0)
                    )
                )
            )
        ),
    )

    c_enc = Clap2Encoder(Clap2EncoderConfig(batch_size=4))
    c_enc._torch = fake_torch
    c_enc._model = _FakeModel()
    c_enc._transform = object()
    c_enc._tokenizer = lambda texts: _FakeTensor(np.zeros((len(texts), 3), dtype=np.int64))
    c_enc.space = EmbeddingSpace("clap2", "rev", "audio", "v1", 4, True)

    prepared = [{"patches": _FakeTensor(np.ones((2, 2), dtype=np.float32))} for _ in range(4)]
    a_vecs = c_enc.encode_prepared(prepared, batch_size=4)
    assert a_vecs.shape == (4, 4)
    assert audio_sizes == [4, 2, 2]
    assert empty_calls["n"] == 1

    t_vecs = c_enc.encode_texts(["a", "b", "c", "d"], batch_size=4)
    assert t_vecs.shape == (4, 4)
    assert text_sizes == [4, 2, 2]
    assert empty_calls["n"] == 2

    # 2. Qwen3 validates mrl_dim BEFORE moving model to device (AI-22(1))
    moved_to_device = {"called": False}

    class _DummyHfModel:
        config = SimpleNamespace(hidden_size=16)

        def eval(self):
            return self

        def to(self, _dev):
            moved_to_device["called"] = True
            return self

    snap = tmp_path / "hf" / "hub" / "models--Qwen--Qwen3-Embedding-0.6B" / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")

    q_enc = Qwen3TextEncoder(
        Qwen3TextEncoderConfig(device="cpu", mrl_dim=999, cache_root=tmp_path / "hf")
    )
    monkeypatch.setattr(
        "audiosearch.inference.qwen3_encoder.require_torch", lambda: SimpleNamespace()
    )
    monkeypatch.setattr(
        "audiosearch.inference.qwen3_encoder.require_transformers",
        lambda: SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *_a, **_kw: object()),
            AutoModel=SimpleNamespace(from_pretrained=lambda *_a, **_kw: _DummyHfModel()),
        ),
    )
    with pytest.raises(ValueError, match="invalid MRL dimension"):
        q_enc.load()
    assert moved_to_device["called"] is False
    assert q_enc._model is None

    # 3. AI-22(2) & R2-AI-10: peak_memory None-safe, broken CUDA close safe, cache reset clears VS
    rss_seq = iter([None, 2048])
    monkeypatch.setattr(runtime_mod, "_rss_bytes", lambda: next(rss_seq))

    class _ExplodingCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def empty_cache() -> None:
            raise RuntimeError("no kernel image")

        @staticmethod
        def reset_peak_memory_stats() -> None:
            raise RuntimeError("no kernel image")

        @staticmethod
        def max_memory_allocated() -> int:
            raise RuntimeError("no kernel image")

        @staticmethod
        def synchronize() -> None:
            raise RuntimeError("no kernel image")

    broken_torch = SimpleNamespace(
        float32="float32",
        cuda=_ExplodingCuda(),
        ones=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("no kernel image")),
    )
    runtime_mod.reset_cuda_probe_cache()
    monkeypatch.setattr(runtime_mod, "require_torch", lambda: broken_torch)
    monkeypatch.setitem(sys.modules, "torch", broken_torch)
    try:
        vector_store_mod._CUDA_TORCH_CACHE = (True, broken_torch)
        runtime_mod.reset_cuda_probe_cache()
        assert vector_store_mod._CUDA_TORCH_CACHE is None

        with runtime_mod.peak_memory():
            pass
        assert runtime_mod.last_peak()["rss_peak_bytes"] == 2048
        assert runtime_mod.last_peak()["gpu_peak_bytes"] is None
        runtime_mod.release_memory()
        meter = runtime_mod.ResourceMeter("test")
        meter.reset_gpu_peak()
        assert meter.sample_gpu() is None
        q_enc.close()
        c_enc.close()
    finally:
        runtime_mod.reset_cuda_probe_cache()


# ---------------------------------------------------------------------------
# 3. Full Chinese / English query & negation regression matrix
# ---------------------------------------------------------------------------


def test_query_rules_and_interpret_full_regression_matrix() -> None:
    # Single-char "别" left-boundary protection (AI-5)
    p_loud = analyze_ai_query("特别响的爆炸")
    assert p_loud.hard_exclusions == ()
    assert "explosion" in p_loud.audio_prompt.casefold()
    assert "特别响" in p_loud.positive_text_query

    for benign in ("识别语音", "区别", "告别", "类别", "木头 分别 爆炸", "别人的声音", "别致"):
        assert analyze_ai_query(benign).hard_exclusions == (), benign

    # Real "别" negations still work!
    p_bie1 = analyze_ai_query("别放金属")
    assert p_bie1.positive_text_query == ""
    assert p_bie1.audio_prompt == ""
    assert "metal" in p_bie1.hard_exclusions

    p_bie2 = analyze_ai_query("爆炸 别加人声")
    assert p_bie2.positive_text_query == "爆炸"
    assert "explosion" in p_bie2.audio_prompt.casefold()
    assert "voice" in p_bie2.hard_exclusions

    # Chinese negation with space & "不是"/"不需要"/"不带" (R2-AI-2, R2-AI-3)
    p_space_only = analyze_ai_query("不要 人声")
    assert p_space_only.positive_text_query == ""
    assert p_space_only.audio_prompt == ""
    assert "voice" in p_space_only.hard_exclusions

    p_space_pos = analyze_ai_query("爆炸 排除 人声")
    assert p_space_pos.positive_text_query == "爆炸"
    assert "voice" in p_space_pos.hard_exclusions

    p_not_metal = analyze_ai_query("不是金属")
    assert p_not_metal.positive_text_query == ""
    assert "metal" in p_not_metal.hard_exclusions

    for pure_cn in ("不需要金属", "不带金属"):
        p_neg = analyze_ai_query(pure_cn)
        assert p_neg.positive_text_query == "", pure_cn
        assert p_neg.audio_prompt == "", pure_cn
        assert "metal" in p_neg.hard_exclusions, pure_cn

    # Space-separated multiple negations (R2-AI-3)
    p_multi_cn = analyze_ai_query("爆炸 不要金属 不要人声")
    assert p_multi_cn.positive_text_query == "爆炸"
    assert "explosion" in p_multi_cn.audio_prompt.casefold()
    assert "metal" in p_multi_cn.hard_exclusions
    assert "voice" in p_multi_cn.hard_exclusions

    p_multi_en = analyze_ai_query("explosion without metal without voice")
    assert p_multi_en.positive_text_query == "explosion"
    assert "explosion" in p_multi_en.audio_prompt.casefold()
    assert "metal" in p_multi_en.hard_exclusions
    assert "voice" in p_multi_en.hard_exclusions

    # Relative Chinese exclusions closing at 的 (AI-10, R2-AI-3)
    p_rel1 = analyze_ai_query("不含金属的木头敲击 脚步")
    assert "木头敲击" in p_rel1.positive_text_query
    assert "脚步" in p_rel1.positive_text_query
    assert "wood" in p_rel1.audio_prompt.casefold()
    assert "footsteps" in p_rel1.audio_prompt.casefold()
    assert "metal" in p_rel1.hard_exclusions

    p_rel2 = analyze_ai_query("不要金属的木头敲击")
    assert p_rel2.positive_text_query == "木头敲击"
    assert "wood" in p_rel2.audio_prompt.casefold()
    assert "knock" in p_rel2.audio_prompt.casefold()
    assert "metal" in p_rel2.hard_exclusions

    # English negation articles, pure exclusion, negative dB, unclosed quote (R2-AI-2, AI-10)
    p_not_a = analyze_ai_query("explosion not a loop")
    assert p_not_a.positive_text_query == "explosion"
    assert "explosion" in p_not_a.audio_prompt.casefold()
    assert "loop" in p_not_a.hard_exclusions
    assert "a" not in p_not_a.hard_exclusions

    p_not_the = analyze_ai_query("wood not the metal")
    assert "metal" in p_not_the.hard_exclusions
    assert "the" not in p_not_the.hard_exclusions

    p_not_too = analyze_ai_query("fire not too loud")
    assert "loud" in p_not_too.hard_exclusions
    assert "too" not in p_not_too.hard_exclusions

    p_not_so_upper = analyze_ai_query("explosion NOT so loud")
    assert p_not_so_upper.positive_text_query == "explosion"
    assert "loud" in p_not_so_upper.hard_exclusions
    assert "so" not in p_not_so_upper.hard_exclusions
    assert "loud" not in p_not_so_upper.audio_prompt.casefold()

    p_not_multi_sw = analyze_ai_query("explosion NOT a very loud")
    assert p_not_multi_sw.positive_text_query == "explosion"
    assert "loud" in p_not_multi_sw.hard_exclusions
    assert "loud" not in p_not_multi_sw.audio_prompt.casefold()

    p_pure_en = analyze_ai_query("without metal")
    assert p_pure_en.positive_text_query == ""
    assert p_pure_en.audio_prompt == ""
    assert p_pure_en.hard_exclusions == ("metal",)

    p_db = analyze_ai_query("Fire -12dB")
    assert p_db.hard_exclusions == ()
    assert "-12dB" in p_db.positive_text_query

    p_unclosed = analyze_ai_query('-"fire')
    assert p_unclosed.hard_exclusions == ("fire",)

    # ASCII word-boundary exclusion matching (AI-9)
    p_ice = analyze_ai_query("ui 不要冰")
    assert "ice" in p_ice.hard_exclusions
    rec_voice_notice = _make_record("voice_notice.wav", rel_path="ui/voice_notice.wav")
    rec_ui_ice = _make_record("ui_ice_hit.wav", rel_path="ui/ui_ice_hit.wav")
    assert _matches_exclusions(rec_voice_notice, p_ice.hard_exclusions) is False
    assert _matches_exclusions(rec_ui_ice, p_ice.hard_exclusions) is True
    assert _matches_exclusions(_make_record("train.wav"), ("rain",)) is False
    assert _matches_exclusions(_make_record("window.wav"), ("wind",)) is False
    assert _matches_exclusions(_make_record("chair.wav"), ("air",)) is False

    # Single-char noun & filler anti-adhesion + recursive _accepted_match (R2-AI-9)
    r_mic = interpret("麦克风")
    assert "wind" not in " ".join(r_mic.audio_descriptions)
    assert "麦克风" in r_mic.omitted_spans

    r_alarm = interpret("闹钟")
    assert "gong" not in " ".join(r_alarm.audio_descriptions)
    assert "闹钟" in r_alarm.omitted_spans

    r_rocket = interpret("火箭")
    assert "fire" not in " ".join(r_rocket.audio_descriptions)
    assert "arrow" not in " ".join(r_rocket.audio_descriptions)
    assert "火箭" in r_rocket.omitted_spans

    r_tape = interpret("磁带")
    assert "带" not in r_tape.dropped_fillers
    assert "磁带" in r_tape.omitted_spans

    r_belt = interpret("传送带")
    assert "带" not in r_belt.dropped_fillers
    assert "带" in r_belt.omitted_spans

    r_chord = interpret("和弦")
    assert "和" not in r_chord.dropped_fillers
    assert "和弦" in r_chord.omitted_spans

    r_recoil = interpret("后坐力")
    assert "后" not in r_recoil.dropped_fillers
    assert "后坐力" in r_recoil.omitted_spans

    r_chain = interpret("甲冰风乙")
    assert r_chain.omitted_spans == ("甲冰风乙",)

    # Pre-normalization & interpret _TERM_MAP["八位"] boundary protection (R2-AI-9)
    p_28 = analyze_ai_query("28位 爆炸")
    assert "eight-bit" not in p_28.audio_prompt.casefold()
    assert "explosion" in p_28.audio_prompt.casefold()

    p_pos = analyze_ai_query("8 位置")
    assert "eight-bit" not in p_pos.audio_prompt.casefold()

    p_18bit = analyze_ai_query("十八位 爆炸")
    assert "8-bit" not in p_18bit.audio_prompt.casefold()
    assert "eight-bit" not in p_18bit.audio_prompt.casefold()
    assert "explosion" in p_18bit.audio_prompt.casefold()
    assert "十八位" in interpret("十八位 爆炸").omitted_spans

    for benign_bit in ("八位置 爆炸", "八位数 爆炸"):
        p_b = analyze_ai_query(benign_bit)
        assert "8-bit" not in p_b.audio_prompt.casefold(), benign_bit
        assert "eight-bit" not in p_b.audio_prompt.casefold(), benign_bit

    assert "8-bit" in " ".join(interpret("复古八位像素").audio_descriptions).casefold()


# ---------------------------------------------------------------------------
# 4. Metadata enrich & Find Similar large-pack pushdown + hidden filtering
# ---------------------------------------------------------------------------


def test_metadata_enrich_translation_only_empty_bad_audio_and_door_ucs(tmp_path: Path) -> None:
    # Bilingual translation sanity (AI-21, R2-AI-7)
    zh_door = translate_sound_text("Hard hit through the open door", "zh")
    assert "门铃" not in zh_door
    assert "划过" not in zh_door
    assert "轻击" not in zh_door
    assert "门" in zh_door

    assert "water" not in translate_sound_text("水晶", "en").casefold()
    assert "fire" not in translate_sound_text("火山", "en").casefold()
    en_crystal = translate_sound_text("魔法水晶 爆炸", "en")
    assert "水晶" in en_crystal and "magic" in en_crystal.casefold()
    en_neg = translate_sound_text("没有回声的木门", "en")
    assert "without" in en_neg.casefold() and "echo" in en_neg.casefold()

    # Filename UCS ranking prioritizes DOOR* over BELLDoor (R2-AI-7(d))
    door_ranks = AiMetadataEnricher._rank_ucs_by_filename("door.wav")
    assert door_ranks and door_ranks[0].entry.category == "DOORS"
    door_open_ranks = AiMetadataEnricher._rank_ucs_by_filename("door_open.wav")
    assert door_open_ranks and door_open_ranks[0].entry.category == "DOORS"

    # Enricher behavior on existing description, only_empty, no-op dirty guard, 0-frame WAV
    sfx = tmp_path / "sfx"
    _write_wav(sfx / "SFX_042.wav", seconds=0.5)
    # Write a 0-frame valid WAV header
    empty_wav = sfx / "empty_zero.wav"
    empty_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(empty_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16_000)
        wf.writeframes(b"")

    db_path = tmp_path / "enrich_hard.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx)
    LibraryScanner(db_path).scan_root(root.id)
    recs = {r.filename: r for r in store.query_page(offset=0, limit=10)}
    store.update_file_metadata(
        recs["SFX_042.wav"].id,
        {"description": "Heavy wooden door slamming in a hall"},
        source="user",
    )

    class _StubAudioEnc:
        def encode_texts(self, prompts):
            out = np.zeros((len(prompts), 512), dtype=np.float32)
            out[:, 0] = 1.0
            return out

        def encode_audio_items(self, items, *, batch_size=None):
            return np.ones((len(items), 512), dtype=np.float32)

    class _StubEng:
        def __init__(self) -> None:
            self._lock = threading.RLock()
            self._enc = _StubAudioEnc()

        def _get_audio_encoder(self):
            return self._enc

    enricher = AiMetadataEnricher(store, None, _StubEng())  # type: ignore[arg-type]
    try:
        # AI-7: only_empty=True must NEVER overwrite existing description even with translate_mode
        s_keep = enricher.enrich_file(
            recs["SFX_042.wav"].id, translate_mode="zh", only_empty=True
        )
        assert "description" not in s_keep.suggested_fields

        # AI-7: translate_mode="zh" + only_empty=False translates existing description (not UCS)
        s_zh = enricher.enrich_file(
            recs["SFX_042.wav"].id, translate_mode="zh", only_empty=False
        )
        assert "description" in s_zh.suggested_fields
        assert "门" in s_zh.suggested_fields["description"]
        assert "气流" not in s_zh.suggested_fields["description"]

        # R2-AI-7(c): translate_mode="en" on already-English description does NOT mark dirty
        s_en = enricher.enrich_file(
            recs["SFX_042.wav"].id, translate_mode="en", only_empty=False
        )
        assert "description" not in s_en.suggested_fields

        # AI-8: enrich_files batch survives 0-frame WAV without crashing
        batch_res = enricher.enrich_files(
            [recs["empty_zero.wav"].id, recs["SFX_042.wav"].id],
            only_empty=True,
        )
        assert len(batch_res) == 2
    finally:
        store.close()


def test_find_similar_large_pack_pushdown_range_and_hidden_filtering(tmp_path: Path) -> None:
    sfx = tmp_path / "sfx_pack"
    # Create 2 real WAVs and synthesize 1005 PackA rows + 2 PackB rows in SQLite/vector index
    seed_wav = _write_wav(sfx / "PackA" / "seed_long.wav", seconds=25.0)
    other_wav = _write_wav(sfx / "PackB" / "target_b1.wav", seconds=0.5)
    _write_wav(sfx / "PackB" / "target_b2.wav", seconds=0.5)

    db_path = tmp_path / "large_pack.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx)
    LibraryScanner(db_path).scan_root(root.id)
    scanned = {r.filename: r for r in store.query_page(offset=0, limit=10)}
    seed_rec = scanned["seed_long.wav"]
    b1_rec = scanned["target_b1.wav"]
    b2_rec = scanned["target_b2.wav"]

    # Bulk-insert 1005 extra PackA files into SQLite
    conn = store._conn()
    with conn:
        conn.execute("UPDATE files SET package = 'PackA' WHERE id = ?", (seed_rec.id,))
        conn.execute(
            "UPDATE files SET package = 'PackB' WHERE id IN (?, ?)", (b1_rec.id, b2_rec.id)
        )
        extra_rows = [
            (
                root.id,
                seed_rec.folder_id,
                f"PackA/dup_{i:04d}.wav",
                f"dup_{i:04d}.wav",
                ".wav",
                1024,
                100,
                1.0,
                16000,
                1,
                16,
                "PackA",
                "",
                "",
                "{}",
                "{}",
                1,
            )
            for i in range(1005)
        ]
        conn.executemany(
            "INSERT INTO files(root_id, folder_id, rel_path, filename, ext, size_bytes, "
            "mtime_ns, duration_sec, sample_rate, channels, bit_depth, package, "
            "description, embedded_text, bext_json, ixml_json, is_available) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            extra_rows,
        )

    all_ids = [
        int(r[0]) for r in conn.execute("SELECT id FROM files ORDER BY id ASC").fetchall()
    ]
    vec_idx = LibraryVectorIndex(tmp_path / "vec_pack", profile="small")
    a_metas = [(fid, 100) for fid in all_ids]
    a_spans = [(fid, 100, 0.0, 1.0) for fid in all_ids]
    # PackA items have score ~0.99; PackB items have score ~0.90
    vecs = []
    for fid in all_ids:
        if fid in (b1_rec.id, b2_rec.id):
            vecs.append(_unit_vec(512, 0, 0.90) + _unit_vec(512, 1, 0.4359))
        else:
            vecs.append(_unit_vec(512, 0, 0.995) + _unit_vec(512, 1, 0.099))
    vec_idx.append_audio_batch(a_metas, a_spans, np.stack(vecs))
    vec_idx.append_text_batch(
        [(b1_rec.id, 100, "h1"), (b2_rec.id, 100, "h2")],
        np.stack([_unit_vec(512, 0), _unit_vec(512, 0)]),
    )

    encoded_windows: list[int] = []

    class _RangeMockEnc:
        def load(self) -> None:
            return None

        def encode_queries(self, texts):
            return np.stack([_unit_vec(512, 0) for _ in texts], axis=0)

        def encode_texts(self, texts):
            return np.stack([_unit_vec(512, 0) for _ in texts], axis=0)

        def encode_audio_items(self, items, *, batch_size=None):
            encoded_windows.append(len(items))
            return np.stack([_unit_vec(512, 0) for _ in items], axis=0)

    enc = _RangeMockEnc()
    engine = AiSearchEngine(store, vec_idx, text_encoder=enc, audio_encoder=enc)
    try:
        # R2-AI-4(a): PackA has 1005 items > fetch_k=1000, pushdown still finds both PackB hits!
        sim = engine.find_similar_file(
            seed_rec.id, exclude_same_folder_or_package=True, limit=10, min_score=0.5
        )
        assert {r.id for r in sim.records} == {b1_rec.id, b2_rec.id}
        assert sim.total_candidates == 2
        assert sim.has_more is False

        # R2-AI-4(b): find_similar_range validates bounds & slices >10s spans via plan_audio_windows
        with pytest.raises(ValueError):
            engine.find_similar_range(seed_rec.id, 5.0, 2.0)
        with pytest.raises(ValueError):
            engine.find_similar_range(seed_rec.id, 0.0, float("inf"))
        sim_long = engine.find_similar_range(
            seed_rec.id, 0.0, 24.0, exclude_same_folder_or_package=True, min_score=0.5
        )
        assert len(sim_long.records) == 2
        assert encoded_windows and encoded_windows[-1] > 1

        # AI-12: allowed_file_ids fast path AND refine_similar_semantic pure-exclusion honor hidden
        store.hide_files([b1_rec.id])
        sem = engine.search_semantic(
            "boom", allowed_file_ids={b1_rec.id, b2_rec.id}, text_min_score=0.1
        )
        assert [r.id for r in sem.records] == [b2_rec.id]

        refined = engine.refine_similar_semantic("-unrelated_token", base_resp=sim)
        assert [r.id for r in refined.records] == [b2_rec.id]
    finally:
        engine.close()
        vec_idx.close()
        store.close()
        assert seed_wav.exists() and other_wav.exists()


# ---------------------------------------------------------------------------
# 5. `small` AI Profile full chain & HF cache probing
# ---------------------------------------------------------------------------


def _seed_snapshot(root: Path, model_id: str, rev: str, marker: str = "config.json") -> Path:
    repo = root / "hub" / ("models--" + model_id.replace("/", "--"))
    snap = repo / "snapshots" / rev
    snap.mkdir(parents=True, exist_ok=True)
    (snap / marker).write_text("{}", encoding="utf-8")
    refs = repo / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(rev, encoding="utf-8")
    return snap


def test_hf_cache_root_small_profile_empty_snapshots_and_refs_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AUDIOSEARCH_MODELS_DIR", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)

    # 1. snapshot_directory prefers valid refs/main over newer empty snapshot dir (R2-AI-5)
    hf_root = tmp_path / "hf_refs"
    valid_snap = _seed_snapshot(hf_root, SMALL_CLAP2_MODEL, "aaa111", "open_clip_config.json")
    newer_empty = (
        hf_root
        / "hub"
        / ("models--" + SMALL_CLAP2_MODEL.replace("/", "--"))
        / "snapshots"
        / "bbb222"
    )
    newer_empty.mkdir(parents=True)
    os.utime(newer_empty, (time.time() + 100, time.time() + 100))
    assert snapshot_directory(SMALL_CLAP2_MODEL, "latest", hf_root) == valid_snap

    # 2. Empty snapshots/ in data/models/hf must NOT hijack valid SMALL_CLAP2 in HF_HOME (AI-13)
    db_path = tmp_path / "data" / "library.sqlite3"
    empty_qwen_snaps = (
        tmp_path
        / "data"
        / "models"
        / "hf"
        / "hub"
        / "models--Qwen--Qwen3-Embedding-0.6B"
        / "snapshots"
    )
    empty_qwen_snaps.mkdir(parents=True)
    monkeypatch.setenv("HF_HOME", str(hf_root))
    assert resolve_hf_cache_root(db_path, profile="small") == hf_root

    # 3. Dual-tower complete root beats single-tower root (R2-AI-5)
    single_root = tmp_path / "data" / "models" / "hf"
    _seed_snapshot(single_root, DEFAULT_QWEN3_MODEL, "q1", "config.json")
    dual_root = tmp_path / "dual_hf"
    _seed_snapshot(dual_root, DEFAULT_QWEN3_MODEL, "q1", "config.json")
    _seed_snapshot(dual_root, SMALL_CLAP2_MODEL, "s1", "open_clip_config.json")
    monkeypatch.setenv("HF_HOME", str(dual_root))
    assert resolve_hf_cache_root(db_path, profile="small") == dual_root

    # 4. Frozen mode does NOT let CWD .local/models/hf shadow exe_dir/models/hf
    cwd_local = tmp_path / ".local" / "models" / "hf"
    _seed_snapshot(cwd_local, DEFAULT_QWEN3_MODEL, "cwd1", "config.json")
    _seed_snapshot(cwd_local, DEFAULT_CLAP2_MODEL, "cwd2", "open_clip_config.json")
    exe_dir = tmp_path / "portable"
    fake_exe = exe_dir / "Whistle.exe"
    fake_exe.parent.mkdir(parents=True)
    fake_exe.write_bytes(b"")
    exe_hf = exe_dir / "models" / "hf"
    _seed_snapshot(exe_hf, DEFAULT_QWEN3_MODEL, "e1", "config.json")
    _seed_snapshot(exe_hf, DEFAULT_CLAP2_MODEL, "e2", "open_clip_config.json")
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setattr("sys.frozen", True, raising=False)
    monkeypatch.setattr("sys.executable", str(fake_exe))
    assert resolve_hf_cache_root(tmp_path / "other" / "library.sqlite3") == exe_hf


def test_small_profile_full_cli_worker_daemon_and_index_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    appdata = tmp_path / "appdata"
    data_dir = tmp_path / "app" / "data"
    sfx_dir = tmp_path / "sfx"
    _write_wav(sfx_dir / "hit.wav", seconds=0.5)
    db_path = data_dir / "library.sqlite3"

    store = LibraryStore(db_path)
    root = store.add_root(sfx_dir)
    LibraryScanner(db_path).scan_root(root.id)
    col = store.create_collection("FavSFX")
    rec = store.query_page(offset=0, limit=1)[0]
    store.add_files_to_collection(col.id, [rec.id])
    store.close()

    # Build a `small` vector index (leave `large` absent!)
    small_vec_dir = vector_dir_for_db(db_path, "small")
    v_idx = LibraryVectorIndex(small_vec_dir, profile="small")
    v_idx.append_text_batch([(rec.id, rec.mtime_ns, "h1")], _unit_vec(512, 0)[None, :])
    v_idx.append_audio_batch(
        [(rec.id, rec.mtime_ns)],
        [(rec.id, rec.mtime_ns, 0.0, 0.5)],
        _unit_vec(512, 0)[None, :],
    )
    v_idx.close()

    # 1. write_global_cli_config persists profile="small" and resolve_runtime_config reads it
    monkeypatch.setenv("APPDATA", str(appdata))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(appdata))
    monkeypatch.delenv("WHISTLE_CLI_DATA_DIR", raising=False)
    monkeypatch.delenv("AUDIOSEARCH_DATA_DIR", raising=False)
    cfg_file = write_global_cli_config(db_path=db_path, profile="small", appdata_dir=appdata)
    assert cfg_file is not None
    saved = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert saved["profile"] == "small"

    rcfg = ipc_client_mod.resolve_runtime_config()
    assert rcfg.profile == "small"

    # 2. Fallback to desktop settings when config.json omits `profile`
    saved.pop("profile", None)
    cfg_file.write_text(json.dumps(saved), encoding="utf-8")
    (data_dir / "browser-settings.json").write_text(
        json.dumps({"ai_profile": "small"}), encoding="utf-8"
    )
    rcfg_fb = ipc_client_mod.resolve_runtime_config()
    assert rcfg_fb.profile == "small"

    # 3. sqlite_fast.query_status_ro honors small profile + provides file_count & direct_item_count
    st = query_status_ro(db_path, profile=rcfg_fb.profile)
    assert st["vectors"]["profile"] == "small"
    assert st["vectors"]["text_indexed"] == 1
    assert st["vectors"]["audio_indexed"] == 1
    assert st["vectors"]["coverage_pct"] == 100.0
    assert st["collections"][0]["file_count"] == 1
    assert st["collections"][0]["direct_item_count"] == 1

    # 4. worker-daemon CLI parser accepts --profile and spawn_headless_worker forwards it
    parsed_daemon = whistle_cli_mod.build_parser().parse_args(
        ["worker-daemon", "--db", str(db_path), "--profile", "small"]
    )
    assert parsed_daemon.profile == "small"

    spawned_cmds: list[list[str]] = []

    def _fake_popen(cmd, **_kwargs):
        spawned_cmds.append(list(cmd))
        # Immediately write a live heartbeat so spawn_headless_worker returns
        hb_dir = ipc_client_mod.ipc_dir_for(rcfg_fb)
        hb_dir.mkdir(parents=True, exist_ok=True)
        (hb_dir / ipc_client_mod.HEARTBEAT_FILENAME).write_text(
            json.dumps({"pid": os.getpid(), "owner": "headless", "heartbeat_at": time.time()}),
            encoding="utf-8",
        )
        return SimpleNamespace(pid=os.getpid())

    fake_runner = tmp_path / "whistle-cli.exe"
    fake_runner.write_bytes(b"exe")
    monkeypatch.setattr(ipc_client_mod.subprocess, "Popen", _fake_popen)
    frozen_cfg = ipc_client_mod.RuntimeConfig(
        data_dir=data_dir,
        db_path=db_path,
        models_dir=None,
        runtime_kind="frozen",
        runner_exe=fake_runner,
        resolved_via="test",
        profile="small",
    )
    ipc_client_mod.spawn_headless_worker(frozen_cfg, wait_ready_sec=2.0)
    assert "--profile" in spawned_cmds[-1]
    assert spawned_cmds[-1][spawned_cmds[-1].index("--profile") + 1] == "small"

    # 4b. Empty local models/hf or empty snapshots/ must NOT hijack HF_HOME via --models-dir
    monkeypatch.delenv("AUDIOSEARCH_MODELS_DIR", raising=False)
    empty_local_hf = data_dir / "models" / "hf"
    (empty_local_hf / "hub" / "models--Qwen--Qwen3-Embedding-0.6B" / "snapshots").mkdir(
        parents=True, exist_ok=True
    )
    hf_home_small = tmp_path / "hf_home_small"
    _seed_snapshot(hf_home_small, DEFAULT_QWEN3_MODEL, "q1", "config.json")
    _seed_snapshot(hf_home_small, SMALL_CLAP2_MODEL, "s1", "open_clip_config.json")
    monkeypatch.setenv("HF_HOME", str(hf_home_small))

    # Even if saved config recorded the empty local models_dir, _infer_models_dir must reject it
    saved_with_empty = json.loads(cfg_file.read_text(encoding="utf-8"))
    saved_with_empty["models_dir"] = str(empty_local_hf)
    cfg_file.write_text(json.dumps(saved_with_empty), encoding="utf-8")
    rcfg_empty = ipc_client_mod.resolve_runtime_config()
    assert rcfg_empty.profile == "small"
    assert rcfg_empty.models_dir is None

    # Single-tower local models/hf yields to dual-tower HF_HOME
    _seed_snapshot(empty_local_hf, DEFAULT_QWEN3_MODEL, "q_local", "config.json")
    assert ipc_client_mod.resolve_runtime_config().models_dir is None

    # Once local models/hf has both towers for target profile, it is selected cleanly
    _seed_snapshot(empty_local_hf, SMALL_CLAP2_MODEL, "s_local", "open_clip_config.json")
    assert ipc_client_mod.resolve_runtime_config().models_dir == empty_local_hf

    # 5. AGT-12: WhistleAgentService._get_index reloads when DB appears after _index_mtime_ns == -1
    reload_dir = tmp_path / "reload_case"
    reload_db = reload_dir / "library.sqlite3"
    LibraryStore(reload_db).close()
    svc = WhistleAgentService(reload_db, profile="small", owner="headless")
    try:
        # Simulate worker started before index.sqlite3 existed (_index_mtime_ns == -1)
        svc._index = SimpleNamespace(close=lambda: None)  # type: ignore[assignment]
        svc._index_mtime_ns = -1
        # External indexer now builds small index
        ext_dir = vector_dir_for_db(reload_db, "small")
        ext_idx = LibraryVectorIndex(ext_dir, profile="small")
        ext_idx.append_text_batch([(1, 1, "h")], _unit_vec(512, 0)[None, :])
        ext_idx.close()

        reloaded = svc._get_index()
        assert isinstance(reloaded, LibraryVectorIndex)
        assert reloaded.coverage(1).text_files == 1
        assert svc._index_mtime_ns > 0
    finally:
        svc.close()


# ---------------------------------------------------------------------------
# 6. Phase 3 polish regressions (post-negation 的, package idx, small, close/0-dur)
# ---------------------------------------------------------------------------


def test_post_positioned_chinese_negation_with_de_modifier_vs_attributive() -> None:
    # 1. Post-positioned 「爆炸 不要刺耳的金属声」 keeps metal negative, replaces modifier 刺耳
    r_metal = interpret("爆炸 不要刺耳的金属声")
    assert r_metal.audio_descriptions == ["explosion"]
    assert "刺耳" not in r_metal.excluded_terms
    p_metal = analyze_ai_query("爆炸 不要刺耳的金属声")
    assert p_metal.positive_text_query == "爆炸"
    assert "explosion" in p_metal.audio_prompt.casefold()
    assert "metal" not in p_metal.audio_prompt.casefold()
    assert "metal" in p_metal.hard_exclusions
    assert "刺耳" not in p_metal.hard_exclusions
    assert _matches_exclusions(_make_record("Explosion_Metal_01.wav"), p_metal.hard_exclusions)
    assert not _matches_exclusions(
        _make_record("Explosion_Deep_01.wav"), p_metal.hard_exclusions
    )

    # 2. Post-positioned with unknown positive subject 「环境音 不要嘈杂的人声」
    p_amb = analyze_ai_query("环境音 不要嘈杂的人声")
    assert p_amb.positive_text_query == "环境音"
    assert "人声" not in p_amb.positive_text_query
    assert "voice" not in p_amb.audio_prompt.casefold()
    assert "voice" in p_amb.hard_exclusions
    assert "嘈杂" not in p_amb.hard_exclusions

    # 3. Post-positioned 「脚步 不要太响的回声」
    p_step = analyze_ai_query("脚步 不要太响的回声")
    assert p_step.positive_text_query == "脚步"
    assert "footsteps" in p_step.audio_prompt.casefold()
    assert "echo" not in p_step.audio_prompt.casefold()
    assert "echo" in p_step.hard_exclusions
    assert "太响" not in p_step.hard_exclusions

    # 4. Chained post-positioned 「爆炸 不要金属 不要刺耳的人声」 keeps first exclusion
    p_chain = analyze_ai_query("爆炸 不要金属 不要刺耳的人声")
    assert p_chain.positive_text_query == "爆炸"
    assert "explosion" in p_chain.audio_prompt.casefold()
    assert "metal" not in p_chain.audio_prompt.casefold()
    assert "voice" not in p_chain.audio_prompt.casefold()
    assert "metal" in p_chain.hard_exclusions
    assert "voice" in p_chain.hard_exclusions
    assert "刺耳" not in p_chain.hard_exclusions

    # 5. Trailing 的 with no head noun 「爆炸 不要刺耳的」 keeps modifier A
    p_tail = analyze_ai_query("爆炸 不要刺耳的")
    assert p_tail.positive_text_query == "爆炸"
    assert "explosion" in p_tail.audio_prompt.casefold()
    assert "刺耳" in p_tail.hard_exclusions

    # 6. Comma / spaced variants still keep head noun excluded
    for variant in ("爆炸，不要刺耳的金属声", "爆炸 不要 刺耳 的 金属声"):
        p_var = analyze_ai_query(variant)
        assert p_var.positive_text_query == "爆炸", variant
        assert "metal" not in p_var.audio_prompt.casefold(), variant
        assert "metal" in p_var.hard_exclusions, variant
        assert "刺耳" not in p_var.hard_exclusions, variant

    # 7. Pre-positioned attributive exclusions still close at 的 and preserve positive head
    p_attr1 = analyze_ai_query("不要金属的木头敲击")
    assert p_attr1.positive_text_query == "木头敲击"
    assert "wood" in p_attr1.audio_prompt.casefold()
    assert "knock" in p_attr1.audio_prompt.casefold()
    assert "metal" not in p_attr1.audio_prompt.casefold()
    assert "metal" in p_attr1.hard_exclusions

    p_attr2 = analyze_ai_query("不含金属的木头敲击 脚步")
    assert p_attr2.positive_text_query == "木头敲击 脚步"
    assert "wood" in p_attr2.audio_prompt.casefold()
    assert "knock" in p_attr2.audio_prompt.casefold()
    assert "footsteps" in p_attr2.audio_prompt.casefold()
    assert "metal" in p_attr2.hard_exclusions

    p_attr3 = analyze_ai_query("没有人的森林鸟鸣 夜晚")
    assert p_attr3.positive_text_query == "森林鸟鸣 夜晚"
    assert "forest" in p_attr3.audio_prompt.casefold()
    assert "bird chirp" in p_attr3.audio_prompt.casefold()
    assert "night ambience" in p_attr3.audio_prompt.casefold()
    assert "人" in p_attr3.hard_exclusions


def test_same_folder_or_package_uses_package_index_and_narrow_unicode_fallback(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "pkg_idx.sqlite3"
    sfx = tmp_path / "sfx"
    names = (
        "a1.wav",
        "a2.wav",
        "cn1.wav",
        "cn2.wav",
        "eu1.wav",
        "eu2.wav",
        "um1.wav",
        "um2.wav",
        "de1.wav",
        "de2.wav",
    )
    for name in names:
        _write_wav(sfx / name.split(".")[0] / name, seconds=0.2)

    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx)
        LibraryScanner(db_path).scan_root(root.id)
        recs = {r.filename: r for r in store.query_page(offset=0, limit=20)}

        pkg_assign = {
            "a1.wav": "PackAlpha",
            "a2.wav": "packalpha",
            "cn1.wav": "中文武器音效包",
            "cn2.wav": "中文武器音效包",
            "eu1.wav": "épée",
            "eu2.wav": "Épée",
            "um1.wav": "ümlaut",
            "um2.wav": "Ümlaut",
            "de1.wav": "Straße",
            "de2.wav": "strasse",
        }
        conn = store._conn()
        with conn:
            for fname, pkg in pkg_assign.items():
                conn.execute("UPDATE files SET package = ? WHERE id = ?", (pkg, recs[fname].id))

        refreshed = {r.filename: r for r in store.query_page(offset=0, limit=20)}

        # 1. EXPLAIN QUERY PLAN must use idx_files_package (never full-table SCAN files)
        for sql, params in (
            (
                "EXPLAIN QUERY PLAN SELECT id FROM files "
                "WHERE (root_id = ? AND folder_id = ?) OR package = ? COLLATE NOCASE",
                (root.id, refreshed["a1.wav"].folder_id, "PackAlpha"),
            ),
            (
                "EXPLAIN QUERY PLAN SELECT id FROM files "
                "WHERE (root_id = ? AND folder_id IS NULL) OR package = ? COLLATE NOCASE",
                (root.id, "PackAlpha"),
            ),
        ):
            details = [str(r["detail"]) for r in conn.execute(sql, params).fetchall()]
            assert any("SEARCH files USING INDEX idx_files_package" in d for d in details), details
            assert not any("SCAN files" in d for d in details), details

        # 2. Trace SQL to ensure ASCII and pure-Chinese packages NEVER run full-table fallback
        executed_sql: list[str] = []
        conn.set_trace_callback(executed_sql.append)
        try:
            executed_sql.clear()
            ascii_ids = store.same_folder_or_package_file_ids(refreshed["a1.wav"])
            assert ascii_ids == {refreshed["a1.wav"].id, refreshed["a2.wav"].id}
            assert len(executed_sql) == 1
            assert not any("package != ''" in q for q in executed_sql)

            executed_sql.clear()
            cn_ids = store.same_folder_or_package_file_ids(refreshed["cn1.wav"])
            assert cn_ids == {refreshed["cn1.wav"].id, refreshed["cn2.wav"].id}
            assert len(executed_sql) == 1
            assert not any("package != ''" in q for q in executed_sql)

            # 3. Cased non-ASCII Latin packages match bidirectionally (épée/Épée, ü/Ü, ß)
            eu_lower = store.same_folder_or_package_file_ids(refreshed["eu1.wav"])
            eu_upper = store.same_folder_or_package_file_ids(refreshed["eu2.wav"])
            assert eu_lower == {refreshed["eu1.wav"].id, refreshed["eu2.wav"].id}
            assert eu_upper == {refreshed["eu1.wav"].id, refreshed["eu2.wav"].id}

            um_lower = store.same_folder_or_package_file_ids(refreshed["um1.wav"])
            um_upper = store.same_folder_or_package_file_ids(refreshed["um2.wav"])
            assert um_lower == {refreshed["um1.wav"].id, refreshed["um2.wav"].id}
            assert um_upper == {refreshed["um1.wav"].id, refreshed["um2.wav"].id}

            de_sharp = store.same_folder_or_package_file_ids(refreshed["de1.wav"])
            assert de_sharp == {refreshed["de1.wav"].id, refreshed["de2.wav"].id}
        finally:
            conn.set_trace_callback(None)
    finally:
        store.close()


def test_small_profile_settings_precedence_and_setup_installer_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    appdata = tmp_path / "appdata"
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("APPDATA", str(appdata))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(appdata))
    monkeypatch.delenv("WHISTLE_CLI_DATA_DIR", raising=False)
    monkeypatch.delenv("AUDIOSEARCH_DATA_DIR", raising=False)
    monkeypatch.delenv("AUDIOSEARCH_MODELS_DIR", raising=False)
    monkeypatch.delattr(sys, "frozen", raising=False)

    fake_repo = tmp_path / "repo"
    data_dir = fake_repo / ".local"
    db_path = data_dir / "library.sqlite3"
    LibraryStore(db_path).close()
    (fake_repo / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    venv_bin = fake_repo / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    venv_bin.mkdir(parents=True)
    py_name = "python.exe" if os.name == "nt" else "python"
    (venv_bin / py_name).write_bytes(b"py")

    # 1. Local browser-settings.json ai_profile="small" beats stale config.json profile="large"
    cfg_file = appdata / "whistle-cli" / "config.json"
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(
        json.dumps(
            {
                "data_dir": str(data_dir),
                "db_path": str(db_path),
                "profile": "large",
            }
        ),
        encoding="utf-8",
    )
    (data_dir / "browser-settings.json").write_text(
        json.dumps({"ai_profile": "small"}), encoding="utf-8"
    )
    rcfg = ipc_client_mod.resolve_runtime_config()
    assert rcfg.profile == "small"

    # 2. setup_helper.deploy_cli_and_skills resolves small HF root and persists profile="small"
    local_large_hf = data_dir / "models" / "hf"
    _seed_snapshot(local_large_hf, DEFAULT_QWEN3_MODEL, "q_l", "config.json")
    _seed_snapshot(local_large_hf, DEFAULT_CLAP2_MODEL, "c_l", "open_clip_config.json")
    hf_home_small = tmp_path / "hf_home_small"
    _seed_snapshot(hf_home_small, DEFAULT_QWEN3_MODEL, "q_s", "config.json")
    _seed_snapshot(hf_home_small, SMALL_CLAP2_MODEL, "c_s", "open_clip_config.json")
    monkeypatch.setenv("HF_HOME", str(hf_home_small))

    reg_state: dict[str, Any] = {"path": r"C:\Tools", "type": 2}
    setup_helper_mod.deploy_cli_and_skills(
        db_path,
        home_dir=fake_home,
        appdata_dir=appdata,
        read_user_path=lambda: (reg_state["path"], reg_state["type"]),
        write_user_path=lambda v, t: reg_state.update({"path": v, "type": t}),
    )
    saved_after_deploy = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert saved_after_deploy["profile"] == "small"
    assert Path(saved_after_deploy["models_dir"]).resolve() == hf_home_small.resolve()

    # 3. installer.configure_whistle persists profile="small" even when old config had "large"
    saved_after_deploy["profile"] = "large"
    cfg_file.write_text(json.dumps(saved_after_deploy), encoding="utf-8")
    installer_mod.configure_whistle(whistle_dir=str(fake_repo))
    saved_after_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert saved_after_cfg["profile"] == "small"


def test_vector_store_skip_close_does_not_interrupt_kept_thread_and_indexer_skips_silent_media(
    tmp_path: Path,
) -> None:
    # Part A: LibraryVectorIndex.close(skip_thread_ids={tid}) only interrupts to_close conns
    vec_dir = tmp_path / "vec_no_int"
    idx = LibraryVectorIndex(vec_dir, profile="small")
    kept_in_query_ev = threading.Event()
    victim_in_query_ev = threading.Event()
    release_ev = threading.Event()
    kept_res: dict[str, Any] = {}
    victim_res: dict[str, Any] = {}

    def _kept_worker() -> None:
        kept_res["tid"] = threading.get_ident()
        conn = idx._conn()

        def _hold() -> str:
            kept_in_query_ev.set()
            assert release_ev.wait(timeout=5.0)
            return "ok"

        conn.create_function("hold_udf", 0, _hold)
        try:
            row = conn.execute("SELECT hold_udf()").fetchone()
            kept_res["value"] = row[0] if row else None
        except BaseException as exc:
            kept_res["error"] = exc
        finally:
            idx.close_current_thread()

    def _victim_worker() -> None:
        conn = idx._conn()
        conn.create_function("mark_started", 0, lambda: (victim_in_query_ev.set(), 1)[1])
        try:
            row = conn.execute(
                "WITH RECURSIVE cnt(x) AS ("
                "SELECT mark_started() UNION ALL SELECT x + 1 FROM cnt WHERE x < 100000000"
                ") SELECT COUNT(*) FROM cnt"
            ).fetchone()
            victim_res["value"] = row[0] if row else None
        except BaseException as exc:
            victim_res["error"] = exc
        finally:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    try:
        main_conn = idx._conn()
        th_kept = threading.Thread(target=_kept_worker)
        th_victim = threading.Thread(target=_victim_worker)
        th_kept.start()
        th_victim.start()
        assert kept_in_query_ev.wait(timeout=5.0)
        assert victim_in_query_ev.wait(timeout=5.0)
        idx.close(skip_thread_ids={kept_res["tid"]})
        release_ev.set()
        th_kept.join(timeout=5.0)
        th_victim.join(timeout=5.0)
        assert "error" not in kept_res
        assert kept_res["value"] == "ok"
        assert isinstance(victim_res.get("error"), sqlite3.OperationalError)
        assert "interrupted" in str(victim_res["error"]).casefold()
        with pytest.raises(sqlite3.ProgrammingError):
            main_conn.execute("SELECT 1")
    finally:
        idx.close()

    # Part B: VectorIndexer skips silent video (sr=0/ch=0) and 0-dur WAV (100%, failed=0)
    sfx = tmp_path / "sfx_silent"
    _write_wav(sfx / "good.wav", seconds=0.5)
    zero_wav = sfx / "zero.wav"
    with wave.open(str(zero_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16_000)
        wf.writeframes(b"")
    silent_mp4 = sfx / "silent_clip.mp4"
    silent_mp4.write_bytes(b"")

    db_path = tmp_path / "silent_lib.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx)
    LibraryScanner(db_path).scan_root(root.id)
    with store._conn() as conn:
        conn.execute(
            "INSERT INTO files(root_id, folder_id, rel_path, filename, ext, size_bytes, "
            "mtime_ns, duration_sec, sample_rate, channels, bit_depth, package, "
            "description, embedded_text, bext_json, ixml_json, is_available) "
            "VALUES (?, NULL, 'silent_clip.mp4', 'silent_clip.mp4', '.mp4', 1024, "
            "100, 3.0, 0, 0, 0, '', 'silent video', '', '{}', '{}', 1)",
            (root.id,),
        )
    store.close()

    class _StubTextEnc:
        def load(self) -> None:
            return None

        def encode_documents(self, texts, *, batch_size=None):
            return np.stack([_unit_vec(512, 0) for _ in texts], axis=0)

    class _StubAudioEnc:
        def __init__(self) -> None:
            self.loads = 0

        def load(self) -> None:
            self.loads += 1

        def encode_audio_items(self, items, *, batch_size=None):
            return np.stack([_unit_vec(512, 0) for _ in items], axis=0)

    a_enc = _StubAudioEnc()
    progress_events: list[Any] = []
    indexer = VectorIndexer(
        db_path,
        profile="small",
        text_encoder=_StubTextEnc(),
        audio_encoder=a_enc,
    )
    report = indexer.run(on_progress=progress_events.append)
    assert report.status == "done"
    assert report.total_files == 3
    assert report.encoded_text == 3
    assert report.encoded_audio == 1
    assert report.skipped_audio == 2
    assert report.failed == 0
    assert progress_events
    final_prog = progress_events[-1]
    assert final_prog.phase == "done"
    assert final_prog.text_done == final_prog.total_files == 3
    assert final_prog.audio_done == final_prog.total_files == 3
    assert final_prog.failed == 0

    # All-silent library reaches 100% without loading the audio encoder
    only_silent_db = tmp_path / "only_silent.sqlite3"
    only_dir = tmp_path / "only_silent_sfx"
    only_dir.mkdir()
    store2 = LibraryStore(only_silent_db)
    r2 = store2.add_root(only_dir)
    with store2._conn() as conn:
        conn.execute(
            "INSERT INTO files(root_id, folder_id, rel_path, filename, ext, size_bytes, "
            "mtime_ns, duration_sec, sample_rate, channels, bit_depth, package, "
            "description, embedded_text, bext_json, ixml_json, is_available) "
            "VALUES (?, NULL, 'no_audio.mp4', 'no_audio.mp4', '.mp4', 512, "
            "100, 2.0, 0, 0, 0, '', '', '', '{}', '{}', 1)",
            (r2.id,),
        )
    store2.close()

    a_enc2 = _StubAudioEnc()
    prog2: list[Any] = []
    rep2 = VectorIndexer(
        only_silent_db,
        profile="small",
        text_encoder=_StubTextEnc(),
        audio_encoder=a_enc2,
    ).run(on_progress=prog2.append)
    assert rep2.status == "done"
    assert rep2.total_files == 1
    assert rep2.encoded_audio == 0
    assert rep2.skipped_audio == 1
    assert rep2.failed == 0
    assert a_enc2.loads == 0
    assert prog2[-1].audio_done == prog2[-1].total_files == 1
    assert prog2[-1].failed == 0
