"""Behavioral tests for fast, non-blocking window shutdown and resource cleanup."""

from __future__ import annotations

import os
import shutil
import sqlite3
import threading
import time
import wave
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from audiosearch.ai.vector_store import LibraryVectorIndex, vector_dir_for_db
from audiosearch.audition.sink import SoundDeviceSink
from audiosearch.browser.__main__ import _has_lingering_exit_blockers
from audiosearch.browser.main_window import BrowserWindow, create_app
from audiosearch.browser.settings import load_settings, settings_path_for_db
from audiosearch.library.scanner import LibraryScanner
from audiosearch.library.store import LibraryStore

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class _FakeAudition(QObject):
    positionChanged = Signal(int, float)
    stateChanged = Signal(str)
    failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.output_rate_hz = 48000
        self.device_error = None
        self.state = "empty"
        self.position_seconds = 0.0
        self.current_file_id: int | None = None
        self.closed = False

    def set_volume_db(self, _db: float) -> None:
        return None

    def set_loop(self, _enabled: bool) -> None:
        return None

    def set_selection(self, _sel) -> None:
        return None

    def set_pitch_rate(self, _pitch: float, _rate: float) -> None:
        return None

    def set_preserve_pitch(self, _enabled: bool) -> None:
        return None

    def play_file(
        self, file_id: int, _path: Path, start_seconds: float = 0.0, *, end_seconds=None
    ) -> None:
        self.current_file_id = file_id
        self.state = "playing"
        self.position_seconds = float(start_seconds)
        self.stateChanged.emit("playing")

    def toggle_pause_resume(self) -> None:
        return None

    def stop(self) -> None:
        self.state = "paused"
        self.stateChanged.emit("paused")

    def close(self) -> None:
        self.closed = True


class _FakeSpotClient:
    def status(self):
        return type(
            "S", (), {"connected": False, "track_name": "", "project_name": "", "cursor_sec": 0.0}
        )()

    def spot(self, _files):
        return True, "ok"


def _write_wav(path: Path, seconds: float = 0.2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 16000
    frames = int(sr * seconds)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.zeros(frames, dtype="<i2").tobytes())


def _pump_until(app: QApplication, pred, timeout_sec: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        app.processEvents()
        if pred():
            return
        time.sleep(0.01)
    app.processEvents()
    assert pred(), f"Timed out after {timeout_sec}s"


def test_close_hides_immediately_and_bounds_slow_ai_warmup(tmp_path: Path, monkeypatch) -> None:
    sfx_dir = tmp_path / "sfx"
    _write_wav(sfx_dir / "hit.wav")
    db_path = tmp_path / "slow_warmup.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    vec_idx = LibraryVectorIndex(vector_dir_for_db(db_path, "large"), profile="large")
    s_tmp = LibraryStore(db_path)
    fid = s_tmp.query_page(offset=0, limit=1)[0].id
    s_tmp.close()
    vec_idx.append_text_batch(
        [(fid, 1, "h")],
        np.ones((1, vec_idx.profile.text_dim), dtype=np.float32),
    )

    entered_warmup = threading.Event()
    release_warmup = threading.Event()

    class _BlockingWarmupEngine:
        def warmup(self, **_kwargs):
            entered_warmup.set()
            release_warmup.wait(timeout=5.0)
            return {"cancelled": True}

        def close(self) -> None:
            return None

    app = create_app([])
    audition = _FakeAudition()
    win = BrowserWindow(
        db_path,
        audition=audition,
        spot_client=_FakeSpotClient(),
        ai_index=vec_idx,
        ai_engine=_BlockingWarmupEngine(),
    )

    hidden_before_join: list[bool] = []
    orig_begin_shutdown = win._ai_worker.begin_shutdown

    def _spy_begin_shutdown(*args, **kwargs):
        hidden_before_join.append(not win.isVisible())
        return orig_begin_shutdown(*args, **kwargs)

    monkeypatch.setattr(win._ai_worker, "begin_shutdown", _spy_begin_shutdown)

    try:
        win.resize(1260, 740)
        win.show()
        _pump_until(app, lambda: win.table_model.rowCount() == 1)
        expected_w, expected_h = win.width(), win.height()

        # Select row and add pending note to ensure edits & geometry flush before hide.
        rec = win.table_model.record_at(0)
        assert rec is not None
        win.inspector.show_file(rec, [])
        win.inspector.note_edit.setPlainText("keep this note")

        assert win._schedule_ai_warmup() is True
        assert entered_warmup.wait(timeout=2.0)

        t0 = time.perf_counter()
        win.close()
        elapsed = time.perf_counter() - t0
        app.processEvents()

        assert hidden_before_join == [True]
        assert not win.isVisible()
        assert audition.closed is True
        assert elapsed < 1.2
        assert win.has_lingering_workers is True

        # Re-entrant close() must be a fast no-op.
        t_re = time.perf_counter()
        win.close()
        assert (time.perf_counter() - t_re) < 0.2

        saved = load_settings(settings_path_for_db(db_path))
        assert saved.window_width == expected_w
        assert saved.window_height == expected_h
        recheck = LibraryStore(db_path)
        try:
            assert recheck.get_file(fid).note == "keep this note"
        finally:
            recheck.close()
    finally:
        release_warmup.set()
        if win._ai_worker._thread is not None:
            win._ai_worker._thread.join(timeout=2.0)
        vec_idx.close()
        app.processEvents()


def test_clean_close_releases_all_handles_for_rmtree(tmp_path: Path) -> None:
    work_dir = tmp_path / "clean_case"
    sfx_dir = work_dir / "sfx"
    _write_wav(sfx_dir / "boom.wav")
    db_path = work_dir / "library.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    app = create_app([])
    win = BrowserWindow(db_path, audition=_FakeAudition(), spot_client=_FakeSpotClient())
    win.show()
    _pump_until(app, lambda: win.table_model.rowCount() == 1)
    rec = win.table_model.record_at(0)
    assert rec is not None
    _pump_until(app, lambda: win.thumbnail_manager.get_cached(rec.id, rec.mtime_ns) is not None)

    t0 = time.perf_counter()
    win.close()
    elapsed = time.perf_counter() - t0
    app.processEvents()

    assert elapsed < 1.0
    assert win.has_lingering_workers is False
    # All SQLite handles must be closed cleanly so Windows allows deleting the folder.
    shutil.rmtree(work_dir)
    assert not work_dir.exists()


def test_store_interrupt_all_and_skip_thread_close(tmp_path: Path) -> None:
    db_path = tmp_path / "interrupt.sqlite3"
    store = LibraryStore(db_path)

    started = threading.Event()
    finished = threading.Event()
    errors: list[BaseException] = []

    def _slow_query() -> None:
        conn = store._conn()
        started.set()
        try:
            conn.execute(
                "WITH RECURSIVE cnt(x) AS ("
                "SELECT 1 UNION ALL SELECT x+1 FROM cnt WHERE x < 20000000"
                ") SELECT MAX(x) FROM cnt"
            ).fetchall()
        except Exception as exc:
            errors.append(exc)
        finally:
            finished.set()

    th = threading.Thread(target=_slow_query, daemon=True)
    th.start()
    assert started.wait(timeout=2.0)
    time.sleep(0.05)

    t0 = time.perf_counter()
    store.interrupt_all()
    assert finished.wait(timeout=0.5)
    assert (time.perf_counter() - t0) < 0.5
    assert errors and isinstance(errors[0], sqlite3.OperationalError)
    th.join(timeout=1.0)

    # Now verify close(skip_thread_ids=...) skips a live worker thread's connection cleanly.
    hold_started = threading.Event()
    hold_release = threading.Event()
    holder_tid: list[int] = []

    def _hold_conn() -> None:
        holder_tid.append(threading.get_ident())
        store._conn().execute("SELECT 1").fetchone()
        hold_started.set()
        hold_release.wait(timeout=3.0)

    holder = threading.Thread(target=_hold_conn, daemon=True)
    holder.start()
    assert hold_started.wait(timeout=2.0)
    try:
        store.close(skip_thread_ids={holder_tid[0]})
        assert len(store._conns) == 1
    finally:
        hold_release.set()
        holder.join(timeout=2.0)
        store.close()


def test_vector_index_close_not_blocked_by_worker_lock(tmp_path: Path) -> None:
    vec_dir = tmp_path / "vectors"
    idx = LibraryVectorIndex(vec_dir, profile="large")

    locked = threading.Event()
    release = threading.Event()
    worker_tid: list[int] = []

    def _hold_lock() -> None:
        worker_tid.append(threading.get_ident())
        _ = idx._conn()
        with idx._lock:
            locked.set()
            release.wait(timeout=3.0)

    th = threading.Thread(target=_hold_lock, daemon=True)
    th.start()
    assert locked.wait(timeout=2.0)
    try:
        t0 = time.perf_counter()
        idx.close(skip_thread_ids={worker_tid[0]})
        assert (time.perf_counter() - t0) < 0.2
    finally:
        release.set()
        th.join(timeout=2.0)
        idx.close()


def test_store_online_refresh_honors_cancel_event(tmp_path: Path) -> None:
    root_dir = tmp_path / "root"
    sub_dir = root_dir / "pack"
    _write_wav(sub_dir / "a.wav")
    db_path = tmp_path / "online_cancel.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(root_dir)
        LibraryScanner(db_path).scan_root(root.id)
        shutil.rmtree(root_dir)

        cancel_ev = threading.Event()
        cancel_ev.set()

        store.refresh_roots_online(cancel_event=cancel_ev)
        # Cancelled before checking disk -> root keeps previous online=True state.
        assert store.get_root(root.id).is_online is True

        assert store._sync_root_files_availability(
            store._conn(), store.get_root(root.id), cancel_event=cancel_ev
        ) is False
    finally:
        store.close()


def test_sink_close_prefers_abort_and_falls_back_to_stop() -> None:
    class _AbortStream:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def abort(self) -> None:
            self.calls.append("abort")

        def stop(self) -> None:
            self.calls.append("stop")

        def close(self) -> None:
            self.calls.append("close")

    class _StopOnlyStream:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def stop(self) -> None:
            self.calls.append("stop")

        def close(self) -> None:
            self.calls.append("close")

    sink = SoundDeviceSink(48000, 2)
    s_abort = _AbortStream()
    sink._stream = s_abort
    sink.close()
    assert s_abort.calls == ["abort", "close"]

    s_stop = _StopOnlyStream()
    sink._stream = s_stop
    sink.close()
    assert s_stop.calls == ["stop", "close"]


def test_has_lingering_exit_blockers_detection() -> None:
    class _FakeWin:
        def __init__(self, lingering: bool) -> None:
            self.has_lingering_workers = lingering

    assert _has_lingering_exit_blockers(_FakeWin(True)) is True
    assert _has_lingering_exit_blockers(_FakeWin(False)) is False

    stop_ev = threading.Event()
    started = threading.Event()

    def _pool_worker() -> None:
        started.set()
        stop_ev.wait(timeout=3.0)

    th = threading.Thread(target=_pool_worker, name="ThreadPoolExecutor-99_0", daemon=True)
    th.start()
    assert started.wait(timeout=1.0)
    try:
        assert _has_lingering_exit_blockers(_FakeWin(False)) is True
    finally:
        stop_ev.set()
        th.join(timeout=1.0)
