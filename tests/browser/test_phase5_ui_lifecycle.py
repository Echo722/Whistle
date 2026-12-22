"""Phase 5A behavioral regression tests: UI lifecycle, SQLite closing, widgets & CSV."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import subprocess
import sys
import threading
import time
import wave
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QCloseEvent, QKeyEvent, QWheelEvent
from PySide6.QtWidgets import QAbstractItemView, QApplication, QInputDialog, QMessageBox

from audiosearch.ai.search_engine import AiSearchHit, AiSearchResponse
from audiosearch.browser import collections_tree
from audiosearch.browser.collections_tree import (
    KIND_COLLECTION,
    KIND_COLLECTION_FOLDER,
    KIND_DUPLICATES,
    SidebarViewTarget,
)
from audiosearch.browser.drag_knob import DragValueControl
from audiosearch.browser.file_drag import FILE_IDS_MIME, start_files_drag
from audiosearch.browser.file_table import (
    COLUMNS,
    FileTableModel,
    FileTableView,
    _strip_win32_extended_prefix,
    _to_win32_extended_path,
)
from audiosearch.browser.formatting import format_axis_time, format_duration
from audiosearch.browser.inspector import InspectorPanel
from audiosearch.browser.main_window import (
    BrowserWindow,
    _build_delayed_restart_command,
    _fmt_clock,
    _fmt_short_clock,
    _OnlineCheckWorker,
    _OnlineSignals,
    _strip_one_shot_cli_args,
    create_app,
)
from audiosearch.browser.metadata_dialogs import MetadataEditorDialog, WriteBackDialog
from audiosearch.browser.metadata_tools_dialogs import (
    AiEnrichDialog,
    BatchRenameDialog,
    CsvMetadataDialog,
)
from audiosearch.browser.theme import apply_theme, build_stylesheet
from audiosearch.browser.video_preview import VideoPopoutDialog
from audiosearch.library.duplicates import DuplicateScanReport
from audiosearch.library.metadata_csv import (
    apply_metadata_csv_import,
    export_metadata_csv,
    preview_metadata_csv_import,
    read_csv_rows,
)
from audiosearch.library.scanner import LibraryScanner, ScanProgress, ScanReport
from audiosearch.library.store import LibraryStore, QueryFilter


def _write_wav(path: Path, *, duration_sec: float = 0.15, sr: int = 8000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(sr * duration_sec))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * n_frames)
    return path


def _pump(cond=None, timeout_sec: float = 3.0) -> bool:
    app = QApplication.instance()
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if app is not None:
            app.processEvents()
        if cond is not None and cond():
            return True
        time.sleep(0.01)
    if app is not None:
        app.processEvents()
    return cond() if cond is not None else True


class _FakeAudition:
    def __init__(self) -> None:
        self.state = "empty"
        self.position_seconds = 0.0
        self.current_file_id: int | None = None
        self.device_error: str | None = None
        self.output_rate_hz = 48000
        self.active_device_name = "MockDevice"
        self.device_fallback = False
        self.can_resume_buffered = True
        self.play_calls: list[tuple[int, Path, float]] = []
        self.stop_calls = 0
        self.closed = False
        self._pos_cb: list = []
        self._state_cb: list = []
        self._fail_cb: list = []
        self.positionChanged = SimpleNamespace(connect=self._pos_cb.append)
        self.stateChanged = SimpleNamespace(connect=self._state_cb.append)
        self.failed = SimpleNamespace(connect=self._fail_cb.append)

    def set_loop(self, _v: bool) -> None:
        pass

    def set_volume_db(self, _v: float) -> None:
        pass

    def set_pitch_rate(self, _p: float, _r: float) -> None:
        pass

    def set_preserve_pitch(self, _v: bool) -> None:
        pass

    def set_selection(self, _sel) -> None:
        pass

    def play_file(
        self, file_id: int, path: Path, start_seconds: float = 0.0, **_kw
    ) -> None:
        self.current_file_id = int(file_id)
        self.position_seconds = float(start_seconds)
        self.state = "playing"
        self.play_calls.append((int(file_id), Path(path), float(start_seconds)))

    def toggle_pause_resume(self) -> None:
        self.state = "paused" if self.state == "playing" else "playing"

    def stop(self) -> None:
        self.stop_calls += 1
        self.state = "empty"
        self.position_seconds = 0.0

    def close(self) -> None:
        self.closed = True


class _FakeSpotClient:
    def __init__(self, *, connected: bool = True) -> None:
        self.connected = connected
        self.spot_calls: list[Path] = []

    def status(self):
        return SimpleNamespace(
            connected=self.connected,
            track_name="SFX" if self.connected else "",
            project_name="Demo" if self.connected else "",
            cursor_sec=1.0,
            copy_imported_media=None,
            project_miscopts=None,
        )

    def spot(self, path: Path, **_kw):
        self.spot_calls.append(Path(path))
        return SimpleNamespace(ok=True, track_name="SFX", position=1.0, message="")


def _make_library(
    tmp_path: Path, names: list[str]
) -> tuple[Path, Path, int]:
    db_path = tmp_path / "lib.sqlite3"
    root_dir = tmp_path / "sfx"
    root_dir.mkdir(parents=True, exist_ok=True)
    for rel in names:
        _write_wav(root_dir / rel)
    store = LibraryStore(db_path)
    root = store.add_root(root_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)
    return db_path, root_dir, root.id


# ---------------------------------------------------------------------------
# 1. SQLite thread-safe close, unified lock interrupt & rename_collection
# ---------------------------------------------------------------------------
def test_store_close_skip_threads_unified_lock_and_collection_rename(
    tmp_path: Path,
) -> None:
    db_path, _, _ = _make_library(tmp_path, ["a.wav", "b.wav"])
    store = LibraryStore(db_path)

    # LIB-4 & R2-MW-5: close(skip_thread_ids={worker_tid}) keeps worker conn
    ready = threading.Event()
    proceed = threading.Event()
    worker_tid_box: list[int] = []
    worker_ok = False

    def _worker() -> None:
        nonlocal worker_ok
        tid = threading.get_ident()
        worker_tid_box.append(tid)
        conn_before = store._conn()
        assert store.total_file_count() == 2
        ready.set()
        assert proceed.wait(timeout=3.0)
        # Must reuse the exact same tracked connection (not leaked/reopened)
        conn_after = store._conn()
        worker_ok = conn_after is conn_before and store.total_file_count() == 2
        store.close_current_thread()

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    assert ready.wait(timeout=3.0)
    wtid = worker_tid_box[0]

    # Trigger main thread conn, then close skipping worker thread
    assert store.total_file_count() == 2
    store.close(skip_thread_ids={wtid})
    tracked_tids = {tid for tid, _ in store._conns}
    assert wtid in tracked_tids
    assert threading.get_ident() not in tracked_tids

    # Safe interrupt_thread on active worker & missing tid
    store.interrupt_thread(wtid)
    store.interrupt_thread(999_999_999)

    proceed.set()
    th.join(timeout=3.0)
    assert worker_ok is True
    assert not store._conns

    # R2-LIB-12: rename_collection duplicate raises ValueError, not IntegrityError
    store2 = LibraryStore(db_path)
    try:
        c1 = store2.create_collection("Alpha")
        c2 = store2.create_collection("Beta")
        try:
            store2.rename_collection(c2.id, "Alpha")
            raise AssertionError("Expected ValueError for duplicate collection name")
        except ValueError as exc:
            assert not isinstance(exc, sqlite3.IntegrityError)
            assert "already exists" in str(exc).lower()
        store2.rename_collection(c1.id, "AlphaRenamed")
        names = {c.name for c in store2.list_collections()}
        assert "AlphaRenamed" in names
    finally:
        store2.close()


# ---------------------------------------------------------------------------
# 2. MW-1: hot-update restart releases lock, strips --add-root & safe fallback
# ---------------------------------------------------------------------------
def test_mw1_restart_releases_lock_strips_add_root_and_delayed_fallback(
    tmp_path: Path, monkeypatch
) -> None:
    create_app([])
    assert _strip_one_shot_cli_args(
        ["--db", "x.db", "--add-root", "C:\\sfx", "--add-root=D:\\more", "--foo"]
    ) == ["--db", "x.db", "--foo"]

    db_path, _, _ = _make_library(tmp_path, ["a.wav"])
    events: list[str] = []
    spawned: list[list[str]] = []
    orig_popen = subprocess.Popen

    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "--db", str(db_path), "--add-root", "C:\\tmp", "--add-root=D:\\x"],
    )
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda cmd, **_kw: (events.append("popen"), spawned.append(list(cmd))),
    )
    monkeypatch.setattr(QApplication, "quit", lambda _self=None: events.append("quit"))

    # Always uses delayed PID-waiting restart helper before on_before_restart & close
    win = BrowserWindow(
        db_path,
        audition=_FakeAudition(),
        spot_client=_FakeSpotClient(),
        on_before_restart=lambda: events.append("release_lock") or True,
    )
    try:
        _pump(lambda: win.table_model.rowCount() == 1)
        win._restart_application()
    finally:
        win.close()

    assert events[:3] == ["popen", "release_lock", "quit"]
    assert len(spawned) == 1
    assert spawned[0][1] == "-c"
    assert f"pid = {os.getpid()}" in spawned[0][2]
    assert "--add-root" not in spawned[0][2]
    assert "--db" in spawned[0][2]
    assert "wintypes.HANDLE" in spawned[0][2]

    # When on_before_restart is None, still launches identical PID-waiting helper
    spawned_fb: list[list[str]] = []
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda cmd, **_kw: spawned_fb.append(list(cmd)),
    )
    win2 = BrowserWindow(
        db_path,
        audition=_FakeAudition(),
        spot_client=_FakeSpotClient(),
    )
    try:
        _pump(lambda: win2.table_model.rowCount() == 1)
        win2._restart_application()
    finally:
        win2.close()

    assert len(spawned_fb) == 1
    assert spawned_fb[0][1] == "-c"
    assert f"pid = {os.getpid()}" in spawned_fb[0][2]
    assert "--add-root" not in spawned_fb[0][2]
    assert "wintypes.HANDLE" in spawned_fb[0][2]

    # Frozen Win32 PowerShell delayed restart must preserve spaced arguments
    if sys.platform == "win32":
        monkeypatch.setattr(subprocess, "Popen", orig_popen)
        monkeypatch.setattr("audiosearch.browser.main_window.is_frozen", lambda: True)
        out_json = tmp_path / "My Space Folder" / "argv.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        probe_py = out_json.parent / "write_argv.py"
        probe_py.write_text(
            "import json, pathlib, sys\n"
            "pathlib.Path(sys.argv[1]).write_text("
            "json.dumps(sys.argv[2:]), encoding='utf-8')\n",
            encoding="utf-8",
        )
        spaced_db = str(out_json.parent / "lib space.sqlite3")
        ps_cmd, ps_kw = _build_delayed_restart_command(
            999_999_999,
            [sys.executable, str(probe_py), str(out_json), "--db", spaced_db, "--name", "a b c"],
        )
        subprocess.run(ps_cmd, check=True, timeout=15, **ps_kw)
        assert _pump(lambda: out_json.exists(), timeout_sec=5.0)
        assert json.loads(out_json.read_text(encoding="utf-8")) == [
            "--db",
            spaced_db,
            "--name",
            "a b c",
        ]


# ---------------------------------------------------------------------------
# 3. MW-3: run tokens, _closing guards & _enter_duplicate_mode _query_gen
# ---------------------------------------------------------------------------
def test_mw3_run_tokens_closing_guards_and_dup_query_gen(tmp_path: Path) -> None:
    create_app([])
    db_path, _, _ = _make_library(tmp_path, ["a.wav", "b.wav"])
    win = BrowserWindow(
        db_path, audition=_FakeAudition(), spot_client=_FakeSpotClient()
    )
    try:
        _pump(lambda: win.table_model.rowCount() == 2)

        # Stale scan token must not hide active scan pause button
        win._scan_run_token = 5
        win.scan_pause_btn.setVisible(True)
        win.scan_label.setText("run-5")
        win._on_scan_progress(
            ScanProgress(
                root_id=1,
                scanned=1,
                added=1,
                updated=0,
                skipped=0,
                errors=0,
                current_dir="",
                status="scanning",
            ),
            4,
        )
        scan_rep = ScanReport(
            root_id=1,
            scanned=1,
            added=1,
            updated=0,
            skipped=0,
            removed=0,
            errors=0,
            status="done",
        )
        win._on_scan_done(scan_rep, 4)
        win._on_scan_failed("old err", 4)
        assert win.scan_pause_btn.isHidden() is False
        assert win.scan_label.text() == "run-5"

        # Stale dup token must not reset dup_scan_btn
        win._dup_run_token = 3
        win.dup_scan_btn.setText("暂停查重")
        dup_rep = DuplicateScanReport(
            mode="name_duration",
            status="done",
            groups_found=0,
            total_files=0,
            redundant_files=0,
            reclaimable_bytes=0,
            elapsed_seconds=0.1,
        )
        win._on_dup_scan_done(dup_rep, 2)
        win._on_dup_scan_failed("old dup err", 2)
        assert win.dup_scan_btn.text() == "暂停查重"

        # Stale AI index token must not reset ai_index_btn
        win._ai_index_run_token = 7
        win.ai_index_btn.setText("暂停建库")
        win._on_ai_index_done(
            SimpleNamespace(encoded_text=1, encoded_audio=1, elapsed_seconds=0.1), 6
        )
        win._on_ai_index_failed("old ai err", 6)
        assert win.ai_index_btn.text() == "暂停建库"

        # _enter_duplicate_mode bumps _query_gen
        q_before = win._query_gen
        win._enter_duplicate_mode()
        assert win._query_gen > q_before
    finally:
        win.close()

    # After closeEvent, all async slots must be no-ops and NOT reopen SQLite
    assert win._closing is True
    assert not win.store._conns
    called = False

    def _boom(_arg) -> None:
        nonlocal called
        called = True

    win._on_scan_done(
        ScanReport(
            root_id=1,
            scanned=0,
            added=0,
            updated=0,
            skipped=0,
            removed=0,
            errors=0,
            status="done",
        ),
        win._scan_run_token,
    )
    win._on_dup_scan_done(
        DuplicateScanReport(
            mode="name_duration",
            status="done",
            groups_found=0,
            total_files=0,
            redundant_files=0,
            reclaimable_bytes=0,
            elapsed_seconds=0.1,
        ),
        win._dup_run_token,
    )
    win._on_ai_index_done(
        SimpleNamespace(encoded_text=0, encoded_audio=0, elapsed_seconds=0.0),
        win._ai_index_run_token,
    )
    win._on_ai_coverage_reconciled()
    win._on_peaks_loaded(win._peak_gen, 1, None)  # type: ignore[arg-type]
    win._on_peaks_failed(win._peak_gen, 1, "err")
    win._on_custom_ai_done(_boom, "ok")
    win._on_custom_ai_failed(_boom, "fail")
    win._on_query_failed(win._query_gen, "err")
    win._on_ai_search_finished(
        win._ai_search_gen,
        AiSearchResponse(
            mode="semantic",
            query_text="x",
            records=(),
            hits=(),
            total_indexed_text=0,
            total_indexed_audio=0,
            elapsed_ms=1.0,
        ),
    )
    win._on_ai_search_failed(win._ai_search_gen, "err")
    win._on_thumbnails_ready()
    assert called is False
    assert not win.store._conns


# ---------------------------------------------------------------------------
# 4. R2-MW-2 & MW-15: >50 baked drag files preserved + audio temp error recovery
# ---------------------------------------------------------------------------
def test_r2_mw2_batch_drag_over_50_baked_files_and_mw15_status(
    tmp_path: Path, monkeypatch
) -> None:
    create_app([])
    names = [f"clip_{i:02d}.wav" for i in range(55)]
    db_path, _, _ = _make_library(tmp_path, names)
    win = BrowserWindow(
        db_path, audition=_FakeAudition(), spot_client=_FakeSpotClient()
    )
    try:
        _pump(lambda: win.table_model.rowCount() == 55)
        recs = [win.table_model.record_at(i) for i in range(55)]
        assert all(r is not None for r in recs)

        rem_log: list[int] = []
        monkeypatch.setattr(
            win, "_maybe_show_reaper_copy_reminder", lambda: rem_log.append(1)
        )

        # Stub render_range to create unique rendered files fast
        def _fake_render(src: Path, **kw) -> Path:
            out_dir = Path(kw["out_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / f"baked_{src.name}"
            out.write_bytes(b"RIFF0000")
            return out

        monkeypatch.setattr("audiosearch.browser.main_window.render_range", _fake_render)
        win.bake_drag_btn.setChecked(True)
        win.pitch_knob.setValue(3.0)

        pairs = win._resolve_table_drag_paths(recs)  # type: ignore[arg-type]
        assert len(pairs) == 55
        assert all(p.exists() and p.parent == win._render_dir for p, _ in pairs)
        assert len(rem_log) == 1

        # MW-15: temporary audio error updates cache key so healthy refresh recovers
        win._update_device_status()
        healthy_text = win.status_audio.text()
        win._on_audition_failed("WASAPI glitch")
        assert "WASAPI glitch" in win.status_audio.text()
        assert win.status_audio.property("statusState") == "error"
        win._update_device_status()
        assert win.status_audio.text() == healthy_text
        assert win.status_audio.property("statusState") == "idle"
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 5. R2-MW-4, R2-MW-14 & MW-16: collections duplicate/rename/delete/move
# ---------------------------------------------------------------------------
def test_r2_mw4_r2_mw14_mw16_collections_lifecycle(
    tmp_path: Path, monkeypatch
) -> None:
    create_app([])
    db_path, root_dir, root_id = _make_library(
        tmp_path, ["pack/a.wav", "pack/b.wav"]
    )
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _p, title, text, *_a: warnings.append(f"{title}:{text}"),
    )

    win = BrowserWindow(
        db_path, audition=_FakeAudition(), spot_client=_FakeSpotClient()
    )
    try:
        _pump(lambda: win.table_model.rowCount() == 2)
        c1 = win.store.create_collection("Magic")
        c2 = win.store.create_collection("UI")
        c3 = win.store.create_collection("Archive")

        # Duplicate create & rename show warning without uncaught exception
        monkeypatch.setattr(QInputDialog, "getText", lambda *_a, **_kw: ("Magic", True))
        win._on_create_collection()
        assert len(warnings) == 1
        win._on_rename_collection(c2.id)
        assert len(warnings) == 2

        # Select Magic collection, rename it -> path_edit & _location sync
        win._on_sidebar_view_selected(
            SidebarViewTarget(
                kind=KIND_COLLECTION, collection_id=c1.id, display_path="Magic"
            )
        )
        assert win.path_edit.text() == "Magic"
        monkeypatch.setattr(
            QInputDialog, "getText", lambda *_a, **_kw: ("Spells", True)
        )
        win._on_rename_collection(c1.id)
        assert win.path_edit.text() == "Spells"
        assert win._location.display_path == "Spells"
        assert win._active_sidebar is not None
        assert win._active_sidebar.display_path == "Spells"

        # Delete active collection -> reset to 全部素材
        win._on_delete_collection(c1.id)
        assert win._active_sidebar is None
        assert win._location.display_path == "全部素材"
        assert win.path_edit.text() == "全部素材"

        # MW-16: two collections mount same folder; moving B's mount must not hijack A
        folders = win.store.list_folders(root_id, parent_id=None)
        pack_f = folders[0]
        win.store.add_folder_to_collection(
            c2.id, root_id, pack_f.id, pack_f.rel_path, label="pack"
        )
        win.store.add_folder_to_collection(
            c3.id, root_id, pack_f.id, pack_f.rel_path, label="pack"
        )
        cf_a = win.store.list_collection_folders(c2.id)[0]
        cf_b = win.store.list_collection_folders(c3.id)[0]
        win._on_sidebar_view_selected(
            SidebarViewTarget(
                kind=KIND_COLLECTION_FOLDER,
                collection_id=c2.id,
                root_id=root_id,
                folder_id=pack_f.id,
                folder_rel_path=pack_f.rel_path,
                display_path=str(root_dir / "pack"),
            )
        )
        c4 = win.store.create_collection("Target")
        win._on_collection_folder_moved(cf_b.id, c4.id, 0)
        assert win._active_sidebar is not None
        assert win._active_sidebar.collection_id == c2.id

        # R2-MW-14: removing active collection folder clears _active_sidebar
        win._on_remove_collection_folder(cf_a.id)
        assert win._active_sidebar is None
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 6. MW-5, R2-MW-7, R2-MW-10, R2-MW-16: dup exit paths, AI sort & clock fmt
# ---------------------------------------------------------------------------
def test_mw5_r2_mw7_r2_mw10_r2_mw16_dup_exit_and_sort(tmp_path: Path) -> None:
    create_app([])
    db_path, _, _ = _make_library(tmp_path, ["a.wav", "b.wav"])

    class _DummyAi:
        def search_semantic(self, **kw) -> AiSearchResponse:
            return AiSearchResponse(
                mode="semantic",
                query_text=kw["query"],
                records=(),
                hits=(),
                total_indexed_text=1,
                total_indexed_audio=1,
                elapsed_ms=1.0,
            )

        def find_similar_file(self, **_kw) -> AiSearchResponse:
            return AiSearchResponse(
                mode="similar",
                query_text="a.wav",
                records=(),
                hits=(),
                total_indexed_text=1,
                total_indexed_audio=1,
                elapsed_ms=1.0,
            )

    win = BrowserWindow(
        db_path,
        audition=_FakeAudition(),
        spot_client=_FakeSpotClient(),
        ai_engine=_DummyAi(),
    )
    try:
        _pump(lambda: win.table_model.rowCount() == 2)
        rec0 = win.table_model.record_at(0)
        assert rec0 is not None

        # User hides hit_reason in AI mode; entering/exiting dup must preserve it
        win._col_layouts["ai"]["hidden"].add("hit_reason")

        # Enter duplicate mode via sidebar
        win._on_sidebar_view_selected(
            SidebarViewTarget(kind=KIND_DUPLICATES, display_path="重复文件")
        )
        assert win._dup_mode is True
        assert win.table_model.is_duplicate_mode is True

        # Path 1: switch to AI mode with empty box -> exits dup & refreshes table
        win._set_search_mode(True)
        _pump(lambda: not win.table_model.is_duplicate_mode)
        assert win._dup_mode is False
        assert win.dup_banner.isVisible() is False
        assert win._active_sidebar is None
        assert "hit_reason" in win._col_layouts["ai"]["hidden"]

        # R2-MW-10: idle AI mode ignores sorting on AI columns
        prev_sort = (win._sort_column, win._sort_asc)
        win._on_sort_changed("relevance", False)
        assert (win._sort_column, win._sort_asc) == prev_sort

        # Path 2: same-mode search history replay exits dup mode cleanly (R2-MW-7)
        win._set_search_mode(False)
        win._on_sidebar_view_selected(
            SidebarViewTarget(kind=KIND_DUPLICATES, display_path="重复文件")
        )
        assert win._dup_mode is True
        win._apply_history_entry(SimpleNamespace(mode="keyword", query="a"))
        _pump(lambda: not win.table_model.is_duplicate_mode and win.table_model.rowCount() == 1)
        assert win._dup_mode is False
        assert win.dup_banner.isVisible() is False
        assert win._active_sidebar is None

        # Path 3: Find Similar from dup mode clears KIND_DUPLICATES
        win._on_sidebar_view_selected(
            SidebarViewTarget(kind=KIND_DUPLICATES, display_path="重复文件")
        )
        win._start_find_similar(rec0.id, None)
        assert win._dup_mode is False
        assert win._active_sidebar is None
        assert "hit_reason" in win._col_layouts["ai"]["hidden"]

        # R2-MW-16 clock formatting
        assert _fmt_clock(59.9999) == "1:00.000"
        assert _fmt_clock(float("inf")) == "0:00.000"
        assert _fmt_clock(float("nan")) == "0:00.000"
        assert _fmt_short_clock(59.6) == "1:00"
        assert _fmt_short_clock(float("inf")) == "0:00"
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 7. MW-6: eventFilter passthrough & stale _current_file cleanup
# ---------------------------------------------------------------------------
def test_mw6_event_filter_passthrough_and_stale_current_file(
    tmp_path: Path,
) -> None:
    create_app([])
    db_path, _, root_id = _make_library(tmp_path, ["alpha.wav", "beta.wav"])
    spot = _FakeSpotClient(connected=True)
    win = BrowserWindow(db_path, audition=_FakeAudition(), spot_client=spot)
    win.show()
    try:
        _pump(lambda: win.table_model.rowCount() == 2)
        space_ev = QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier
        )
        enter_ev = QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier
        )
        esc_ev = QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier
        )

        # Space / Enter pass through on QPushButton, QCheckBox, QComboBox, FolderTree
        for w in (
            win.add_folder_btn,
            win.filter_fav_cb,
            win.filter_ext_combo,
            win.folder_tree,
        ):
            w.setFocus()
            _pump(timeout_sec=0.05)
            assert win._handle_key_press(space_ev, w) is False
            assert win._handle_key_press(enter_ev, w) is False

        # Table focus on row 1 while _current_file is row 0 -> Enter spots row 1
        win._on_audition_row(0)
        assert win._current_file is not None
        assert win._current_file.filename == "alpha.wav"
        win.table_view.setFocus()
        win.table_view.setCurrentIndex(win.table_model.index(1, 0))
        win.table_view.selectRow(1)
        _pump(timeout_sec=0.05)
        assert win._handle_key_press(enter_ev, win.table_view) is True
        assert spot.spot_calls[-1].name == "beta.wav"

        # F2 inline editing: Esc must pass through to editor
        desc_col = next(i for i, col in enumerate(COLUMNS) if col[0] == "description")
        win.table_view.setCurrentIndex(win.table_model.index(0, desc_col))
        win.table_view.edit(win.table_model.index(0, desc_col))
        _pump(timeout_sec=0.05)
        assert win.table_view.state() == QAbstractItemView.State.EditingState
        assert win._handle_key_press(esc_ev, win.table_view) is False

        # 0-result query clears stale _current_file
        win.search_input.setText("nonexistent_token_xyz")
        win._dispatch_query()
        _pump(lambda: win.table_model.rowCount() == 0)
        assert win._current_file is None

        # Removing root clears _current_file
        win.search_input.clear()
        win._dispatch_query()
        _pump(lambda: win.table_model.rowCount() == 2)
        win._on_audition_row(0)
        assert win._current_file is not None
        win._remove_root(root_id)
        assert win._current_file is None
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 8. MW-7..MW-14, R2-MW-6/8/9/12: silent video, seek, relocate, backoff, URLs
# ---------------------------------------------------------------------------
def test_silent_video_relocate_backoff_and_misc_mw_fixes(
    tmp_path: Path, monkeypatch
) -> None:
    create_app([])
    db_path, root_dir, root_id = _make_library(
        tmp_path, ["top/sub/a.wav", "top/b.wav"]
    )

    class _MockAi:
        def search_semantic(self, **kw) -> AiSearchResponse:
            return AiSearchResponse(
                mode="semantic",
                query_text="original_q",
                records=(),
                hits=(),
                total_indexed_text=1,
                total_indexed_audio=1,
                elapsed_ms=1.0,
            )

        def find_similar_file(self, **_kw) -> AiSearchResponse:
            return AiSearchResponse(
                mode="similar",
                query_text="a.wav",
                records=(),
                hits=(),
                total_indexed_text=1,
                total_indexed_audio=1,
                elapsed_ms=1.0,
            )

    win = BrowserWindow(
        db_path,
        audition=_FakeAudition(),
        spot_client=_FakeSpotClient(),
        ai_engine=_MockAi(),
    )
    try:
        _pump(lambda: win.table_model.rowCount() == 2)
        rec0 = win.table_model.record_at(0)
        assert rec0 is not None

        # R2-MW-8: stopping ordinary audio keeps _silent_video_state == "empty"
        win._current_file = rec0
        win._stop_playback()
        assert win._silent_video_state == "empty"

        # R2-MW-8 + MW-13: silent video rate re-anchor, selection, 0s guard, zoom skip
        fake_vid = tmp_path / "silent.mp4"
        fake_vid.write_bytes(b"00")
        silent_rec = SimpleNamespace(
            id=999,
            root_id=root_id,
            full_path=fake_vid,
            rel_path="silent.mp4",
            filename="silent.mp4",
            duration_sec=10.0,
            sample_rate=0,
            is_available=True,
            mtime_ns=1,
        )
        win._current_file = silent_rec  # type: ignore[assignment]
        win._start_silent_video(silent_rec, 1.0)  # type: ignore[arg-type]
        assert win._silent_video_state == "playing"
        win._silent_video_anchor_mono = time.monotonic() - 1.0
        win.rate_knob.setValue(2.0)
        # Re-anchored around 2.0s (1.0 start + 1.0s * 1.0x old rate), NOT 3.0s
        assert 1.8 <= win._silent_video_pos <= 2.3
        assert win._silent_video_rate == 2.0

        # Zoom on silent video does NOT submit peak job
        peak_gen_before = win._peak_gen
        win._pending_zoom = (0.0, 2.0)
        win._load_zoom_peaks()
        assert win._peak_gen == peak_gen_before

        # Pause + selection change + resume respects selection bounds
        win._pause_silent_video()
        win._on_selection_changed((4.0, 6.0))
        win._resume_silent_video()
        assert win._silent_video_start == 4.0
        assert win._silent_video_end == 6.0
        assert 4.0 <= win._silent_video_pos < 6.0

        # MW-7: switching to folder row stops silent video timer
        folder_entry = (SimpleNamespace(id=1, name="top"), str(root_dir / "top"), True)
        win.table_model._folders = [folder_entry]
        win.table_model._total_count = 1
        win._on_audition_row(0)
        assert win._silent_video_timer.isActive() is False
        assert win._silent_video_state == "empty"

        # 0-second silent video stops immediately
        zero_vid = SimpleNamespace(**{**silent_rec.__dict__, "duration_sec": 0.0})
        win._current_file = zero_vid  # type: ignore[assignment]
        win._start_silent_video(zero_vid, 0.0)  # type: ignore[arg-type]
        assert win._silent_video_state == "empty"

        # R2-MW-6: _start_find_similar clears _similar_base_resp even with preserve_subquery
        win._similar_base_resp = AiSearchResponse(
            mode="similar",
            query_text="old",
            records=(rec0,),
            hits=(),
            total_indexed_text=1,
            total_indexed_audio=1,
            elapsed_ms=1.0,
        )
        win._start_find_similar(rec0.id, None, preserve_subquery=True)
        assert win._similar_base_resp is None

        # MW-14: AI search history records resp.query_text, not edited search_input
        hist_logged: list[tuple[str, str, int]] = []
        monkeypatch.setattr(
            win._db_worker,
            "enqueue_search_history",
            lambda q, m, c: hist_logged.append((q, m, c)),
        )
        win.search_input.setText("typed_later")
        win._on_ai_search_finished(
            win._ai_search_gen,
            AiSearchResponse(
                mode="semantic",
                query_text="submitted_query",
                records=(rec0,),
                hits=(
                    AiSearchHit(
                        file_id=rec0.id,
                        rank=1,
                        score=0.9,
                        relevance_pct=90,
                        hit_reason="ok",
                    ),
                ),
                total_indexed_text=1,
                total_indexed_audio=1,
                elapsed_ms=1.0,
            ),
        )
        assert hist_logged == [("submitted_query", "ai", 1)]

        # MW-11: dropped URLs with invalid path do not crash & match indexed path
        coll = win.store.create_collection("Drops")
        win._on_urls_dropped_on_collection(
            coll.id, ["\x00bad", str(rec0.full_path)]
        )
        coll_recs = win.store.query_page(
            offset=0, limit=10, filters=QueryFilter(collection_id=coll.id)
        )
        assert rec0.id in {r.id for r in coll_recs}

        # MW-12: _OnlineCheckWorker exponential backoff never overflows at fails=2000
        online_w = _OnlineCheckWorker(
            win.store, _OnlineSignals(win), threading.Event(), base_backoff_sec=30.0
        )
        online_w._sync_backoff[root_id] = (2000, 0.0)
        delay = online_w._record_sync_failure(
            SimpleNamespace(id=root_id, path=str(root_dir)), "disk err"
        )
        assert delay == 600.0

        # R2-MW-9: _on_import_reaper_shortcuts falls back to _resolved_reaper_dir
        custom_reaper = tmp_path / "CustomReaper"
        custom_reaper.mkdir()
        win._reaper_resource_dir = str(custom_reaper)
        seen_ini: list[Path] = []

        class _StubImportDlg:
            import_report = None

            def __init__(self, _store, *, ini_path, parent=None) -> None:
                seen_ini.append(Path(ini_path))

            def exec(self) -> int:
                return 0

            def deleteLater(self) -> None:
                pass

        monkeypatch.setattr(
            "audiosearch.browser.main_window.ReaperShortcutsImportDialog",
            _StubImportDlg,
        )
        win._on_import_reaper_shortcuts()
        assert seen_ini and seen_ini[0].parent == custom_reaper

        # R2-MW-12: add_and_scan_root catches OSError
        warns: list[str] = []
        monkeypatch.setattr(
            QMessageBox,
            "warning",
            lambda _p, t, m, *_a: warns.append(f"{t}:{m}"),
        )
        monkeypatch.setattr(
            win.store,
            "add_root",
            lambda _p: (_ for _ in ()).throw(OSError("drive gone")),
        )
        win.add_and_scan_root(tmp_path / "missing_drive")
        assert len(warns) == 1
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 9. UI-1, R2-UI-1, R2-UI-9, UI-21: Inspector note preservation & shutdown
# ---------------------------------------------------------------------------
def test_ui1_r2_ui1_r2_ui9_ui21_inspector_and_popout(tmp_path: Path) -> None:
    create_app([])
    db_path, _, _ = _make_library(tmp_path, ["note_test.wav"])
    store = LibraryStore(db_path)
    try:
        rec = store.query_page(offset=0, limit=1)[0]
        panel = InspectorPanel()
        # UI-21: 6 non-rich-text labels use PlainText
        for lbl in (
            panel.title_label,
            panel.path_value_label,
            panel.brand_value_label,
            panel.package_value_label,
            panel.ucs_value_label,
            panel.detail_label,
        ):
            assert lbl.textFormat() == Qt.TextFormat.PlainText

        # UI-1: same-file refresh preserves unsaved dirty note & debounce timer
        panel.show_file(rec, {})
        panel.note_edit.setPlainText("unsaved draft")
        assert panel._note_dirty is True
        panel.show_file(rec, {})
        assert panel.note_edit.toPlainText() == "unsaved draft"
        assert panel._note_dirty is True

        # R2-UI-1: VideoPopoutDialog closes (super().closeEvent) before emitting closed
        popout = VideoPopoutDialog()
        popout.show()
        visible_in_slot: list[bool] = []
        popout.closed.connect(lambda: visible_in_slot.append(popout.isVisible()))
        popout.closeEvent(QCloseEvent())
        assert visible_in_slot == [False]
        popout.deleteLater()

        # R2-UI-9: show_file(None) and begin_shutdown zero _video_gen & block slots
        panel._video_gen = 42
        panel.show_file(None)
        assert panel._video_gen == 0
        panel.begin_shutdown()
        assert panel._closed is True
        assert panel._video_gen == 0
        panel._on_cover_resolved(1, None)
        panel._on_video_loaded(1, None)  # type: ignore[arg-type]
        panel._on_video_frame_ready(1, 0.0, None)  # type: ignore[arg-type]
        panel._on_video_failed(1, "err")
        panel._on_popout_closed()
        panel.deleteLater()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 10. UI-2, UI-24, R2-UI-2 & collections_tree slimming
# ---------------------------------------------------------------------------
def test_ui2_ui24_r2_ui2_folder_tree_and_slim_collections_tree(
    tmp_path: Path,
) -> None:
    create_app([])
    assert not hasattr(collections_tree, "CollectionsTree")
    assert collections_tree.KIND_COLLECTION == "collection"

    db_path, root_dir, root_id = _make_library(
        tmp_path, ["pack/sub/a.wav", "pack/b.wav"]
    )
    win = BrowserWindow(
        db_path, audition=_FakeAudition(), spot_client=_FakeSpotClient()
    )
    try:
        _pump(lambda: win.table_model.rowCount() == 2)
        coll = win.store.create_collection("FavPack")
        pack = win.store.list_folders(root_id, parent_id=None)[0]
        win.store.add_folder_to_collection(
            coll.id, root_id, pack.id, pack.rel_path, label="pack"
        )
        win.folder_tree.reload()

        # Find mounted pack item under FavPack and expand it
        cf_item = None
        for i in range(win.folder_tree.topLevelItemCount()):
            top = win.folder_tree.topLevelItem(i)
            for j in range(top.childCount()):
                ch = top.child(j)
                if ch.text(0) == "pack":
                    cf_item = ch
                    break
        assert cf_item is not None
        cf_item.setExpanded(True)
        _pump(lambda: cf_item.childCount() == 1)
        sub_item = cf_item.child(0)
        assert sub_item.text(0) == "sub"

        # R2-UI-2: child of collection-mounted folder keeps collection context
        emitted: list[SidebarViewTarget] = []
        win.folder_tree.viewSelected.connect(emitted.append)
        win.folder_tree.setCurrentItem(sub_item)
        assert emitted and emitted[-1].kind == KIND_COLLECTION_FOLDER
        assert emitted[-1].collection_id == coll.id

        # UI-2: reload() clears stale item refs before clear()
        win.folder_tree._drag_item = cf_item
        win.folder_tree._press_prev_item = cf_item
        win.folder_tree.reload()
        assert win.folder_tree._drag_item is None
        assert win.folder_tree._press_prev_item is None

        # UI-24: collection mount remains expanded after reload even if physical is collapsed
        reloaded_cf = None
        for i in range(win.folder_tree.topLevelItemCount()):
            top = win.folder_tree.topLevelItem(i)
            for j in range(top.childCount()):
                ch = top.child(j)
                if ch.text(0) == "pack":
                    reloaded_cf = ch
                    break
        assert reloaded_cf is not None
        assert reloaded_cf.isExpanded() is True
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 11. UI-4, UI-9..13, R2-UI-3, R2-UI-4: FileTableView & FileTableModel
# ---------------------------------------------------------------------------
def test_file_table_page_retry_unc_video_edit_and_standalone_enter(
    tmp_path: Path, monkeypatch
) -> None:
    create_app([])
    # UI-13: long UNC path round-trip
    unc = r"\\fileserver\share\dir\sound.wav"
    ext = _to_win32_extended_path(unc)
    assert ext.startswith("\\\\?\\UNC\\fileserver\\share\\")
    assert _strip_win32_extended_prefix(ext) == unc

    db_path, root_dir, root_id = _make_library(tmp_path, ["a.wav", "b.wav"])
    store = LibraryStore(db_path)
    try:
        model = FileTableModel(store)
        view = FileTableView(model)
        recs = store.query_page(offset=0, limit=10)
        model.apply_snapshot(
            total_count=2,
            first_page=recs,
            query="",
            root_id=None,
            folder_id=None,
            folder_rel_path="",
            include_subfolders=True,
            sort_column="filename",
            sort_asc=True,
        )

        # UI-4: failed page load removes _in_flight_pages without caching []
        model._in_flight_pages.add(3)
        model._on_page_loaded(model._snapshot_gen, 3, [], False)
        assert 3 not in model._in_flight_pages
        assert 3 not in model._pages

        # UI-10: _on_model_reset stops key repeat audition timer
        view._key_repeat_audition_timer.start()
        view._on_model_reset()
        assert view._key_repeat_audition_timer.isActive() is False

        # UI-12: standalone multi-select Enter emits spotFilesRequested
        spotted: list[list[int]] = []
        view.spotFilesRequested.connect(spotted.append)
        view.setCurrentIndex(model.index(0, 0))
        view.selectAll()
        ev = QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier
        )
        view.keyPressEvent(ev)
        assert spotted and len(spotted[0]) == 2

        # R2-UI-4: unchanged stripped setData returns False; video row not editable
        desc_col = next(i for i, col in enumerate(COLUMNS) if col[0] == "description")
        assert model.flags(model.index(0, desc_col)) & Qt.ItemFlag.ItemIsEditable
        assert model.setData(model.index(0, desc_col), "   ") is False
        vid_path = root_dir / "clip.mp4"
        vid_path.write_bytes(b"00")
        vid_rec = replace(recs[0], filename="clip.mp4", rel_path="clip.mp4", ext=".mp4")
        model._pages[0] = [vid_rec, recs[1]]
        assert not (model.flags(model.index(0, desc_col)) & Qt.ItemFlag.ItemIsEditable)
        assert model.setData(model.index(0, desc_col), "hello") is False

        # flags() must never trigger synchronous store.query_page() on uncached rows
        model._file_total_count = 250
        model._total_count = 250
        model.set_scroll_throttled(True)
        query_calls: list[int] = []
        orig_qp = store.query_page

        def _spy_qp(*args, **kwargs):
            query_calls.append(1)
            return orig_qp(*args, **kwargs)

        monkeypatch.setattr(store, "query_page", _spy_qp)
        uncached_flags = model.flags(model.index(210, desc_col))
        assert not (uncached_flags & Qt.ItemFlag.ItemIsEditable)
        assert query_calls == []
        model.set_scroll_throttled(False)
        model._file_total_count = 2
        model._total_count = 2

        # UI-11: single-file drag passes file_ids to start_file_drag
        captured_ids: list[list[int] | None] = []
        monkeypatch.setattr(
            "audiosearch.browser.file_table.start_file_drag",
            lambda _w, _p, *, file_ids=None: captured_ids.append(file_ids) or True,
        )
        model._pages[0] = recs
        view.clearSelection()
        view._start_drag_for_row(0)
        assert captured_ids == [[recs[0].id]]

        model.begin_shutdown()
        view.deleteLater()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 12. UI-3, UI-5, UI-6, UI-7, UI-16, R2-UI-5..8: Metadata & Tools Dialogs
# ---------------------------------------------------------------------------
def test_metadata_and_tools_dialogs_safety_and_state(
    tmp_path: Path, monkeypatch
) -> None:
    create_app([])
    db_path, _, _ = _make_library(tmp_path, ["one.wav", "two.wav"])
    store = LibraryStore(db_path)
    try:
        recs = store.query_page(offset=0, limit=10)
        id1, id2 = recs[0].id, recs[1].id
        store.update_file_metadata(id1, {"description": "  keep me  "}, source="user")

        # R2-UI-5: single-file editor stores stripped initial values
        ed1 = MetadataEditorDialog(store, [id1])
        assert ed1._single_initial["description"] == "keep me"
        ed1.deleteLater()

        warns: list[str] = []
        monkeypatch.setattr(
            QMessageBox, "warning", lambda _p, t, m, *_a: warns.append(f"{t}:{m}")
        )

        # UI-3: batch_ucs_combo ignores stale itemData when text is manually edited
        ed_batch = MetadataEditorDialog(store, [id1, id2])
        ed_batch.batch_ucs_combo.setCurrentIndex(1)
        ed_batch.batch_ucs_combo.setEditText("zzzz_nonexistent_ucs_term")
        ed_batch._on_apply_ucs_batch()
        assert warns and "有效 UCS 分类" in warns[-1]
        assert store.get_canonical_metadata(id1).get("cat_id", ("", "", False))[0] == ""
        ed_batch.deleteLater()

        # UI-5 & R2-UI-6: WriteBackDialog blocks close while running & scopes discard
        wb = WriteBackDialog(store, [id2], async_preview=False)
        assert wb.discard_btn.isEnabled() is False  # id2 is clean while id1 is dirty
        wb._op_running = True
        ev = QCloseEvent()
        wb.closeEvent(ev)
        assert ev.isAccepted() is False
        wb._op_running = False
        wb.deleteLater()

        # WriteBackDialog worker on_progress swallows RuntimeError if dialog destroyed
        wb2 = WriteBackDialog(store, [id1], async_preview=False)
        wb_finished = threading.Event()

        def _stub_exec_wb(_s, _ids, *, on_progress=None):
            if on_progress is not None:
                on_progress(1, 1, "one.wav")
            wb_finished.set()
            return SimpleNamespace(
                batch_id=1, succeeded=1, failed=0, skipped=0, errors=[]
            )

        monkeypatch.setattr(
            "audiosearch.browser.metadata_dialogs.execute_write_back", _stub_exec_wb
        )
        monkeypatch.setattr(
            wb2,
            "_progressSig",
            SimpleNamespace(emit=lambda *_a: (_ for _ in ()).throw(RuntimeError("gone"))),
        )
        wb2._on_execute_write()
        assert wb_finished.wait(timeout=3.0)
        if wb2._worker_thread is not None:
            wb2._worker_thread.join(timeout=3.0)
        wb2._op_running = False
        wb2.deleteLater()

        # UI-6, UI-7, R2-UI-8: AiEnrichDialog snapshots, pops cleared & handles errors
        def _failing_provider():
            raise RuntimeError("cuda unavailable")

        ai_dlg = AiEnrichDialog(
            store,
            [id1],
            run_ai_job=lambda fn, ok, err: None,
            ai_index=None,
            ai_engine_provider=_failing_provider,
        )
        ai_dlg.start_analysis()
        assert ai_dlg.analyze_btn.isEnabled() is True
        assert "cuda unavailable" in ai_dlg.status_label.text()

        # Test UI-6 pop on cleared/dash cell, UCS dropdown swap & UI-7 cancel on close
        store.update_file_metadata(
            id1,
            {"cat_id": "AIRBlow", "category": "AIR", "subcategory": "BLOW"},
            source="user",
        )
        e_top1 = SimpleNamespace(
            cat_id="AMBBird",
            category="AMBIENCE",
            subcategory="BIRDSONG",
            category_zh="环境",
            subcategory_zh="鸟鸣",
        )
        e_alt = SimpleNamespace(
            cat_id="AIRBrst",
            category="AIR",
            subcategory="BURST",
            category_zh="气流",
            subcategory_zh="喷气",
        )
        e_orig = SimpleNamespace(
            cat_id="AIRBlow",
            category="AIR",
            subcategory="BLOW",
            category_zh="气流",
            subcategory_zh="吹风",
        )
        sug = SimpleNamespace(
            file_id=id1,
            filename="one.wav",
            suggested_fields={
                "cat_id": "AMBBird",
                "category": "AMBIENCE",
                "subcategory": "BIRDSONG",
                "description": "ai_desc",
                "keywords": "ai_kw",
            },
            current_fields={
                "cat_id": "AIRBlow",
                "category": "AIR",
                "subcategory": "BLOW",
                "description": "keep me",
                "keywords": "",
            },
            top_ucs=[
                SimpleNamespace(entry=e_top1, score=0.9),
                SimpleNamespace(entry=e_alt, score=0.8),
                SimpleNamespace(entry=e_orig, score=0.7),
            ],
            confidence=0.9,
            note="ok",
        )
        ai_dlg._on_analysis_done([sug], run_opts=(True, True, False, "only_empty"))
        ai_dlg._row_ucs_combos[0].setCurrentIndex(1)  # switch to AIRBrst/AIR/BURST
        ai_dlg.results_table.item(0, 3).setText("—")
        ai_dlg.results_table.item(0, 4).setText("manual_kw")
        ai_dlg._on_apply()
        fields_after = store.get_canonical_metadata(id1)
        assert fields_after["description"][0] == "keep me"
        assert fields_after["keywords"][0] == "manual_kw"
        assert (
            fields_after["cat_id"][0],
            fields_after["category"][0],
            fields_after["subcategory"][0],
        ) == ("AIRBrst", "AIR", "BURST")

        # Switching to original entry must NOT fall back to Top-1
        store.update_file_metadata(
            id1,
            {"cat_id": "AIRBlow", "category": "AIR", "subcategory": "BLOW"},
            source="user",
        )
        ai_dlg._on_analysis_done([sug], run_opts=(True, True, False, "only_empty"))
        ai_dlg._row_ucs_combos[0].setCurrentIndex(2)  # original AIRBlow/AIR/BLOW
        ai_dlg.results_table.item(0, 3).setText("—")
        ai_dlg.results_table.item(0, 4).setText("—")
        ai_dlg._on_apply()
        fields_same = store.get_canonical_metadata(id1)
        assert (
            fields_same["cat_id"][0],
            fields_same["category"][0],
            fields_same["subcategory"][0],
        ) == ("AIRBlow", "AIR", "BLOW")

        ai_dlg.closeEvent(QCloseEvent())
        assert ai_dlg._closed is True
        assert ai_dlg._cancel_event.is_set() is True
        ai_dlg.deleteLater()

        # R2-UI-7: BatchRenameDialog catches execute error cleanly
        ren = BatchRenameDialog(store, [id1])
        ren.template_edit.setText("{filename}_renamed")
        monkeypatch.setattr(
            "audiosearch.browser.metadata_tools_dialogs.execute_batch_rename",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("access denied")),
        )
        ren._on_execute()
        assert any("access denied" in w for w in warns)
        ren.deleteLater()

        # UI-16: CsvMetadataDialog clears stale preview when loading bad/missing file
        csv_dlg = CsvMetadataDialog(store, [id1])
        csv_dlg._import_preview = object()  # type: ignore[assignment]
        csv_dlg.import_table.setRowCount(1)
        csv_dlg.apply_import_btn.setEnabled(True)
        csv_dlg.load_import_file(tmp_path / "does_not_exist.csv")
        assert csv_dlg._import_preview is None
        assert csv_dlg.import_table.rowCount() == 0
        assert csv_dlg.apply_import_btn.isEnabled() is False
        csv_dlg.deleteLater()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 13. UI-14, UI-17, UI-19, UI-22, UI-25, R2-UI-12: Widgets, Drag & Formatting
# ---------------------------------------------------------------------------
def test_drag_knob_formatting_mime_and_theme(tmp_path: Path, monkeypatch) -> None:
    create_app([])
    # UI-14: fine wheel (Shift) never stalls at 2.79 / 3.75
    knob = DragValueControl(
        "变速",
        minimum=0.25,
        maximum=4.0,
        default=1.0,
        value_format=lambda v: f"{v:.2f}x",
        wheel_step=0.05,
        decimals=2,
    )
    knob.setValue(2.79)
    ev = QWheelEvent(
        QPointF(5.0, 5.0),
        QPointF(5.0, 5.0),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.ShiftModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    for _ in range(5):
        knob.wheelEvent(ev)
    assert knob.value() > 2.80

    # UI-22: non-finite ignored
    cur = knob.value()
    knob.setValue(float("nan"))
    knob.setValue(float("inf"))
    assert knob.value() == cur

    # R2-UI-12: inline -.5 / +.5 accepted
    knob2 = DragValueControl(
        "变调",
        minimum=-24.0,
        maximum=24.0,
        default=0.0,
        value_format=lambda v: f"{v:+.1f} st",
        wheel_step=1.0,
        decimals=1,
    )
    assert knob2.submit_text("-.5") is True
    assert math.isclose(knob2.value(), -0.5, abs_tol=1e-6)
    assert knob2.submit_text("+.5") is True
    assert math.isclose(knob2.value(), 0.5, abs_tol=1e-6)
    knob.deleteLater()
    knob2.deleteLater()

    # UI-17: start_files_drag keeps file_ids aligned when skipping missing paths
    from PySide6.QtGui import QDrag
    from PySide6.QtWidgets import QWidget

    captured_mimes: list[object] = []

    def _fake_exec(self_drag, *_args, **_kw):
        captured_mimes.append(self_drag.mimeData())
        return Qt.DropAction.CopyAction

    monkeypatch.setattr(QDrag, "exec", _fake_exec)
    host = QWidget()
    good = _write_wav(tmp_path / "good.wav")
    missing = tmp_path / "gone.wav"
    assert start_files_drag(host, [missing, good], file_ids=[10, 20]) is True
    assert len(captured_mimes) == 1
    mime = captured_mimes[0]
    assert json.loads(bytes(mime.data(FILE_IDS_MIME)).decode("utf-8")) == [20]  # type: ignore[union-attr]
    host.deleteLater()

    # UI-19: formatting rounding and non-finite guards
    assert format_duration(59.999) == "1:00.00"
    assert format_duration(float("inf")) == "0.00s"
    assert format_duration(float("nan")) == "0.00s"
    assert format_axis_time(59.999, 120.0) == "1:00"
    assert format_axis_time(float("nan"), 10.0) == "0:00.00"

    # UI-25 & R2-UI-11: no invalid QSS line-height, and apply_theme refreshes palette
    assert "line-height:" not in build_stylesheet("standard")
    app = QApplication.instance()
    assert app is not None
    apply_theme(app, "standard")
    from PySide6.QtGui import QPalette

    app.setPalette(QPalette())
    apply_theme(app, "standard")
    assert app.palette().color(QPalette.ColorRole.Window).name().lower() == "#1b1a18"


# ---------------------------------------------------------------------------
# 14. META-16, META-17, META-18, R2-META-11: CSV round-trip, formulas & tx
# ---------------------------------------------------------------------------
def test_csv_multiline_formulas_missing_cols_aliases_and_atomic_tx(
    tmp_path: Path, monkeypatch
) -> None:
    db_path, _, _ = _make_library(tmp_path, ["'-take1.wav", "b.wav"])
    store = LibraryStore(db_path)
    try:
        recs = store.query_page(offset=0, limit=10)
        f1 = next(r for r in recs if r.filename == "'-take1.wav")
        f2 = next(r for r in recs if r.filename == "b.wav")
        store.update_file_metadata(
            f1.id,
            {
                "description": "line1\nline2",
                "keywords": "=CMD|'/C calc'!A0",
                "notes": "'-3dB hit'",
                "fx_name": "'normal quote",
                "designer": "Alice",
            },
            source="user",
        )
        store.set_note(f1.id, "\r=1+1")
        store.set_note(f2.id, " =CMD('calc')")

        # META-16 & META-17: multiline, \r, leading-space formula & leading-' bijection
        out_csv = tmp_path / "meta.csv"
        export_metadata_csv(store, out_csv, file_ids=[f1.id, f2.id])
        raw_text = out_csv.read_bytes().decode("utf-8-sig")
        assert "'=CMD|'/C calc'!A0" in raw_text
        assert "' =CMD('calc')" in raw_text
        assert "''-3dB hit'" in raw_text
        assert "''-take1.wav" in raw_text
        _headers, rows = read_csv_rows(out_csv)
        assert len(rows) == 2
        assert rows[0]["description"] == "line1\nline2"
        assert rows[0]["keywords"] == "'=CMD|'/C calc'!A0"
        assert rows[0]["notes"] == "''-3dB hit'"
        assert rows[0]["fx_name"] == "'normal quote"
        assert rows[0]["user_note"] == "'\r=1+1"
        assert rows[1]["user_note"] == "' =CMD('calc')"
        roundtrip_prev = preview_metadata_csv_import(store, out_csv)
        assert roundtrip_prev.total_rows == 2
        assert roundtrip_prev.matched == ()
        assert roundtrip_prev.skipped == ()

        # Verify unescaping restores all tricky values & matches filename cleanly
        store.update_file_metadata(
            f1.id, {"keywords": "", "notes": "", "fx_name": ""}, source="user"
        )
        store.set_note(f1.id, "")
        store.set_note(f2.id, "")
        restore_prev = preview_metadata_csv_import(store, out_csv)
        rest_map = {
            c.field: (c.before, c.after) for c in restore_prev.matched[0].changes
        }
        assert rest_map["keywords"] == ("", "=CMD|'/C calc'!A0")
        assert rest_map["notes"] == ("", "'-3dB hit'")
        assert rest_map["fx_name"] == ("", "'normal quote")
        assert rest_map["user_note"] == ("", "\r=1+1")
        rest_map2 = {
            c.field: (c.before, c.after) for c in restore_prev.matched[1].changes
        }
        assert rest_map2["user_note"] == ("", " =CMD('calc')")
        apply_metadata_csv_import(store, out_csv)
        canon1 = store.get_canonical_metadata(f1.id)
        assert canon1["keywords"][0] == "=CMD|'/C calc'!A0"
        assert canon1["notes"][0] == "'-3dB hit'"
        assert canon1["fx_name"][0] == "'normal quote"
        f1_fresh = store.get_file(f1.id)
        assert f1_fresh is not None and f1_fresh.note == "\r=1+1"
        f2_fresh = store.get_file(f2.id)
        assert f2_fresh is not None and f2_fresh.note == " =CMD('calc')"

        # Hand-authored CSV matching filename "'-take1.wav" without file_id also matches
        by_name_csv = tmp_path / "by_name.csv"
        by_name_csv.write_text(
            "filename,designer\n'-take1.wav,Bob\n", encoding="utf-8"
        )
        by_name_prev = preview_metadata_csv_import(store, by_name_csv)
        assert len(by_name_prev.matched) == 1
        assert by_name_prev.matched[0].file_id == f1.id
        store.set_note(f1.id, "")

        # META-18: missing column stays None & does NOT wipe DB on overwrite_empty=True
        partial_csv = tmp_path / "partial.csv"
        partial_csv.write_text(
            f"File ID,User Note,Description\n{f1.id},hello,updated\n",
            encoding="utf-8",
        )
        preview = preview_metadata_csv_import(
            store, partial_csv, overwrite_empty=True
        )
        assert len(preview.matched) == 1
        part_map = {c.field: (c.before, c.after) for c in preview.matched[0].changes}
        assert "designer" not in part_map  # missing column skipped!
        assert part_map["user_note"] == ("", "hello")
        assert part_map["description"] == ("line1\nline2", "updated")

        # R2-META-11: duplicate file_id rows merge cleanly
        dup_csv = tmp_path / "dup.csv"
        dup_csv.write_text(
            f"file_id,description,keywords\n{f1.id},first,k1\n{f1.id},,k2\n",
            encoding="utf-8",
        )
        dup_prev = preview_metadata_csv_import(store, dup_csv, overwrite_empty=False)
        assert len(dup_prev.matched) == 1
        dup_map = {c.field: (c.before, c.after) for c in dup_prev.matched[0].changes}
        assert dup_map["description"][1] == "first"
        assert dup_map["keywords"][1] == "k2"

        # META-18: atomic transaction rollback if mid-import write raises
        tx_csv = tmp_path / "tx.csv"
        tx_csv.write_text(
            f"file_id,description\n{f1.id},tx1\n{f2.id},tx2\n",
            encoding="utf-8",
        )
        orig_update = store.update_file_metadata
        calls = 0

        def _fail_second(fid: int, updates: dict[str, str], **kw):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("simulated crash")
            return orig_update(fid, updates, **kw)

        monkeypatch.setattr(store, "update_file_metadata", _fail_second)
        try:
            apply_metadata_csv_import(store, tx_csv)
            raise AssertionError("Expected RuntimeError")
        except RuntimeError:
            pass
        # First file's update must have been rolled back!
        assert store.get_canonical_metadata(f1.id)["description"][0] == "line1\nline2"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 15. Polish: R5 write-back/undo closeEvent & restart protection + target_ids
# ---------------------------------------------------------------------------
def test_r5_write_back_and_undo_threads_protected_on_close_restart_and_exit(
    tmp_path: Path, monkeypatch
) -> None:
    from audiosearch.browser import __main__ as browser_main_mod

    create_app([])
    db_path, _, _ = _make_library(tmp_path, ["alpha.wav", "beta.wav"])

    # 1. BrowserWindow.closeEvent & _restart_application block while WriteBack/Undo alive,
    #    but allow closing while read-only WhistleWritePreview is alive.
    for thread_name in ("WhistleWriteBack", "WhistleUndoWriteBack"):
        win = BrowserWindow(
            db_path, audition=_FakeAudition(), spot_client=_FakeSpotClient()
        )
        release_ev = threading.Event()
        started_ev = threading.Event()
        spawned: list[object] = []
        monkeypatch.setattr(
            subprocess,
            "Popen",
            lambda cmd, _box=spawned, **_kw: _box.append(cmd),
        )

        def _hold_write(
            s_ev: threading.Event = started_ev,
            r_ev: threading.Event = release_ev,
        ) -> None:
            s_ev.set()
            r_ev.wait(timeout=5.0)

        th = threading.Thread(target=_hold_write, name=thread_name, daemon=True)
        th.start()
        assert started_ev.wait(timeout=2.0)
        try:
            _pump(lambda _w=win: _w.table_model.rowCount() == 2)
            win._register_background_thread(th)
            assert win._active_write_back_threads() == [th]

            ev = QCloseEvent()
            win.closeEvent(ev)
            assert ev.isAccepted() is False
            assert win._closing is False
            assert win.store.total_file_count() == 2
            assert "写回" in win.statusBar().currentMessage()

            # _restart_application must also refuse while active write-back/undo runs
            win._restart_application()
            assert spawned == []
            assert win._closing is False

            # Process-wide exit blocker guard must never allow os._exit while active
            assert browser_main_mod._has_lingering_exit_blockers(win) is False
            win._has_lingering_workers = True
            assert browser_main_mod._has_lingering_exit_blockers(win) is False
            win._has_lingering_workers = False
        finally:
            release_ev.set()
            th.join(timeout=3.0)
            win.close()
        assert win._closing is True

    # Read-only WhistleWritePreview does NOT block closeEvent
    win_prev = BrowserWindow(
        db_path, audition=_FakeAudition(), spot_client=_FakeSpotClient()
    )
    prev_started = threading.Event()
    prev_release = threading.Event()

    def _hold_preview() -> None:
        prev_started.set()
        prev_release.wait(timeout=2.0)

    th_prev = threading.Thread(
        target=_hold_preview, name="WhistleWritePreview", daemon=True
    )
    th_prev.start()
    assert prev_started.wait(timeout=2.0)
    try:
        _pump(lambda: win_prev.table_model.rowCount() == 2)
        win_prev._register_background_thread(th_prev)
        assert win_prev._active_write_back_threads() == []
        ev_p = QCloseEvent()
        win_prev.closeEvent(ev_p)
        assert ev_p.isAccepted() is True
        assert win_prev._closing is True
    finally:
        prev_release.set()
        th_prev.join(timeout=3.0)

    # 2. Defense-in-depth: store.interrupt_all(skip_thread_ids=...) skips protected TID,
    #    and unexpected write-back thread late in closeEvent keeps conn & never triggers os._exit.
    win_def = BrowserWindow(
        db_path, audition=_FakeAudition(), spot_client=_FakeSpotClient()
    )
    _pump(lambda: win_def.table_model.rowCount() == 2)
    late_started = threading.Event()
    late_release = threading.Event()
    late_tid_box: list[int] = []
    late_ok = False

    def _late_writer() -> None:
        nonlocal late_ok
        tid = threading.get_ident()
        late_tid_box.append(tid)
        conn_before = win_def.store._conn()
        assert win_def.store.total_file_count() == 2
        late_started.set()
        assert late_release.wait(timeout=5.0)
        # Must NOT have been interrupted or closed during closeEvent
        late_ok = (
            win_def.store._conn() is conn_before
            and win_def.store.total_file_count() == 2
        )
        win_def.store.close_current_thread()

    th_late = threading.Thread(
        target=_late_writer, name="WhistleWriteBack", daemon=True
    )
    orig_flush = win_def._flush_saved_settings
    interrupt_calls: list[set[int] | None] = []
    orig_interrupt_all = win_def.store.interrupt_all

    def _spy_interrupt_all(*, skip_thread_ids=None, only_current_thread=False) -> None:
        interrupt_calls.append(set(skip_thread_ids) if skip_thread_ids else None)
        orig_interrupt_all(
            skip_thread_ids=skip_thread_ids,
            only_current_thread=only_current_thread,
        )

    def _spawn_late_after_entry_check() -> None:
        orig_flush()
        th_late.start()
        assert late_started.wait(timeout=2.0)
        win_def._register_background_thread(th_late)

    monkeypatch.setattr(win_def.store, "interrupt_all", _spy_interrupt_all)
    monkeypatch.setattr(win_def, "_flush_saved_settings", _spawn_late_after_entry_check)
    try:
        ev_def = QCloseEvent()
        win_def.closeEvent(ev_def)
        assert ev_def.isAccepted() is True
        wtid = late_tid_box[0]
        assert interrupt_calls and interrupt_calls[0] == {wtid}
        assert wtid in {tid for tid, _ in win_def.store._conns}
        assert win_def.has_lingering_workers is False
        assert browser_main_mod._has_lingering_exit_blockers(win_def) is False
    finally:
        late_release.set()
        th_late.join(timeout=3.0)
    assert late_ok is True
    assert not win_def.store._conns

    # 3. WriteBackDialog._on_execute_write passes exact preview target_ids (not None)
    store = LibraryStore(db_path)
    try:
        recs = store.query_page(offset=0, limit=10)
        id1, id2 = recs[0].id, recs[1].id
        store.update_file_metadata(id1, {"description": "first"}, source="user")

        before_ids: list[list[int]] = []
        exec_ids: list[list[int] | None] = []
        done_ev = threading.Event()

        def _capture_exec(_s, file_ids, *, on_progress=None):
            exec_ids.append(list(file_ids) if file_ids is not None else None)
            done_ev.set()
            return SimpleNamespace(succeeded=[], failed=[], skipped=[])

        monkeypatch.setattr(
            "audiosearch.browser.metadata_dialogs.execute_write_back",
            _capture_exec,
        )
        dlg = WriteBackDialog(
            store,
            None,
            before_disk_write=lambda ids: before_ids.append(list(ids)),
            async_preview=False,
        )
        try:
            # Dirty a second file AFTER preview was computed
            store.update_file_metadata(id2, {"description": "late"}, source="user")
            dlg._on_execute_write()
            assert done_ev.wait(timeout=3.0)
            if dlg._worker_thread is not None:
                dlg._worker_thread.join(timeout=3.0)
            assert before_ids == [[id1]]
            assert exec_ids == [[id1]]
        finally:
            dlg._op_running = False
            dlg.close()
            dlg.deleteLater()
    finally:
        store.close()
