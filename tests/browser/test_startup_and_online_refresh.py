"""Behavioral tests for startup fluidity, single-instance guard, patch sentinel safety, and async online refresh."""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QEventLoop
from PySide6.QtWidgets import QMenu

from audiosearch.ai.vector_store import LibraryVectorIndex
from audiosearch.browser.__main__ import launch_browser
from audiosearch.browser.main_window import BrowserWindow, create_app
from audiosearch.browser.single_instance import (
    SingleInstanceGuard,
    notify_existing_instance,
)
from audiosearch.browser.startup_perf import STARTUP_LOG_FILENAME, StartupProfiler
from audiosearch.browser.updater import (
    RUNTIME_ABI,
    UpdateManifest,
    apply_patch_zip,
    effective_version,
    mark_patch_boot_healthy,
    restore_patch_boot_sentinel_if_pending,
)
from audiosearch.library.scanner import LibraryScanner
from audiosearch.library.store import LibraryStore, QueryFilter

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _write_wav(path: Path, *, duration_sec: float = 0.2, sr: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, int(sr * duration_sec))
    samples = np.zeros(n, dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


class _FakeAudition:
    def __init__(self) -> None:
        self.device_error = None
        self.output_rate_hz = 48000
        self.active_device_name = "Fake"
        self.device_fallback = False
        self.state = "empty"
        self.position_seconds = 0.0
        self.current_file_id = None
        self.positionChanged = _DummySignal()
        self.stateChanged = _DummySignal()
        self.failed = _DummySignal()

    def set_volume_db(self, _db: float) -> None:
        pass

    def set_loop(self, _enabled: bool) -> None:
        pass

    def set_selection(self, _sel) -> None:
        pass

    def set_pitch_rate(self, _p: float, _r: float) -> None:
        pass

    def set_preserve_pitch(self, _enabled: bool) -> None:
        pass

    def stop(self) -> None:
        self.state = "empty"

    def close(self) -> None:
        self.state = "empty"


class _DummySignal:
    def connect(self, _fn) -> None:
        pass


def _pump(app, *, timeout_sec: float = 2.0, cond=None) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if cond is not None and cond():
            return True
        time.sleep(0.01)
    app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
    return bool(cond()) if cond is not None else True


def _load_launcher_module(name: str = "whistle_launcher_beh_test"):
    launcher_path = Path(__file__).resolve().parents[2] / "packaging" / "launcher.py"
    spec = importlib.util.spec_from_file_location(name, str(launcher_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_patch_zip(zip_path: Path, *, version: str, min_abi: int = RUNTIME_ABI) -> tuple[str, int]:
    import hashlib
    import json
    import zipfile

    manifest = {"version": version, "min_runtime_abi": min_abi}
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("audiosearch/__init__.py", f'__version__ = "{version}"\n')
        zf.writestr("patch_manifest.json", json.dumps(manifest))
    raw = zip_path.read_bytes()
    return hashlib.sha256(raw).hexdigest(), len(raw)


def test_right_click_subfolder_refresh_scans_only_target_subtree_async(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib_dir = tmp_path / "sfx"
    a_wav = lib_dir / "pack_a" / "hit_a.wav"
    b_wav = lib_dir / "pack_b" / "hit_b.wav"
    _write_wav(a_wav)
    _write_wav(b_wav)

    db_path = tmp_path / "lib.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(lib_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    app = create_app([])
    win = BrowserWindow(db_path, audition=_FakeAudition(), enable_agent_ipc=False)
    try:
        win.show()
        assert _pump(app, timeout_sec=2.0, cond=lambda: win.table_model.rowCount() == 2)

        # Verify FolderTree context menu emits (root_id, rel_path) for subfolder and avoids sync exists()
        win.folder_tree.set_local_roots_expanded(True)
        root_item = win.folder_tree.find_root_item(root.id)
        assert root_item is not None
        win.folder_tree.expandItem(root_item)
        _pump(app, timeout_sec=0.2)
        pack_a_item = next(
            root_item.child(i)
            for i in range(root_item.childCount())
            if root_item.child(i).text(0) == "pack_a"
        )
        win.folder_tree.scrollToItem(pack_a_item)
        _pump(app, timeout_sec=0.1)

        # Make sure safe_path_exists is NOT called when opening the context menu
        def _forbid_sync_exists(_p):
            raise AssertionError("Context menu popup must not call safe_path_exists synchronously")

        captured_menu: list[QMenu] = []

        class _NoExecMenu(QMenu):
            def exec(self, *_args, **_kwargs):
                captured_menu.append(self)
                return None

        with monkeypatch.context() as mp:
            mp.setattr("audiosearch.browser.folder_tree.safe_path_exists", _forbid_sync_exists)
            mp.setattr("audiosearch.browser.folder_tree.QMenu", _NoExecMenu)
            rect = win.folder_tree.visualItemRect(pack_a_item)
            assert rect.isValid()
            win.folder_tree._on_context_menu(rect.center())
        assert captured_menu
        refresh_act = next(
            act for act in captured_menu[-1].actions() if act.text() == "刷新在线状态"
        )
        emitted: list[tuple[object, str]] = []
        win.folder_tree.refreshOnlineRequested.connect(lambda rid, rp: emitted.append((rid, rp)))

        # Remove both files on disk, then trigger refresh ONLY on pack_a
        a_wav.unlink()
        b_wav.unlink()

        folder_calls: list[tuple[int, str, int]] = []
        root_calls: list[int] = []
        orig_folder = win.store.refresh_folder_online
        orig_root = win.store.refresh_root_folders_online

        def _spy_folder(rid: int, rel: str, **kw):
            folder_calls.append((rid, rel, threading.get_ident()))
            return orig_folder(rid, rel, **kw)

        def _spy_root(rid=None, **kw):
            root_calls.append(1)
            return orig_root(rid, **kw)

        monkeypatch.setattr(win.store, "refresh_folder_online", _spy_folder)
        monkeypatch.setattr(win.store, "refresh_root_folders_online", _spy_root)

        refresh_act.trigger()
        assert emitted == [(root.id, "pack_a")]

        assert _pump(
            app,
            timeout_sec=2.0,
            cond=lambda: "已刷新在线状态" in win.statusBar().currentMessage(),
        )
        assert len(folder_calls) == 1
        assert folder_calls[0][0] == root.id
        assert folder_calls[0][1] == "pack_a"
        assert folder_calls[0][2] != threading.main_thread().ident
        assert root_calls == []

        by_name = {r.filename: r for r in win.store.query_page(offset=0, limit=10)}
        assert by_name["hit_a.wav"].is_available is False
        assert by_name["hit_b.wav"].is_available is True
    finally:
        win.close()
        app.processEvents()


def test_manual_root_refresh_is_non_blocking_and_deduplicates_reentry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib_dir = tmp_path / "sfx"
    _write_wav(lib_dir / "pack" / "a.wav")
    db_path = tmp_path / "lib.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(lib_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    app = create_app([])
    win = BrowserWindow(db_path, audition=_FakeAudition(), enable_agent_ipc=False)
    try:
        assert _pump(app, timeout_sec=2.0, cond=lambda: win.table_model.rowCount() == 1)

        entered = threading.Event()
        release = threading.Event()
        calls: list[int] = []
        orig = win.store.refresh_root_folders_online

        def _slow_refresh(rid=None, **kw):
            calls.append(threading.get_ident())
            entered.set()
            release.wait(timeout=3.0)
            return orig(rid, **kw)

        monkeypatch.setattr(win.store, "refresh_root_folders_online", _slow_refresh)

        t0 = time.perf_counter()
        win._refresh_online_now(root.id, "")
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.1
        assert entered.wait(timeout=2.0)

        # Duplicate clicks for same root or nested subfolder while running are coalesced/ignored
        win._refresh_online_now(root.id, "")
        win._refresh_online_now(root.id, "pack")
        assert "请稍候" in win.statusBar().currentMessage()

        release.set()
        assert _pump(
            app,
            timeout_sec=2.0,
            cond=lambda: "已刷新在线状态" in win.statusBar().currentMessage(),
        )
        assert len(calls) == 1
        assert calls[0] != threading.main_thread().ident
    finally:
        win.close()
        app.processEvents()


def test_root_offline_preserves_file_flags_and_recovers_legacy_zero_flags(tmp_path: Path) -> None:
    lib_dir = tmp_path / "ext_drive"
    _write_wav(lib_dir / "sub" / "one.wav")
    _write_wav(lib_dir / "sub" / "two.wav")
    db_path = tmp_path / "legacy.sqlite3"

    store = LibraryStore(db_path)
    root = store.add_root(lib_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    # Unplug drive -> refresh_roots_online marks root offline WITHOUT bulk-writing files.is_available
    unplugged = tmp_path / "ext_drive_unplugged"
    shutil.move(str(lib_dir), str(unplugged))

    store = LibraryStore(db_path)
    try:
        store.refresh_roots_online()
        assert store.get_root(root.id).is_online is False
        raw_flags = [
            int(r[0])
            for r in store._conn().execute("SELECT is_available FROM files WHERE root_id = ?", (root.id,)).fetchall()
        ]
        assert raw_flags == [1, 1]
        # Read path still sees them offline via roots.is_online JOIN
        assert all(not r.is_available for r in store.query_page(offset=0, limit=10))
        assert store.query_count(filters=QueryFilter(online_only=True)) == 0

        # Scanning an offline root also must not bulk-zero files.is_available
        LibraryScanner(db_path).scan_root(root.id)
        raw_after_scan = [
            int(r[0])
            for r in store._conn().execute("SELECT is_available FROM files WHERE root_id = ?", (root.id,)).fetchall()
        ]
        assert raw_after_scan == [1, 1]

        # Simulate legacy DB where an older version had set files.is_available = 0 on offline root
        with store._conn():
            store._conn().execute("UPDATE files SET is_available = 0 WHERE root_id = ?", (root.id,))
    finally:
        store.close()

    # Reconnect drive before opening BrowserWindow -> post-show _OnlineCheckWorker repairs legacy rows
    shutil.move(str(unplugged), str(lib_dir))
    app = create_app([])
    win = BrowserWindow(db_path, audition=_FakeAudition(), enable_agent_ipc=False)
    try:
        assert _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: (
                win.store.get_root(root.id).is_online
                and win.store.query_count(filters=QueryFilter(online_only=True)) == 2
            ),
        )
        assert all(r.is_available for r in win.store.query_page(offset=0, limit=10))
    finally:
        win.close()
        app.processEvents()


def test_startup_defers_heavy_checks_and_writes_startup_perf_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib_dir = tmp_path / "sfx"
    _write_wav(lib_dir / "clip.wav")
    db_path = tmp_path / "perf_startup.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(lib_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    online_calls: list[int] = []
    orig_refresh = LibraryStore.refresh_roots_online

    def _spy_refresh(self, *args, **kwargs):
        online_calls.append(threading.get_ident())
        return orig_refresh(self, *args, **kwargs)

    monkeypatch.setattr(LibraryStore, "refresh_roots_online", _spy_refresh)

    log_path = tmp_path / "logs" / STARTUP_LOG_FILENAME
    profiler = StartupProfiler(log_path=log_path, enabled=True)

    app = create_app([])
    win = BrowserWindow(
        db_path,
        audition=_FakeAudition(),
        enable_agent_ipc=False,
        startup_profiler=profiler,
    )
    try:
        # During __init__, refresh_roots_online must NOT have run synchronously on main thread
        assert online_calls == []
        win.show()
        assert _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: log_path.is_file() and bool(online_calls),
        )
        assert online_calls[0] != threading.main_thread().ident
        content = log_path.read_text(encoding="utf-8")
        assert "store_open=" in content
        assert "window_show=" in content
        assert "first_query_ready=" in content
        assert "post_show_online_done=" in content
    finally:
        win.close()
        app.processEvents()


def test_vector_index_persisted_coverage_cache_and_invalidation(tmp_path: Path) -> None:
    vec_dir = tmp_path / "vectors" / "small"
    idx = LibraryVectorIndex(vec_dir, profile="small")
    try:
        idx.append_text_batch(
            [(1, 100, "h1"), (2, 100, "h2")],
            np.ones((2, 512), dtype=np.float32),
        )
        idx.append_audio_batch(
            [(1, 100)],
            [(1, 100, 0.0, 0.5), (1, 100, 0.5, 1.0)],
            np.ones((2, 512), dtype=np.float32),
        )
        cov1 = idx.coverage(total_files=2)
        assert (cov1.text_files, cov1.audio_files, cov1.audio_windows) == (2, 1, 2)
    finally:
        idx.close()

    # Reopen in a fresh instance: index_meta carries cached counts and stays exact after mutations
    idx2 = LibraryVectorIndex(vec_dir, profile="small")
    try:
        row = idx2._conn().execute(
            "SELECT value FROM index_meta WHERE key = 'coverage_cache'"
        ).fetchone()
        assert row is not None
        cov2 = idx2.coverage(total_files=2)
        assert (cov2.text_files, cov2.audio_files, cov2.audio_windows) == (2, 1, 2)

        idx2.deactivate_file_ids([1])
        cov3 = idx2.coverage(total_files=2)
        assert (cov3.text_files, cov3.audio_files, cov3.audio_windows) == (1, 0, 0)
    finally:
        idx2.close()


def test_single_instance_guard_isolation_and_activation_handoff(tmp_path: Path) -> None:
    db_a = tmp_path / "lib_a" / "library.sqlite3"
    db_b = tmp_path / "lib_b" / "library.sqlite3"
    db_a.parent.mkdir(parents=True)
    db_b.parent.mkdir(parents=True)

    guard_a1 = SingleInstanceGuard(db_a)
    guard_a2 = SingleInstanceGuard(db_a)
    guard_b = SingleInstanceGuard(db_b)
    try:
        assert guard_a1.try_acquire() is True
        assert guard_a2.try_acquire() is False
        # Distinct library database gets its own independent lock
        assert guard_b.try_acquire() is True

        activated = threading.Event()
        received: list[dict] = []

        def _on_act(payload: dict) -> None:
            received.append(payload)
            activated.set()

        guard_a1.register_window(hwnd=0, on_activate=_on_act)
        extra_root = tmp_path / "incoming_pack"
        extra_root.mkdir()
        assert notify_existing_instance(db_a, add_root=extra_root, wait_window_sec=0.05) is True
        assert activated.wait(timeout=2.0)
        assert received and received[0].get("add_root") == str(extra_root.resolve())
    finally:
        guard_b.release()
        guard_a1.release()
        guard_a2.release()

    # After release, another instance can cleanly acquire the same lock
    guard_a3 = SingleInstanceGuard(db_a)
    try:
        assert guard_a3.try_acquire() is True
    finally:
        guard_a3.release()


def test_launch_browser_secondary_instance_exits_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "single" / "library.sqlite3"
    db_path.parent.mkdir(parents=True)

    primary = SingleInstanceGuard(db_path)
    assert primary.try_acquire() is True
    activated = threading.Event()
    primary.register_window(hwnd=0, on_activate=lambda _p: activated.set())
    try:
        # Ensure BrowserWindow is never instantiated by secondary launch
        def _boom(*_args, **_kwargs):
            raise AssertionError("Secondary instance must not construct BrowserWindow")

        monkeypatch.setattr("audiosearch.browser.main_window.BrowserWindow", _boom)
        rc = launch_browser(db_path=db_path, single_instance=True)
        assert rc == 0
        assert activated.wait(timeout=2.0)
    finally:
        primary.release()


def test_launcher_cli_sentinel_protection_early_mutex_and_narrowed_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_launcher_module()
    app_root = tmp_path / "Whistle"
    z2 = tmp_path / "v2.zip"
    sha2, sz2 = _build_patch_zip(z2, version="0.2.0")
    apply_patch_zip(z2, UpdateManifest("0.2.0", RUNTIME_ABI, "", sha2, sz2, "", "", ""), app_root=app_root)
    mark_patch_boot_healthy(app_root)

    z3 = tmp_path / "v3.zip"
    sha3, sz3 = _build_patch_zip(z3, version="0.2.1")
    apply_patch_zip(z3, UpdateManifest("0.2.1", RUNTIME_ABI, "", sha3, sz3, "", "", ""), app_root=app_root)
    sentinel = app_root / "app_patch" / ".boot_attempt"
    assert sentinel.read_text(encoding="utf-8") == "0"

    # 1. Non-GUI CLI invocations must NOT touch .boot_attempt or roll back the patch
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delenv("WHISTLE_PATCH_DIR", raising=False)
    assert mod._is_non_gui_argv(["--worker-daemon", "--db", "x.sqlite3"]) is True
    assert mod._is_non_gui_argv(["--cli-redirect", "a", "b", "status"]) is True
    assert mod._is_non_gui_argv(["--smoke-test"]) is True
    assert mod._is_non_gui_argv([]) is False

    active = mod._prepare_patch_sys_path(app_root, touch_boot_sentinel=False)
    assert active == app_root / "app_patch"
    assert sentinel.read_text(encoding="utf-8") == "0"
    assert effective_version(app_root) == "0.2.1"

    # 2. Legacy-launcher fallback helper restores "1" -> "0" when old launcher flipped sentinel
    sentinel.write_text("1", encoding="utf-8")
    monkeypatch.delenv("WHISTLE_LAUNCHER_TOUCHED_SENTINEL", raising=False)
    assert restore_patch_boot_sentinel_if_pending(app_root) is True
    assert sentinel.read_text(encoding="utf-8") == "0"

    # 3. Secondary GUI launch while primary holds mutex exits early BEFORE touching .boot_attempt
    sentinel.write_text("1", encoding="utf-8")
    db_path = app_root / "data" / "library.sqlite3"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    primary = SingleInstanceGuard(db_path)
    assert primary.try_acquire() is True
    try:
        fake_exe = app_root / "Whistle.exe"
        fake_exe.write_bytes(b"")
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        monkeypatch.setattr(sys, "executable", str(fake_exe))
        rc = mod._run_with_patch_fallback(["--db", str(db_path)])
        assert rc == 0
        # Crucial: sentinel still untouched and v0.2.1 was NOT rolled back!
        assert effective_version(app_root) == "0.2.1"
        assert sentinel.read_text(encoding="utf-8") == "1"
    finally:
        primary.release()

    # 4. Runtime exception AFTER mark_patch_boot_healthy must NOT roll back app_patch
    sentinel.write_text("0", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(app_root / "Whistle.exe"))
    fake_main_mod = type(sys)("audiosearch.browser.__main__")

    def _runtime_crash(_argv):
        mark_patch_boot_healthy(app_root)
        raise RuntimeError("simulated runtime error after healthy boot")

    fake_main_mod.main = _runtime_crash  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audiosearch.browser.__main__", fake_main_mod)
    with pytest.raises(RuntimeError, match="simulated runtime error"):
        mod._run_with_patch_fallback(["--db", str(db_path)])
    assert effective_version(app_root) == "0.2.1"


def test_browser_entrypoint_lazy_import_skips_gui_stack_and_cli_launcher_preserves_sentinel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    # 1. Importing audiosearch.browser.__main__ in a fresh interpreter must NOT pull in PySide6/av/sounddevice
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, audiosearch.browser.__main__; "
                "bad = [m for m in ('PySide6', 'audiosearch.browser.main_window', 'av', 'sounddevice') "
                "if m in sys.modules]; "
                "assert not bad, f'eagerly imported: {bad}'"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr

    # 2. cli_launcher must activate app_patch without flipping .boot_attempt or rolling back on CLI errors
    launcher_mod = _load_launcher_module("whistle_launcher_for_cli_test")
    monkeypatch.setitem(sys.modules, "packaging.launcher", launcher_mod)
    cli_launcher_path = Path(__file__).resolve().parents[2] / "packaging" / "cli_launcher.py"
    spec = importlib.util.spec_from_file_location("whistle_cli_launcher_test", str(cli_launcher_path))
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    app_root = tmp_path / "WhistleCli"
    z = tmp_path / "v4.zip"
    sha, sz = _build_patch_zip(z, version="0.2.2")
    apply_patch_zip(z, UpdateManifest("0.2.2", RUNTIME_ABI, "", sha, sz, "", "", ""), app_root=app_root)
    sentinel = app_root / "app_patch" / ".boot_attempt"
    assert sentinel.read_text(encoding="utf-8") == "0"

    fake_cli = app_root / "whistle-cli.exe"
    fake_cli.write_bytes(b"")
    fake_wcli = type(sys)("whistle_cli.cli")
    fake_wcli.main = lambda _argv: 0  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "whistle_cli.cli", fake_wcli)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_cli))
    monkeypatch.setattr(sys, "argv", [str(fake_cli), "status"])

    assert cli_mod._run_cli_with_patch_fallback() == 0
    assert sentinel.read_text(encoding="utf-8") == "0"
    assert effective_version(app_root) == "0.2.2"


def test_cross_process_secondary_launch_exits_cleanly_and_notifies_primary(tmp_path: Path) -> None:
    import subprocess

    db_path = tmp_path / "xproc" / "library.sqlite3"
    db_path.parent.mkdir(parents=True)
    incoming = tmp_path / "incoming_sfx"
    incoming.mkdir()

    guard = SingleInstanceGuard(db_path)
    assert guard.try_acquire() is True
    activated = threading.Event()
    received: list[dict] = []

    def _on_act(payload: dict) -> None:
        received.append(payload)
        activated.set()

    guard.register_window(hwnd=0, on_activate=_on_act)
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "audiosearch.browser",
                "--db",
                str(db_path),
                "--add-root",
                str(incoming),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
        assert activated.wait(timeout=3.0)
        assert received and received[0].get("add_root") == str(incoming.resolve())
    finally:
        guard.release()


def test_legacy_heal_not_bypassed_when_cli_or_service_marks_root_online_first(
    tmp_path: Path,
) -> None:
    """Repro & regression: legacy offline files still heal even if CLI/IPC flips root online first."""
    lib_dir = tmp_path / "ext_drive"
    _write_wav(lib_dir / "pack" / "one.wav")
    _write_wav(lib_dir / "pack" / "two.wav")
    db_path = tmp_path / "heal_bypass.sqlite3"

    store = LibraryStore(db_path)
    root = store.add_root(lib_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    # Simulate legacy offline state: root offline AND all files.is_available = 0
    unplugged = tmp_path / "ext_drive_gone"
    shutil.move(str(lib_dir), str(unplugged))
    store = LibraryStore(db_path)
    try:
        store.refresh_roots_online()
        with store._conn():
            store._conn().execute("UPDATE files SET is_available = 0 WHERE root_id = ?", (root.id,))
        assert store.get_root(root.id).is_online is False
    finally:
        store.close()

    # Drive returns, then an external CLI/IPC call runs refresh_roots_online() BEFORE GUI opens
    shutil.move(str(unplugged), str(lib_dir))
    cli_store = LibraryStore(db_path)
    try:
        cli_store.refresh_roots_online()
        re_root = cli_store.get_root(root.id)
        assert re_root is not None
        assert re_root.is_online is True
        assert re_root.needs_availability_sync is True
        # Legacy files are still 0 right after CLI flip
        assert cli_store.query_count(filters=QueryFilter(online_only=True)) == 0
    finally:
        cli_store.close()

    # Opening BrowserWindow later MUST still heal all files via persisted needs_availability_sync
    app = create_app([])
    win = BrowserWindow(db_path, audition=_FakeAudition(), enable_agent_ipc=False)
    try:
        assert _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: (
                win.store.query_count(filters=QueryFilter(online_only=True)) == 2
                and win.store.get_root(root.id).needs_availability_sync is False
            ),
        )
        assert all(r.is_available for r in win.store.query_page(offset=0, limit=10))
    finally:
        win.close()
        app.processEvents()


def test_sync_aborts_without_mass_offline_when_root_unplugs_mid_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib_dir = tmp_path / "usb_pool"
    _write_wav(lib_dir / "dir_a" / "a.wav")
    _write_wav(lib_dir / "dir_b" / "b.wav")
    db_path = tmp_path / "mid_unplug.sqlite3"

    store = LibraryStore(db_path)
    root = store.add_root(lib_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    store = LibraryStore(db_path)
    try:
        # Case A: root becomes unreadable right as _sync_root_files_availability starts
        orig_listdir = LibraryStore._listdir_names
        monkeypatch.setattr(LibraryStore, "_listdir_names", staticmethod(lambda _p: None))
        assert store._sync_root_files_availability(store._conn(), store.get_root(root.id)) is False
        assert store.query_count(filters=QueryFilter(online_only=True)) == 2
        assert store.get_root(root.id).needs_availability_sync is True
        monkeypatch.setattr(LibraryStore, "_listdir_names", orig_listdir)

        # Case B: root unplugs mid-sync after root listing succeeded
        store.mark_root_availability_sync(root.id, False)
        unplugged = tmp_path / "usb_pool_gone"
        calls = 0

        def _unplug_on_second_dir(path: Path):
            nonlocal calls
            calls += 1
            if calls == 2 and lib_dir.exists():
                shutil.move(str(lib_dir), str(unplugged))
            return orig_listdir(path)

        monkeypatch.setattr(LibraryStore, "_listdir_names", staticmethod(_unplug_on_second_dir))
        assert store._sync_root_files_availability(store._conn(), store.get_root(root.id)) is False
        # Files must NOT be mass-marked offline, and needs_availability_sync stays set for recovery
        raw = [
            int(r[0])
            for r in store._conn().execute("SELECT is_available FROM files WHERE root_id = ?", (root.id,)).fetchall()
        ]
        assert raw == [1, 1]
        assert store.get_root(root.id).needs_availability_sync is True
    finally:
        store.close()


def test_single_instance_clears_stale_instance_info_and_drops_expired_activate_request(
    tmp_path: Path,
) -> None:
    import json

    from audiosearch.browser.single_instance import (
        ACTIVATE_REQ_FILENAME,
        INSTANCE_INFO_FILENAME,
        ipc_dir_for_db,
    )

    db_path = tmp_path / "stale" / "library.sqlite3"
    ipc_dir = ipc_dir_for_db(db_path)
    ipc_dir.mkdir(parents=True, exist_ok=True)

    # Plant stale instance info (as if previous process crashed) and an expired activation request
    info_path = ipc_dir / INSTANCE_INFO_FILENAME
    info_path.write_text(json.dumps({"pid": 999999, "hwnd": 123456}), encoding="utf-8")
    req_path = ipc_dir / ACTIVATE_REQ_FILENAME
    req_path.write_text(
        json.dumps(
            {
                "requested_at": time.time() - 120.0,
                "sender_pid": 999998,
                "add_root": str(tmp_path / "should_not_be_added"),
            }
        ),
        encoding="utf-8",
    )

    guard = SingleInstanceGuard(db_path)
    try:
        assert guard.try_acquire() is True
        # Stale desktop.instance.json must be removed immediately upon acquiring mutex
        assert not info_path.exists()

        received: list[dict] = []
        guard.register_window(hwnd=0, on_activate=lambda p: received.append(p))
        # Expired activation request must be dropped silently and cleaned up
        assert received == []
        assert not req_path.exists()
    finally:
        guard.release()


def test_ai_warmup_timer_waits_for_async_coverage_without_main_thread_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from audiosearch.ai.vector_store import IndexCoverage

    lib_dir = tmp_path / "sfx"
    _write_wav(lib_dir / "hit.wav")
    db_path = tmp_path / "warmup_async.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(lib_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    warmup_calls: list[tuple[bool, bool]] = []

    class _FakeEngine:
        def warmup(self, *, include_text: bool, include_audio: bool, cancel_check=None) -> None:
            warmup_calls.append((include_text, include_audio))

    cov_threads: list[int] = []

    class _FakeIndex:
        def coverage(self, total: int) -> IndexCoverage:
            cov_threads.append(threading.get_ident())
            return IndexCoverage(
                profile="small",
                total_files=total,
                text_files=1,
                audio_files=1,
                audio_windows=1,
            )

        def close_current_thread(self) -> None:
            pass

    app = create_app([])
    win = BrowserWindow(
        db_path,
        audition=_FakeAudition(),
        ai_engine=_FakeEngine(),
        enable_agent_ipc=False,
    )
    try:
        win._ai_warmup_on_startup = True
        fake_idx = _FakeIndex()
        monkeypatch.setattr(win, "_ensure_ai_index", lambda: fake_idx)

        # Simulate 1.5s warmup timer firing BEFORE async coverage finishes -> must NOT scan on main thread
        assert win._ai_coverage_initialized is False
        win._on_ai_warmup_timer()
        assert win._ai_warmup_pending is True
        assert cov_threads == []
        assert warmup_calls == []

        # Once post-show async coverage completes off-thread, warmup fires automatically reusing cached cov
        assert _pump(app, timeout_sec=3.0, cond=lambda: len(warmup_calls) == 1)
        assert warmup_calls == [(True, True)]
        assert len(cov_threads) == 1
        assert cov_threads[0] != threading.main_thread().ident
    finally:
        win.close()
        app.processEvents()


def test_launcher_db_path_resolution_matches_runtime_paths_all_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from audiosearch.browser.runtime_paths import default_db_path
    from audiosearch.browser.single_instance import instance_key_for_db

    mod = _load_launcher_module("whistle_launcher_path_parity")

    # 1. Explicit --db and --data-dir
    explicit_db = tmp_path / "custom" / "my.sqlite3"
    p_db, _ = mod._resolve_gui_db_and_root(tmp_path, ["--db", str(explicit_db)])
    assert p_db == explicit_db.resolve()
    assert mod._instance_key_for_db(p_db) == instance_key_for_db(explicit_db)

    explicit_dir = tmp_path / "data_custom"
    p_dir, _ = mod._resolve_gui_db_and_root(tmp_path, ["--data-dir", str(explicit_dir)])
    assert p_dir == (explicit_dir / "library.sqlite3").resolve()
    assert mod._instance_key_for_db(p_dir) == instance_key_for_db(explicit_dir / "library.sqlite3")

    # 2. AUDIOSEARCH_DATA_DIR env
    env_dir = tmp_path / "env_data"
    monkeypatch.setenv("AUDIOSEARCH_DATA_DIR", str(env_dir))
    p_env, _ = mod._resolve_gui_db_and_root(tmp_path, [])
    assert p_env == default_db_path().resolve()
    assert mod._instance_key_for_db(p_env) == instance_key_for_db(default_db_path())
    monkeypatch.delenv("AUDIOSEARCH_DATA_DIR", raising=False)

    # 3. Frozen writable portable bundle
    exe_dir = tmp_path / "PortableWhistle"
    exe_dir.mkdir(parents=True)
    fake_exe = exe_dir / "Whistle.exe"
    fake_exe.write_bytes(b"")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))
    p_frozen, _ = mod._resolve_gui_db_and_root(exe_dir, [])
    assert p_frozen == default_db_path().resolve()
    assert mod._instance_key_for_db(p_frozen) == instance_key_for_db(default_db_path())

    # 4. Frozen read-only directory fallback to LOCALAPPDATA
    local_app = tmp_path / "LocalApp"
    monkeypatch.setenv("LOCALAPPDATA", str(local_app))
    monkeypatch.setattr(mod, "_dir_is_writable", lambda _p: False)
    monkeypatch.setattr("audiosearch.browser.runtime_paths._dir_is_writable", lambda _p: False)
    p_ro, _ = mod._resolve_gui_db_and_root(exe_dir, [])
    assert p_ro == default_db_path().resolve()
    assert mod._instance_key_for_db(p_ro) == instance_key_for_db(default_db_path())


def test_legacy_heal_via_agent_search_service_then_gui_open(tmp_path: Path) -> None:
    """End-to-end repro matching WhistleAgentService.search() flipping root online before GUI."""
    from audiosearch.agent.search_service import WhistleAgentService

    lib_dir = tmp_path / "sfx_ext"
    _write_wav(lib_dir / "pack" / "alpha.wav")
    _write_wav(lib_dir / "pack" / "beta.wav")
    db_path = tmp_path / "svc_heal.sqlite3"

    store = LibraryStore(db_path)
    root = store.add_root(lib_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    gone = tmp_path / "sfx_ext_gone"
    shutil.move(str(lib_dir), str(gone))
    store = LibraryStore(db_path)
    try:
        store.refresh_roots_online()
        with store._conn():
            store._conn().execute("UPDATE files SET is_available = 0 WHERE root_id = ?", (root.id,))
    finally:
        store.close()

    # Drive returns and headless CLI/Agent search flips roots.is_online=1 first
    shutil.move(str(gone), str(lib_dir))
    svc = WhistleAgentService(db_path, owner="headless")
    try:
        svc.search({"query": "alpha", "mode": "keyword", "limit": 10})
    finally:
        svc.close()

    app = create_app([])
    win = BrowserWindow(db_path, audition=_FakeAudition(), enable_agent_ipc=False)
    try:
        assert _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: (
                win.store.query_count(filters=QueryFilter(online_only=True)) == 2
                and win.store.get_root(root.id).needs_availability_sync is False
            ),
        )
    finally:
        win.close()
        app.processEvents()


def test_periodic_sync_exponential_backoff_logging_and_manual_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    lib_dir = tmp_path / "sfx_retry"
    _write_wav(lib_dir / "pack" / "hit.wav")
    db_path = tmp_path / "backoff.sqlite3"

    store = LibraryStore(db_path)
    root = store.add_root(lib_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    store = LibraryStore(db_path)
    try:
        with store._conn():
            store._conn().execute("UPDATE files SET is_available = 0 WHERE root_id = ?", (root.id,))
        store.mark_root_availability_sync(root.id, True)
    finally:
        store.close()

    app = create_app([])
    win = BrowserWindow(db_path, audition=_FakeAudition(), enable_agent_ipc=False)
    try:
        # Use short backoff window for deterministic testing
        win._online_worker._base_backoff_sec = 0.25
        win._online_worker._max_backoff_sec = 1.0

        attempts: list[float] = []
        fail_sync = {"enabled": True}
        orig_sync = win.store._sync_root_files_availability

        def _flaky_sync(conn, root_rec, **kw):
            attempts.append(time.monotonic())
            if fail_sync["enabled"]:
                raise sqlite3.OperationalError("database is locked")
            return orig_sync(conn, root_rec, **kw)

        monkeypatch.setattr(win.store, "_sync_root_files_availability", _flaky_sync)

        # Wait for first post-show attempt to fail and enter backoff
        assert _pump(app, timeout_sec=2.0, cond=lambda: len(attempts) == 1)
        log_path = db_path.parent / "logs" / "online-sync.log"
        assert _pump(app, timeout_sec=1.0, cond=lambda: log_path.is_file())
        log_text = log_path.read_text(encoding="utf-8")
        assert "database is locked" in log_text
        assert "attempt=1" in log_text

        # Immediate repeated periodic triggers during backoff window MUST be skipped
        for _ in range(4):
            win._online_worker.trigger()
            _pump(app, timeout_sec=0.03)
        assert len(attempts) == 1

        # Wait past first backoff (0.25s) -> second attempt runs and doubles delay to 0.50s
        time.sleep(0.28)
        win._online_worker.trigger()
        assert _pump(app, timeout_sec=2.0, cond=lambda: len(attempts) == 2)
        assert "attempt=2" in log_path.read_text(encoding="utf-8")

        # Manual refresh overrides backoff immediately and clears pending sync once healthy
        fail_sync["enabled"] = False
        win._refresh_online_now(root.id, "")
        assert _pump(
            app,
            timeout_sec=2.0,
            cond=lambda: (
                win.store.query_count(filters=QueryFilter(online_only=True)) == 1
                and win.store.get_root(root.id).needs_availability_sync is False
            ),
        )
        assert len(attempts) == 3
        assert int(root.id) not in win._online_worker._sync_backoff
    finally:
        win.close()
        app.processEvents()




