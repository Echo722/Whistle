"""Behavioral and UI tests for REAPER one-click bridge setup and multi-select Spot."""

from __future__ import annotations

import os
import wave
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QPushButton

from audiosearch.browser import reaper_dialog
from audiosearch.browser.main_window import BrowserWindow, create_app
from audiosearch.browser.reaper_dialog import ReaperSetupDialog
from audiosearch.browser.reaper_setup import (
    SIMILAR_SCRIPT_FILENAME,
    STARTUP_MARKER_BEGIN,
    STARTUP_MARKER_END,
    STARTUP_SNIPPET,
    find_bundled_similar_script,
    find_bundled_spot_script,
    inspect_reaper_copy_imported_media,
    inspect_reaper_install,
    install_reaper_bridge,
    resolve_reaper_media_copy_state,
    uninstall_reaper_bridge,
)
from audiosearch.browser.reaper_spot import SpotBridgeStatus, SpotResult
from audiosearch.library.scanner import LibraryScanner
from audiosearch.library.store import LibraryStore
from tests.ai.test_browser_ai_ui import _FakeAudition, _wait_until

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _make_wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(2400, dtype="<i2").tobytes())


class _SwitchableFakeSpotClient:
    def __init__(
        self,
        *,
        connected: bool = False,
        copyimpmedia: int | None = None,
        miscopts: int | None = None,
    ) -> None:
        self.connected = connected
        self.copyimpmedia = copyimpmedia
        self.miscopts = miscopts
        self.calls: list[dict[str, object]] = []
        self._cursor = 4.0

    def status(self) -> SpotBridgeStatus:
        if self.connected:
            return SpotBridgeStatus(
                connected=True,
                project_name="Demo.rpp",
                track_name="SFX_Main",
                cursor_sec=self._cursor,
                copyimpmedia=self.copyimpmedia,
                miscopts=self.miscopts,
            )
        return SpotBridgeStatus(connected=False)

    def spot(self, path: Path, **kwargs) -> SpotResult:
        self.calls.append({"path": Path(path), **kwargs})
        pos = self._cursor
        self._cursor += 0.5
        return SpotResult(
            ok=True,
            message="ok",
            track_name="SFX_Main",
            position=pos,
            length=0.5,
        )


def test_bundled_spot_script_matches_repo_script():
    bundled = find_bundled_spot_script()
    assert bundled is not None and bundled.is_file()
    repo_script = Path(__file__).resolve().parents[2] / "reaper" / "audiosearch_spot_bridge.lua"
    assert repo_script.is_file()
    assert bundled.read_bytes() == repo_script.read_bytes()

    sim_bundled = find_bundled_similar_script()
    assert sim_bundled is not None and sim_bundled.is_file()
    sim_repo = Path(__file__).resolve().parents[2] / "reaper" / SIMILAR_SCRIPT_FILENAME
    assert sim_repo.is_file()
    assert sim_bundled.read_bytes() == sim_repo.read_bytes()


def test_reaper_install_preserves_existing_startup_and_uninstalls_cleanly(tmp_path: Path):
    reaper_dir = tmp_path / "REAPER"
    scripts_dir = reaper_dir / "Scripts"
    scripts_dir.mkdir(parents=True)
    startup_path = scripts_dir / "__startup.lua"
    existing_startup = (
        "-- User custom scripts\n"
        'dofile(reaper.GetResourcePath() .. "/Scripts/reaper_mcp_bridge.lua")\n'
    )
    startup_path.write_text(existing_startup, encoding="utf-8")

    state = install_reaper_bridge(reaper_dir, enable_startup=True)
    assert state.script_installed is True
    assert state.script_up_to_date is True
    assert state.startup_registered is True
    assert state.script_dest == scripts_dir / "audiosearch_spot_bridge.lua"
    assert state.script_dest.is_file()
    assert state.similar_script_installed is True
    assert state.similar_script_up_to_date is True
    assert state.similar_script_dest == scripts_dir / SIMILAR_SCRIPT_FILENAME
    assert state.similar_script_dest.is_file()

    startup_after = startup_path.read_text(encoding="utf-8")
    assert "reaper_mcp_bridge.lua" in startup_after
    assert STARTUP_MARKER_BEGIN in startup_after
    assert STARTUP_MARKER_END in startup_after

    # Idempotent re-install must not duplicate marker block
    state2 = install_reaper_bridge(reaper_dir, enable_startup=True)
    assert state2.startup_registered is True
    assert startup_path.read_text(encoding="utf-8").count(STARTUP_MARKER_BEGIN) == 1

    # Disable auto-startup while keeping script
    state_no_auto = install_reaper_bridge(reaper_dir, enable_startup=False)
    assert state_no_auto.script_installed is True
    assert state_no_auto.startup_registered is False
    startup_clean = startup_path.read_text(encoding="utf-8")
    assert "reaper_mcp_bridge.lua" in startup_clean
    assert STARTUP_MARKER_BEGIN not in startup_clean

    # Re-enable then uninstall completely: user lines survive
    install_reaper_bridge(reaper_dir, enable_startup=True)
    state_un = uninstall_reaper_bridge(reaper_dir)
    assert state_un.script_installed is False
    assert state_un.similar_script_installed is False
    assert state_un.startup_registered is False
    assert not state_un.script_dest.exists()
    assert state_un.similar_script_dest is not None and not state_un.similar_script_dest.exists()
    assert startup_path.is_file()
    assert "reaper_mcp_bridge.lua" in startup_path.read_text(encoding="utf-8")

    # Fresh REAPER dir with no prior __startup.lua cleans up __startup.lua too
    reaper_fresh = tmp_path / "REAPER_FRESH"
    install_reaper_bridge(reaper_fresh, enable_startup=True)
    assert (reaper_fresh / "Scripts" / "__startup.lua").is_file()
    uninstall_reaper_bridge(reaper_fresh)
    assert inspect_reaper_install(reaper_fresh).script_installed is False
    assert not (reaper_fresh / "Scripts" / "__startup.lua").exists()


def test_reaper_detects_legacy_startup_and_skips_redundant_write(tmp_path: Path):
    bundled = find_bundled_spot_script()
    assert bundled is not None
    reaper_dir = tmp_path / "REAPER_PORTABLE"
    scripts_dir = reaper_dir / "Scripts"
    scripts_dir.mkdir(parents=True)
    dest = scripts_dir / "audiosearch_spot_bridge.lua"
    dest.write_bytes(bundled.read_bytes())

    legacy_startup = (
        'dofile(reaper.GetResourcePath() .. "/Scripts/reaper_mcp_bridge.lua")  -- reaper-mcp\n'
        'pcall(dofile, reaper.GetResourcePath() .. "/Scripts/audiosearch_spot_bridge.lua")  -- audiosearch-spot\n'
    )
    startup_path = scripts_dir / "__startup.lua"
    startup_path.write_text(legacy_startup, encoding="utf-8")

    state = inspect_reaper_install(reaper_dir)
    assert state.script_installed is True
    assert state.script_up_to_date is True
    assert state.startup_registered is True

    # No-op install leaves legacy __startup.lua byte-identical without rewriting
    after = install_reaper_bridge(reaper_dir, enable_startup=True)
    assert after.startup_registered is True
    assert startup_path.read_text(encoding="utf-8") == legacy_startup

    # Uninstall cleanly strips legacy audiosearch line while keeping reaper_mcp_bridge
    uninstalled = uninstall_reaper_bridge(reaper_dir)
    assert uninstalled.script_installed is False
    assert uninstalled.startup_registered is False
    remaining = startup_path.read_text(encoding="utf-8")
    assert "reaper_mcp_bridge.lua" in remaining
    assert "audiosearch_spot_bridge.lua" not in remaining


def test_reaper_updates_outdated_managed_startup_block(tmp_path: Path):
    bundled = find_bundled_spot_script()
    sim_bundled = find_bundled_similar_script()
    assert bundled is not None and sim_bundled is not None
    reaper_dir = tmp_path / "REAPER_OUTDATED"
    scripts_dir = reaper_dir / "Scripts"
    scripts_dir.mkdir(parents=True)
    (scripts_dir / "audiosearch_spot_bridge.lua").write_bytes(bundled.read_bytes())
    (scripts_dir / SIMILAR_SCRIPT_FILENAME).write_bytes(sim_bundled.read_bytes())

    outdated_startup = (
        "-- User line\n"
        f"{STARTUP_MARKER_BEGIN}\n"
        'dofile(reaper.GetResourcePath() .. "/Scripts/audiosearch_spot_bridge.lua") -- old\n'
        f"{STARTUP_MARKER_END}\n"
    )
    startup_path = scripts_dir / "__startup.lua"
    startup_path.write_text(outdated_startup, encoding="utf-8")

    install_reaper_bridge(reaper_dir, enable_startup=True)
    updated = startup_path.read_text(encoding="utf-8")
    assert "-- User line" in updated
    assert STARTUP_SNIPPET in updated
    assert "-- old" not in updated


def test_reaper_setup_dialog_ui_and_one_click_install(tmp_path: Path):
    create_app([])
    reaper_dir = tmp_path / "REAPER_PORTABLE"
    fake_spot = _SwitchableFakeSpotClient(connected=False)

    dlg = ReaperSetupDialog(fake_spot, reaper_dir=reaper_dir)
    try:
        assert "未连接" in dlg.conn_status_label.text()
        assert "未安装" in dlg.script_status_label.text()
        assert dlg.uninstall_btn.isEnabled() is False

        dlg.install_btn.click()
        assert (reaper_dir / "Scripts" / "audiosearch_spot_bridge.lua").is_file()
        assert (reaper_dir / "Scripts" / "__startup.lua").is_file()
        assert "已安装" in dlg.script_status_label.text()
        assert dlg.uninstall_btn.isEnabled() is True

        # Clicking again when already up-to-date gives explicit ready message
        dlg.install_btn.click()
        assert "已是最新版本" in dlg.feedback_label.text()

        fake_spot.connected = True
        dlg.refresh_btn.click()
        assert "已连接" in dlg.conn_status_label.text()
        assert "SFX_Main" in dlg.conn_status_label.text()

        dlg.uninstall_btn.click()
        assert not (reaper_dir / "Scripts" / "audiosearch_spot_bridge.lua").exists()
        assert dlg.uninstall_btn.isEnabled() is False
    finally:
        dlg.close()


def test_reaper_setup_dialog_handles_permission_error_gracefully(tmp_path: Path, monkeypatch):
    create_app([])
    reaper_dir = tmp_path / "LOCKED_REAPER"
    fake_spot = _SwitchableFakeSpotClient(connected=False)

    def _deny(*_args, **_kwargs):
        raise PermissionError(5, "拒绝访问")

    monkeypatch.setattr(reaper_dialog, "install_reaper_bridge", _deny)
    dlg = ReaperSetupDialog(fake_spot, reaper_dir=reaper_dir)
    try:
        dlg.install_btn.click()
        assert "无权限写入" in dlg.feedback_label.text()
        assert "audiosearch_spot_bridge.lua" in dlg.feedback_label.text()
    finally:
        dlg.close()


def test_multi_select_sequential_spot_and_status_button(tmp_path: Path):
    create_app([])
    sfx = tmp_path / "sfx"
    _make_wav(sfx / "a_hit_01.wav")
    _make_wav(sfx / "b_hit_02.wav")

    db_path = tmp_path / "spot_multi.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx)
    LibraryScanner(db_path).scan_root(root.id)
    store.close()

    fake_spot = _SwitchableFakeSpotClient(connected=False)
    win = BrowserWindow(db_path, audition=_FakeAudition(), spot_client=fake_spot)
    win.show()
    _wait_until(lambda: win.table_model.rowCount() == 2)

    try:
        assert isinstance(win.status_mode, QPushButton)
        assert "REAPER 未连接" in win.status_mode.text()

        fake_spot.connected = True
        win._refresh_reaper_status()
        assert "REAPER 已连接" in win.status_mode.text()

        rec0 = win.table_model.record_at(0)
        rec1 = win.table_model.record_at(1)
        assert rec0 is not None and rec1 is not None

        win.table_view.spotFilesRequested.emit([rec0.id, rec1.id])
        assert len(fake_spot.calls) == 2
        assert fake_spot.calls[0]["path"] == rec0.full_path
        assert fake_spot.calls[1]["path"] == rec1.full_path
        assert fake_spot.calls[0]["move_cursor"] is True
        assert fake_spot.calls[1]["move_cursor"] is True
        assert "连续插入 REAPER：2 条" in win.statusBar().currentMessage()
    finally:
        win.close()


def test_inspect_reaper_copy_imported_media_states(tmp_path: Path):
    missing_dir = tmp_path / "MISSING_REAPER"
    st_missing = inspect_reaper_copy_imported_media(missing_dir)
    assert st_missing.ini_exists is False
    assert st_missing.status == "unknown"
    assert st_missing.copyimpmedia_raw is None

    no_section_dir = tmp_path / "NO_SECTION"
    no_section_dir.mkdir(parents=True)
    (no_section_dir / "reaper.ini").write_text("[other]\nfoo=1\n", encoding="utf-8")
    st_no_sec = inspect_reaper_copy_imported_media(no_section_dir)
    assert st_no_sec.ini_exists is True
    assert st_no_sec.status == "unknown"

    omit_key_dir = tmp_path / "OMIT_KEY"
    omit_key_dir.mkdir(parents=True)
    (omit_key_dir / "reaper.ini").write_text(
        "[other]\ncopyimpmedia=1\n[REAPER]\nimportpath=C:/temp\n",
        encoding="utf-8",
    )
    st_omit = inspect_reaper_copy_imported_media(omit_key_dir)
    assert st_omit.ini_exists is True
    assert st_omit.status == "disabled"
    assert st_omit.copyimpmedia_raw == 0

    for raw_val in ("0", "16"):
        disabled_dir = tmp_path / f"DISABLED_{raw_val}"
        disabled_dir.mkdir(parents=True)
        (disabled_dir / "reaper.ini").write_text(
            f"[REAPER]\ncopyimpmedia={raw_val}\n", encoding="utf-8"
        )
        st = inspect_reaper_copy_imported_media(disabled_dir)
        assert st.status == "disabled"
        assert st.copyimpmedia_raw == int(raw_val)

    for raw_val in ("1", "17"):
        enabled_dir = tmp_path / f"ENABLED_{raw_val}"
        enabled_dir.mkdir(parents=True)
        (enabled_dir / "reaper.ini").write_text(
            f"[REAPER]\ncopyimpmedia={raw_val}\n", encoding="utf-8"
        )
        st = inspect_reaper_copy_imported_media(enabled_dir)
        assert st.status == "enabled"
        assert st.copyimpmedia_raw == int(raw_val)

    bad_dir = tmp_path / "BAD_VAL"
    bad_dir.mkdir(parents=True)
    (bad_dir / "reaper.ini").write_text("[REAPER]\ncopyimpmedia=abc\n", encoding="utf-8")
    st_bad = inspect_reaper_copy_imported_media(bad_dir)
    assert st_bad.ini_exists is True
    assert st_bad.status == "unknown"
    assert st_bad.copyimpmedia_raw is None

    # miscopts project override: force_no_copy (bits 1-2 == 2 -> val 4 or 5) overrides global=17
    for misc_val in (4, 5):
        no_copy_dir = tmp_path / f"FORCE_NO_COPY_{misc_val}"
        no_copy_dir.mkdir(parents=True)
        (no_copy_dir / "reaper.ini").write_text(
            f"[REAPER]\ncopyimpmedia=17\nmiscopts={misc_val}\n",
            encoding="utf-8",
        )
        st_nc = inspect_reaper_copy_imported_media(no_copy_dir)
        assert st_nc.status == "disabled"
        assert st_nc.project_override == "force_no_copy"
        assert st_nc.reason == "project_force_no_copy"
        assert st_nc.miscopts_raw == misc_val

    # miscopts project override: force_copy (bits 1-2 == 1 -> val 2 or 3) overrides global=0
    for misc_val in (2, 3):
        copy_dir = tmp_path / f"FORCE_COPY_{misc_val}"
        copy_dir.mkdir(parents=True)
        (copy_dir / "reaper.ini").write_text(
            f"[REAPER]\ncopyimpmedia=0\nmiscopts={misc_val}\n",
            encoding="utf-8",
        )
        st_fc = inspect_reaper_copy_imported_media(copy_dir)
        assert st_fc.status == "enabled"
        assert st_fc.project_override == "force_copy"
        assert st_fc.reason == "project_force_copy"
        assert st_fc.miscopts_raw == misc_val

    global_dir = tmp_path / "FOLLOW_GLOBAL"
    global_dir.mkdir(parents=True)
    (global_dir / "reaper.ini").write_text(
        "[REAPER]\ncopyimpmedia=17\nmiscopts=0\n",
        encoding="utf-8",
    )
    st_gl = inspect_reaper_copy_imported_media(global_dir)
    assert st_gl.status == "enabled"
    assert st_gl.project_override == "global"
    assert st_gl.reason == "global_enabled"


def test_reaper_setup_dialog_displays_media_copy_check(tmp_path: Path):
    create_app([])
    reaper_dir = tmp_path / "REAPER_INI_TEST"
    reaper_dir.mkdir(parents=True)
    ini_path = reaper_dir / "reaper.ini"
    ini_path.write_text("[REAPER]\ncopyimpmedia=0\n", encoding="utf-8")
    fake_spot = _SwitchableFakeSpotClient(connected=False)

    dlg = ReaperSetupDialog(fake_spot, reaper_dir=reaper_dir)
    try:
        assert "未开启「导入时复制媒体到工程目录」" in dlg.media_copy_status_label.text()
        assert (
            "Copy imported media to project media directory"
            in dlg.media_copy_status_label.text()
        )

        ini_path.write_text("[REAPER]\ncopyimpmedia=17\n", encoding="utf-8")
        dlg.refresh_btn.click()
        assert "全局配置体检通过" in dlg.media_copy_status_label.text()

        empty_dir = tmp_path / "REAPER_NO_INI"
        dlg.reaper_dir_edit.setText(str(empty_dir))
        assert "未检测到 reaper.ini" in dlg.media_copy_status_label.text()
    finally:
        dlg.close()


def test_render_drag_shows_reaper_copy_banner_and_respects_dismiss_and_enabled(
    tmp_path: Path, monkeypatch
):
    create_app([])
    sfx = tmp_path / "sfx_drag"
    _make_wav(sfx / "hit_01.wav")
    db_path = tmp_path / "drag_guard.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx)
    LibraryScanner(db_path).scan_root(root.id)
    store.close()

    reaper_dir = tmp_path / "REAPER_GUARD"
    reaper_dir.mkdir(parents=True)
    ini_path = reaper_dir / "reaper.ini"
    ini_path.write_text("[REAPER]\ncopyimpmedia=0\n", encoding="utf-8")

    monkeypatch.setattr(
        "audiosearch.browser.main_window.default_reaper_resource_dir",
        lambda: reaper_dir,
    )
    monkeypatch.setattr(
        "audiosearch.browser.reaper_setup.default_reaper_resource_dir",
        lambda: reaper_dir,
    )
    dragged: list[Path] = []
    monkeypatch.setattr(
        "audiosearch.browser.main_window.start_file_drag",
        lambda _w, path, **_kw: dragged.append(Path(path)) or True,
    )

    win = BrowserWindow(db_path, audition=_FakeAudition(), spot_client=_SwitchableFakeSpotClient())
    win.show()
    _wait_until(lambda: win.table_model.rowCount() == 1)
    try:
        rec = win.table_model.record_at(0)
        assert rec is not None
        win._current_file = rec
        assert win.reaper_copy_banner.isVisible() is False

        # 1. Disabled copyimpmedia + selection drag -> banner appears
        win._on_selection_drag(0.0, 0.05, False)
        assert len(dragged) == 1
        assert win.reaper_copy_banner.isVisible() is True
        assert "Copy imported media" in win.reaper_copy_banner_label.text()
        assert "50" in win.reaper_copy_banner_label.text()

        # 2. Close hides only for now; baked table drag shows it again
        win.reaper_copy_close_btn.click()
        assert win.reaper_copy_banner.isVisible() is False
        win.bake_drag_btn.setChecked(True)
        win.pitch_knob.setValue(2.0)
        rendered_path = win._resolve_table_drag_path(rec)
        assert rendered_path.parent == win._render_dir
        assert win.reaper_copy_banner.isVisible() is True

        # 3. Dismiss permanently persists and suppresses subsequent drags
        win.reaper_copy_dismiss_btn.click()
        assert win.reaper_copy_banner.isVisible() is False
        assert win._reaper_copy_tip_dismissed is True
        win._on_selection_drag(0.0, 0.05, True)
        assert win.reaper_copy_banner.isVisible() is False
    finally:
        win.close()

    # Reopen window: dismissed flag remains persisted across restart
    win2 = BrowserWindow(db_path, audition=_FakeAudition(), spot_client=_SwitchableFakeSpotClient())
    win2.show()
    _wait_until(lambda: win2.table_model.rowCount() == 1)
    try:
        rec2 = win2.table_model.record_at(0)
        assert rec2 is not None
        win2._current_file = rec2
        assert win2._reaper_copy_tip_dismissed is True
        win2._on_selection_drag(0.0, 0.05, False)
        assert win2.reaper_copy_banner.isVisible() is False
    finally:
        win2.close()

    # Enabled copyimpmedia (17) never pops up reminder even on a fresh DB
    db_ok = tmp_path / "drag_guard_ok.sqlite3"
    store_ok = LibraryStore(db_ok)
    root_ok = store_ok.add_root(sfx)
    LibraryScanner(db_ok).scan_root(root_ok.id)
    store_ok.close()
    ini_path.write_text("[REAPER]\ncopyimpmedia=17\n", encoding="utf-8")

    win3 = BrowserWindow(db_ok, audition=_FakeAudition(), spot_client=_SwitchableFakeSpotClient())
    win3.show()
    _wait_until(lambda: win3.table_model.rowCount() == 1)
    try:
        rec3 = win3.table_model.record_at(0)
        assert rec3 is not None
        win3._current_file = rec3
        win3._on_selection_drag(0.0, 0.05, False)
        assert win3.reaper_copy_banner.isVisible() is False
    finally:
        win3.close()


def test_resolve_reaper_media_copy_live_bridge_overrides_ini(tmp_path: Path, monkeypatch):
    create_app([])
    reaper_dir = tmp_path / "REAPER_LIVE"
    reaper_dir.mkdir(parents=True)
    (reaper_dir / "reaper.ini").write_text("[REAPER]\ncopyimpmedia=17\n", encoding="utf-8")

    # Even though ini says global copy=17, live bridge reports current project miscopts=4 (Do not copy)
    live_bad = SpotBridgeStatus(
        connected=True,
        project_name="Unsafe.rpp",
        track_name="SFX",
        cursor_sec=1.0,
        copyimpmedia=17,
        miscopts=4,
    )
    resolved_bad = resolve_reaper_media_copy_state(reaper_dir, spot_status=live_bad)
    assert resolved_bad.status == "disabled"
    assert resolved_bad.source == "live_bridge"
    assert resolved_bad.project_override == "force_no_copy"
    assert resolved_bad.reason == "project_force_no_copy"

    fake_spot = _SwitchableFakeSpotClient(connected=True, copyimpmedia=17, miscopts=4)
    dlg = ReaperSetupDialog(fake_spot, reaper_dir=reaper_dir)
    try:
        txt = dlg.media_copy_status_label.text()
        assert "当前 REAPER 工程设为「Do not copy media to project path」" in txt
        assert "Alt+Enter" in txt

        fake_spot.miscopts = 0
        dlg.refresh_btn.click()
        assert "防丢轨体检通过" in dlg.media_copy_status_label.text()
    finally:
        dlg.close()

    # Main window selection drag pops banner when live bridge reports miscopts=4 despite ini=17
    sfx = tmp_path / "sfx_live"
    _make_wav(sfx / "ui_01.wav")
    db_path = tmp_path / "live_guard.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx)
    LibraryScanner(db_path).scan_root(root.id)
    store.close()

    monkeypatch.setattr(
        "audiosearch.browser.main_window.default_reaper_resource_dir",
        lambda: reaper_dir,
    )
    monkeypatch.setattr(
        "audiosearch.browser.reaper_setup.default_reaper_resource_dir",
        lambda: reaper_dir,
    )
    monkeypatch.setattr(
        "audiosearch.browser.main_window.start_file_drag",
        lambda _w, _path, **_kw: True,
    )

    fake_spot.miscopts = 4
    win = BrowserWindow(db_path, audition=_FakeAudition(), spot_client=fake_spot)
    win.show()
    _wait_until(lambda: win.table_model.rowCount() == 1)
    try:
        rec = win.table_model.record_at(0)
        assert rec is not None
        win._current_file = rec
        win._on_selection_drag(0.0, 0.05, False)
        assert win.reaper_copy_banner.isVisible() is True
        assert "Do not copy media to project path" in win.reaper_copy_banner_label.text()
        assert "Alt+Enter" in win.reaper_copy_banner_label.text()
    finally:
        win.close()
