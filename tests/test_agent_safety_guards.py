"""Isolated behavioral tests for Phase 0 safety guards (User PATH, config merge, File IPC)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from whistle_cli import installer as installer_mod
from whistle_cli.ipc_client import RuntimeConfig, call_worker

from audiosearch.agent import ipc_worker as ipc_worker_mod
from audiosearch.agent import setup_helper as setup_helper_mod
from audiosearch.agent.ipc_worker import WhistleIpcServer, write_global_cli_config
from audiosearch.agent.search_service import WhistleAgentService
from audiosearch.library.store import LibraryStore


class _FakeRegKey:
    def __enter__(self) -> _FakeRegKey:
        return self

    def __exit__(self, *_args: Any) -> bool:
        return False


def _make_fake_winreg(
    state: dict[str, Any],
    *,
    open_exc: BaseException | None = None,
    query_exc: BaseException | None = None,
) -> SimpleNamespace:
    set_calls: list[tuple[str, int, str]] = []
    state["set_calls"] = set_calls

    def _open_key(_root: Any, _subkey: str, _reserved: int = 0, _access: int = 0) -> _FakeRegKey:
        if open_exc is not None:
            raise open_exc
        return _FakeRegKey()

    def _create_key_ex(
        _root: Any, _subkey: str, _reserved: int = 0, _access: int = 0
    ) -> _FakeRegKey:
        return _FakeRegKey()

    def _query_value_ex(_key: Any, name: str) -> tuple[str, int]:
        if query_exc is not None:
            raise query_exc
        if name not in state or state[name] is None:
            raise FileNotFoundError(2, "The system cannot find the file specified", name)
        return str(state[name]), int(state.get("type", 2))

    def _set_value_ex(
        _key: Any, name: str, _reserved: int, reg_type: int, value: str
    ) -> None:
        set_calls.append((name, int(reg_type), str(value)))
        state[name] = str(value)
        state["type"] = int(reg_type)

    return SimpleNamespace(
        HKEY_CURRENT_USER=object(),
        KEY_READ=1,
        KEY_SET_VALUE=2,
        REG_SZ=1,
        REG_EXPAND_SZ=2,
        OpenKey=_open_key,
        CreateKeyEx=_create_key_ex,
        QueryValueEx=_query_value_ex,
        SetValueEx=_set_value_ex,
    )


def _silence_wm_settingchange(monkeypatch: pytest.MonkeyPatch) -> None:
    if sys.platform != "win32":
        return
    fake_user32 = SimpleNamespace(SendMessageTimeoutW=lambda *_a, **_kw: 1)
    fake_windll = SimpleNamespace(user32=fake_user32)
    monkeypatch.setattr(setup_helper_mod.ctypes, "windll", fake_windll, raising=False)
    monkeypatch.setattr(installer_mod.ctypes, "windll", fake_windll, raising=False)


def _wait_until(predicate, timeout_sec: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    assert predicate()


def test_user_path_read_errors_abort_without_wiping_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    _silence_wm_settingchange(monkeypatch)
    target_dir = tmp_path / "whistle_bin"
    target_dir.mkdir()

    # 1. PermissionError on QueryValueEx must propagate and NEVER call SetValueEx
    reg_perm: dict[str, Any] = {"Path": r"%USERPROFILE%\bin;C:\CriticalTools", "type": 2}
    monkeypatch.setitem(
        sys.modules,
        "winreg",
        _make_fake_winreg(reg_perm, query_exc=PermissionError(5, "Access is denied")),
    )
    with pytest.raises(PermissionError):
        setup_helper_mod.ensure_dir_on_user_path(target_dir)
    assert reg_perm["set_calls"] == []
    assert reg_perm["Path"] == r"%USERPROFILE%\bin;C:\CriticalTools"

    with pytest.raises(PermissionError):
        installer_mod._add_dir_to_win32_user_path(target_dir)
    assert reg_perm["set_calls"] == []
    assert reg_perm["Path"] == r"%USERPROFILE%\bin;C:\CriticalTools"

    # 2. Non-FileNotFound OSError on OpenKey must also propagate without writing
    reg_locked: dict[str, Any] = {"Path": r"C:\KeepMe", "type": 2}
    monkeypatch.setitem(
        sys.modules,
        "winreg",
        _make_fake_winreg(reg_locked, open_exc=OSError(32, "Registry key locked")),
    )
    with pytest.raises(OSError, match="Registry key locked"):
        setup_helper_mod.ensure_dir_on_user_path(target_dir)
    assert reg_locked["set_calls"] == []

    with pytest.raises(OSError, match="Registry key locked"):
        installer_mod._add_dir_to_win32_user_path(target_dir)
    assert reg_locked["set_calls"] == []

    # 3. Genuine FileNotFoundError (no User Path yet) cleanly creates REG_EXPAND_SZ Path
    reg_missing_a: dict[str, Any] = {}
    monkeypatch.setitem(sys.modules, "winreg", _make_fake_winreg(reg_missing_a))
    changed_a = setup_helper_mod.ensure_dir_on_user_path(target_dir)
    assert changed_a is True
    assert reg_missing_a["Path"] == str(target_dir.resolve())
    assert reg_missing_a["type"] == 2

    reg_missing_b: dict[str, Any] = {}
    monkeypatch.setitem(sys.modules, "winreg", _make_fake_winreg(reg_missing_b))
    changed_b = installer_mod._add_dir_to_win32_user_path(target_dir)
    assert changed_b is True
    assert reg_missing_b["Path"] == str(target_dir.resolve())
    assert reg_missing_b["type"] == 2


def test_setup_helper_preserves_existing_quoted_prev_dir_and_prunes_deleted_quoted_prev_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    still_there = tmp_path / "Old Whistle"
    still_there.mkdir()
    gone_dir = tmp_path / "Moved Whistle"
    new_dir = tmp_path / "New Whistle"
    new_dir.mkdir()

    # Quoted existing previous_dir must NOT be falsely treated as nonexistent
    reg1 = {"path": f'"{still_there}";C:\\Tools', "type": 2}
    setup_helper_mod.ensure_dir_on_user_path(
        new_dir,
        previous_dir=still_there,
        read_user_path=lambda: (reg1["path"], reg1["type"]),
        write_user_path=lambda v, t: reg1.update({"path": v, "type": t}),
    )
    parts1 = reg1["path"].split(";")
    assert f'"{still_there}"' in parts1
    assert str(new_dir.resolve()) in parts1

    # Quoted deleted previous_dir IS pruned
    reg2 = {"path": f'"{gone_dir}";C:\\Tools', "type": 2}
    setup_helper_mod.ensure_dir_on_user_path(
        new_dir,
        previous_dir=gone_dir,
        read_user_path=lambda: (reg2["path"], reg2["type"]),
        write_user_path=lambda v, t: reg2.update({"path": v, "type": t}),
    )
    parts2 = reg2["path"].split(";")
    assert f'"{gone_dir}"' not in parts2
    assert str(new_dir.resolve()) in parts2


def test_setup_helper_never_adds_venv_scripts_to_user_path_and_merges_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    fake_home = tmp_path / "home"
    fake_appdata = tmp_path / "appdata"
    fake_home.mkdir()
    fake_appdata.mkdir()

    # Seed an existing custom field in config.json to verify read-merge-write
    cfg_file = fake_appdata / "whistle-cli" / "config.json"
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text(json.dumps({"custom_pref": "keep_me"}), encoding="utf-8")

    # Place a whistle-cli inside a .venv\Scripts directory on PATH
    cli_name = "whistle-cli.exe" if os.name == "nt" else "whistle-cli"
    fake_venv = tmp_path / "repo" / ".venv"
    fake_venv_scripts = fake_venv / ("Scripts" if os.name == "nt" else "bin")
    fake_venv_scripts.mkdir(parents=True)
    (fake_venv / "pyvenv.cfg").write_text("home = C:\\Python312\n", encoding="utf-8")
    (fake_venv_scripts / cli_name).write_bytes(b"stub")

    monkeypatch.setenv("PATH", str(fake_venv_scripts))
    monkeypatch.delattr(sys, "frozen", raising=False)

    db_path = tmp_path / "repo" / ".local" / "library.sqlite3"
    LibraryStore(db_path).close()

    reg_state: dict[str, Any] = {"path": r"C:\Tools", "type": 2}
    report = setup_helper_mod.deploy_cli_and_skills(
        db_path,
        home_dir=fake_home,
        appdata_dir=fake_appdata,
        read_user_path=lambda: (reg_state["path"], reg_state["type"]),
        write_user_path=lambda v, t: reg_state.update({"path": v, "type": t}),
    )

    expected_local_bin = str((fake_home / ".local" / "bin").resolve())
    assert ".venv" not in report.path_dir_added.casefold()
    assert str(fake_venv_scripts.resolve()) not in reg_state["path"]
    assert str(Path(sys.executable).resolve().parent) not in reg_state["path"]
    assert Path(report.path_dir_added).resolve() == Path(expected_local_bin)
    assert expected_local_bin in reg_state["path"].split(";")

    saved = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert saved["custom_pref"] == "keep_me"
    assert Path(saved["cli_bin_dir"]).resolve() == Path(expected_local_bin)

    # Also verify: if .venv\Scripts is first on PATH and an external bin dir is second,
    # deploy_cli_and_skills skips .venv\Scripts and picks the external bin dir.
    ext_bin = tmp_path / "external_bin"
    ext_bin.mkdir()
    (ext_bin / cli_name).write_bytes(b"ext-cli")
    monkeypatch.setenv("PATH", f"{fake_venv_scripts}{os.pathsep}{ext_bin}")
    reg_state2: dict[str, Any] = {"path": r"C:\Tools", "type": 2}
    fake_home2 = tmp_path / "home2"
    fake_home2.mkdir()
    rep2 = setup_helper_mod.deploy_cli_and_skills(
        db_path,
        home_dir=fake_home2,
        appdata_dir=fake_appdata,
        read_user_path=lambda: (reg_state2["path"], reg_state2["type"]),
        write_user_path=lambda v, t: reg_state2.update({"path": v, "type": t}),
    )
    assert Path(rep2.path_dir_added).resolve() == ext_bin.resolve()
    assert str(ext_bin.resolve()) in reg_state2["path"].split(";")
    assert ".venv" not in reg_state2["path"].casefold()


def test_installer_setup_all_blocks_venv_path_pollution_and_preserves_config_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    _silence_wm_settingchange(monkeypatch)
    monkeypatch.delattr(sys, "frozen", raising=False)

    fake_home = tmp_path / "home"
    fake_appdata = tmp_path / "appdata"
    fake_home.mkdir()
    fake_appdata.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setenv("APPDATA", str(fake_appdata))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(fake_appdata))

    # Build a fake Whisper/Whistle repo structure with .venv/Scripts/python.exe
    fake_repo = tmp_path / "repo"
    venv_dir = fake_repo / ".venv"
    venv_bin = venv_dir / ("Scripts" if os.name == "nt" else "bin")
    venv_bin.mkdir(parents=True)
    (venv_dir / "pyvenv.cfg").write_text("home = C:\\Python312\n", encoding="utf-8")
    py_name = "python.exe" if os.name == "nt" else "python"
    cli_name = "whistle-cli.exe" if os.name == "nt" else "whistle-cli"
    (venv_bin / py_name).write_bytes(b"py")
    (venv_bin / cli_name).write_bytes(b"cli-in-venv")
    (fake_repo / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    db_path = fake_repo / ".local" / "library.sqlite3"
    LibraryStore(db_path).close()

    monkeypatch.setenv("PATH", str(venv_bin))
    monkeypatch.setattr(sys, "argv", [str(venv_bin / cli_name), "setup"])

    # Case 1: Only .venv/Scripts has whistle-cli -> User PATH must NOT be modified
    reg_case1: dict[str, Any] = {"Path": r"C:\Tools", "type": 2}
    monkeypatch.setitem(sys.modules, "winreg", _make_fake_winreg(reg_case1))

    installer_mod.setup_all(whistle_dir=str(fake_repo))
    assert reg_case1["set_calls"] == []
    assert ".venv" not in reg_case1["Path"].casefold()
    assert str(Path(sys.executable).resolve().parent) not in reg_case1["Path"]

    # Case 2: Standalone whistle-cli in ~/.local/bin -> adds ~/.local/bin & saves cli_bin_dir
    local_bin = fake_home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    (local_bin / cli_name).write_bytes(b"standalone-cli")

    reg_case2: dict[str, Any] = {"Path": r"C:\Tools", "type": 2}
    monkeypatch.setitem(sys.modules, "winreg", _make_fake_winreg(reg_case2))

    # Pre-seed extra field to ensure setup_all / configure_whistle preserve it
    cfg_file = fake_appdata / "whistle-cli" / "config.json"
    existing = json.loads(cfg_file.read_text(encoding="utf-8"))
    existing["custom_keep"] = "preserved"
    cfg_file.write_text(json.dumps(existing), encoding="utf-8")

    installer_mod.setup_all(whistle_dir=str(fake_repo))
    assert str(local_bin.resolve()) in reg_case2["Path"].split(";")
    assert ".venv" not in reg_case2["Path"].casefold()

    saved2 = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert Path(saved2["cli_bin_dir"]).resolve() == local_bin.resolve()
    assert saved2["custom_keep"] == "preserved"

    # Case 3: Subsequent configure_whistle() and write_global_cli_config() preserve cli_bin_dir
    installer_mod.configure_whistle(whistle_dir=str(fake_repo))
    saved3 = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert Path(saved3["cli_bin_dir"]).resolve() == local_bin.resolve()
    assert saved3["custom_keep"] == "preserved"

    written = write_global_cli_config(db_path=db_path, appdata_dir=fake_appdata)
    assert written == cfg_file
    saved4 = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert Path(saved4["cli_bin_dir"]).resolve() == local_bin.resolve()
    assert saved4["custom_keep"] == "preserved"

    # Case 4: Switching repos refreshes stale pythonpath; switching to frozen clears pythonpath
    stale_src = tmp_path / "other_repo_A" / "src"
    saved4["pythonpath"] = str(stale_src)
    cfg_file.write_text(json.dumps(saved4), encoding="utf-8")

    write_global_cli_config(db_path=db_path, appdata_dir=fake_appdata, runtime_kind="venv")
    saved5 = json.loads(cfg_file.read_text(encoding="utf-8"))
    expected_src = Path(ipc_worker_mod.__file__).resolve().parents[2]
    assert Path(saved5["pythonpath"]).resolve() == expected_src
    assert Path(saved5["cli_bin_dir"]).resolve() == local_bin.resolve()
    assert saved5["custom_keep"] == "preserved"

    fake_portable_exe = tmp_path / "portable" / cli_name
    fake_portable_exe.parent.mkdir(parents=True)
    fake_portable_exe.write_bytes(b"portable")
    write_global_cli_config(
        db_path=db_path,
        appdata_dir=fake_appdata,
        runtime_kind="frozen",
        runner_exe=fake_portable_exe,
    )
    saved6 = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert saved6["pythonpath"] == ""
    assert saved6["runtime_kind"] == "frozen"
    assert Path(saved6["cli_bin_dir"]).resolve() == local_bin.resolve()
    assert saved6["custom_keep"] == "preserved"


def test_find_external_cli_keeps_launcher_dir_without_dereferencing_symlink_into_tool_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(sys, "frozen", raising=False)
    cli_name = "whistle-cli.exe" if os.name == "nt" else "whistle-cli"

    # Simulate ~/.local/bin/whistle-cli symlinked into uv's isolated tool venv
    tool_venv = tmp_path / "uv" / "tools" / "whistle-cli"
    tool_venv_bin = tool_venv / ("Scripts" if os.name == "nt" else "bin")
    tool_venv_bin.mkdir(parents=True)
    (tool_venv / "pyvenv.cfg").write_text("home = C:\\Python312\n", encoding="utf-8")
    tool_target = tool_venv_bin / cli_name
    tool_target.write_bytes(b"tool-venv-target")

    ext_bin = tmp_path / "ext_local_bin"
    ext_bin.mkdir()
    launcher = ext_bin / cli_name
    launcher.write_bytes(b"symlink-stub")

    fake_venv_bin = tmp_path / "repo" / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    fake_venv_bin.mkdir(parents=True)
    (fake_venv_bin / cli_name).write_bytes(b"repo-venv-cli")

    orig_resolve = Path.resolve

    def _symlink_resolve(self: Path, strict: bool = False) -> Path:
        if os.path.normcase(str(self)) == os.path.normcase(str(launcher)):
            return tool_target
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _symlink_resolve)

    # 1. Direct shutil.which hit on symlinked launcher stays in ext_bin (NOT tool_venv_bin)
    monkeypatch.setenv("PATH", str(ext_bin))
    hit_sh = setup_helper_mod._find_external_whistle_cli()
    hit_inst = installer_mod._find_external_whistle_cli()
    assert hit_sh is not None and hit_sh.parent == ext_bin
    assert hit_inst is not None and hit_inst.parent == ext_bin

    # 2. Fallback PATH scan (after skipping .venv/Scripts) also keeps ext_bin (NOT tool_venv_bin)
    monkeypatch.setenv("PATH", f"{fake_venv_bin}{os.pathsep}{ext_bin}")
    hit_sh2 = setup_helper_mod._find_external_whistle_cli()
    hit_inst2 = installer_mod._find_external_whistle_cli()
    assert hit_sh2 is not None and hit_sh2.parent == ext_bin
    assert hit_inst2 is not None and hit_inst2.parent == ext_bin

    # 3. installer._resolve_setup_cli_dir via sys.argv[0] also keeps ext_bin
    monkeypatch.setattr(sys, "argv", [str(launcher), "setup"])
    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    resolved_dir = installer_mod._resolve_setup_cli_dir(home=empty_home)
    assert resolved_dir == ext_bin


def test_ipc_rejects_path_traversal_req_id_and_survives_malformed_json(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    db_path = data_dir / "library.sqlite3"
    store = LibraryStore(db_path)
    service = WhistleAgentService(db_path, store=store, owner="desktop")
    server = WhistleIpcServer(service)
    server.start_background()
    try:
        ipc_dir = server.ipc_dir

        # 1. Path traversal / illegal req_ids must NEVER write outside (or inside) ipc_dir
        bad_id_cases = [
            ("trav_posix.req.json", {"id": "../pwned_posix", "action": "ping"}),
            ("trav_win.req.json", {"id": r"..\pwned_win", "action": "ping"}),
            ("trav_sub.req.json", {"id": "sub_escape/pwned", "action": "ping"}),
            ("trav_nl.req.json", {"id": "good_id\n", "action": "ping"}),
            ("trav_list.req.json", {"id": ["../pwned"], "action": "ping"}),
        ]
        for fname, payload in bad_id_cases:
            (ipc_dir / fname).write_text(json.dumps(payload), encoding="utf-8")

        _wait_until(lambda: all(not (ipc_dir / fname).exists() for fname, _ in bad_id_cases))
        assert not (data_dir / "pwned_posix.res.json").exists()
        assert not (data_dir / "pwned_win.res.json").exists()
        assert not (ipc_dir / "sub_escape").exists()
        assert not (ipc_dir / "good_id.res.json").exists()

        # 2. Non-dict JSON payloads must NOT crash serve_forever() with AttributeError
        non_dict_cases = [
            ("nondict_list", "[]"),
            ("nondict_num", "123"),
            ("nondict_null", "null"),
            ("nondict_str", '"hello"'),
        ]
        for stem, raw_text in non_dict_cases:
            (ipc_dir / f"{stem}.req.json").write_text(raw_text, encoding="utf-8")

        _wait_until(
            lambda: all(not (ipc_dir / f"{stem}.req.json").exists() for stem, _ in non_dict_cases)
        )
        for stem, _ in non_dict_cases:
            res_p = ipc_dir / f"{stem}.res.json"
            assert res_p.is_file()
            res_data = json.loads(res_p.read_text(encoding="utf-8"))
            assert res_data["ok"] is False
            assert "JSON object" in str(res_data["error"])

        # 3. Corrupt JSON and invalid UTF-8 bytes are cleaned up without crashing or spinning
        corrupt_req = ipc_dir / "corrupt_json.req.json"
        corrupt_req.write_text("{bad", encoding="utf-8")
        binary_req = ipc_dir / "corrupt_bin.req.json"
        binary_req.write_bytes(b"\xff\xfe\x00\x80")

        _wait_until(lambda: not corrupt_req.exists() and not binary_req.exists())

        # 4. Server loop is still completely healthy and serves real ping requests
        assert server._thread is not None and server._thread.is_alive()
        cfg = RuntimeConfig(
            data_dir=data_dir,
            db_path=db_path,
            models_dir=None,
            runtime_kind="venv",
            runner_exe=None,
            resolved_via="test",
        )
        pong = call_worker("ping", {}, cfg=cfg, auto_spawn=False, timeout=5.0)
        assert pong["pong"] is True
    finally:
        server.stop()
        store.close()


def test_ipc_undeletable_corrupt_json_sleeps_instead_of_cpu_spin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "spin_data"
    db_path = data_dir / "library.sqlite3"
    store = LibraryStore(db_path)
    service = WhistleAgentService(db_path, store=store, owner="desktop")
    server = WhistleIpcServer(service)
    server.ipc_dir.mkdir(parents=True, exist_ok=True)

    stuck_req = server.ipc_dir / "stuck_bad.req.json"
    stuck_req.write_text("{bad", encoding="utf-8")

    orig_unlink = Path.unlink
    orig_process = server._process_one_request
    process_calls = 0

    def _fail_unlink_for_stuck(self: Path, missing_ok: bool = False) -> None:
        if self.name == stuck_req.name:
            raise PermissionError(13, "Locked by external reader")
        orig_unlink(self, missing_ok=missing_ok)

    def _counting_process(req_path: Path) -> bool:
        nonlocal process_calls
        process_calls += 1
        return orig_process(req_path)

    monkeypatch.setattr(Path, "unlink", _fail_unlink_for_stuck)
    monkeypatch.setattr(server, "_process_one_request", _counting_process)

    server.start_background()
    try:
        time.sleep(0.18)
    finally:
        server.stop()
        store.close()

    # With POLL_INTERVAL_SEC = 0.02s, 0.18s should execute ~9 polls, never hundreds/thousands
    assert 1 <= process_calls <= 20
    assert ipc_worker_mod.POLL_INTERVAL_SEC >= 0.01


def _prepare_ready_cli_env(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Build an isolated config.json + SKILL.md + runner environment where only PATH varies."""
    fake_home = tmp_path / "home"
    fake_appdata = tmp_path / "appdata"
    skill_file = fake_home / ".agents" / "skills" / "whistle-cli" / "SKILL.md"
    skill_file.parent.mkdir(parents=True, exist_ok=True)
    skill_file.write_text("# whistle-cli skill\n", encoding="utf-8")

    db_path = tmp_path / "data" / "library.sqlite3"
    LibraryStore(db_path).close()

    runner_exe = tmp_path / "runtime" / ("python.exe" if os.name == "nt" else "python")
    runner_exe.parent.mkdir(parents=True, exist_ok=True)
    runner_exe.write_bytes(b"runner-stub")

    cfg_file = fake_appdata / "whistle-cli" / "config.json"
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(
        json.dumps(
            {
                "db_path": str(db_path.resolve()),
                "runner_exe": str(runner_exe.resolve()),
            }
        ),
        encoding="utf-8",
    )
    return fake_home, fake_appdata, db_path, runner_exe


def test_inspect_cli_status_handles_user_path_read_oserror_without_false_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home, fake_appdata, db_path, _runner_exe = _prepare_ready_cli_env(tmp_path)
    cli_name = "whistle-cli.exe" if os.name == "nt" else "whistle-cli"
    ext_bin = tmp_path / "external_bin"
    ext_bin.mkdir()
    (ext_bin / cli_name).write_bytes(b"ext-cli")

    monkeypatch.delattr(sys, "frozen", raising=False)

    def _boom_read_user_path() -> tuple[str, int]:
        raise PermissionError(5, "Access is denied")

    # 1. Even when current process PATH has a valid external whistle-cli (which_hit),
    #    failing to read persistent User PATH must NOT crash and must still report needs_repair=True
    monkeypatch.setenv("PATH", str(ext_bin))
    st_with_which = setup_helper_mod.inspect_cli_integration_status(
        db_path,
        home_dir=fake_home,
        appdata_dir=fake_appdata,
        read_user_path=_boom_read_user_path,
    )
    assert st_with_which.configured is True
    assert st_with_which.config_matches_db is True
    assert st_with_which.cli_on_path is True
    assert st_with_which.needs_repair is True
    assert "当前状态：" in st_with_which.summary_text
    assert "PATH" in st_with_which.summary_text
    assert "已就绪" not in st_with_which.summary_text

    # 2. When current process PATH has no whistle-cli either, still degrades cleanly
    monkeypatch.setenv("PATH", "")
    st_without_which = setup_helper_mod.inspect_cli_integration_status(
        db_path,
        home_dir=fake_home,
        appdata_dir=fake_appdata,
        read_user_path=_boom_read_user_path,
    )
    assert st_without_which.cli_on_path is False
    assert st_without_which.cli_exe_path == ""
    assert st_without_which.needs_repair is True
    assert "当前状态：" in st_without_which.summary_text
    assert "PATH" in st_without_which.summary_text
    assert "已就绪" not in st_without_which.summary_text

    # 3. End-to-end through default _read_win32_user_path when winreg raises PermissionError
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("PATH", str(ext_bin))
    monkeypatch.setitem(
        sys.modules,
        "winreg",
        _make_fake_winreg({}, query_exc=PermissionError(5, "Access is denied")),
    )
    st_winreg = setup_helper_mod.inspect_cli_integration_status(
        db_path,
        home_dir=fake_home,
        appdata_dir=fake_appdata,
    )
    assert st_winreg.needs_repair is True
    assert "当前状态：" in st_winreg.summary_text
    assert "PATH" in st_winreg.summary_text


def test_inspect_cli_status_ignores_legacy_venv_entry_in_user_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home, fake_appdata, db_path, _runner_exe = _prepare_ready_cli_env(tmp_path)
    cli_name = "whistle-cli.exe" if os.name == "nt" else "whistle-cli"

    fake_venv = tmp_path / "repo" / ".venv"
    fake_venv_scripts = fake_venv / ("Scripts" if os.name == "nt" else "bin")
    fake_venv_scripts.mkdir(parents=True)
    (fake_venv / "pyvenv.cfg").write_text("home = C:\\Python312\n", encoding="utf-8")
    (fake_venv_scripts / cli_name).write_bytes(b"venv-cli")

    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.setenv("PATH", str(fake_venv_scripts))

    # User PATH only contains <repo>\.venv\Scripts -> must be ignored in unfrozen mode
    st = setup_helper_mod.inspect_cli_integration_status(
        db_path,
        home_dir=fake_home,
        appdata_dir=fake_appdata,
        read_user_path=lambda: (str(fake_venv_scripts), 2),
    )
    assert st.configured is True
    assert st.config_matches_db is True
    assert st.installed_targets == ("agents",)
    assert st.cli_exe_path == ""
    assert st.cli_on_path is False
    assert st.needs_repair is True

    # If a valid external bin appears after .venv\Scripts in User PATH, skip .venv and pick it
    ext_bin = tmp_path / "external_bin"
    ext_bin.mkdir()
    (ext_bin / cli_name).write_bytes(b"ext-cli")
    st_valid = setup_helper_mod.inspect_cli_integration_status(
        db_path,
        home_dir=fake_home,
        appdata_dir=fake_appdata,
        read_user_path=lambda: (f"{fake_venv_scripts}{os.pathsep}{ext_bin}", 2),
    )
    assert st_valid.cli_on_path is True
    assert Path(st_valid.cli_exe_path).resolve() == (ext_bin / cli_name).resolve()
    assert st_valid.needs_repair is False


def test_inspect_cli_status_survives_offline_or_oserror_paths_in_user_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home, fake_appdata, db_path, _runner_exe = _prepare_ready_cli_env(tmp_path)
    cli_name = "whistle-cli.exe" if os.name == "nt" else "whistle-cli"

    bad_dir = tmp_path / "offline_drive_z"
    good_bin = tmp_path / "good_bin"
    good_bin.mkdir()
    (good_bin / cli_name).write_bytes(b"good-cli")

    bad_prefix = os.path.normcase(str(bad_dir))
    orig_is_file = Path.is_file
    orig_resolve = Path.resolve

    def _is_under_bad(path: Path) -> bool:
        norm = os.path.normcase(str(path))
        return norm == bad_prefix or norm.startswith(bad_prefix + os.sep)

    def _flaky_is_file(self: Path) -> bool:
        if _is_under_bad(self):
            raise OSError(21, "The device is not ready", str(self))
        return orig_is_file(self)

    def _flaky_resolve(self: Path, strict: bool = False) -> Path:
        if _is_under_bad(self):
            raise OSError(21, "The device is not ready", str(self))
        return orig_resolve(self, strict=strict)

    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(Path, "is_file", _flaky_is_file)
    monkeypatch.setattr(Path, "resolve", _flaky_resolve)

    # 1. Offline/broken entry before a healthy entry in User PATH must not crash scanning
    st = setup_helper_mod.inspect_cli_integration_status(
        db_path,
        home_dir=fake_home,
        appdata_dir=fake_appdata,
        read_user_path=lambda: (f"{bad_dir}{os.pathsep}{good_bin}", 2),
    )
    assert st.cli_on_path is True
    assert Path(st.cli_exe_path).resolve() == (good_bin / cli_name).resolve()
    assert st.needs_repair is False

    # 2. Offline runner_exe in config.json must also degrade cleanly via _safe_is_file
    cfg_file = fake_appdata / "whistle-cli" / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "db_path": str(db_path.resolve()),
                "runner_exe": str(bad_dir / "runner.exe"),
            }
        ),
        encoding="utf-8",
    )
    st_bad_runner = setup_helper_mod.inspect_cli_integration_status(
        db_path,
        home_dir=fake_home,
        appdata_dir=fake_appdata,
        read_user_path=lambda: (str(good_bin), 2),
    )
    assert st_bad_runner.configured is True
    assert st_bad_runner.needs_repair is True
    assert "目录变更" in st_bad_runner.summary_text
