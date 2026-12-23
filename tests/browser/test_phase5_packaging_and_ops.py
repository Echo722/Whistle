"""Comprehensive behavioral tests for Phase 5B packaging, updater, CUDA, REAPER, and IPC fixes."""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import warnings
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QCoreApplication, QEventLoop
from PySide6.QtGui import QDesktopServices
from whistle_cli import ipc_client as ipc_client_mod
from whistle_cli.ipc_client import (
    RuntimeConfig,
    WorkerError,
    call_worker,
    get_worker_heartbeat,
    spawn_headless_worker,
)

from audiosearch.agent import ipc_worker as ipc_worker_mod
from audiosearch.agent.ipc_worker import WhistleIpcServer, read_live_heartbeat
from audiosearch.agent.search_service import WhistleAgentService
from audiosearch.agent.setup_helper import (
    _build_portable_cmd_shim,
    _build_portable_ps1_shim,
    deploy_cli_and_skills,
)
from audiosearch.browser import __main__ as browser_main_mod
from audiosearch.browser import cuda_updater as cuda_updater_mod
from audiosearch.browser import reaper_shortcuts as reaper_shortcuts_mod
from audiosearch.browser import single_instance as single_instance_mod
from audiosearch.browser import update_dialog as update_dialog_mod
from audiosearch.browser import updater as updater_mod
from audiosearch.browser.cuda_updater import (
    CudaRuntimeInfo,
    CudaWheelSpec,
    download_and_stage_cuda_upgrade,
    find_staged_cuda_upgrade,
    inspect_cuda_runtime,
    launch_apply_cuda_script,
    write_apply_cuda_script,
)
from audiosearch.browser.main_window import create_app
from audiosearch.browser.reaper_dialog import ReaperSetupDialog
from audiosearch.browser.reaper_setup import (
    SCRIPT_FILENAME,
    SCRIPT_SUBDIR,
    STARTUP_MARKER_BEGIN,
    install_reaper_bridge,
    uninstall_reaper_bridge,
)
from audiosearch.browser.reaper_shortcuts import (
    build_reaper_import_plan,
    parse_reaper_ini_shortcuts,
)
from audiosearch.browser.reaper_shortcuts_dialog import ReaperShortcutsImportDialog
from audiosearch.browser.reaper_spot import (
    SPOT_PROTOCOL,
    ReaperSpotClient,
    SpotBridgeStatus,
    default_spot_channel_dir,
)
from audiosearch.browser.settings import BrowserSettings, load_settings
from audiosearch.browser.single_instance import SingleInstanceGuard
from audiosearch.browser.update_dialog import UpdateDialog, _CudaUpgradeSignals
from audiosearch.browser.updater import (
    APP_VERSION,
    RUNTIME_ABI,
    UpdateCheckResult,
    UpdateManifest,
    active_patch_info,
    apply_patch_zip,
    can_rollback,
    check_for_updates,
    download_and_stage_patch,
    effective_version,
    is_newer_version,
    is_running_from_patch,
    is_safe_release_url,
    is_valid_sha256,
    rollback_patch,
)
from audiosearch.integrations.reaper import channel as channel_mod
from audiosearch.library.store import LibraryStore

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_patch_zip(
    out_zip: Path,
    *,
    version: str = "0.2.0",
    min_abi: int = 1,
    marker: str = "v2",
) -> tuple[str, int]:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("audiosearch/__init__.py", f'__version__ = "{version}"\n')
        zf.writestr("audiosearch/marker.txt", marker)
        zf.writestr(
            "patch_manifest.json",
            json.dumps({"version": version, "min_runtime_abi": min_abi}),
        )
    raw = out_zip.read_bytes()
    return hashlib.sha256(raw).hexdigest().lower(), len(raw)


def _build_fake_wheel(out_path: Path, entries: dict[str, bytes]) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return hashlib.sha256(out_path.read_bytes()).hexdigest().lower()


def _load_script_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _wait_until(predicate, timeout_sec: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.015)
    return bool(predicate())


# ---------------------------------------------------------------------------
# 1. Updater: Semver pre-release, min_runtime_abi, URL/SHA security, atomic swap
# ---------------------------------------------------------------------------


def test_updater_semver_prerelease_abi_and_url_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_app([])

    # Semver pre-release ordering (OPS-6)
    assert is_newer_version("0.4.2", "0.4.2-rc1") is True
    assert is_newer_version("0.4.2-rc1", "0.4.2-beta.1") is True
    assert is_newer_version("0.4.2-beta.1", "0.4.2") is False
    assert is_newer_version("0.4.2-beta.10", "0.4.2-beta.2") is True
    assert is_newer_version("0.4.2-rc10", "0.4.2-rc2") is True
    assert is_newer_version("0.4.2", "0.4.2+build.99") is False
    # SemVer 2.0.0 §11.4.3: numeric < non-numeric, and non-ASCII digits never crash
    assert is_newer_version("1.0.0-1a", "1.0.0-2") is True
    assert is_newer_version("1.0.0-2", "1.0.0-1a") is False
    assert is_newer_version("1.0.0-alpha.1a", "1.0.0-alpha.2") is True
    assert isinstance(is_newer_version("1.0.\u00b2", "1.0.0-1"), bool)

    # Incompatible min_runtime_abi in app_patch ignored by active_patch_info/effective_version
    app_root = tmp_path / "WhistleAbi"
    bad_patch = app_root / "app_patch"
    (bad_patch / "audiosearch").mkdir(parents=True)
    (bad_patch / "audiosearch" / "__init__.py").write_text("# bad\n", encoding="utf-8")
    (bad_patch / "patch_manifest.json").write_text(
        json.dumps({"version": "9.9.9", "min_runtime_abi": 99}),
        encoding="utf-8",
    )
    assert active_patch_info(app_root) is None
    assert effective_version(app_root) == APP_VERSION

    # apply_patch_zip & download_and_stage_patch reject min_runtime_abi > RUNTIME_ABI (R2-OPS-9)
    z_hi = tmp_path / "hi.zip"
    sha_hi, sz_hi = _build_patch_zip(z_hi, version="9.9.9", min_abi=99)
    m_hi = UpdateManifest("9.9.9", 99, z_hi.as_uri(), sha_hi, sz_hi, "", "", "")
    with pytest.raises(ValueError, match="ABI"):
        apply_patch_zip(z_hi, m_hi, app_root=app_root)
    with pytest.raises(ValueError, match="ABI"):
        download_and_stage_patch(m_hi, app_root=app_root)

    # URL scheme & redirect & SHA-256 validation (OPS-16)
    assert is_valid_sha256("a" * 64) is True
    assert is_valid_sha256("not-a-sha") is False
    assert is_safe_release_url("https://github.com/Echo722/Whistle/releases") is True
    assert is_safe_release_url("javascript:alert(1)") is False
    assert is_safe_release_url("file:///C:/Windows/System32/calc.exe") is False

    res_http = check_for_updates(manifest_url="http://example.com/latest.json")
    assert res_http.status == "error"
    assert "HTTPS" in res_http.message

    # Redirect handler refuses downgrade to http:// or file://
    redir = updater_mod._HttpsOnlyRedirectHandler()
    dummy_req = urllib.request.Request("https://example.com/latest.json")
    with pytest.raises(ValueError, match="HTTPS"):
        redir.redirect_request(dummy_req, None, 302, "Found", {}, "http://evil.example/p.zip")
    with pytest.raises(ValueError, match="HTTPS"):
        redir.redirect_request(dummy_req, None, 302, "Found", {}, "file:///C:/secret.zip")

    # Manifest with bad SHA or HTTP patch_url rejected in check_for_updates
    manifest_file = tmp_path / "latest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "version": "9.0.0",
                "min_runtime_abi": 1,
                "patch_url": "http://insecure.example/p.zip",
                "patch_sha256": "b" * 64,
                "release_url": "file:///C:/Windows/calc.exe",
            }
        ),
        encoding="utf-8",
    )
    res_bad_url = check_for_updates(manifest_url=manifest_file.as_uri(), current_version="0.1.0")
    assert res_bad_url.status == "error"
    assert res_bad_url.manifest is not None
    assert res_bad_url.manifest.release_url == ""

    manifest_file.write_text(
        json.dumps(
            {
                "version": "9.0.0",
                "min_runtime_abi": 1,
                "patch_url": "https://github.com/Echo722/Whistle/releases/download/v9.0.0/p.zip",
                "patch_sha256": "short-invalid",
            }
        ),
        encoding="utf-8",
    )
    res_bad_sha = check_for_updates(manifest_url=manifest_file.as_uri(), current_version="0.1.0")
    assert res_bad_sha.status == "error"
    assert "SHA-256" in res_bad_sha.message

    # UpdateDialog._on_open_release refuses non-http(s) URLs
    opened_urls: list[str] = []
    monkeypatch.setattr(
        QDesktopServices,
        "openUrl",
        staticmethod(lambda qurl: opened_urls.append(qurl.toString()) or True),
    )
    evil_res = UpdateCheckResult(
        status="full_update_required",
        current_version="0.1.0",
        current_runtime_abi=1,
        manifest=UpdateManifest("0.9.0", 99, "", "", 0, "file:///C:/Windows/calc.exe", "", ""),
        message="need full",
    )
    stub_cuda = CudaRuntimeInfo(
        is_frozen=False,
        internal_dir=None,
        can_upgrade_in_place=False,
        torch_dist_version="",
        supports_sm120=False,
        cuda_available=False,
        cuda_usable=False,
        gpu_name="",
        gpu_capability="",
        probe_reason="",
        upgrade_recommended=False,
        upgrade_available=False,
    )
    dlg = UpdateDialog(initial_result=evil_res, initial_cuda_info=stub_cuda)
    try:
        assert dlg.open_release_btn.isVisible() is False
        dlg._on_open_release()
        assert opened_urls == []
    finally:
        dlg.close()
        dlg.deleteLater()
        QCoreApplication.processEvents()

    # WHISTLE_PATCH_DIR honored consistently across updater helpers (OPS-19)
    custom_root = tmp_path / "CustomEnvRoot"
    custom_patch = custom_root / "app_patch"
    z_ok = tmp_path / "ok.zip"
    sha_ok, sz_ok = _build_patch_zip(z_ok, version="0.5.0", min_abi=1)
    monkeypatch.setenv("WHISTLE_PATCH_DIR", str(custom_patch))
    apply_patch_zip(
        z_ok,
        UpdateManifest("0.5.0", 1, z_ok.as_uri(), sha_ok, sz_ok, "", "", ""),
        app_root=None,
    )
    assert can_rollback(None) is True
    assert is_running_from_patch() is True
    assert effective_version(None) == "0.5.0"
    assert rollback_patch(None) is True
    assert can_rollback(None) is False
    assert is_running_from_patch() is False


def test_apply_patch_zip_preserves_prev_on_failure_and_rollback_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_app([])
    app_root = tmp_path / "WhistleSwap"

    z1 = tmp_path / "v1.zip"
    sha1, sz1 = _build_patch_zip(z1, version="0.2.0", min_abi=1, marker="v1")
    apply_patch_zip(z1, UpdateManifest("0.2.0", 1, "", sha1, sz1, "", "", ""), app_root=app_root)

    z2 = tmp_path / "v2.zip"
    sha2, sz2 = _build_patch_zip(z2, version="0.2.1", min_abi=1, marker="v2")
    apply_patch_zip(z2, UpdateManifest("0.2.1", 1, "", sha2, sz2, "", "", ""), app_root=app_root)
    assert (app_root / "app_patch" / "audiosearch" / "marker.txt").read_text() == "v2"
    assert (app_root / "app_patch.prev" / "audiosearch" / "marker.txt").read_text() == "v1"

    # Simulate failure when renaming app_patch -> app_patch.prev during v0.2.2 install (R2-OPS-9)
    z3 = tmp_path / "v3.zip"
    sha3, sz3 = _build_patch_zip(z3, version="0.2.2", min_abi=1, marker="v3")
    orig_rename = updater_mod._rename_dir_with_retry

    def _fail_on_patch_move(src: Path, dst: Path, **kw) -> None:
        if src.name == "app_patch" and dst.name == "app_patch.prev":
            raise PermissionError("simulated AV lock on app_patch")
        orig_rename(src, dst, **kw)

    monkeypatch.setattr(updater_mod, "_rename_dir_with_retry", _fail_on_patch_move)
    with pytest.raises(PermissionError, match="simulated AV lock"):
        apply_patch_zip(
            z3, UpdateManifest("0.2.2", 1, "", sha3, sz3, "", "", ""), app_root=app_root
        )

    # Both app_patch (v2) and app_patch.prev (v1) survived intact, and app_patch.next is cleaned up!
    assert (app_root / "app_patch" / "audiosearch" / "marker.txt").read_text() == "v2"
    assert (app_root / "app_patch.prev" / "audiosearch" / "marker.txt").read_text() == "v1"
    assert not (app_root / "app_patch.next").exists()

    # Rollback when patch_dir is locked raises PermissionError without destroying app_patch.prev
    monkeypatch.setattr(
        updater_mod,
        "_rename_dir_with_retry",
        lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("locked")),
    )
    monkeypatch.setattr(
        updater_mod,
        "_rmtree_with_retry",
        lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("locked")),
    )
    with pytest.raises(PermissionError, match="正被占用"):
        rollback_patch(app_root)
    assert (app_root / "app_patch.prev" / "audiosearch" / "marker.txt").read_text() == "v1"

    # UpdateDialog._on_rollback catches exception cleanly without crashing (OPS-13)
    up_to_date = UpdateCheckResult("up_to_date", "0.2.1", RUNTIME_ABI, message="ok")
    stub_cuda = CudaRuntimeInfo(
        is_frozen=False,
        internal_dir=None,
        can_upgrade_in_place=False,
        torch_dist_version="",
        supports_sm120=False,
        cuda_available=False,
        cuda_usable=False,
        gpu_name="",
        gpu_capability="",
        probe_reason="",
        upgrade_recommended=False,
        upgrade_available=False,
    )
    dlg = UpdateDialog(app_root=app_root, initial_result=up_to_date, initial_cuda_info=stub_cuda)
    try:
        dlg._on_rollback()
        assert "回退失败" in dlg.status_label.text()
    finally:
        dlg.close()
        dlg.deleteLater()
        QCoreApplication.processEvents()


# ---------------------------------------------------------------------------
# 2. CUDA Upgrader & UpdateDialog: 64-bit progress, PYZ lock, functorch, batch
# ---------------------------------------------------------------------------


def test_cuda_signal_288gb_no_overflow_ready_recovery_and_restart_state(
    tmp_path: Path,
) -> None:
    app = create_app([])
    app_root = tmp_path / "WhistleCudaDlg"
    stage_dir = app_root / "_cuda_upgrade_stage"
    payload_dir = stage_dir / "payload"
    (payload_dir / "torch").mkdir(parents=True)
    script_path = write_apply_cuda_script(app_root, payload_dir, target_pid=0)
    (stage_dir / "ready.json").write_text(
        json.dumps(
            {
                "target_version": cuda_updater_mod.CUDA_UPGRADE_TARGET_VERSION,
                "payload_dir": str(payload_dir),
                "script_path": str(script_path),
            }
        ),
        encoding="utf-8",
    )

    info = CudaRuntimeInfo(
        is_frozen=True,
        internal_dir=app_root / "_internal",
        can_upgrade_in_place=True,
        torch_dist_version="2.9.1+cu126",
        supports_sm120=False,
        cuda_available=True,
        cuda_usable=False,
        gpu_name="RTX 5080",
        gpu_capability="sm_120",
        probe_reason="no kernel",
        upgrade_recommended=True,
        upgrade_available=True,
    )
    up_to_date = UpdateCheckResult("up_to_date", "0.4.1", RUNTIME_ABI, message="最新")
    dlg = UpdateDialog(app_root=app_root, initial_result=up_to_date, initial_cuda_info=info)
    try:
        # R2-OPS-7: Reopening dialog detects staged ready.json + payload/torch automatically
        assert find_staged_cuda_upgrade(app_root) is not None
        assert dlg.cuda_action_btn.text() == "立即重启并完成升级"
        assert dlg.cuda_action_btn.isEnabled() is True

        # R2-OPS-2: Emitting > INT32_MAX (2.88 GB) across Signal(object, object, str) never fails
        received: list[tuple[int, int, str]] = []
        sig = _CudaUpgradeSignals()
        sig.progress.connect(lambda d, t, s: received.append((int(d), int(t), str(s))))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sig.progress.emit(2_200_000_000, 2_876_650_000, "正在下载 torch")
            dlg._cuda_dl_signals.progress.emit(2_200_000_000, 2_876_650_000, "正在下载 torch")
            app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
        assert not [w for w in caught if "Overflow" in str(w.message)]
        assert received == [(2_200_000_000, 2_876_650_000, "正在下载 torch")]
        assert dlg.progress_bar.value() == int((2_200_000_000 * 100) / 2_876_650_000)
        assert "2.05 / 2.68 GB" in dlg.cuda_status_label.text()

        # R2-OPS-7(c): After rollback (_staged_restart=True) + CUDA failure, restart button stays on
        dlg._staged_restart = True
        dlg.action_btn.setText("立即重启生效")
        dlg.action_btn.setEnabled(False)
        dlg._on_cuda_failed("网络中断")
        assert dlg.action_btn.isEnabled() is True

        # OPS-13: Global download slot mutex prevents concurrent patch + CUDA downloads
        assert update_dialog_mod._try_acquire_update_slot("cuda") is True
        try:
            assert update_dialog_mod._try_acquire_update_slot("patch") is False
        finally:
            update_dialog_mod._release_update_slot("cuda")
    finally:
        dlg.close()
        dlg.deleteLater()
        QCoreApplication.processEvents()


def test_cuda_pyz_lock_extra_dirs_416_resume_and_special_char_cmd_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # R2-OPS-1: PYZ-loaded torch with mismatched base version disables in-place upgrade
    pyz_loader_cls = type("PyiFrozenImporter", (), {})
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        get_arch_list=lambda: ["sm_86"],
        get_device_name=lambda _i=0: "RTX 5070",
        get_device_capability=lambda _i=0: (12, 0),
    )
    old_pyz_torch = SimpleNamespace(
        __version__="2.7.0+cu126",
        __loader__=pyz_loader_cls(),
        cuda=fake_cuda,
        float32="f32",
        ones=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("no kernel")),
    )
    app_pyz = tmp_path / "PyzApp"
    (app_pyz / "_internal" / "torch").mkdir(parents=True)
    info_pyz = inspect_cuda_runtime(
        app_root=app_pyz, frozen_override=True, torch_mod=old_pyz_torch
    )
    assert info_pyz.pyz_locked is True
    assert info_pyz.can_upgrade_in_place is False
    assert info_pyz.upgrade_available is False
    assert "完整安装包" in info_pyz.in_place_block_reason
    with pytest.raises(RuntimeError, match="PYZ"):
        download_and_stage_cuda_upgrade(
            app_root=app_pyz,
            base_url="https://download.pytorch.org/whl/cu128",
            min_free_bytes=1,
            torch_mod=old_pyz_torch,
        )

    # Matching 2.9.1 base version under PYZ is still allowed
    same_pyz_torch = SimpleNamespace(
        __version__="2.9.1+cu126",
        __loader__=pyz_loader_cls(),
        cuda=fake_cuda,
        float32="f32",
        ones=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("no kernel")),
    )
    info_same = inspect_cuda_runtime(
        app_root=app_pyz, frozen_override=True, torch_mod=same_pyz_torch
    )
    assert info_same.pyz_locked is True
    assert info_same.can_upgrade_in_place is True

    # OPS-16: _open_wheel_response strictly rejects http:// and file:// by default
    with pytest.raises(ValueError, match="HTTPS"):
        cuda_updater_mod._open_wheel_response(
            "http://evil.example/torch.whl", offset=0, timeout=2.0
        )
    with pytest.raises(ValueError, match="HTTPS"):
        cuda_updater_mod._open_wheel_response("file:///C:/torch.whl", offset=0, timeout=2.0)

    # OPS-3 + OPS-7 + R2-OPS-5 + OPS-2: Path with BOTH '&' AND '!' AND functorch/torchgen
    app_root = tmp_path / "Audio & SFX! Pack" / "Whistle"
    internal = app_root / "_internal"
    (internal / "torch" / "lib").mkdir(parents=True)
    (internal / "torch" / "lib" / "c10.dll").write_bytes(b"OLD_TORCH")
    (internal / "functorch").mkdir(parents=True)
    (internal / "functorch" / "_C.pyd").write_bytes(b"OLD_FT")
    (internal / "torchgen").mkdir(parents=True)
    (internal / "torchgen" / "gen.py").write_bytes(b"OLD_TG")
    (internal / "torch-2.9.1+cu126.dist-info").mkdir(parents=True)
    (internal / "torch-2.9.1+cu126.dist-info" / "METADATA").write_text("old", encoding="utf-8")

    wheel_repo = tmp_path / "wheels"
    torch_whl = wheel_repo / "torch-2.9.1+cu128-cp312-cp312-win_amd64.whl"
    tv_whl = wheel_repo / "torchvision-0.24.1+cu128-cp312-cp312-win_amd64.whl"
    sha_torch = _build_fake_wheel(
        torch_whl,
        {
            "torch/__init__.py": b"# cu128\n",
            "torch/lib/c10.dll": b"NEW_TORCH",
            "functorch/_C.pyd": b"NEW_FT",
            "torchgen/gen.py": b"NEW_TG",
            "torch-2.9.1+cu128.dist-info/METADATA": b"Version: 2.9.1+cu128\n",
        },
    )
    sha_tv = _build_fake_wheel(
        tv_whl,
        {
            "torchvision/__init__.py": b"# tv\n",
            "torchvision-0.24.1+cu128.dist-info/METADATA": b"Version: 0.24.1+cu128\n",
        },
    )
    specs = (
        CudaWheelSpec(
            "torch",
            torch_whl.name,
            torch_whl.name,
            sha_torch,
            2048,
            "torch",
            "torch-",
            extra_package_dirs=("functorch", "torchgen"),
        ),
        CudaWheelSpec(
            "torchvision",
            tv_whl.name,
            tv_whl.name,
            sha_tv,
            1024,
            "torchvision",
            "torchvision-",
        ),
    )

    # OPS-18: HTTP 416 adopts already-complete .part without re-downloading!
    cache_dir = app_root / cuda_updater_mod.CUDA_CACHE_DIR_NAME
    cache_dir.mkdir(parents=True, exist_ok=True)
    part_file = cache_dir / (torch_whl.name + ".part")
    shutil.copyfile(torch_whl, part_file)
    open_calls: list[int] = []

    def _raise_416_once(url: str, *, offset: int, timeout: float, allow_file: bool = False):
        open_calls.append(offset)
        raise urllib.error.HTTPError(url, 416, "Range Not Satisfiable", {}, None)

    monkeypatch.setattr(cuda_updater_mod, "_open_wheel_response", _raise_416_once)
    adopted = cuda_updater_mod._download_wheel_with_resume(
        "https://download.pytorch.org/whl/cu128",
        specs[0],
        cache_dir / torch_whl.name,
        bytes_before=0,
        total_bytes=2048,
    )
    assert adopted.is_file()
    assert open_calls == [torch_whl.stat().st_size]  # Did NOT retry at offset=0!
    monkeypatch.undo()

    # R2-OPS-7(b): Free space check deducts already-cached wheels
    cached_size = (cache_dir / torch_whl.name).stat().st_size
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(10_000_000, 9_000_000, 1000),
    )
    staged = download_and_stage_cuda_upgrade(
        app_root=app_root,
        base_url=wheel_repo.as_uri(),
        specs=specs,
        min_free_bytes=cached_size + 500,  # Needs only 500 bytes more after cache deduction
        target_pid=0,
    )
    monkeypatch.undo()

    script_text = staged.apply_script_path.read_text(encoding="utf-8")
    assert "enabledelayedexpansion" not in script_text.lower()
    assert target_pid_has_timeout(app_root, staged.payload_dir)
    assert "functorch" in script_text
    assert "torchgen" in script_text

    # Re-write with target_pid=0 before executing live swap (target_pid_has_timeout overwrote it)
    staged_script = write_apply_cuda_script(
        app_root, staged.payload_dir, target_pid=0, specs=specs
    )
    ready_file = staged.stage_dir / "ready.json"
    launch_apply_cuda_script(staged_script)
    assert _wait_until(
        lambda: not ready_file.exists() and (internal / "torchvision" / "__init__.py").is_file(),
        timeout_sec=15.0,
    )
    assert (internal / "torch" / "lib" / "c10.dll").read_bytes() == b"NEW_TORCH"
    assert (internal / "functorch" / "_C.pyd").read_bytes() == b"NEW_FT"
    assert (internal / "torchgen" / "gen.py").read_bytes() == b"NEW_TG"
    assert (internal / "torchvision" / "__init__.py").is_file()
    assert not ready_file.exists()

    # OPS-2: Rollback removes newly moved-in torchvision (not previously present) & restores torch
    rb_root = tmp_path / "Rollback & Test!" / "Whistle"
    rb_int = rb_root / "_internal"
    (rb_int / "torch").mkdir(parents=True)
    (rb_int / "torch" / "orig.txt").write_text("OLD", encoding="utf-8")
    rb_payload = rb_root / "_cuda_upgrade_stage" / "payload"
    (rb_payload / "torch").mkdir(parents=True)
    (rb_payload / "torch" / "new.txt").write_text("NEW", encoding="utf-8")
    (rb_payload / "torchvision").mkdir(parents=True)
    (rb_payload / "torchvision" / "new_tv.txt").write_text("NEW_TV", encoding="utf-8")
    # Create a broken dist-info collision: pre-create a non-empty colliding dir inside _internal
    # after backup (with a prefix not backed up) so move_in of dist-info fails!
    (rb_payload / "extra-1.0.dist-info").mkdir(parents=True)
    (rb_int / "extra-1.0.dist-info").mkdir(parents=True)
    (rb_int / "extra-1.0.dist-info" / "blocker.txt").write_text("block", encoding="utf-8")

    rb_script = write_apply_cuda_script(rb_root, rb_payload, target_pid=0)
    proc_rb = subprocess.run(
        f'cmd.exe /c ""{rb_script}""',
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc_rb.returncode == 1
    assert (rb_int / "torch" / "orig.txt").read_text(encoding="utf-8") == "OLD"
    assert not (rb_int / "torchvision").exists()  # Newly moved-in torchvision rolled back!
    assert not (rb_int / "_cuda_backup").exists()

    # OPS-2(b): When :restore_backup fails (target path blocked by a file), %BACKUP% is preserved!
    rb2_root = tmp_path / "RollbackKeepBackup" / "Whistle"
    rb2_int = rb2_root / "_internal"
    (rb2_int / "torch").mkdir(parents=True)
    (rb2_int / "torch" / "orig.txt").write_text("KEEP_OLD", encoding="utf-8")
    rb2_payload = rb2_root / "_cuda_upgrade_stage" / "payload"
    (rb2_payload / "torch").mkdir(parents=True)
    locked_new = rb2_payload / "torch" / "new.txt"
    locked_new.write_text("NEW", encoding="utf-8")
    # Lock payload/torch/new.txt so moving payload/torch in fails after backup, and place a
    # locked blocker in _internal/torch? Even simpler: keep a handle open on payload/torch/new.txt
    # AND create a colliding non-removable blocker file at _internal/torch after backup by
    # testing backup preservation when _internal/functorch backup fails while torch is locked:
    # Here we test directly: hold open handle on rb2_int/functorch/lock.bin -> torch backs up to
    # _cuda_backup/torch, functorch backup fails -> rollback tries to restore torch while we
    # verify normal restore; then verify restore failure preserves _cuda_backup via file blocker.
    rb2_script = write_apply_cuda_script(rb2_root, rb2_payload, target_pid=0)
    # Pre-seed _cuda_backup/torch and a file (not dir) at _internal/torch so rmdir fails & move
    # cannot overwrite it -> RB_ERR=1 -> _cuda_backup MUST be preserved!
    shutil.rmtree(rb2_int / "torch")
    (rb2_int / "torch").write_text("blocker_file", encoding="utf-8")
    (rb2_int / "_cuda_backup" / "torch").mkdir(parents=True)
    (rb2_int / "_cuda_backup" / "torch" / "orig.txt").write_text("KEEP_OLD", encoding="utf-8")
    # Invoke :rollback block via a wrapper that jumps straight to :rollback
    rb2_lines = rb2_script.read_text(encoding="utf-8").splitlines()
    rb2_probe = rb2_root / "_cuda_upgrade_stage" / "probe_rb.cmd"
    inserted = []
    for line in rb2_lines:
        inserted.append(line)
        if line.startswith('set "EXE='):
            inserted.append("goto :rollback")
    rb2_probe.write_bytes(("\r\n".join(inserted) + "\r\n").encode("utf-8"))
    proc_rb2 = subprocess.run(
        f'cmd.exe /c ""{rb2_probe}""',
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc_rb2.returncode == 1
    backup_orig = rb2_int / "_cuda_backup" / "torch" / "orig.txt"
    assert backup_orig.read_text(encoding="utf-8") == "KEEP_OLD"


def target_pid_has_timeout(app_root: Path, payload_dir: Path) -> bool:
    script = write_apply_cuda_script(app_root, payload_dir, target_pid=999999)
    txt = script.read_text(encoding="utf-8")
    return "goto :fail_timeout" in txt and "exit /b 2" in txt


# ---------------------------------------------------------------------------
# 3. Smoke test, spec, build scripts, and CI workflow
# ---------------------------------------------------------------------------


def test_smoke_test_torch_ok_and_packaging_scripts_and_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # R2-OPS-3: run_smoke_test separates torch_ok bool from error string
    real_import = importlib.import_module

    def _fail_torch(name: str, *args, **kwargs):
        if name == "torch":
            raise OSError("[WinError 126] missing c10.dll")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(browser_main_mod.importlib, "import_module", _fail_torch)
    code, report = browser_main_mod.run_smoke_test(tmp_path / "smoke.sqlite3")
    assert code == 0
    assert report["core"]["whistle_cli"] is True
    assert report["ai"]["torch_ok"] is False
    assert report["ai"]["torch_version"] == ""
    assert "WinError 126" in report["ai"]["torch_error"]
    assert "torchvision" in report["ai"]
    monkeypatch.undo()

    # R2-OPS-1 & OPS-17: audiosearch.spec sets module_collection_mode="py" & collects torchvision
    spec_text = (REPO_ROOT / "packaging" / "audiosearch.spec").read_text(encoding="utf-8")
    ast.parse(spec_text)
    assert '"torch": "py"' in spec_text
    assert '"torchvision": "py"' in spec_text
    assert '"functorch": "py"' in spec_text
    assert '"torchgen": "py"' in spec_text
    assert '"torchvision"' in spec_text

    # OPS-5 & OPS-19: build_patch.py validates version and reads custom repo_root metadata
    bp_mod = _load_script_module(REPO_ROOT / "packaging" / "build_patch.py", "bp_phase5_test")
    custom_repo = tmp_path / "CustomRepo"
    (custom_repo / "src" / "audiosearch" / "browser").mkdir(parents=True)
    (custom_repo / "src" / "audiosearch" / "__init__.py").write_text("", encoding="utf-8")
    (custom_repo / "src" / "audiosearch" / "browser" / "updater.py").write_text(
        'APP_VERSION = "7.8.9"\nRUNTIME_ABI = 5\n',
        encoding="utf-8",
    )
    assert bp_mod._read_default_metadata(custom_repo) == ("7.8.9", 5)
    for bad_ver in ("../evil", "0.1/bad", r"0.1\bad", "0.1'bad"):
        with pytest.raises(ValueError):
            bp_mod.build_patch(version=bad_ver, repo_root=custom_repo, out_dir=tmp_path / "out")

    # OPS-4: build_patch.ps1 packs whistle_cli including SKILL.md and rejects traversal version
    ps_script = REPO_ROOT / "packaging" / "build_patch.ps1"
    bad_ps = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ps_script),
            "-Version",
            "../evil",
            "-OutDir",
            str(tmp_path / "ps_bad"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert bad_ps.returncode != 0

    ps_out = tmp_path / "ps_good"
    ok_ps = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ps_script),
            "-Version",
            "0.4.2-rc1",
            "-Notes",
            "Phase5B patch",
            "-OutDir",
            str(ps_out),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ok_ps.returncode == 0, ok_ps.stdout + "\n" + ok_ps.stderr
    ps_zip = ps_out / "whistle-patch-v0.4.2-rc1.zip"
    assert ps_zip.is_file()
    with zipfile.ZipFile(ps_zip, "r") as zf:
        names = set(zf.namelist())
    assert "whistle_cli/__init__.py" in names
    assert "whistle_cli/skill_data/SKILL.md" in names
    assert "audiosearch/__init__.py" in names

    # OPS-17 & R2-OPS-3 & R2-OPS-6: build_windows.ps1 checks
    bw_text = (REPO_ROOT / "packaging" / "build_windows.ps1").read_text(encoding="utf-8")
    assert "*AudioSearchTool\\.venv*" not in bw_text
    assert "$TargetVenv" in bw_text
    assert "-Encoding UTF8" in bw_text
    assert "$report.ai.torch_ok -ne $true" in bw_text
    assert "$report.ai.torchvision -ne $true" in bw_text
    assert "$report.core.whistle_cli -eq $true" in bw_text
    assert "robocopy $BundleDir $SameVolStage /E" in bw_text

    # OPS-5: release-patch.yml security hardening
    yml_text = (REPO_ROOT / ".github" / "workflows" / "release-patch.yml").read_text(
        encoding="utf-8"
    )
    assert "secrets.token_hex" in yml_text
    assert "sys.argv[1]" in yml_text
    assert "open('${LATEST_FILE}'" not in yml_text
    assert "--prerelease" in yml_text
    assert 'git checkout --detach "refs/tags/${RELEASE_TAG}"' in yml_text


# ---------------------------------------------------------------------------
# 4. Launcher, SingleInstance, __main__.py, and Settings resilience
# ---------------------------------------------------------------------------


def test_launcher_env_hygiene_sentinel_pid_systemexit_and_secondary_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher_mod = _load_script_module(
        REPO_ROOT / "packaging" / "launcher.py", "launcher_phase5_test"
    )
    cli_mod = _load_script_module(
        REPO_ROOT / "packaging" / "cli_launcher.py", "cli_launcher_phase5_test"
    )

    # R2-OPS-4: Stale WHISTLE_PATCH_DIR is popped when no valid patch exists
    empty_root = tmp_path / "NoPatch"
    empty_root.mkdir()
    monkeypatch.setenv("WHISTLE_PATCH_DIR", str(tmp_path / "stale_patch"))
    assert launcher_mod._prepare_patch_sys_path(empty_root) is None
    assert "WHISTLE_PATCH_DIR" not in os.environ

    monkeypatch.setenv("WHISTLE_PATCH_DIR", str(tmp_path / "stale_patch"))
    assert cli_mod._activate_patch_read_only(empty_root) is None
    assert "WHISTLE_PATCH_DIR" not in os.environ

    # R2-OPS-4: WHISTLE_LAUNCH_MONO is overwritten on launch, not inherited via setdefault
    monkeypatch.setenv("WHISTLE_LAUNCH_MONO", "1.2345")
    fake_main = type(sys)("audiosearch.browser.__main__")
    fake_main.main = lambda _argv: 0  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audiosearch.browser.__main__", fake_main)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    assert launcher_mod._run_with_patch_fallback(["--smoke-test"]) == 0
    assert os.environ["WHISTLE_LAUNCH_MONO"] != "1.2345"

    # Prepare two stacked patches (v0.2.0 in prev, v0.2.1 in patch)
    app_root = tmp_path / "StackedApp"
    z1 = tmp_path / "s1.zip"
    sha1, sz1 = _build_patch_zip(z1, version="0.2.0", min_abi=RUNTIME_ABI, marker="v1")
    apply_patch_zip(
        z1, UpdateManifest("0.2.0", RUNTIME_ABI, "", sha1, sz1, "", "", ""), app_root=app_root
    )
    z2 = tmp_path / "s2.zip"
    sha2, sz2 = _build_patch_zip(z2, version="0.2.1", min_abi=RUNTIME_ABI, marker="v2")
    apply_patch_zip(
        z2, UpdateManifest("0.2.1", RUNTIME_ABI, "", sha2, sz2, "", "", ""), app_root=app_root
    )
    sentinel = app_root / "app_patch" / ".boot_attempt"
    pid_file = app_root / "app_patch" / ".boot_attempt.pid"

    # OPS-8: Live sibling PID owning .boot_attempt="1" skips false rollback
    sentinel.write_text("1", encoding="utf-8")
    pid_file.write_text("424242", encoding="utf-8")
    monkeypatch.setattr(launcher_mod, "_pid_is_alive", lambda pid: pid == 424242)
    monkeypatch.setattr(sys, "path", list(sys.path))
    act = launcher_mod._prepare_patch_sys_path(app_root)
    assert act == app_root / "app_patch"
    assert effective_version(app_root) == "0.2.1"

    # OPS-8: argparse SystemExit(2) restores .boot_attempt back to "0"
    sentinel.write_text("0", encoding="utf-8")
    pid_file.unlink(missing_ok=True)
    fake_exe = app_root / "Whistle.exe"
    fake_exe.write_bytes(b"")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))
    bad_arg_main = type(sys)("audiosearch.browser.__main__")
    bad_arg_main.main = lambda _argv: (_ for _ in ()).throw(SystemExit(2))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audiosearch.browser.__main__", bad_arg_main)
    with pytest.raises(SystemExit) as exc_info:
        launcher_mod._run_with_patch_fallback(["--unknown-flag"])
    assert exc_info.value.code == 2
    assert sentinel.read_text(encoding="utf-8") == "0"
    assert effective_version(app_root) == "0.2.1"

    # R2-OPS-4(c): Crash on v0.2.1 rolls back to v0.2.0 AND arms sentinel="1" so second crash
    # falls all the way back to built-in runtime (no infinite loop)
    monkeypatch.setattr(launcher_mod, "_pid_is_alive", lambda _pid: False)
    sentinel.write_text("1", encoding="utf-8")
    pid_file.write_text("999991", encoding="utf-8")
    act_prev = launcher_mod._prepare_patch_sys_path(app_root)
    assert act_prev == app_root / "app_patch"
    assert effective_version(app_root) == "0.2.0"
    assert (app_root / "app_patch" / ".boot_attempt").read_text(encoding="utf-8") == "1"

    act_builtin = launcher_mod._prepare_patch_sys_path(app_root)
    assert act_builtin is None
    assert "WHISTLE_PATCH_DIR" not in os.environ

    # OPS-9: Exception rollback clears BOTH audiosearch* and whistle_cli* from sys.modules
    dummy_wcli = type(sys)("whistle_cli._phase5_dummy")
    monkeypatch.setitem(sys.modules, "whistle_cli._phase5_dummy", dummy_wcli)
    z3 = tmp_path / "s3.zip"
    sha3, sz3 = _build_patch_zip(z3, version="0.2.2", min_abi=RUNTIME_ABI, marker="v3")
    apply_patch_zip(
        z3, UpdateManifest("0.2.2", RUNTIME_ABI, "", sha3, sz3, "", "", ""), app_root=app_root
    )
    real_main_mod = browser_main_mod
    crash_mod = type(sys)("audiosearch.browser.__main__")
    crash_mod.main = lambda _argv: (_ for _ in ()).throw(ImportError("broken patch"))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audiosearch.browser.__main__", crash_mod)

    class _CatchRollback(RuntimeError):
        pass

    def _fail_rollback(_d: Path) -> None:
        assert "whistle_cli._phase5_dummy" not in sys.modules
        raise _CatchRollback("verified")

    monkeypatch.setattr(launcher_mod, "_rollback_patch_dirs", _fail_rollback)
    saved_modules = {
        k: v
        for k, v in sys.modules.items()
        if k == "audiosearch"
        or k.startswith("audiosearch.")
        or k == "whistle_cli"
        or k.startswith("whistle_cli.")
    }
    try:
        with pytest.raises(_CatchRollback, match="verified"):
            launcher_mod._run_with_patch_fallback(["--db", str(tmp_path / "d.sqlite3")])
        assert "whistle_cli._phase5_dummy" not in sys.modules
        assert "audiosearch.browser.updater" not in sys.modules
    finally:
        for k in list(sys.modules):
            if k == "whistle_cli._phase5_dummy":
                sys.modules.pop(k, None)
        for k, v in saved_modules.items():
            if k != "whistle_cli._phase5_dummy":
                sys.modules[k] = v
        sys.modules["audiosearch.browser.__main__"] = real_main_mod


def test_single_instance_ctypes_signatures_idempotency_and_crash_log_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.name == "nt":
        from ctypes import wintypes

        k32 = single_instance_mod._win32_kernel32()
        u32 = single_instance_mod._win32_user32()
        assert k32.CreateMutexW.restype == wintypes.HANDLE
        assert k32.OpenEventW.restype == wintypes.HANDLE
        assert u32.SetForegroundWindow.argtypes == [wintypes.HWND]

        # OPS-10: CreateMutexW returning NULL with non-183 error degrades to True (not silent exit)
        fake_k32 = SimpleNamespace(
            CreateMutexW=lambda *_a: 0,
            CloseHandle=lambda *_a: True,
        )
        monkeypatch.setattr(single_instance_mod, "_win32_kernel32", lambda: fake_k32)
        monkeypatch.setattr(single_instance_mod.ctypes, "get_last_error", lambda: 5)
        g_acl = SingleInstanceGuard(tmp_path / "acl.sqlite3")
        assert g_acl.try_acquire() is True
        g_acl.release()
        g_acl.release()  # Idempotent!
        monkeypatch.undo()

    # OPS-9 & MW-1: If _install_crash_logging raises OSError, launch_browser still releases guard
    db_path = tmp_path / "crash_log_guard" / "library.sqlite3"
    db_path.parent.mkdir(parents=True)
    monkeypatch.setattr(
        browser_main_mod,
        "_install_crash_logging",
        lambda _p: (_ for _ in ()).throw(OSError("disk full")),
    )
    with pytest.raises(OSError, match="disk full"):
        browser_main_mod.launch_browser(db_path=db_path, single_instance=True)

    # Mutex MUST be released so a follow-up guard acquires cleanly!
    guard2 = SingleInstanceGuard(db_path)
    try:
        assert guard2.try_acquire() is True
    finally:
        guard2.release()


def test_settings_single_bad_or_nonfinite_field_preserves_other_preferences(
    tmp_path: Path,
) -> None:
    p = tmp_path / "browser-settings.json"
    # Raw JSON with Infinity / NaN / null / wrong types mixed with valid user settings
    p.write_text(
        '{\n'
        '  "output_device_name": "MyDAC Pro",\n'
        '  "ai_result_limit": 2000,\n'
        '  "autoplay": false,\n'
        '  "volume_db": NaN,\n'
        '  "window_width": Infinity,\n'
        '  "window_height": null,\n'
        '  "h_splitter_sizes": [200, Infinity, 300],\n'
        '  "column_widths": {"filename": 333, "bad_inf": Infinity, "bad_bool": true},\n'
        '  "collapsed_collections": [7, Infinity, true, "nope", 3],\n'
        '  "sort_asc": "invalid_str",\n'
        '  "reaper_resource_dir": "D:/PortableREAPER"\n'
        '}\n',
        encoding="utf-8",
    )
    defaults = BrowserSettings()
    loaded = load_settings(p)
    # Valid preferences preserved!
    assert loaded.output_device_name == "MyDAC Pro"
    assert loaded.ai_result_limit == 2000
    assert loaded.autoplay is False
    assert loaded.column_widths == {"filename": 333}
    assert loaded.collapsed_collections == [3, 7]
    assert loaded.reaper_resource_dir == "D:/PortableREAPER"
    # Only broken/non-finite fields fell back to defaults!
    assert loaded.volume_db == defaults.volume_db
    assert loaded.window_width == defaults.window_width
    assert loaded.window_height == defaults.window_height
    assert loaded.h_splitter_sizes == defaults.h_splitter_sizes
    assert loaded.sort_asc == defaults.sort_asc


# ---------------------------------------------------------------------------
# 5. REAPER setup, dialog, shortcuts, spot channel, and Lua parity
# ---------------------------------------------------------------------------


def test_reaper_setup_gbk_multiline_legacy_migration_and_dialog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_app([])
    reaper_dir = tmp_path / "REAPER_GBK"
    scripts_dir = reaper_dir / "Scripts"
    scripts_dir.mkdir(parents=True)
    startup = scripts_dir / "__startup.lua"

    # OPS-11(a)(b): GBK-encoded __startup.lua + multi-line custom reference
    gbk_line = 'dofile("D:\\音效\\other.lua")\n'
    multiline_custom = (
        'local my_bridge = "D:/Custom/audiosearch_spot_bridge.lua"\n'
        "if reaper.file_exists(my_bridge) then dofile(my_bridge) end\n"
    )
    startup.write_bytes((gbk_line + multiline_custom).encode("gbk"))

    install_reaper_bridge(reaper_dir, enable_startup=True)
    raw_after = startup.read_bytes()
    assert b"\xef\xbf\xbd" not in raw_after  # Zero U+FFFD corruption!
    decoded = raw_after.decode("gbk")
    assert 'dofile("D:\\音效\\other.lua")' in decoded
    assert 'local my_bridge = "D:/Custom/audiosearch_spot_bridge.lua"' in decoded
    assert "if reaper.file_exists(my_bridge) then dofile(my_bridge) end" in decoded
    assert STARTUP_MARKER_BEGIN in decoded

    uninstall_reaper_bridge(reaper_dir)
    decoded_un = startup.read_bytes().decode("gbk")
    assert 'dofile("D:\\音效\\other.lua")' in decoded_un
    assert 'local my_bridge = "D:/Custom/audiosearch_spot_bridge.lua"' in decoded_un
    assert STARTUP_MARKER_BEGIN not in decoded_un

    # OPS-11(c) & R2-OPS-11(c): Same-content legacy subdir script migrates and cleans legacy copy
    reaper_mig = tmp_path / "REAPER_MIGRATE"
    legacy_script = reaper_mig / "Scripts" / SCRIPT_SUBDIR / SCRIPT_FILENAME
    legacy_script.parent.mkdir(parents=True)
    bundled = REPO_ROOT / "reaper" / SCRIPT_FILENAME
    legacy_script.write_bytes(bundled.read_bytes())
    mig_startup = reaper_mig / "Scripts" / "__startup.lua"
    legacy_line = (
        'dofile(reaper.GetResourcePath() .. '
        '"/Scripts/AudioSearchTool/audiosearch_spot_bridge.lua")\n'
    )
    mig_startup.write_text(legacy_line, encoding="utf-8")
    st = install_reaper_bridge(reaper_mig, enable_startup=True)
    assert st.script_dest == reaper_mig / "Scripts" / SCRIPT_FILENAME
    assert st.script_dest.is_file()
    assert not legacy_script.exists()
    assert not legacy_script.parent.exists()
    assert STARTUP_MARKER_BEGIN in mig_startup.read_text(encoding="utf-8")

    # R2-OPS-11: ReaperSetupDialog uses QDesktopServices.openUrl and resets startup pref on edit
    opened: list[str] = []
    monkeypatch.setattr(
        QDesktopServices,
        "openUrl",
        staticmethod(lambda qurl: opened.append(qurl.toLocalFile()) or True),
    )
    fake_spot = SimpleNamespace(status=lambda: SpotBridgeStatus(connected=False))
    dlg = ReaperSetupDialog(fake_spot, reaper_dir=reaper_mig)
    try:
        dlg._on_open_dir()
        assert len(opened) == 1
        assert Path(opened[0]).resolve() == (reaper_mig / "Scripts").resolve()
        # Switch to a dir without startup registration -> checkbox updates via reset
        unreg_dir = tmp_path / "REAPER_UNREG"
        (unreg_dir / "Scripts").mkdir(parents=True)
        (unreg_dir / "Scripts" / SCRIPT_FILENAME).write_bytes(bundled.read_bytes())
        assert dlg.startup_checkbox.isChecked() is True
        dlg.reaper_dir_edit.setText(str(unreg_dir))
        assert dlg.startup_checkbox.isChecked() is False
    finally:
        dlg.close()
        dlg.deleteLater()
        QCoreApplication.processEvents()


def test_reaper_shortcuts_quoted_divider_path_gbk_oserror_and_safe_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_app([])
    lib = tmp_path / "音效库"
    foley = lib / "脚步声"
    foley.mkdir(parents=True)
    store = LibraryStore(tmp_path / "lib.sqlite3")
    try:
        store.add_root(lib)
        ini_path = tmp_path / "reaper.ini"
        # GBK-encoded reaper.ini with quoted divider, quoted path, quoted DB:, and UNC path
        lines = [
            "[reaper_explorer]",
            "Shortcut0=---",
            'ShortcutT0="--- Foley ---"',
            f'Shortcut1="{lib}"',
            "Shortcut2=00.ReaperFileList",
            'ShortcutT2="DB: my sfx"',
            r'Shortcut3="\\offline-server-nonexistent\share\sfx"',
        ]
        ini_path.write_bytes("\n".join(lines).encode("gbk"))

        total, groups, _special, dbs = parse_reaper_ini_shortcuts(ini_path)
        assert total == 4
        assert len(dbs) == 1
        assert len(groups) == 1
        assert groups[0][0] == "Foley"
        assert groups[0][2][0][1] == str(lib)

        exists_calls: list[str] = []
        monkeypatch.setattr(
            reaper_shortcuts_mod,
            "safe_path_exists",
            lambda p: exists_calls.append(str(p)) or False,
        )
        plan = build_reaper_import_plan(ini_path, store)
        assert plan.read_error == ""
        assert len(plan.groups) == 1
        assert plan.groups[0].name == "Foley"
        assert plan.groups[0].matched_items[0].match_status == "matched_root"
        assert any("offline-server-nonexistent" in c for c in exists_calls)

        # Unreadable reaper.ini does not crash build_reaper_import_plan or dialog (R2-OPS-8)
        monkeypatch.setattr(
            reaper_shortcuts_mod,
            "_read_ini_text",
            lambda _p: (_ for _ in ()).throw(PermissionError("locked")),
        )
        err_plan = build_reaper_import_plan(ini_path, store)
        assert "locked" in err_plan.read_error
        dlg = ReaperShortcutsImportDialog(store, ini_path=ini_path)
        try:
            assert "无法读取" in dlg.summary_label.text()
        finally:
            dlg.close()
    finally:
        store.close()


def test_reaper_spot_retry_ordering_channel_cleanup_and_lua_sha256_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exact SHA-256 parity between both Lua bridge copies + R2-OPS-10 guards
    lua_repo = REPO_ROOT / "reaper" / "audiosearch_spot_bridge.lua"
    lua_res = (
        REPO_ROOT / "src" / "audiosearch" / "browser" / "resources" / "audiosearch_spot_bridge.lua"
    )
    b1 = lua_repo.read_bytes()
    b2 = lua_res.read_bytes()
    assert hashlib.sha256(b1).hexdigest() == hashlib.sha256(b2).hexdigest()
    lua_txt = b1.decode("utf-8")
    assert "if not text then return nil end" in lua_txt
    assert "remove_backoff" in lua_txt
    assert "processed < 4" in lua_txt

    # OPS-12: status() tolerates brief missing/locked heartbeat window via short retry
    ch_dir = tmp_path / "spot_retry"
    ch_dir.mkdir()
    client = ReaperSpotClient(ch_dir, heartbeat_ttl=3.0)
    hb_bytes = channel_mod.encode_message(
        {
            "protocol": SPOT_PROTOCOL,
            "epoch": time.time(),
            "project": "Demo.rpp",
            "track_name": "SFX",
            "cursor": 1.0,
        }
    )

    def _delayed_write() -> None:
        time.sleep(0.015)
        channel_mod.atomic_write(client.heartbeat_path, hb_bytes)

    th = threading.Thread(target=_delayed_write, daemon=True)
    th.start()
    st = client.status(retries=5, retry_pause_sec=0.015)
    th.join(timeout=1.0)
    assert st.connected is True
    assert st.project_name == "Demo.rpp"

    # OPS-12: fallback without LOCALAPPDATA matches REAPER resource dir
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    fb_dir = default_spot_channel_dir()
    assert fb_dir.parts[-2:] == ("AudioSearchTool", "reaper-spot")
    monkeypatch.undo()

    # OPS-18: channel.atomic_write cleans up .tmp on os.replace failure
    target = tmp_path / "atomic_target.txt"
    monkeypatch.setattr(
        channel_mod.os, "replace", lambda *_a: (_ for _ in ()).throw(PermissionError("deny"))
    )
    with pytest.raises(PermissionError):
        channel_mod.atomic_write(target, b"hello")
    assert list(tmp_path.glob("atomic_target.txt.*.tmp")) == []


# ---------------------------------------------------------------------------
# 6. IPC heartbeat/busy/yield, stdlib IPC client, and portable shim
# ---------------------------------------------------------------------------


def test_ipc_background_heartbeat_busy_and_desktop_yield_safety(tmp_path: Path) -> None:
    data_dir = tmp_path / "ipc_data"
    db_path = data_dir / "library.sqlite3"
    LibraryStore(db_path).close()

    # AGT-4: Background heartbeat keeps refreshing with busy=True during long blocking _dispatch
    started = threading.Event()
    release = threading.Event()

    svc_h = WhistleAgentService(db_path, owner="headless")
    srv_h = WhistleIpcServer(
        svc_h,
        heartbeat_interval_sec=0.06,
        sweep_interval_sec=1.0,
    )
    orig_dispatch = srv_h._dispatch

    def _slow_dispatch(action: str, params: dict):
        if action == "slow_test":
            started.set()
            release.wait(timeout=3.0)
            return {"slept": True}
        return orig_dispatch(action, params)

    srv_h._dispatch = _slow_dispatch  # type: ignore[method-assign]

    # Seed an old stale .res.json to verify AGT-28 periodic sweep
    srv_h.ipc_dir.mkdir(parents=True, exist_ok=True)
    stale_res = srv_h.ipc_dir / "stale_old.res.json"
    stale_res.write_text("{}", encoding="utf-8")
    old_t = time.time() - 600.0
    os.utime(stale_res, (old_t, old_t))

    srv_h.start_background()
    try:
        assert not stale_res.exists()

        cfg = RuntimeConfig(
            data_dir=data_dir,
            db_path=db_path,
            models_dir=None,
            runtime_kind="venv",
            runner_exe=None,
            resolved_via="test",
        )
        call_result: list[object] = []

        def _do_slow() -> None:
            call_result.append(call_worker("slow_test", {}, cfg=cfg, auto_spawn=False, timeout=5.0))

        caller_th = threading.Thread(target=_do_slow, daemon=True)
        caller_th.start()
        assert started.wait(timeout=2.0)

        hb1 = read_live_heartbeat(srv_h.ipc_dir, expected_db_path=db_path)
        assert hb1 is not None
        assert hb1["busy"] is True
        assert hb1["owner"] == "headless"
        assert hb1.get("instance_token")
        t1 = float(hb1["heartbeat_at"])

        # Wait > 2 heartbeat intervals while headless is STILL blocked in _dispatch
        assert _wait_until(
            lambda: (
                (hb := read_live_heartbeat(srv_h.ipc_dir, expected_db_path=db_path)) is not None
                and float(hb["heartbeat_at"]) > t1
            ),
            timeout_sec=1.5,
        )

        # AGT-5: Desktop starts while headless is busy -> coordinates yield via worker.lock,
        # headless finishes in-flight task, exits WITHOUT deleting desktop heartbeat!
        svc_d = WhistleAgentService(db_path, owner="desktop")
        srv_d = WhistleIpcServer(svc_d, heartbeat_interval_sec=0.1)
        srv_d.start_background(wait_ready=False)
        try:
            time.sleep(0.12)
            # Release headless's slow request -> headless finishes it and yields cleanly
            release.set()
            caller_th.join(timeout=3.0)
            assert call_result == [{"slept": True}]

            assert _wait_until(
                lambda: (
                    (hb := read_live_heartbeat(srv_d.ipc_dir, expected_db_path=db_path)) is not None
                    and hb.get("owner") == "desktop"
                ),
                timeout_sec=3.0,
            )
            # Wait for headless thread to finish exit cleanup
            if srv_h._thread is not None:
                srv_h._thread.join(timeout=2.0)
            assert srv_h._thread is None or not srv_h._thread.is_alive()

            # Desktop heartbeat MUST still exist & serve ping after headless exited!
            hb_after = read_live_heartbeat(srv_d.ipc_dir, expected_db_path=db_path)
            assert hb_after is not None and hb_after["owner"] == "desktop"
            pong = call_worker("ping", {}, cfg=cfg, auto_spawn=False, timeout=3.0)
            assert pong["owner"] == "desktop"
        finally:
            srv_d.stop()
            svc_d.close()
    finally:
        release.set()
        srv_h.stop()
        svc_h.close()


def test_ipc_client_db_mismatch_fast_exit_toctou_retry_and_stdlib_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Verify tools/whistle-cli/whistle_cli/ipc_client.py uses 100% Python stdlib only
    client_src = (REPO_ROOT / "tools" / "whistle-cli" / "whistle_cli" / "ipc_client.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(client_src)
    stdlib = set(sys.stdlib_module_names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in stdlib
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top in stdlib or top == "whistle_cli"

    # R2-AGT-16 & AGT-11: get_worker_heartbeat rejects wrong db_path and wrong proc_create_time
    data_dir = tmp_path / "shared_dir"
    db_a = data_dir / "db_a.sqlite3"
    db_b = data_dir / "db_b.sqlite3"
    LibraryStore(db_a).close()
    LibraryStore(db_b).close()
    ipc_dir = data_dir / "ipc"
    ipc_dir.mkdir(parents=True)
    my_ct = ipc_client_mod.get_process_create_time(os.getpid())
    (ipc_dir / "worker.heartbeat.json").write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "proc_create_time": my_ct,
                "owner": "headless",
                "db_path": str(db_a.resolve()),
                "heartbeat_at": time.time(),
            }
        ),
        encoding="utf-8",
    )
    cfg_a = RuntimeConfig(data_dir, db_a, None, "venv", Path(sys.executable), "test")
    cfg_b = RuntimeConfig(data_dir, db_b, None, "venv", Path(sys.executable), "test")
    assert get_worker_heartbeat(cfg_a) is not None
    assert get_worker_heartbeat(cfg_b) is None

    if my_ct is not None:
        (ipc_dir / "worker.heartbeat.json").write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "proc_create_time": my_ct + 12345,
                    "owner": "headless",
                    "db_path": str(db_a.resolve()),
                    "heartbeat_at": time.time(),
                }
            ),
            encoding="utf-8",
        )
        assert get_worker_heartbeat(cfg_a) is None

    # AGT-11: spawn_headless_worker fails immediately when child exits early (no 15s wait)
    (ipc_dir / "worker.heartbeat.json").unlink(missing_ok=True)
    fake_runner = tmp_path / "instant_fail.cmd"
    fake_runner.write_text("@echo off\r\nexit /b 42\r\n", encoding="utf-8")
    cfg_fail = RuntimeConfig(data_dir, db_a, None, "frozen", fake_runner, "test")
    t0 = time.monotonic()
    with pytest.raises(WorkerError, match="exited immediately"):
        spawn_headless_worker(cfg_fail, wait_ready_sec=10.0)
    assert (time.monotonic() - t0) < 3.0

    # AGT-11: call_worker retries once when headless worker exits right before claiming .req.json
    svc = WhistleAgentService(db_a, owner="desktop")
    srv = WhistleIpcServer(svc)
    state = {"calls": 0}

    def _mock_hb(cfg, **_kw):
        state["calls"] += 1
        if state["calls"] == 1:
            return {
                "pid": 999998,
                "proc_create_time": 1,
                "instance_token": "dead_tok",
                "owner": "headless",
                "db_path": str(db_a.resolve()),
                "heartbeat_at": time.time(),
            }
        return read_live_heartbeat(srv.ipc_dir, expected_db_path=db_a)

    def _mock_spawn(_cfg, **_kw):
        srv.start_background()
        hb = read_live_heartbeat(srv.ipc_dir, expected_db_path=db_a)
        assert hb is not None
        return hb

    monkeypatch.setattr(ipc_client_mod, "get_worker_heartbeat", _mock_hb)
    monkeypatch.setattr(ipc_client_mod, "spawn_headless_worker", _mock_spawn)
    monkeypatch.setattr(
        ipc_client_mod,
        "pid_matches_identity",
        lambda pid, ct=None: pid != 999998 and ipc_worker_mod._pid_matches_identity(pid, ct),
    )
    try:
        res = call_worker("ping", {}, cfg=cfg_a, auto_spawn=True, timeout=5.0)
        assert res["pong"] is True
    finally:
        srv.stop()
        svc.close()


def test_portable_shim_escapes_dollar_spaces_quotes_forwards_stdin_and_utf8(
    tmp_path: Path,
) -> None:
    if os.name != "nt":
        pytest.skip("Windows portable shim test")

    # 1. Verify deploy_cli_and_skills generates single-quoted runner path when dir contains '$'
    fake_home = tmp_path / "home"
    fake_appdata = tmp_path / "appdata"
    portable_dir = tmp_path / "Dir $100 SFX" / "Whistle"
    portable_dir.mkdir(parents=True)
    (portable_dir / "Whistle.exe").write_bytes(b"MZ")
    db_path = portable_dir / "data" / "library.sqlite3"
    LibraryStore(db_path).close()

    reg = {"path": "", "type": 2}
    rep = deploy_cli_and_skills(
        db_path,
        home_dir=fake_home,
        appdata_dir=fake_appdata,
        frozen_exe_dir=portable_dir,
        read_user_path=lambda: (reg["path"], reg["type"]),
        write_user_path=lambda v, t: reg.update({"path": v, "type": t}),
    )
    ps_shim = fake_home / ".local" / "bin" / "whistle-cli.ps1"
    cmd_shim = fake_home / ".local" / "bin" / "whistle-cli.cmd"
    assert ps_shim.is_file() and cmd_shim.is_file()
    assert rep.cli_exe_path == str(cmd_shim)
    # UTF-8 BOM present for PowerShell 5.1 non-ASCII path safety; single-quoted $runner
    assert ps_shim.read_bytes().startswith(b"\xef\xbb\xbf")
    ps_text = ps_shim.read_text(encoding="utf-8-sig")
    assert "$runner = '" in ps_text
    assert "WHISTLE_CLI_STDIN_FILE" in ps_text

    # 2. End-to-end execution of generated .cmd shim against a real Windows runner in '$'/space dir
    runner_dir = tmp_path / "Runner $Pay 音效"
    runner_dir.mkdir(parents=True)
    echo_py = runner_dir / "echo_runner.py"
    echo_py.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "assert sys.argv[1] == '--cli-redirect'\n"
        "out_p, err_p = Path(sys.argv[2]), Path(sys.argv[3])\n"
        "in_env = os.environ.get('WHISTLE_CLI_STDIN_FILE', '')\n"
        "stdin_txt = Path(in_env).read_text(encoding='utf-8') if in_env else ''\n"
        "payload = {'args': sys.argv[4:], 'stdin': stdin_txt, 'cn': '火球爆炸音效'}\n"
        "out_p.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')\n"
        "err_p.write_text('警告中文', encoding='utf-8')\n"
        "sys.exit(7)\n",
        encoding="utf-8",
    )
    runner_cmd = runner_dir / "fake_whistle.cmd"
    runner_cmd.write_text(
        f'@echo off\r\nchcp 65001 >nul 2>nul\r\n"{sys.executable}" "{echo_py}" %*\r\n',
        encoding="utf-8",
    )

    test_cmd = tmp_path / "test_shim.cmd"
    test_cmd.write_text(_build_portable_cmd_shim(runner_cmd), encoding="utf-8")
    test_ps = tmp_path / "test_shim.ps1"
    test_ps.write_text(_build_portable_ps1_shim(runner_cmd), encoding="utf-8-sig")

    stdin_payload = json.dumps(
        {"query": "魔法火球", "layers": [{"query": "$100 boom"}]},
        ensure_ascii=False,
    )
    proc = subprocess.run(
        [
            str(test_cmd),
            "search",
            'heavy $env:USERNAME "soft chime" impact',
            "--args-file",
            "-",
        ],
        input=stdin_payload.encode("utf-8"),
        capture_output=True,
        timeout=30,
    )
    assert proc.returncode == 7, proc.stderr.decode("utf-8", errors="replace")
    parsed = json.loads(proc.stdout.decode("utf-8"))
    assert parsed["args"] == [
        "search",
        'heavy $env:USERNAME "soft chime" impact',
        "--args-file",
        "-",
    ]
    assert json.loads(parsed["stdin"]) == {
        "query": "魔法火球",
        "layers": [{"query": "$100 boom"}],
    }
    assert parsed["cn"] == "火球爆炸音效"
    assert proc.stderr.decode("utf-8") == "警告中文"

    # Also verify PowerShell shim directly for quoted/space/$ args (non-dash args via -File)
    proc_ps = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(test_ps),
            "search",
            'heavy $env:USERNAME "soft chime" impact',
        ],
        input=stdin_payload.encode("utf-8"),
        capture_output=True,
        timeout=30,
    )
    assert proc_ps.returncode == 7, proc_ps.stderr.decode("utf-8", errors="replace")
    parsed_ps = json.loads(proc_ps.stdout.decode("utf-8"))
    assert parsed_ps["args"] == [
        "search",
        'heavy $env:USERNAME "soft chime" impact',
    ]
    assert parsed_ps["cn"] == "火球爆炸音效"
    assert proc_ps.stderr.decode("utf-8") == "警告中文"

    # 3. Verify __main__.py --cli-redirect binds WHISTLE_CLI_STDIN_FILE to sys.stdin
    in_file = tmp_path / "cli_in.json"
    in_file.write_text('{"mode":"keyword","layers":[]}', encoding="utf-8")
    out_file = tmp_path / "cli_out.txt"
    err_file = tmp_path / "cli_err.txt"
    seen_stdin: list[str] = []
    import whistle_cli.cli as wcli_mod

    orig_main = wcli_mod.main

    def _capture_cli(argv: list[str]) -> int:
        seen_stdin.append(sys.stdin.read())
        print("中文输出OK:" + ",".join(argv))
        return 0

    wcli_mod.main = _capture_cli
    prev_env = os.environ.get("WHISTLE_CLI_STDIN_FILE")
    os.environ["WHISTLE_CLI_STDIN_FILE"] = str(in_file)
    try:
        rc = browser_main_mod.main(
            ["--cli-redirect", str(out_file), str(err_file), "search", "--args-file", "-"]
        )
    finally:
        wcli_mod.main = orig_main
        if prev_env is None:
            os.environ.pop("WHISTLE_CLI_STDIN_FILE", None)
        else:
            os.environ["WHISTLE_CLI_STDIN_FILE"] = prev_env
    assert rc == 0
    assert seen_stdin == ['{"mode":"keyword","layers":[]}']
    assert "中文输出OK:search,--args-file,-" in out_file.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 10. Verifier Round-1 Regression Suite (#1-#9)
# ---------------------------------------------------------------------------


def test_verifier_regressions_updater_cuda_and_ipc_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app([])

    # #9: mark_patch_boot_healthy() without WHISTLE_PATCH_DIR must NOT delete app_patch sentinel
    root_bi = tmp_path / "BuiltinFallback"
    sentinel_bi = root_bi / "app_patch" / ".boot_attempt"
    sentinel_bi.parent.mkdir(parents=True)
    sentinel_bi.write_text("1", encoding="utf-8")
    monkeypatch.delenv("WHISTLE_PATCH_DIR", raising=False)
    monkeypatch.delenv("WHISTLE_BOOT_HEALTHY", raising=False)
    monkeypatch.setattr(updater_mod, "executable_dir", lambda: root_bi)
    updater_mod.mark_patch_boot_healthy()
    assert os.environ.get("WHISTLE_BOOT_HEALTHY") == "1"
    assert sentinel_bi.is_file()
    assert sentinel_bi.read_text(encoding="utf-8") == "1"

    # #7: Frozen UpdateDialog with existing ready.json STILL runs _CudaInspectWorker
    app_staged = tmp_path / "StagedFrozen"
    st_dir = app_staged / "_cuda_upgrade_stage"
    pl_dir = st_dir / "payload"
    (pl_dir / "torch").mkdir(parents=True)
    sc_path = write_apply_cuda_script(app_staged, pl_dir, target_pid=0)
    (st_dir / "ready.json").write_text(
        json.dumps(
            {
                "target_version": cuda_updater_mod.CUDA_UPGRADE_TARGET_VERSION,
                "payload_dir": str(pl_dir),
                "script_path": str(sc_path),
            }
        ),
        encoding="utf-8",
    )
    inspected: list[Path | None] = []
    pyz_blocked = CudaRuntimeInfo(
        is_frozen=True,
        internal_dir=app_staged / "_internal",
        can_upgrade_in_place=False,
        torch_dist_version="2.7.0+cu126",
        supports_sm120=False,
        cuda_available=True,
        cuda_usable=False,
        gpu_name="RTX 5070",
        gpu_capability="12.0",
        probe_reason="sm120",
        upgrade_recommended=False,
        upgrade_available=False,
        pyz_locked=True,
        in_place_block_reason="PYZ 版本锁：请下载完整安装包",
    )

    def _fake_inspect(*, app_root: Path | None = None) -> CudaRuntimeInfo:
        inspected.append(app_root)
        return pyz_blocked

    monkeypatch.setattr(update_dialog_mod, "is_frozen", lambda: True)
    monkeypatch.setattr(update_dialog_mod, "inspect_cuda_runtime", _fake_inspect)
    dlg = UpdateDialog(
        app_root=app_staged,
        initial_result=UpdateCheckResult("up_to_date", "0.4.1", RUNTIME_ABI, message="ok"),
    )
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not inspected:
            app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
            time.sleep(0.02)
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
        assert inspected == [app_staged]
        assert dlg.cuda_action_btn.isVisible() is False
        assert "PYZ" in dlg.cuda_status_label.text()
    finally:
        dlg.close()
        dlg.deleteLater()
        QCoreApplication.processEvents()

    # #8: CUDA batch :rollback works cleanly when install path contains '%' (plus '&', '!', '()')
    if os.name == "nt":
        pct_root = tmp_path / "100% Audio & (x86)!"
        pct_int = pct_root / "_internal"
        (pct_int / "torch").mkdir(parents=True)
        (pct_int / "torch" / "orig.txt").write_text("OLD_PCT", encoding="utf-8")
        pct_payload = pct_root / "_cuda_upgrade_stage" / "payload"
        (pct_payload / "torch").mkdir(parents=True)
        (pct_payload / "torch" / "new.txt").write_text("NEW_PCT", encoding="utf-8")
        (pct_payload / "extra-1.0.dist-info").mkdir(parents=True)
        (pct_int / "extra-1.0.dist-info").mkdir(parents=True)
        pct_script = write_apply_cuda_script(
            pct_root, pct_payload, target_pid=0, relaunch_exe=None
        )
        proc_pct = subprocess.run(
            f'cmd.exe /c ""{pct_script}""',
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert proc_pct.returncode == 1
        assert (pct_int / "torch" / "orig.txt").read_text(encoding="utf-8") == "OLD_PCT"
        assert not (pct_int / "_cuda_backup").exists()

    # #3: _sweep_stale_files preserves aged desktop.instance.json while removing stale req/res/tmp
    ipc_sweep = tmp_path / "ipc_sweep"
    ipc_sweep.mkdir()
    keep_names = ("desktop.instance.json", "desktop.activate.json", "desktop.lock")
    drop_names = ("old.req.json", "old.res.json", "orphan.tmp")
    old_ts = time.time() - 600.0
    for name in keep_names + drop_names:
        f = ipc_sweep / name
        f.write_text("{}", encoding="utf-8")
        os.utime(f, (old_ts, old_ts))
    db_sw = tmp_path / "sw.sqlite3"
    store_sw = LibraryStore(db_sw)
    try:
        svc_sw = WhistleAgentService(db_sw, store=store_sw, owner="desktop")
        srv_sw = WhistleIpcServer(svc_sw, ipc_dir=ipc_sweep)
        srv_sw._sweep_stale_files(max_age_sec=300.0)
        for name in keep_names:
            assert (ipc_sweep / name).is_file(), f"{name} must survive stale sweep"
        for name in drop_names:
            assert not (ipc_sweep / name).exists(), f"{name} should be swept"
    finally:
        store_sw.close()

    # #4: Headless busy during desktop.yield keeps refreshing heartbeat until task finishes;
    # desktop refuses lockless start when worker.lock cannot be acquired.
    ipc_y = tmp_path / "ipc_busy_yield"
    ipc_y.mkdir()
    db_y = tmp_path / "busy_yield.sqlite3"
    store_y = LibraryStore(db_y)
    entered = threading.Event()
    release_task = threading.Event()
    try:
        svc_h = WhistleAgentService(db_y, store=store_y, owner="headless")
        srv_h = WhistleIpcServer(svc_h, ipc_dir=ipc_y, heartbeat_interval_sec=0.05)

        def _slow_dispatch(action: str, params: dict) -> dict:
            if action == "status":
                entered.set()
                release_task.wait(timeout=4.0)
                return {"done": True}
            return WhistleIpcServer._dispatch(srv_h, action, params)

        srv_h._dispatch = _slow_dispatch  # type: ignore[method-assign]
        srv_h.start_background(wait_ready=True)
        (ipc_y / "busy1.req.json").write_text(
            json.dumps({"id": "busy1", "action": "status", "params": {}}),
            encoding="utf-8",
        )
        assert entered.wait(timeout=3.0)

        yield_res: list[object] = []

        def _run_yield() -> None:
            fh = ipc_worker_mod._request_headless_yield(
                ipc_y,
                timeout=0.35,
                max_busy_timeout=4.0,
                instance_token="desk-yield-tok",
            )
            yield_res.append(fh)

        t_yield = threading.Thread(target=_run_yield, daemon=True)
        t_yield.start()
        time.sleep(0.5)
        # While headless is still busy past base timeout (0.35s), heartbeat stays alive & busy!
        hb_mid = read_live_heartbeat(ipc_y, max_age_sec=0.3)
        assert hb_mid is not None and hb_mid.get("owner") == "headless"
        assert hb_mid.get("busy") is True
        assert t_yield.is_alive() is True
        release_task.set()
        t_yield.join(timeout=4.0)
        assert not t_yield.is_alive()
        assert len(yield_res) == 1 and yield_res[0] is not None
        # Hold worker.lock and verify another desktop server refuses lockless start
        svc_d2 = WhistleAgentService(db_y, store=store_y, owner="desktop")
        srv_d2 = WhistleIpcServer(svc_d2, ipc_dir=ipc_y)
        monkeypatch.setattr(ipc_worker_mod, "_request_headless_yield", lambda *_a, **_kw: None)
        srv_d2.serve_forever()
        assert not (ipc_y / "worker.heartbeat.json").exists()
        ipc_worker_mod._release_worker_lock(yield_res[0])
        srv_h.stop(timeout=2.0)
    finally:
        release_task.set()
        store_y.close()

    # #5(a): spawn_headless_worker tolerates rc=0 sibling exit and returns sibling's heartbeat
    data_5 = tmp_path / "data_5"
    ipc_5 = data_5 / "ipc"
    ipc_5.mkdir(parents=True)
    db_5 = data_5 / "library.sqlite3"
    db_5.write_bytes(b"")
    exit0_runner = tmp_path / "exit0_runner.cmd"
    exit0_runner.write_text("@echo off\r\nexit /b 0\r\n", encoding="utf-8")
    cfg_5 = RuntimeConfig(data_5, db_5, None, "frozen", exit0_runner, "test")

    def _delayed_sibling_hb() -> None:
        time.sleep(0.25)
        (ipc_5 / "worker.heartbeat.json").write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "proc_create_time": ipc_client_mod.get_process_create_time(os.getpid()),
                    "instance_token": "sibling-tok",
                    "owner": "headless",
                    "db_path": str(db_5.resolve()),
                    "heartbeat_at": time.time(),
                }
            ),
            encoding="utf-8",
        )

    th_sib = threading.Thread(target=_delayed_sibling_hb, daemon=True)
    th_sib.start()
    hb_sib = spawn_headless_worker(cfg_5, wait_ready_sec=3.0)
    th_sib.join(timeout=2.0)
    assert hb_sib["instance_token"] == "sibling-tok"

    # #5(b): call_worker switches to new worker when old PID dies after new worker claimed req
    ipc_5b = tmp_path / "data_5b" / "ipc"
    ipc_5b.mkdir(parents=True)
    db_5b = tmp_path / "data_5b" / "library.sqlite3"
    db_5b.write_bytes(b"")
    cfg_5b = RuntimeConfig(
        tmp_path / "data_5b", db_5b, None, "venv", Path(sys.executable), "test"
    )
    (ipc_5b / "worker.heartbeat.json").write_text(
        json.dumps(
            {
                "pid": 999992,
                "proc_create_time": None,
                "instance_token": "dead-old",
                "owner": "headless",
                "db_path": str(db_5b.resolve()),
                "heartbeat_at": time.time(),
            }
        ),
        encoding="utf-8",
    )
    orig_pid_match = ipc_client_mod.pid_matches_identity
    monkeypatch.setattr(
        ipc_client_mod,
        "pid_matches_identity",
        lambda pid, ct: True if pid == 999992 and not claim_done.is_set() else (
            False if pid == 999992 else orig_pid_match(pid, ct)
        ),
    )
    claim_done = threading.Event()
    exec_count = 0

    def _new_desktop_claimer() -> None:
        nonlocal exec_count
        end = time.monotonic() + 5.0
        while time.monotonic() < end:
            reqs = list(ipc_5b.glob("*.req.json"))
            if reqs:
                req = reqs[0]
                req_data = json.loads(req.read_text(encoding="utf-8"))
                req.unlink()
                exec_count += 1
                # Publish new desktop heartbeat as old PID dies while executing slow action
                (ipc_5b / "worker.heartbeat.json").write_text(
                    json.dumps(
                        {
                            "pid": os.getpid(),
                            "proc_create_time": ipc_client_mod.get_process_create_time(os.getpid()),
                            "instance_token": "new-desk",
                            "owner": "desktop",
                            "db_path": str(db_5b.resolve()),
                            "heartbeat_at": time.time(),
                            "busy": True,
                        }
                    ),
                    encoding="utf-8",
                )
                claim_done.set()
                time.sleep(0.45)
                res_p = ipc_5b / f"{req_data['id']}.res.json"
                res_p.write_text(
                    json.dumps({"id": req_data["id"], "ok": True, "result": {"count": exec_count}}),
                    encoding="utf-8",
                )
                return
            time.sleep(0.02)

    th_claim = threading.Thread(target=_new_desktop_claimer, daemon=True)
    th_claim.start()
    res_5b = call_worker("status", {}, cfg=cfg_5b, timeout=5.0, auto_spawn=False)
    th_claim.join(timeout=2.0)
    assert res_5b == {"count": 1}
    assert exec_count == 1
    assert list(ipc_5b.glob("*.res.json")) == []


def test_verifier_regressions_ps1_pipeline_and_cmd_guid_isolation(tmp_path: Path) -> None:
    if os.name != "nt":
        pytest.skip("Windows shim verification only")

    runner_dir = tmp_path / "ShimVerify 音效"
    runner_dir.mkdir(parents=True)
    echo_py = runner_dir / "echo_target.py"
    echo_py.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "assert sys.argv[1] == '--cli-redirect'\n"
        "out_p, err_p = Path(sys.argv[2]), Path(sys.argv[3])\n"
        "in_env = os.environ.get('WHISTLE_CLI_STDIN_FILE', '')\n"
        "stdin_txt = Path(in_env).read_text(encoding='utf-8') if in_env else ''\n"
        "payload = {'args': sys.argv[4:], 'stdin': stdin_txt, 'out_name': out_p.name}\n"
        "out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\\n', "
        "encoding='utf-8')\n"
        "err_p.write_text('警告: 测试\\n', encoding='utf-8')\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    runner_cmd = runner_dir / "fake_whistle.cmd"
    runner_cmd.write_text(
        f'@echo off\r\nchcp 65001 >nul 2>nul\r\n"{sys.executable}" "{echo_py}" %*\r\n',
        encoding="utf-8",
    )

    ps_shim = tmp_path / "whistle-cli.ps1"
    ps_shim.write_text(_build_portable_ps1_shim(runner_cmd), encoding="utf-8-sig")
    cmd_shim = tmp_path / "whistle-cli.cmd"
    cmd_shim.write_text(_build_portable_cmd_shim(runner_cmd), encoding="utf-8")

    # #1: PowerShell pipeline stdout capture (ConvertFrom-Json) + pipeline stdin + embedded "&
    # Run generated PS1 shim directly against real Win32 .exe (python.exe) so embedded '"' + '&'
    # is verified end-to-end without cmd.exe wrapper interference.
    echo_ps = str(echo_py).replace("'", "''")
    ps_exe_text = _build_portable_ps1_shim(Path(sys.executable)).replace(
        '$allArgs = @("--cli-redirect", $out, $err)',
        f"$allArgs = @('{echo_ps}', '--cli-redirect', $out, $err)",
    )
    ps_exe_shim = tmp_path / "whistle-cli-exe.ps1"
    ps_exe_shim.write_text(ps_exe_text, encoding="utf-8-sig")
    ps_cmd = (
        "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false); "
        "$o = ('{\"q\":\"火球\"}' | "
        f"& '{ps_exe_shim}' search 'say \"hello & world\"' '$price' 'a b' --args-file -) "
        "| ConvertFrom-Json; "
        "Write-Output ($o | ConvertTo-Json -Compress)"
    )
    env_stale = dict(os.environ)
    stale_in = tmp_path / "stale_in.txt"
    stale_in.write_text("STALE_SHOULD_NOT_LEAK", encoding="utf-8")
    env_stale["WHISTLE_CLI_STDIN_FILE"] = str(stale_in)
    p_ps = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
        capture_output=True,
        env=env_stale,
        timeout=30,
    )
    assert p_ps.returncode == 0, p_ps.stderr.decode("utf-8", errors="replace")
    obj = json.loads(p_ps.stdout.decode("utf-8").strip())
    assert obj["args"] == ["search", 'say "hello & world"', "$price", "a b", "--args-file", "-"]
    assert json.loads(obj["stdin"]) == {"q": "火球"}
    assert "警告: 测试" in p_ps.stderr.decode("utf-8")

    # Verify PS1 clears inherited WHISTLE_CLI_STDIN_FILE when no pipeline/redirected stdin
    ps_no_in = (
        "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false); "
        f"$o = (& '{ps_shim}' ping) | ConvertFrom-Json; "
        "Write-Output ($o | ConvertTo-Json -Compress)"
    )
    p_ps2 = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_no_in],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env=env_stale,
        timeout=30,
    )
    assert p_ps2.returncode == 0, p_ps2.stderr.decode("utf-8", errors="replace")
    obj2 = json.loads(p_ps2.stdout.decode("utf-8").strip())
    assert obj2["stdin"] == ""

    # #2: Two concurrent same-second .cmd runs use distinct GUID temp files & clear stale env
    p1 = subprocess.Popen(
        [str(cmd_shim), "search", "hello & world", "$100", "--args-file", "-"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env_stale,
    )
    p2 = subprocess.Popen(
        [str(cmd_shim), "search", "second & run", "$200", "--args-file", "-"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env_stale,
    )
    out1, err1 = p1.communicate(b'{"id":1}', timeout=30)
    out2, err2 = p2.communicate(b'{"id":2}', timeout=30)
    assert p1.returncode == 0, err1.decode("utf-8", errors="replace")
    assert p2.returncode == 0, err2.decode("utf-8", errors="replace")
    d1 = json.loads(out1.decode("utf-8"))
    d2 = json.loads(out2.decode("utf-8"))
    assert d1["out_name"] != d2["out_name"]
    assert d1["args"] == ["search", "hello & world", "$100", "--args-file", "-"]
    assert d2["args"] == ["search", "second & run", "$200", "--args-file", "-"]
    assert json.loads(d1["stdin"]) == {"id": 1}
    assert json.loads(d2["stdin"]) == {"id": 2}
    # And without stdin (DEVNULL), stale WHISTLE_CLI_STDIN_FILE does not leak
    p3 = subprocess.run(
        [str(cmd_shim), "ping"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env=env_stale,
        timeout=30,
    )
    assert p3.returncode == 0, p3.stderr.decode("utf-8", errors="replace")
    d3 = json.loads(p3.stdout.decode("utf-8"))
    assert d3["stdin"] == ""


def test_polish_shims_unclosed_stdin_pipe_no_powershell_and_args_file_forms(
    tmp_path: Path,
) -> None:
    if os.name != "nt":
        pytest.skip("Windows shim verification only")

    runner_dir = tmp_path / "ShimPolish $100 音效"
    runner_dir.mkdir(parents=True)
    echo_py = runner_dir / "echo_target.py"
    echo_py.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "assert sys.argv[1] == '--cli-redirect'\n"
        "out_p, err_p = Path(sys.argv[2]), Path(sys.argv[3])\n"
        "in_env = os.environ.get('WHISTLE_CLI_STDIN_FILE', '')\n"
        "stdin_txt = Path(in_env).read_text(encoding='utf-8') if in_env else ''\n"
        "payload = {\n"
        "    'args': sys.argv[4:],\n"
        "    'stdin': stdin_txt,\n"
        "    'out_name': out_p.name,\n"
        "    'out_dir': str(out_p.parent),\n"
        "}\n"
        "out_p.write_text(json.dumps(payload, ensure_ascii=False) + '\\n', encoding='utf-8')\n"
        "err_p.write_text('stderr-ok\\n', encoding='utf-8')\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    runner_cmd = runner_dir / "fake_whistle.cmd"
    runner_cmd.write_text(
        f'@echo off\r\nchcp 65001 >nul 2>nul\r\n"{sys.executable}" "{echo_py}" %*\r\n',
        encoding="utf-8",
    )

    cmd_shim = tmp_path / "whistle-cli.cmd"
    cmd_shim.write_text(_build_portable_cmd_shim(runner_cmd), encoding="utf-8")
    ps_shim = tmp_path / "whistle-cli.ps1"
    ps_shim.write_text(_build_portable_ps1_shim(runner_cmd), encoding="utf-8-sig")

    # Production portable shims target Whistle.exe (no 'call' second-pass '%' stripping)
    echo_cmd_esc = str(echo_py).replace("%", "%%")
    cmd_exe_shim = tmp_path / "whistle-cli-exe.cmd"
    cmd_exe_shim.write_text(
        _build_portable_cmd_shim(Path(sys.executable)).replace(
            "--cli-redirect", f'"{echo_cmd_esc}" --cli-redirect', 1
        ),
        encoding="utf-8",
    )
    echo_ps_esc = str(echo_py).replace("'", "''")
    ps_exe_shim = tmp_path / "whistle-cli-exe.ps1"
    ps_exe_shim.write_text(
        _build_portable_ps1_shim(Path(sys.executable)).replace(
            '$allArgs = @("--cli-redirect", $out, $err)',
            f"$allArgs = @('{echo_ps_esc}', '--cli-redirect', $out, $err)",
            1,
        ),
        encoding="utf-8-sig",
    )

    # Isolated TEMP dir so we can assert zero leftover wcli-* temp dirs after execution
    iso_temp = tmp_path / "Iso & Temp! (1)"
    iso_temp.mkdir()
    stale_in = tmp_path / "stale_in.txt"
    stale_in.write_text("STALE_LEAK", encoding="utf-8")

    # Fake powershell.cmd trap at front of PATH to prove normal .cmd call never launches PowerShell
    trap_dir = tmp_path / "ps_trap_bin"
    trap_dir.mkdir()
    trap_flag = tmp_path / "ps_trap_hit.txt"
    (trap_dir / "powershell.cmd").write_text(
        '@echo off\r\necho HIT>"%WCLI_TRAP_FLAG%"\r\nexit /b 99\r\n',
        encoding="utf-8",
    )

    base_env = dict(os.environ)
    base_env["TEMP"] = str(iso_temp)
    base_env["TMP"] = str(iso_temp)
    base_env["WHISTLE_CLI_STDIN_FILE"] = str(stale_in)

    trap_env = dict(base_env)
    trap_env["PATH"] = f"{trap_dir}{os.pathsep}{base_env.get('PATH', '')}"
    trap_env["WCLI_TRAP_FLAG"] = str(trap_flag)

    # 1. .cmd with UNCLOSED stdin=PIPE on normal 'status' exits quickly & never calls PowerShell
    p_cmd_open = subprocess.Popen(
        [str(cmd_shim), "status"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=trap_env,
    )
    try:
        assert p_cmd_open.stdin is not None
        assert p_cmd_open.stdout is not None
        assert p_cmd_open.stderr is not None
        rc = p_cmd_open.wait(timeout=10)
        out_b = p_cmd_open.stdout.read()
        err_b = p_cmd_open.stderr.read()
    finally:
        if p_cmd_open.stdin is not None:
            p_cmd_open.stdin.close()
        if p_cmd_open.poll() is None:
            p_cmd_open.kill()
            p_cmd_open.wait(timeout=5)
    assert rc == 0, err_b.decode("utf-8", errors="replace")
    assert not trap_flag.exists(), "Normal .cmd invocation must not spawn powershell.exe"
    d_open = json.loads(out_b.decode("utf-8"))
    assert d_open["args"] == ["status"]
    assert d_open["stdin"] == ""
    assert not list(iso_temp.glob("wcli-*"))

    # Verify the trap itself is active when --args-file - IS passed (no false-positive trap)
    trap_check_temp = tmp_path / "trap_check_temp"
    trap_check_temp.mkdir()
    trap_check_env = {**trap_env, "TEMP": str(trap_check_temp), "TMP": str(trap_check_temp)}
    p_trap_check = subprocess.run(
        [str(cmd_shim), "search", "--args-file", "-"],
        input=b"{}",
        capture_output=True,
        env=trap_check_env,
        timeout=15,
    )
    assert p_trap_check.returncode == 99
    assert trap_flag.is_file()
    trap_flag.unlink()

    # 2. .ps1 with UNCLOSED stdin=PIPE on normal 'status' exits cleanly without blocking
    p_ps_open = subprocess.Popen(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ps_shim),
            "status",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=base_env,
    )
    try:
        assert p_ps_open.stdin is not None
        assert p_ps_open.stdout is not None
        assert p_ps_open.stderr is not None
        rc_ps = p_ps_open.wait(timeout=15)
        out_ps = p_ps_open.stdout.read()
        err_ps = p_ps_open.stderr.read()
    finally:
        if p_ps_open.stdin is not None:
            p_ps_open.stdin.close()
        if p_ps_open.poll() is None:
            p_ps_open.kill()
            p_ps_open.wait(timeout=5)
    assert rc_ps == 0, err_ps.decode("utf-8", errors="replace")
    d_ps_open = json.loads(out_ps.decode("utf-8"))
    assert d_ps_open["args"] == ["status"]
    assert d_ps_open["stdin"] == ""

    # Also verify PowerShell -Command "& ps_shim status" with unclosed stdin=PIPE exits cleanly
    p_ps_cmd_open = subprocess.Popen(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            f"& '{ps_shim}' status",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=base_env,
    )
    try:
        assert p_ps_cmd_open.stdin is not None
        assert p_ps_cmd_open.stdout is not None
        assert p_ps_cmd_open.stderr is not None
        rc_psc = p_ps_cmd_open.wait(timeout=15)
        out_psc = p_ps_cmd_open.stdout.read()
        err_psc = p_ps_cmd_open.stderr.read()
    finally:
        if p_ps_cmd_open.stdin is not None:
            p_ps_cmd_open.stdin.close()
        if p_ps_cmd_open.poll() is None:
            p_ps_cmd_open.kill()
            p_ps_cmd_open.wait(timeout=5)
    assert rc_psc == 0, err_psc.decode("utf-8", errors="replace")
    d_psc_open = json.loads(out_psc.decode("utf-8"))
    assert d_psc_open["args"] == ["status"]
    assert d_psc_open["stdin"] == ""

    # Also verify PowerShell pipeline with --args-file=- and ConvertFrom-Json
    ps_pipe_eq = (
        "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false); "
        "$o = ('{\"q\":\"火球\"}' | "
        f"& '{ps_shim}' search --args-file=-) | ConvertFrom-Json; "
        "Write-Output ($o | ConvertTo-Json -Compress)"
    )
    r_ps_pipe_eq = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_pipe_eq],
        capture_output=True,
        env=base_env,
        timeout=20,
    )
    assert r_ps_pipe_eq.returncode == 0, r_ps_pipe_eq.stderr.decode("utf-8", errors="replace")
    d_pipe_eq = json.loads(r_ps_pipe_eq.stdout.decode("utf-8").strip())
    assert d_pipe_eq["args"] == ["search", "--args-file=-"]
    assert json.loads(d_pipe_eq["stdin"]) == {"q": "火球"}

    # 3. Both --args-file - and --args-file=- forward UTF-8 stdin on .cmd and .ps1
    payload_bytes = json.dumps({"query": "火焰爆炸", "limit": 5}, ensure_ascii=False).encode(
        "utf-8"
    )
    for flag_args in (["--args-file", "-"], ["--args-file=-"]):
        r_cmd = subprocess.run(
            [str(cmd_exe_shim), "search", "hello & world", "$price", "100%", *flag_args],
            input=payload_bytes,
            capture_output=True,
            env=base_env,
            timeout=20,
        )
        assert r_cmd.returncode == 0, r_cmd.stderr.decode("utf-8", errors="replace")
        dc = json.loads(r_cmd.stdout.decode("utf-8"))
        assert dc["args"] == ["search", "hello & world", "$price", "100%", *flag_args]
        assert json.loads(dc["stdin"]) == {"query": "火焰爆炸", "limit": 5}

        ps_flag_expr = " ".join(f"'{a}'" for a in flag_args)
        r_ps = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                f"& '{ps_exe_shim}' search 'hello & world' '$price' '100%' {ps_flag_expr}",
            ],
            input=payload_bytes,
            capture_output=True,
            env=base_env,
            timeout=20,
        )
        assert r_ps.returncode == 0, r_ps.stderr.decode("utf-8", errors="replace")
        dp = json.loads(r_ps.stdout.decode("utf-8"))
        assert dp["args"] == ["search", "hello & world", "$price", "100%", *flag_args]
        assert json.loads(dp["stdin"]) == {"query": "火焰爆炸", "limit": 5}

    # 4. Pure-batch .cmd arg scanner is immune to >35 args, (), !, &, %, "", and '--' terminator
    many_args = [f"tok{i}" for i in range(36)]
    p_many = subprocess.Popen(
        [
            str(cmd_exe_shim),
            "search",
            "hello & world",
            "a(b)c",
            "bang!ok!",
            "100%",
            *many_args,
            "--",
            "--args-file",
            "-",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=trap_env,
    )
    try:
        assert p_many.stdout is not None and p_many.stderr is not None
        rc_many = p_many.wait(timeout=15)
        out_many = p_many.stdout.read()
        err_many = p_many.stderr.read()
    finally:
        if p_many.stdin is not None:
            p_many.stdin.close()
        if p_many.poll() is None:
            p_many.kill()
            p_many.wait(timeout=5)
    assert rc_many == 0, err_many.decode("utf-8", errors="replace")
    assert not trap_flag.exists(), "'--' must stop --args-file - scan without spawning PowerShell"
    dm = json.loads(out_many.decode("utf-8"))
    assert dm["stdin"] == ""
    assert dm["args"][:5] == ["search", "hello & world", "a(b)c", "bang!ok!", "100%"]

    # 5. Concurrent same-second pure-batch .cmd runs never collide on atomic temp dirs
    procs = [
        subprocess.Popen(
            [str(cmd_shim), "search", f"item_{i}", "$100"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=trap_env,
        )
        for i in range(4)
    ]
    outs: list[dict[str, object]] = []
    try:
        for idx, p in enumerate(procs):
            assert p.stdout is not None and p.stderr is not None
            rc_i = p.wait(timeout=15)
            out_i = p.stdout.read()
            err_i = p.stderr.read()
            assert rc_i == 0, err_i.decode("utf-8", errors="replace")
            obj_i = json.loads(out_i.decode("utf-8"))
            assert obj_i["args"] == ["search", f"item_{idx}", "$100"]
            outs.append(obj_i)
    finally:
        for p in procs:
            if p.stdin is not None:
                p.stdin.close()
            if p.poll() is None:
                p.kill()
                p.wait(timeout=5)
    assert len({o["out_dir"] for o in outs}) == 4
    assert len({o["out_name"] for o in outs}) == 4
    assert not trap_flag.exists()
    assert not list(iso_temp.glob("wcli-*"))


def test_launcher_double_layer_exception_fallback_remounts_prev_and_builtin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher_mod = _load_script_module(
        REPO_ROOT / "packaging" / "launcher.py", "launcher_phase5_polish_test"
    )

    def _write_runnable_patch_zip(
        out_zip: Path, *, version: str, main_body: str
    ) -> tuple[str, int]:
        out_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("audiosearch/__init__.py", f'__version__ = "{version}"\n')
            zf.writestr("audiosearch/browser/__init__.py", "")
            zf.writestr("audiosearch/browser/__main__.py", main_body)
            zf.writestr(
                "patch_manifest.json",
                json.dumps({"version": version, "min_runtime_abi": RUNTIME_ABI}),
            )
        raw = out_zip.read_bytes()
        return hashlib.sha256(raw).hexdigest().lower(), len(raw)

    # Built-in fallback package (simulates frozen PYZ v0.4.0)
    builtin_root = tmp_path / "builtin_pyz"
    (builtin_root / "audiosearch" / "browser").mkdir(parents=True)
    (builtin_root / "audiosearch" / "__init__.py").write_text(
        '__version__ = "0.4.0"\n', encoding="utf-8"
    )
    (builtin_root / "audiosearch" / "browser" / "__init__.py").write_text("", encoding="utf-8")
    (builtin_root / "audiosearch" / "browser" / "__main__.py").write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "def main(argv):\n"
        "    log_p = Path(os.environ['WHISTLE_TEST_TRACE'])\n"
        "    rec = {'ver': '0.4.0', 'patch_env': os.environ.get('WHISTLE_PATCH_DIR', '')}\n"
        "    with log_p.open('a', encoding='utf-8') as f:\n"
        "        f.write(json.dumps(rec) + '\\n')\n"
        "    return 40\n",
        encoding="utf-8",
    )

    saved_modules = {
        k: v
        for k, v in sys.modules.items()
        if k in ("audiosearch", "whistle_cli")
        or k.startswith(("audiosearch.", "whistle_cli."))
    }
    saved_path = list(sys.path)
    saved_cache = dict(sys.path_importer_cache)
    monkeypatch.setattr(launcher_mod, "_acquire_gui_mutex_early", lambda *_a, **_kw: True)

    try:
        # Case A: v0.4.2 raises startup Exception -> rolls back to v0.4.1, remounts & runs it!
        app_a = tmp_path / "AppFallbackPrev"
        fake_exe_a = app_a / "Whistle.exe"
        fake_exe_a.parent.mkdir(parents=True)
        fake_exe_a.write_bytes(b"")
        trace_a = tmp_path / "trace_a.jsonl"
        monkeypatch.setenv("WHISTLE_TEST_TRACE", str(trace_a))

        z_prev_ok = tmp_path / "v041_ok.zip"
        s1, sz1 = _write_runnable_patch_zip(
            z_prev_ok,
            version="0.4.1",
            main_body=(
                "import json, os\n"
                "from pathlib import Path\n"
                "def main(argv):\n"
                "    pdir = os.environ.get('WHISTLE_PATCH_DIR', '')\n"
                "    mver = json.loads((Path(pdir) / 'patch_manifest.json').read_text("
                "encoding='utf-8'))['version'] if pdir else ''\n"
                "    rec = {'ver': '0.4.1', 'patch_env': pdir, 'manifest_ver': mver}\n"
                "    p = Path(os.environ['WHISTLE_TEST_TRACE'])\n"
                "    with p.open('a', encoding='utf-8') as f:\n"
                "        f.write(json.dumps(rec) + '\\n')\n"
                "    os.environ['WHISTLE_BOOT_HEALTHY'] = '1'\n"
                "    return 41\n"
            ),
        )
        apply_patch_zip(
            z_prev_ok,
            UpdateManifest("0.4.1", RUNTIME_ABI, "", s1, sz1, "", "", ""),
            app_root=app_a,
        )
        # Simulate v0.4.1 having previously booted healthy (sentinel deleted)
        (app_a / "app_patch" / ".boot_attempt").unlink(missing_ok=True)

        z_bad_top = tmp_path / "v042_bad.zip"
        s2, sz2 = _write_runnable_patch_zip(
            z_bad_top,
            version="0.4.2",
            main_body=(
                "import json, os\n"
                "from pathlib import Path\n"
                "def main(argv):\n"
                "    rec = {'ver': '0.4.2', 'patch_env': os.environ.get('WHISTLE_PATCH_DIR', '')}\n"
                "    p = Path(os.environ['WHISTLE_TEST_TRACE'])\n"
                "    with p.open('a', encoding='utf-8') as f:\n"
                "        f.write(json.dumps(rec) + '\\n')\n"
                "    raise ImportError('v0.4.2 startup boom')\n"
            ),
        )
        apply_patch_zip(
            z_bad_top,
            UpdateManifest("0.4.2", RUNTIME_ABI, "", s2, sz2, "", "", ""),
            app_root=app_a,
        )

        sys.path[:] = [str(builtin_root), *saved_path]
        for k in list(sys.modules):
            if k in ("audiosearch", "whistle_cli") or k.startswith(
                ("audiosearch.", "whistle_cli.")
            ):
                sys.modules.pop(k, None)
        importlib.invalidate_caches()
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        monkeypatch.setattr(sys, "executable", str(fake_exe_a))

        rc_a = launcher_mod._run_with_patch_fallback(["--db", str(tmp_path / "a.sqlite3")])
        assert rc_a == 41
        rows_a = [json.loads(line) for line in trace_a.read_text(encoding="utf-8").splitlines()]
        assert [r["ver"] for r in rows_a] == ["0.4.2", "0.4.1"]
        assert rows_a[1]["patch_env"] == str(app_a / "app_patch")
        assert rows_a[1]["manifest_ver"] == "0.4.1"
        assert os.environ.get("WHISTLE_PATCH_DIR") == str(app_a / "app_patch")
        assert not (app_a / "app_patch.prev").exists()
        assert (
            json.loads(
                (app_a / "app_patch.failed" / "patch_manifest.json").read_text(encoding="utf-8")
            )["version"]
            == "0.4.2"
        )
        assert effective_version(None) == "0.4.1"
        assert effective_version(app_a) == "0.4.1"

        # Case B: BOTH v0.4.2 AND restored v0.4.1 raise startup Exception -> falls back to builtin
        app_b = tmp_path / "AppFallbackBuiltin"
        fake_exe_b = app_b / "Whistle.exe"
        fake_exe_b.parent.mkdir(parents=True)
        fake_exe_b.write_bytes(b"")
        trace_b = tmp_path / "trace_b.jsonl"
        monkeypatch.setenv("WHISTLE_TEST_TRACE", str(trace_b))

        z_prev_bad = tmp_path / "v041_bad.zip"
        sb1, szb1 = _write_runnable_patch_zip(
            z_prev_bad,
            version="0.4.1",
            main_body=(
                "import json, os\n"
                "from pathlib import Path\n"
                "def main(argv):\n"
                "    rec = {'ver': '0.4.1', 'patch_env': os.environ.get('WHISTLE_PATCH_DIR', '')}\n"
                "    p = Path(os.environ['WHISTLE_TEST_TRACE'])\n"
                "    with p.open('a', encoding='utf-8') as f:\n"
                "        f.write(json.dumps(rec) + '\\n')\n"
                "    raise RuntimeError('v0.4.1 startup boom')\n"
            ),
        )
        apply_patch_zip(
            z_prev_bad,
            UpdateManifest("0.4.1", RUNTIME_ABI, "", sb1, szb1, "", "", ""),
            app_root=app_b,
        )
        apply_patch_zip(
            z_bad_top,
            UpdateManifest("0.4.2", RUNTIME_ABI, "", s2, sz2, "", "", ""),
            app_root=app_b,
        )

        sys.path[:] = [str(builtin_root), *saved_path]
        for k in list(sys.modules):
            if k in ("audiosearch", "whistle_cli") or k.startswith(
                ("audiosearch.", "whistle_cli.")
            ):
                sys.modules.pop(k, None)
        importlib.invalidate_caches()
        monkeypatch.setattr(sys, "executable", str(fake_exe_b))

        rc_b = launcher_mod._run_with_patch_fallback(["--db", str(tmp_path / "b.sqlite3")])
        assert rc_b == 40
        rows_b = [json.loads(line) for line in trace_b.read_text(encoding="utf-8").splitlines()]
        assert [r["ver"] for r in rows_b] == ["0.4.2", "0.4.1", "0.4.0"]
        assert rows_b[2]["patch_env"] == ""
        assert "WHISTLE_PATCH_DIR" not in os.environ
        assert not (app_b / "app_patch").exists()
        assert not (app_b / "app_patch.prev").exists()
        assert (
            json.loads(
                (app_b / "app_patch.failed" / "patch_manifest.json").read_text(encoding="utf-8")
            )["version"]
            == "0.4.1"
        )
        monkeypatch.setattr(updater_mod, "executable_dir", lambda: app_b)
        assert effective_version(None) == APP_VERSION
        assert effective_version(app_b) == APP_VERSION

        # Case C: SystemExit(2) inside restored v0.4.1 preserves SystemExit & restores sentinel
        app_c = tmp_path / "AppFallbackSysExit"
        fake_exe_c = app_c / "Whistle.exe"
        fake_exe_c.parent.mkdir(parents=True)
        fake_exe_c.write_bytes(b"")
        trace_c = tmp_path / "trace_c.jsonl"
        monkeypatch.setenv("WHISTLE_TEST_TRACE", str(trace_c))

        z_prev_sysexit = tmp_path / "v041_sysexit.zip"
        sc1, szc1 = _write_runnable_patch_zip(
            z_prev_sysexit,
            version="0.4.1",
            main_body="def main(argv):\n    raise SystemExit(2)\n",
        )
        apply_patch_zip(
            z_prev_sysexit,
            UpdateManifest("0.4.1", RUNTIME_ABI, "", sc1, szc1, "", "", ""),
            app_root=app_c,
        )
        apply_patch_zip(
            z_bad_top,
            UpdateManifest("0.4.2", RUNTIME_ABI, "", s2, sz2, "", "", ""),
            app_root=app_c,
        )

        sys.path[:] = [str(builtin_root), *saved_path]
        for k in list(sys.modules):
            if k in ("audiosearch", "whistle_cli") or k.startswith(
                ("audiosearch.", "whistle_cli.")
            ):
                sys.modules.pop(k, None)
        importlib.invalidate_caches()
        monkeypatch.setattr(sys, "executable", str(fake_exe_c))

        with pytest.raises(SystemExit) as exc_c:
            launcher_mod._run_with_patch_fallback(["--db", str(tmp_path / "c.sqlite3")])
        assert exc_c.value.code == 2
        assert (app_c / "app_patch" / ".boot_attempt").read_text(encoding="utf-8") == "0"
        assert effective_version(None) == "0.4.1"
    finally:
        sys.path[:] = saved_path
        sys.path_importer_cache.clear()
        sys.path_importer_cache.update(saved_cache)
        for k in list(sys.modules):
            if k in ("audiosearch", "whistle_cli") or k.startswith(
                ("audiosearch.", "whistle_cli.")
            ):
                sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        importlib.invalidate_caches()
