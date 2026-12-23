"""In-app on-demand CUDA 12.8 runtime upgrader for frozen Windows Whistle bundles."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from audiosearch.browser.runtime_paths import is_frozen
from audiosearch.browser.updater import resolve_app_root
from audiosearch.inference.runtime import probe_cuda

CUDA_UPGRADE_TARGET_VERSION = "2.9.1+cu128"
CUDA_UPGRADE_MIN_DRIVER = "570.65"
DEFAULT_CUDA_WHEEL_BASE_URL = "https://download.pytorch.org/whl/cu128"
CUDA_STAGE_DIR_NAME = "_cuda_upgrade_stage"
CUDA_CACHE_DIR_NAME = "_cuda_upgrade_cache"
CUDA_BACKUP_DIR_NAME = "_cuda_backup"
DEFAULT_MIN_FREE_BYTES = 8 * 1024 * 1024 * 1024  # 8 GiB
_CHUNK_BYTES = 256 * 1024


@dataclass(frozen=True, slots=True)
class CudaWheelSpec:
    name: str
    url_filename: str
    local_filename: str
    sha256: str
    approx_bytes: int
    package_dir: str
    dist_info_prefix: str
    extra_package_dirs: tuple[str, ...] = ()


DEFAULT_CUDA_WHEEL_SPECS: tuple[CudaWheelSpec, ...] = (
    CudaWheelSpec(
        name="torch",
        url_filename="torch-2.9.1%2Bcu128-cp312-cp312-win_amd64.whl",
        local_filename="torch-2.9.1+cu128-cp312-cp312-win_amd64.whl",
        sha256="3a01f0b64c10a82d444d9fd06b3e8c567b1158b76b2764b8f51bfd8f535064b0",
        approx_bytes=2_867_000_000,
        package_dir="torch",
        dist_info_prefix="torch-",
        extra_package_dirs=("functorch", "torchgen"),
    ),
    CudaWheelSpec(
        name="torchvision",
        url_filename="torchvision-0.24.1%2Bcu128-cp312-cp312-win_amd64.whl",
        local_filename="torchvision-0.24.1+cu128-cp312-cp312-win_amd64.whl",
        sha256="33ecea57afa1daeedfed443a8a0cb8e4b0b403fdf18c2a328ba6f9069d403384",
        approx_bytes=9_650_000,
        package_dir="torchvision",
        dist_info_prefix="torchvision-",
    ),
)


@dataclass(frozen=True, slots=True)
class CudaRuntimeInfo:
    is_frozen: bool
    internal_dir: Path | None
    can_upgrade_in_place: bool
    torch_dist_version: str
    supports_sm120: bool
    cuda_available: bool
    cuda_usable: bool
    gpu_name: str
    gpu_capability: str
    probe_reason: str
    upgrade_recommended: bool
    upgrade_available: bool
    pyz_locked: bool = False
    in_place_block_reason: str = ""


@dataclass(frozen=True, slots=True)
class CudaStageResult:
    target_version: str
    stage_dir: Path
    payload_dir: Path
    apply_script_path: Path


def resolve_cuda_wheel_base_url(base_url: str | None = None) -> str:
    if base_url and base_url.strip():
        return base_url.strip().rstrip("/")
    env_url = os.environ.get("WHISTLE_CUDA_WHEEL_BASE_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    return DEFAULT_CUDA_WHEEL_BASE_URL


def _dir_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".cuda_write_probe.{os.getpid()}"
        probe.write_bytes(b"1")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _base_torch_version(raw: str) -> str:
    cleaned = str(raw or "").strip()
    if not cleaned:
        return ""
    head = cleaned.split("+", 1)[0].strip()
    m = re.match(r"^(\d+\.\d+\.\d+)", head)
    return m.group(1) if m else head


def _is_torch_loaded_from_pyz(torch_mod: Any | None) -> bool:
    if torch_mod is None:
        return False
    loader = getattr(torch_mod, "__loader__", None)
    if loader is None:
        spec = getattr(torch_mod, "__spec__", None)
        loader = getattr(spec, "loader", None) if spec is not None else None
    if loader is None:
        return False
    cls = type(loader)
    cls_name = str(getattr(cls, "__name__", ""))
    mod_name = str(getattr(cls, "__module__", ""))
    return "PyiFrozen" in cls_name or "pyimod02_importers" in mod_name


def _check_pyz_compat(
    torch_mod: Any | None,
    torch_dist_version: str,
    target_version: str = CUDA_UPGRADE_TARGET_VERSION,
) -> tuple[bool, str]:
    """Return ``(pyz_locked, block_reason)`` when frozen torch bytecode is locked in PYZ."""
    if not _is_torch_loaded_from_pyz(torch_mod):
        return False, ""
    cur_raw = str(getattr(torch_mod, "__version__", "") or "") or torch_dist_version
    cur_base = _base_torch_version(cur_raw)
    target_base = _base_torch_version(target_version)
    if not cur_base or cur_base != target_base:
        reason = (
            f"当前便携版内置 PyTorch ({cur_base or '未知版本'}) 从内嵌 PYZ 加载，"
            f"与目标 CUDA 12.8 版本 ({target_base}) 主版本不一致，"
            "无法原地替换，请前往发布页下载最新完整安装包。"
        )
        return True, reason
    return True, ""


def _validate_cuda_url(url: str, *, allow_file: bool = False) -> str:
    cleaned = str(url or "").strip()
    parsed = urllib.parse.urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme == "https" and parsed.netloc:
        return cleaned
    if scheme == "file" and allow_file:
        return cleaned
    raise ValueError(f"CUDA 下载地址仅允许使用 HTTPS 协议，已拒绝：{cleaned}")


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_cuda_url(newurl, allow_file=False)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _detect_torch_dist_version(internal_dir: Path | None, torch_mod: Any | None) -> str:
    if internal_dir is not None and internal_dir.is_dir():
        for entry in sorted(internal_dir.iterdir()):
            if entry.is_dir():
                m = re.match(r"^torch-(.+)\.dist-info$", entry.name)
                if m:
                    return m.group(1)
    try:
        return importlib.metadata.version("torch")
    except Exception:
        pass
    if torch_mod is not None:
        return str(getattr(torch_mod, "__version__", "") or "")
    return ""


def inspect_cuda_runtime(
    app_root: Path | None = None,
    *,
    frozen_override: bool | None = None,
    torch_mod: Any | None = None,
) -> CudaRuntimeInfo:
    """Inspect bundled PyTorch CUDA compatibility and whether in-place cu128 upgrade applies."""
    root = resolve_app_root(app_root)
    frozen = is_frozen() if frozen_override is None else bool(frozen_override)
    cand_internal = root / "_internal"
    internal_dir = cand_internal if (frozen and (cand_internal / "torch").is_dir()) else None

    if torch_mod is None:
        try:
            import torch as _torch

            torch_mod = _torch
        except Exception:
            torch_mod = None

    torch_dist_version = _detect_torch_dist_version(internal_dir, torch_mod)
    cuda_available = False
    cuda_usable = False
    gpu_name = ""
    gpu_capability = ""
    probe_reason = "PyTorch 未安装"
    arch_list: list[str] = []

    if torch_mod is not None:
        try:
            cuda_available = bool(torch_mod.cuda.is_available())
        except Exception:
            cuda_available = False
        try:
            arch_list = [str(x) for x in torch_mod.cuda.get_arch_list()]
        except Exception:
            arch_list = []
        if cuda_available:
            try:
                gpu_name = str(torch_mod.cuda.get_device_name(0) or "")
            except Exception:
                gpu_name = ""
            try:
                maj, min_ = torch_mod.cuda.get_device_capability(0)
                gpu_capability = f"sm_{int(maj)}{int(min_)}"
            except Exception:
                gpu_capability = ""
        cuda_usable, probe_reason = probe_cuda(torch_mod, force=True)

    supports_sm120 = ("sm_120" in arch_list) or ("cu128" in torch_dist_version.lower())
    writable = bool(internal_dir is not None and _dir_writable(root) and _dir_writable(internal_dir))
    pyz_locked, block_reason = (
        _check_pyz_compat(torch_mod, torch_dist_version) if frozen else (False, "")
    )
    can_upgrade_in_place = bool(
        frozen
        and os.name == "nt"
        and internal_dir is not None
        and writable
        and not block_reason
    )
    upgrade_available = bool(can_upgrade_in_place and not supports_sm120)
    upgrade_recommended = bool(upgrade_available and cuda_available and not cuda_usable)

    return CudaRuntimeInfo(
        is_frozen=frozen,
        internal_dir=internal_dir,
        can_upgrade_in_place=can_upgrade_in_place,
        torch_dist_version=torch_dist_version,
        supports_sm120=supports_sm120,
        cuda_available=cuda_available,
        cuda_usable=cuda_usable,
        gpu_name=gpu_name,
        gpu_capability=gpu_capability,
        probe_reason=probe_reason,
        upgrade_recommended=upgrade_recommended,
        upgrade_available=upgrade_available,
        pyz_locked=pyz_locked,
        in_place_block_reason=block_reason,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def _open_wheel_response(
    url: str,
    *,
    offset: int,
    timeout: float,
    allow_file: bool = False,
):
    safe_url = _validate_cuda_url(url, allow_file=allow_file)
    headers = {"User-Agent": "Whistle-CUDA-Updater/1.0"}
    if offset > 0:
        headers["Range"] = f"bytes={offset}-"
    req = urllib.request.Request(safe_url, headers=headers)
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler)
    return opener.open(req, timeout=timeout)


def _download_wheel_with_resume(
    base_url: str,
    spec: CudaWheelSpec,
    dest_path: Path,
    *,
    bytes_before: int,
    total_bytes: int,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    timeout: float = 30.0,
    allow_file: bool = False,
) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file():
        if progress_cb is not None:
            progress_cb(
                bytes_before + dest_path.stat().st_size,
                total_bytes,
                f"正在校验缓存 {spec.name}…",
            )
        if _sha256_file(dest_path) == spec.sha256.lower():
            return dest_path
        dest_path.unlink(missing_ok=True)

    part_path = dest_path.with_name(dest_path.name + ".part")
    candidates = [f"{base_url}/{spec.url_filename}"]
    if spec.local_filename != spec.url_filename:
        candidates.append(f"{base_url}/{spec.local_filename}")

    resp = None
    last_exc: Exception | None = None
    offset = part_path.stat().st_size if part_path.is_file() else 0

    for url in candidates:
        attempt_offset = offset
        for _ in range(2):
            try:
                resp = _open_wheel_response(
                    url,
                    offset=attempt_offset,
                    timeout=timeout,
                    allow_file=allow_file,
                )
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 416 and attempt_offset > 0:
                    if part_path.is_file():
                        if progress_cb is not None:
                            progress_cb(
                                bytes_before + part_path.stat().st_size,
                                total_bytes,
                                f"正在校验已下载的 {spec.name}…",
                            )
                        if _sha256_file(part_path) == spec.sha256.lower():
                            os.replace(part_path, dest_path)
                            return dest_path
                    part_path.unlink(missing_ok=True)
                    attempt_offset = 0
                    offset = 0
                    continue
                last_exc = exc
                if exc.code == 404:
                    break
                raise
            except urllib.error.URLError as exc:
                last_exc = exc
                break
        if resp is not None:
            offset = attempt_offset
            break

    if resp is None:
        raise RuntimeError(f"无法下载 {spec.name} 运行库：{last_exc}")

    try:
        with resp:
            status = getattr(resp, "status", 200)
            mode = "ab" if (offset > 0 and status == 206) else "wb"
            downloaded = offset if mode == "ab" else 0
            if mode == "wb" and part_path.exists():
                part_path.unlink(missing_ok=True)
            with part_path.open(mode) as out:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError("已取消下载")
                    chunk = resp.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        progress_cb(
                            bytes_before + downloaded,
                            total_bytes,
                            f"正在下载 {spec.name} 运行库…",
                        )
    except Exception:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("已取消下载") from None
        raise

    if progress_cb is not None:
        progress_cb(bytes_before + downloaded, total_bytes, f"正在校验 {spec.name} SHA-256…")
    actual_sha = _sha256_file(part_path)
    if actual_sha != spec.sha256.lower():
        part_path.unlink(missing_ok=True)
        raise ValueError(
            f"{spec.name} SHA-256 校验失败（期望 {spec.sha256[:12]}…，实际 {actual_sha[:12]}…）"
        )
    os.replace(part_path, dest_path)
    return dest_path


def _extract_wheel_safe(wheel_path: Path, payload_dir: Path, spec: CudaWheelSpec) -> None:
    payload_dir.mkdir(parents=True, exist_ok=True)
    payload_resolved = payload_dir.resolve()

    with zipfile.ZipFile(wheel_path, "r") as zf:
        members: list[tuple[zipfile.ZipInfo, Path]] = []
        matched_dist_dirs: set[str] = set()
        for info in zf.infolist():
            norm = info.filename.replace("\\", "/")
            while norm.startswith("./"):
                norm = norm[2:]
            if not norm:
                continue
            if norm.startswith("/") or ":" in norm.split("/")[0]:
                raise ValueError(f"运行库包包含非法路径：{info.filename}")
            parts = [p for p in norm.split("/") if p]
            if any(p == ".." for p in parts):
                raise ValueError(f"运行库包包含越界路径：{info.filename}")
            top = parts[0]
            allowed_pkg_dirs = {spec.package_dir, *spec.extra_package_dirs}
            is_pkg = top in allowed_pkg_dirs
            is_dist = top.startswith(spec.dist_info_prefix) and top.endswith(".dist-info")
            if not (is_pkg or is_dist):
                continue
            dest = (payload_dir / Path(*parts)).resolve()
            if dest != payload_resolved and payload_resolved not in dest.parents:
                raise ValueError(f"运行库包包含越界路径：{info.filename}")
            if is_dist:
                matched_dist_dirs.add(top)
            members.append((info, dest))

        for info, dest in members:
            if info.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst, _CHUNK_BYTES)

    if not (payload_dir / spec.package_dir).is_dir() or not matched_dist_dirs:
        raise ValueError(f"运行库包结构不完整：缺少 {spec.package_dir} 或 .dist-info")


def _cmd_quote(value: str | Path) -> str:
    return str(value).replace("%", "%%")


def _collect_swap_targets(
    specs: tuple[CudaWheelSpec, ...] = DEFAULT_CUDA_WHEEL_SPECS,
) -> tuple[list[str], list[str]]:
    pkg_dirs: list[str] = []
    dist_prefixes: list[str] = []
    for base_name in ("torch", "functorch", "torchgen", "torchvision"):
        if base_name not in pkg_dirs:
            pkg_dirs.append(base_name)
    for spec in specs:
        for d in (spec.package_dir, *spec.extra_package_dirs):
            if d and d not in pkg_dirs:
                pkg_dirs.append(d)
        if spec.dist_info_prefix and spec.dist_info_prefix not in dist_prefixes:
            dist_prefixes.append(spec.dist_info_prefix)
    for base_pref in ("torch-", "torchvision-"):
        if base_pref not in dist_prefixes:
            dist_prefixes.append(base_pref)
    return pkg_dirs, dist_prefixes


def write_apply_cuda_script(
    app_root: Path,
    payload_dir: Path,
    *,
    target_pid: int | None = None,
    relaunch_exe: Path | None = None,
    log_path: Path | None = None,
    specs: tuple[CudaWheelSpec, ...] = DEFAULT_CUDA_WHEEL_SPECS,
) -> Path:
    """Write a CRLF Windows batch script that atomically swaps CUDA libs after Whistle exits."""
    root = Path(app_root).resolve()
    stage_dir = root / CUDA_STAGE_DIR_NAME
    stage_dir.mkdir(parents=True, exist_ok=True)
    script_path = stage_dir / "apply_cuda_upgrade.cmd"
    internal_dir = root / "_internal"
    backup_dir = internal_dir / CUDA_BACKUP_DIR_NAME
    moved_log_path = stage_dir / "moved_in.txt"
    ready_json_path = stage_dir / "ready.json"
    resolved_payload = Path(payload_dir).resolve()
    resolved_log = (
        Path(log_path).resolve()
        if log_path is not None
        else (root / "data" / "logs" / "cuda-upgrade.log")
    )
    resolved_log.parent.mkdir(parents=True, exist_ok=True)
    pid_val = int(target_pid or 0)
    exe_str = _cmd_quote(Path(relaunch_exe).resolve()) if relaunch_exe is not None else ""
    pkg_dirs, dist_prefixes = _collect_swap_targets(specs)
    optional_pkg_dirs = [d for d in pkg_dirs if d != "torch"]

    lines = [
        "@echo off",
        "setlocal",
        "chcp 65001 >nul",
        "title Whistle - 正在升级 CUDA 12.8 运行库",
        f'set "INTERNAL={_cmd_quote(internal_dir)}"',
        f'set "PAYLOAD={_cmd_quote(resolved_payload)}"',
        f'set "BACKUP={_cmd_quote(backup_dir)}"',
        f'set "MOVED_LOG={_cmd_quote(moved_log_path)}"',
        f'set "READY={_cmd_quote(ready_json_path)}"',
        f'set "LOGFILE={_cmd_quote(resolved_log)}"',
        f'set "EXE={exe_str}"',
        "",
        'echo [%date% %time%] Start CUDA 12.8 runtime swap>>"%LOGFILE%"',
        "echo 正在等待 Whistle 主程序退出释放文件锁...",
    ]

    if pid_val > 0:
        lines.extend(
            [
                "for /L %%i in (1,1,30) do (",
                (
                    f'    tasklist /FI "PID eq {pid_val}" /FO CSV /NH 2>nul '
                    f'| findstr /C:",\\"{pid_val}\\"," >nul'
                ),
                "    if errorlevel 1 goto :do_swap",
                "    ping -n 2 127.0.0.1 >nul",
                ")",
                "goto :fail_timeout",
            ]
        )

    lines.extend(
        [
            ":do_swap",
            "echo 正在备份旧版运行库并切入 CUDA 12.8...",
            'if exist "%MOVED_LOG%" del /f /q "%MOVED_LOG%" >nul 2>nul',
            'if exist "%BACKUP%" rmdir /s /q "%BACKUP%"',
            'mkdir "%BACKUP%"',
            "if errorlevel 1 goto :fail_early",
        ]
    )

    for pkg_dir in pkg_dirs:
        lines.extend(
            [
                (
                    f'if exist "%INTERNAL%\\{pkg_dir}" '
                    f'move /y "%INTERNAL%\\{pkg_dir}" "%BACKUP%\\{pkg_dir}" >nul'
                ),
                "if errorlevel 1 goto :rollback",
            ]
        )

    for prefix in dist_prefixes:
        lines.extend(
            [
                f'for /d %%D in ("%INTERNAL%\\{prefix}*.dist-info") do (',
                '    move /y "%%~fD" "%BACKUP%\\%%~nxD" >nul',
                "    if errorlevel 1 goto :rollback",
                ")",
            ]
        )

    lines.extend(
        [
            "",
            'if not exist "%PAYLOAD%\\torch" goto :rollback',
            'call :move_in "torch"',
            "if errorlevel 1 goto :rollback",
        ]
    )
    for pkg_dir in optional_pkg_dirs:
        lines.extend(
            [
                f'if exist "%PAYLOAD%\\{pkg_dir}" (',
                f'    call :move_in "{pkg_dir}"',
                "    if errorlevel 1 goto :rollback",
                ")",
            ]
        )

    lines.extend(
        [
            'for /d %%D in ("%PAYLOAD%\\*.dist-info") do (',
            '    call :move_in "%%~nxD"',
            "    if errorlevel 1 goto :rollback",
            ")",
            "",
            'echo [%date% %time%] CUDA 12.8 swap succeeded>>"%LOGFILE%"',
            'rmdir /s /q "%BACKUP%" >nul 2>nul',
            'rmdir /s /q "%PAYLOAD%" >nul 2>nul',
            'del /f /q "%MOVED_LOG%" >nul 2>nul',
            'del /f /q "%READY%" >nul 2>nul',
            'if not "%EXE%"=="" start "" "%EXE%"',
            "exit /b 0",
            "",
            ":fail_timeout",
            (
                f'echo [%date% %time%] Timed out waiting for PID {pid_val}, '
                'aborting CUDA swap>>"%LOGFILE%"'
            ),
            "echo 等待 Whistle 主程序退出超时（30 秒），已中止替换。",
            'if not "%EXE%"=="" start "" "%EXE%"',
            "exit /b 2",
            "",
            ":fail_early",
            'echo [%date% %time%] Failed to create backup dir>>"%LOGFILE%"',
            'if not "%EXE%"=="" start "" "%EXE%"',
            "exit /b 1",
            "",
            ":rollback",
            'echo [%date% %time%] Swap failed, rolling back>>"%LOGFILE%"',
            'set "RB_ERR=0"',
            'if exist "%MOVED_LOG%" (',
            '    for /f "usebackq delims=" %%M in ("%MOVED_LOG%") do (',
            '        call :remove_moved_in "%%M"',
            "    )",
            ")",
            'for /d %%D in ("%BACKUP%\\*") do (',
            '    call :restore_backup "%%~nxD"',
            ")",
            'if "%RB_ERR%"=="0" (',
            '    rmdir /s /q "%BACKUP%" >nul 2>nul',
            '    del /f /q "%MOVED_LOG%" >nul 2>nul',
            ") else (",
            '    echo [%date% %time%] Rollback incomplete, backup dir preserved>>"%LOGFILE%"',
            ")",
            'if not "%EXE%"=="" start "" "%EXE%"',
            "exit /b 1",
            "",
            ":move_in",
            'set "ITEM=%~1"',
            'if exist "%INTERNAL%\\%ITEM%" exit /b 1',
            'move /y "%PAYLOAD%\\%ITEM%" "%INTERNAL%\\%ITEM%" >nul',
            "if errorlevel 1 exit /b 1",
            'echo %ITEM%>>"%MOVED_LOG%"',
            "exit /b 0",
            "",
            ":remove_moved_in",
            'set "RITEM=%~1"',
            'if "%RITEM%"=="" exit /b 0',
            'if not exist "%INTERNAL%\\%RITEM%" exit /b 0',
            'if not exist "%PAYLOAD%\\%RITEM%" (',
            '    move /y "%INTERNAL%\\%RITEM%" "%PAYLOAD%\\%RITEM%" >nul 2>nul',
            ")",
            'if exist "%INTERNAL%\\%RITEM%" rmdir /s /q "%INTERNAL%\\%RITEM%" >nul 2>nul',
            'if exist "%INTERNAL%\\%RITEM%" set "RB_ERR=1"',
            "exit /b 0",
            "",
            ":restore_backup",
            'set "NAME=%~1"',
            'if exist "%INTERNAL%\\%NAME%" rmdir /s /q "%INTERNAL%\\%NAME%" >nul 2>nul',
            'if exist "%INTERNAL%\\%NAME%" (',
            '    set "RB_ERR=1"',
            "    exit /b 1",
            ")",
            'move /y "%BACKUP%\\%NAME%" "%INTERNAL%\\%NAME%" >nul',
            'if errorlevel 1 set "RB_ERR=1"',
            "exit /b 0",
        ]
    )

    script_path.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))
    return script_path


def find_staged_cuda_upgrade(
    app_root: Path | None = None,
    *,
    expected_version: str = CUDA_UPGRADE_TARGET_VERSION,
) -> CudaStageResult | None:
    """Detect a previously downloaded & verified CUDA upgrade waiting for restart."""
    root = resolve_app_root(app_root).resolve()
    stage_dir = root / CUDA_STAGE_DIR_NAME
    ready_path = stage_dir / "ready.json"
    if not ready_path.is_file():
        return None
    try:
        data = json.loads(ready_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    target_ver = str(data.get("target_version") or "").strip()
    if not target_ver or (expected_version and target_ver != expected_version):
        return None

    stage_resolved = stage_dir.resolve()
    raw_payload = str(data.get("payload_dir") or "").strip()
    raw_script = str(data.get("script_path") or "").strip()
    payload_dir = Path(raw_payload).resolve() if raw_payload else (stage_resolved / "payload")
    script_path = (
        Path(raw_script).resolve()
        if raw_script
        else (stage_resolved / "apply_cuda_upgrade.cmd")
    )
    if stage_resolved not in payload_dir.parents or stage_resolved not in script_path.parents:
        return None
    if not (payload_dir / "torch").is_dir() or not script_path.is_file():
        return None
    return CudaStageResult(
        target_version=target_ver,
        stage_dir=stage_resolved,
        payload_dir=payload_dir,
        apply_script_path=script_path,
    )


def download_and_stage_cuda_upgrade(
    *,
    app_root: Path | None = None,
    base_url: str | None = None,
    specs: tuple[CudaWheelSpec, ...] = DEFAULT_CUDA_WHEEL_SPECS,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    target_pid: int | None = None,
    relaunch_exe: Path | None = None,
    torch_mod: Any | None = None,
    allow_local_file: bool | None = None,
) -> CudaStageResult:
    """Download, verify, extract, and stage cu128 PyTorch/TorchVision runtime."""
    root = resolve_app_root(app_root).resolve()
    internal_dir = root / "_internal"
    if not internal_dir.is_dir():
        raise FileNotFoundError(f"未找到便携版运行库目录：{internal_dir}")
    if not (_dir_writable(root) and _dir_writable(internal_dir)):
        raise PermissionError("当前程序目录不可写，无法原地升级 CUDA 运行库")

    eff_torch = torch_mod if torch_mod is not None else sys.modules.get("torch")
    if eff_torch is not None and (torch_mod is not None or is_frozen()):
        dist_ver = _detect_torch_dist_version(internal_dir, eff_torch)
        _pyz_locked, block_reason = _check_pyz_compat(eff_torch, dist_ver)
        if block_reason:
            raise RuntimeError(block_reason)

    resolved_base = resolve_cuda_wheel_base_url(base_url)
    allow_file = (
        bool(base_url is not None and os.environ.get("PYTEST_CURRENT_TEST"))
        if allow_local_file is None
        else bool(allow_local_file)
    )
    _validate_cuda_url(resolved_base, allow_file=allow_file)

    cache_dir = root / CUDA_CACHE_DIR_NAME
    stage_dir = root / CUDA_STAGE_DIR_NAME
    payload_dir = stage_dir / "payload"
    ready_path = stage_dir / "ready.json"

    cached_bytes = 0
    if cache_dir.is_dir():
        for spec in specs:
            for fname in (spec.local_filename, spec.local_filename + ".part"):
                cand = cache_dir / fname
                try:
                    if cand.is_file():
                        cached_bytes += cand.stat().st_size
                except OSError:
                    pass

    effective_min_free = max(0, int(min_free_bytes) - cached_bytes)
    free_bytes = shutil.disk_usage(root).free
    if free_bytes < effective_min_free:
        need_gb = effective_min_free / (1024**3)
        free_gb = free_bytes / (1024**3)
        raise OSError(
            f"磁盘可用空间不足（还需至少 {need_gb:.1f} GB，当前仅剩 {free_gb:.1f} GB）"
        )

    ready_path.unlink(missing_ok=True)
    if payload_dir.exists():
        shutil.rmtree(payload_dir)
    payload_dir.mkdir(parents=True, exist_ok=True)

    total_bytes = sum(max(1, int(s.approx_bytes)) for s in specs)
    done_before = 0
    downloaded_wheels: list[tuple[CudaWheelSpec, Path]] = []

    try:
        for spec in specs:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("已取消下载")
            wheel_path = cache_dir / spec.local_filename
            _download_wheel_with_resume(
                resolved_base,
                spec,
                wheel_path,
                bytes_before=done_before,
                total_bytes=total_bytes,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                allow_file=allow_file,
            )
            done_before += max(int(spec.approx_bytes), wheel_path.stat().st_size)
            downloaded_wheels.append((spec, wheel_path))

        for spec, wheel_path in downloaded_wheels:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("已取消下载")
            if progress_cb is not None:
                progress_cb(total_bytes, total_bytes, f"正在解压 {spec.name} 运行库…")
            _extract_wheel_safe(wheel_path, payload_dir, spec)
    except Exception:
        shutil.rmtree(payload_dir, ignore_errors=True)
        ready_path.unlink(missing_ok=True)
        raise

    for _, wheel_path in downloaded_wheels:
        wheel_path.unlink(missing_ok=True)
    try:
        if cache_dir.is_dir() and not any(cache_dir.iterdir()):
            cache_dir.rmdir()
    except OSError:
        pass

    script_path = write_apply_cuda_script(
        root,
        payload_dir,
        target_pid=target_pid if target_pid is not None else os.getpid(),
        relaunch_exe=relaunch_exe,
        specs=specs,
    )
    ready_path.write_text(
        json.dumps(
            {
                "target_version": CUDA_UPGRADE_TARGET_VERSION,
                "payload_dir": str(payload_dir),
                "script_path": str(script_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return CudaStageResult(
        target_version=CUDA_UPGRADE_TARGET_VERSION,
        stage_dir=stage_dir,
        payload_dir=payload_dir,
        apply_script_path=script_path,
    )


def launch_apply_cuda_script(script_path: Path) -> None:
    """Launch the staged swap script in a detached console window before exiting Whistle."""
    resolved = str(Path(script_path).resolve())
    if os.name == "nt":
        # cmd.exe /c strips a single outer quote pair, breaking paths with '&' or spaces.
        # Doubled outer quotes preserve the exact script path reliably.
        cmdline = f'cmd.exe /c ""{resolved}""'
        flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        subprocess.Popen(cmdline, creationflags=flags)  # noqa: S603
        return
    subprocess.Popen(["cmd.exe", "/c", resolved])  # noqa: S603


__all__ = [
    "CUDA_BACKUP_DIR_NAME",
    "CUDA_CACHE_DIR_NAME",
    "CUDA_STAGE_DIR_NAME",
    "CUDA_UPGRADE_MIN_DRIVER",
    "CUDA_UPGRADE_TARGET_VERSION",
    "DEFAULT_CUDA_WHEEL_BASE_URL",
    "DEFAULT_CUDA_WHEEL_SPECS",
    "DEFAULT_MIN_FREE_BYTES",
    "CudaRuntimeInfo",
    "CudaStageResult",
    "CudaWheelSpec",
    "download_and_stage_cuda_upgrade",
    "find_staged_cuda_upgrade",
    "inspect_cuda_runtime",
    "launch_apply_cuda_script",
    "resolve_cuda_wheel_base_url",
    "write_apply_cuda_script",
]
