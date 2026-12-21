"""PyInstaller frozen entry point for Whistle desktop client with hot-patch loader & rollback."""

from __future__ import annotations

import ctypes
import hashlib
import json
import multiprocessing
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

_RUNTIME_ABI = 2
_PATCH_DIR_NAME = "app_patch"
_PATCH_PREV_DIR_NAME = "app_patch.prev"
_PATCH_FAILED_DIR_NAME = "app_patch.failed"
_MANIFEST_NAME = "patch_manifest.json"
_SENTINEL_NAME = ".boot_attempt"

_ERROR_ALREADY_EXISTS = 183
_EVENT_MODIFY_STATE = 0x0002
_SW_RESTORE = 9
_NON_GUI_FLAGS = {"--smoke-test", "-h", "--help"}
_NON_GUI_SUBMODES = {"--worker-daemon", "--cli-redirect"}


def _set_windows_app_id() -> None:
    if os.name != "nt":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Whistle.Desktop.1")
    except Exception:
        pass


def _is_non_gui_argv(argv: list[str]) -> bool:
    if not argv:
        return False
    if argv[0] in _NON_GUI_SUBMODES:
        return True
    return any(arg in _NON_GUI_FLAGS for arg in argv)


def _dir_is_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".audiosearch_write_probe.{os.getpid()}"
        probe.write_bytes(b"1")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _resolve_gui_db_and_root(exe_dir: Path, argv: list[str]) -> tuple[Path, Path | None]:
    db_arg: str | None = None
    data_dir_arg: str | None = None
    add_root_arg: str | None = None

    idx = 0
    while idx < len(argv):
        tok = argv[idx]
        if tok == "--db" and idx + 1 < len(argv):
            db_arg = argv[idx + 1]
            idx += 2
            continue
        if tok.startswith("--db="):
            db_arg = tok.split("=", 1)[1]
            idx += 1
            continue
        if tok == "--data-dir" and idx + 1 < len(argv):
            data_dir_arg = argv[idx + 1]
            idx += 2
            continue
        if tok.startswith("--data-dir="):
            data_dir_arg = tok.split("=", 1)[1]
            idx += 1
            continue
        if tok == "--add-root" and idx + 1 < len(argv):
            add_root_arg = argv[idx + 1]
            idx += 2
            continue
        if tok.startswith("--add-root="):
            add_root_arg = tok.split("=", 1)[1]
            idx += 1
            continue
        idx += 1

    add_root = Path(add_root_arg).resolve() if add_root_arg else None
    if db_arg:
        return Path(db_arg).resolve(), add_root
    if data_dir_arg:
        return (Path(data_dir_arg) / "library.sqlite3").resolve(), add_root

    env_dir = os.environ.get("AUDIOSEARCH_DATA_DIR", "").strip()
    if env_dir:
        return (Path(env_dir).expanduser() / "library.sqlite3").resolve(), add_root

    if getattr(sys, "frozen", False):
        data_dir = exe_dir / "data"
        probe_target = data_dir if data_dir.is_dir() else exe_dir
        if _dir_is_writable(probe_target):
            return (data_dir / "library.sqlite3").resolve(), add_root
        if os.name == "nt":
            base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
            return (Path(base) / "AudioSearchTool" / "data" / "library.sqlite3").resolve(), add_root
        fallback_db = Path.home() / ".local" / "share" / "AudioSearchTool" / "library.sqlite3"
        return fallback_db.resolve(), add_root

    return (Path(".local") / "library.sqlite3").resolve(), add_root


def _instance_key_for_db(db_path: Path) -> str:
    resolved = str(Path(db_path).resolve())
    norm = resolved.casefold() if os.name == "nt" else resolved
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _notify_existing_gui_early(db_path: Path, key: str, add_root: Path | None) -> None:
    ipc_dir = Path(db_path).resolve().parent / "ipc"
    req_path = ipc_dir / "desktop.activate.json"
    info_path = ipc_dir / "desktop.instance.json"
    payload: dict[str, object] = {"requested_at": time.time(), "sender_pid": os.getpid()}
    if add_root is not None:
        payload["add_root"] = str(add_root)
    try:
        ipc_dir.mkdir(parents=True, exist_ok=True)
        tmp = req_path.with_name(f".{req_path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, req_path)
    except OSError:
        pass

    if os.name != "nt":
        return

    try:
        info = None
        deadline = time.monotonic() + 0.2
        while time.monotonic() < deadline:
            if info_path.is_file():
                try:
                    raw = json.loads(info_path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict) and int(raw.get("hwnd") or 0):
                        info = raw
                        break
                except (OSError, ValueError, TypeError, json.JSONDecodeError):
                    pass
            time.sleep(0.025)
        if info is not None:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            pid = int(info.get("pid") or 0)
            hwnd = int(info.get("hwnd") or 0)
            hwnd_ok = False
            if hwnd > 0 and pid > 0:
                owner_pid = ctypes.c_ulong(0)
                tid = user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner_pid))
                hwnd_ok = bool(tid and int(owner_pid.value) == pid)
            if hwnd_ok:
                user32.AllowSetForegroundWindow(pid)
                if user32.IsIconic(hwnd):
                    user32.ShowWindow(hwnd, _SW_RESTORE)
                user32.SetForegroundWindow(hwnd)
    except Exception:
        pass

    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        ev = k32.OpenEventW(_EVENT_MODIFY_STATE, False, f"Local\\WhistleActivate_{key}")
        if ev:
            try:
                k32.SetEvent(ev)
            finally:
                k32.CloseHandle(ev)
    except Exception:
        pass


def _acquire_gui_mutex_early(db_path: Path, add_root: Path | None) -> bool:
    """Acquire per-library Win32 mutex before touching patch sentinels.

    Returns ``True`` if this process owns the lock (or on non-Windows), ``False`` if an
    existing GUI instance was notified and this secondary launch should exit cleanly.
    """
    if os.name != "nt":
        return True
    key = _instance_key_for_db(db_path)
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        ctypes.set_last_error(0)
        handle = k32.CreateMutexW(None, False, f"Local\\WhistleDesktop_{key}")
        err = ctypes.get_last_error()
        if not handle:
            return True
        if err == _ERROR_ALREADY_EXISTS:
            k32.CloseHandle(handle)
            _notify_existing_gui_early(db_path, key, add_root)
            return False
        sys._whistle_early_mutex = (key, int(handle))  # type: ignore[attr-defined]
        try:
            (Path(db_path).resolve().parent / "ipc" / "desktop.instance.json").unlink(
                missing_ok=True
            )
        except OSError:
            pass
        return True
    except Exception:
        return True


def _release_unconsumed_early_mutex() -> None:
    early = getattr(sys, "_whistle_early_mutex", None)
    if isinstance(early, tuple) and len(early) == 2 and early[1]:
        try:
            delattr(sys, "_whistle_early_mutex")
        except AttributeError:
            pass
        if os.name == "nt":
            try:
                ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(int(early[1]))
            except Exception:
                pass


def _rename_dir_with_retry(
    src: Path,
    dst: Path,
    *,
    attempts: int = 12,
    base_delay: float = 0.05,
) -> None:
    """Retry transient Windows directory locks during launcher rollback swaps."""
    for idx in range(attempts):
        try:
            src.rename(dst)
            return
        except PermissionError:
            if idx + 1 >= attempts:
                raise
            time.sleep(base_delay * (idx + 1))


def _rollback_patch_dirs(exe_dir: Path) -> None:
    patch_dir = exe_dir / _PATCH_DIR_NAME
    prev_dir = exe_dir / _PATCH_PREV_DIR_NAME
    failed_dir = exe_dir / _PATCH_FAILED_DIR_NAME
    if failed_dir.exists():
        shutil.rmtree(failed_dir, ignore_errors=True)
    if patch_dir.exists():
        try:
            _rename_dir_with_retry(patch_dir, failed_dir)
        except OSError:
            shutil.rmtree(patch_dir, ignore_errors=True)
    if prev_dir.exists():
        try:
            _rename_dir_with_retry(prev_dir, patch_dir)
        except OSError:
            pass


def _prepare_patch_sys_path(
    exe_dir: Path,
    *,
    runtime_abi: int = _RUNTIME_ABI,
    touch_boot_sentinel: bool = True,
) -> Path | None:
    """Activate ``exe_dir/app_patch`` on ``sys.path`` if valid and auto-rollback on failed boot."""
    os.environ["WHISTLE_LAUNCHER_TOUCHED_SENTINEL"] = "1" if touch_boot_sentinel else "0"
    patch_dir = exe_dir / _PATCH_DIR_NAME
    if not patch_dir.is_dir():
        return None

    if touch_boot_sentinel:
        sentinel = patch_dir / _SENTINEL_NAME
        if sentinel.is_file():
            try:
                state = sentinel.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                state = "1"
            if state == "1":
                # Previous startup with this patch crashed before marking healthy -> rollback once.
                _rollback_patch_dirs(exe_dir)
                if not patch_dir.is_dir():
                    return None
            else:
                try:
                    sentinel.write_text("1", encoding="utf-8")
                except OSError:
                    pass

    manifest_path = patch_dir / _MANIFEST_NAME
    if not (patch_dir / "audiosearch" / "__init__.py").is_file() or not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if int(manifest.get("min_runtime_abi") or 1) > runtime_abi:
            return None
    except (OSError, ValueError, TypeError):
        return None

    patch_str = str(patch_dir)
    if patch_str not in sys.path:
        sys.path.insert(0, patch_str)
    os.environ["WHISTLE_PATCH_DIR"] = patch_str
    return patch_dir


def _run_with_patch_fallback(argv: list[str] | None = None) -> int:
    os.environ.setdefault("WHISTLE_LAUNCH_MONO", str(time.perf_counter()))
    os.environ.pop("WHISTLE_BOOT_HEALTHY", None)
    eff_argv = list(sys.argv[1:] if argv is None else argv)
    exe_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path.cwd()
    is_gui = not _is_non_gui_argv(eff_argv)

    if is_gui:
        db_path, add_root = _resolve_gui_db_and_root(exe_dir, eff_argv)
        if not _acquire_gui_mutex_early(db_path, add_root):
            return 0

    try:
        active_patch = (
            _prepare_patch_sys_path(exe_dir, touch_boot_sentinel=is_gui)
            if getattr(sys, "frozen", False)
            else None
        )
        try:
            from audiosearch.browser.__main__ import main

            return main(eff_argv)
        except Exception:
            boot_healthy = os.environ.get("WHISTLE_BOOT_HEALTHY") == "1"
            if active_patch is not None and is_gui and not boot_healthy:
                patch_str = str(active_patch)
                while patch_str in sys.path:
                    sys.path.remove(patch_str)
                for mod_name in [
                    k for k in sys.modules if k == "audiosearch" or k.startswith("audiosearch.")
                ]:
                    sys.modules.pop(mod_name, None)
                os.environ.pop("WHISTLE_PATCH_DIR", None)
                _rollback_patch_dirs(exe_dir)
                from audiosearch.browser.__main__ import main

                return main(eff_argv)
            raise
    finally:
        _release_unconsumed_early_mutex()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    _set_windows_app_id()
    raise SystemExit(_run_with_patch_fallback())
