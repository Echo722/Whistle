"""Entry point for ``python -m audiosearch.browser`` and frozen executable."""

from __future__ import annotations

import argparse
import faulthandler
import importlib
import json
import os
import sys
import threading
import traceback
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from audiosearch.browser.runtime_paths import (
    default_db_path,
    is_frozen,
    resolve_app_icon_path,
)
from audiosearch.browser.single_instance import (
    SingleInstanceGuard,
    notify_existing_instance,
)
from audiosearch.browser.startup_perf import STARTUP_LOG_FILENAME, StartupProfiler
from audiosearch.browser.updater import restore_patch_boot_sentinel_if_pending


def _install_crash_logging(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    crash_file = log_path.open("a", encoding="utf-8", buffering=1)
    faulthandler.enable(file=crash_file, all_threads=True)

    prev_sys_hook = sys.excepthook
    prev_thread_hook = threading.excepthook

    def _log_exc(prefix: str, exc_type, exc_value, exc_tb) -> None:
        ts = datetime.now().isoformat(timespec="seconds")
        try:
            crash_file.write(f"\n[{ts}] {prefix}\n")
            traceback.print_exception(exc_type, exc_value, exc_tb, file=crash_file)
            crash_file.flush()
        except OSError:
            pass

    def _sys_hook(exc_type, exc_value, exc_tb) -> None:
        _log_exc("Uncaught exception", exc_type, exc_value, exc_tb)
        prev_sys_hook(exc_type, exc_value, exc_tb)

    def _thread_hook(args: threading.ExceptHookArgs) -> None:
        name = args.thread.name if args.thread is not None else "unknown"
        _log_exc(f"Uncaught thread exception ({name})", args.exc_type, args.exc_value, args.exc_traceback)
        prev_thread_hook(args)

    sys.excepthook = _sys_hook
    threading.excepthook = _thread_hook

    def _cleanup() -> None:
        sys.excepthook = prev_sys_hook
        threading.excepthook = prev_thread_hook
        try:
            faulthandler.disable()
        except Exception:
            pass
        try:
            crash_file.close()
        except OSError:
            pass

    return _cleanup


def run_smoke_test(db_path: Path | None = None) -> tuple[int, dict[str, Any]]:
    """Verify bundled resources, SQLite store, audio stack, and optional AI runtime."""
    from audiosearch.browser.reaper_setup import (
        find_bundled_similar_script,
        find_bundled_spot_script,
    )
    from audiosearch.library.store import LibraryStore

    resolved_db = Path(db_path) if db_path is not None else default_db_path()
    report: dict[str, Any] = {
        "frozen": is_frozen(),
        "db_path": str(resolved_db),
        "store_ok": False,
        "reaper_script": False,
        "app_icon": False,
        "core": {},
        "ai": {},
    }

    try:
        store = LibraryStore(resolved_db)
        _ = store.total_file_count()
        store.close()
        report["store_ok"] = True
    except Exception as exc:
        report["store_error"] = f"{type(exc).__name__}: {exc}"

    spot_script = find_bundled_spot_script()
    similar_script = find_bundled_similar_script()
    report["reaper_script"] = bool(
        spot_script is not None
        and spot_script.is_file()
        and similar_script is not None
        and similar_script.is_file()
    )

    icon_path = resolve_app_icon_path()
    report["app_icon"] = bool(icon_path is not None and icon_path.is_file())

    core_mods = (
        "PySide6",
        "sounddevice",
        "soundfile",
        "pedalboard",
        "mutagen",
        "av",
        "whistle_cli",
    )
    for mod in core_mods:
        try:
            importlib.import_module(mod)
            report["core"][mod] = True
        except Exception as exc:
            report["core"][mod] = f"{type(exc).__name__}: {exc}"

    for mod in ("torch", "torchvision", "transformers", "open_clip", "soxr"):
        try:
            imported = importlib.import_module(mod)
            if mod == "torch":
                ver = str(getattr(imported, "__version__", "") or "")
                report["ai"]["torch_ok"] = True
                report["ai"]["torch_version"] = ver
                report["ai"]["torch"] = ver or True
                try:
                    report["ai"]["cuda_available"] = bool(imported.cuda.is_available())
                except Exception:
                    report["ai"]["cuda_available"] = False
                try:
                    from audiosearch.inference.runtime import probe_cuda

                    cuda_usable, probe_reason = probe_cuda(imported, force=True)
                    report["ai"]["cuda_usable"] = bool(cuda_usable)
                    if not cuda_usable:
                        report["ai"]["cuda_probe_reason"] = probe_reason
                except Exception as exc:
                    report["ai"]["cuda_usable"] = False
                    report["ai"]["cuda_probe_reason"] = f"{type(exc).__name__}: {exc}"
                try:
                    report["ai"]["cuda_arch_list"] = list(imported.cuda.get_arch_list())
                except Exception:
                    report["ai"]["cuda_arch_list"] = []
            else:
                report["ai"][mod] = True
        except Exception as exc:
            err_text = f"{type(exc).__name__}: {exc}"
            if mod == "torch":
                report["ai"]["torch_ok"] = False
                report["ai"]["torch_version"] = ""
                report["ai"]["torch_error"] = err_text
                report["ai"]["torch"] = err_text
            else:
                report["ai"][mod] = err_text

    core_all_ok = (
        report["store_ok"]
        and report["reaper_script"]
        and all(v is True for v in report["core"].values())
    )
    return (0 if core_all_ok else 1), report


_CRITICAL_WRITE_THREAD_NAMES = frozenset({"WhistleWriteBack", "WhistleUndoWriteBack"})


def _active_critical_write_threads() -> list[threading.Thread]:
    main_th = threading.main_thread()
    return [
        th
        for th in threading.enumerate()
        if th is not main_th
        and th.is_alive()
        and str(th.name or "") in _CRITICAL_WRITE_THREAD_NAMES
    ]


def _has_lingering_exit_blockers(window: Any | None = None) -> bool:
    """Return True if background threads or Qt pool workers would stall interpreter exit."""
    if _active_critical_write_threads():
        return False
    if window is not None and bool(getattr(window, "has_lingering_workers", False)):
        return True
    if "PySide6.QtCore" in sys.modules:
        try:
            from PySide6.QtCore import QThreadPool

            if QThreadPool.globalInstance().activeThreadCount() > 0:
                return True
        except Exception:
            pass
    main_th = threading.main_thread()
    for th in threading.enumerate():
        if th is main_th or not th.is_alive():
            continue
        name = str(th.name or "")
        if not th.daemon:
            return True
        if name.startswith(("ThreadPoolExecutor-", "AudioSearchAiWorker")):
            return True
    return False


def launch_browser(
    *,
    db_path: Path | None = None,
    add_root: Path | None = None,
    similar_request: dict[str, Any] | None = None,
    no_focus: bool = False,
    argv: list[str] | None = None,
    fast_exit_if_lingering: bool = True,
    single_instance: bool = True,
    startup_profiler: StartupProfiler | None = None,
) -> int:
    resolved_db = Path(db_path).resolve() if db_path is not None else default_db_path().resolve()
    profiler = startup_profiler or StartupProfiler(
        log_path=resolved_db.parent / "logs" / STARTUP_LOG_FILENAME,
        enabled=not bool(sys.modules.get("pytest")),
    )
    profiler.set_log_path(resolved_db.parent / "logs" / STARTUP_LOG_FILENAME)
    profiler.mark("launch_enter")

    guard: SingleInstanceGuard | None = None
    if single_instance:
        guard = SingleInstanceGuard(resolved_db)
        if not guard.try_acquire():
            notify_existing_instance(
                resolved_db,
                add_root=add_root,
                similar_request=similar_request,
                no_focus=no_focus,
            )
            return 0
    profiler.mark("single_instance_ok")

    log_path = resolved_db.parent / "logs" / "browser-crash.log"
    cleanup: Callable[[], None] | None = None
    window: Any | None = None
    force_exit = False
    rc = 0
    try:
        cleanup = _install_crash_logging(log_path)
        from PySide6.QtCore import QObject, Signal

        from audiosearch.browser.main_window import BrowserWindow, create_app

        profiler.mark("import_main_window")
        app = create_app(argv)
        profiler.mark("create_app")
        window = BrowserWindow(
            db_path=resolved_db,
            startup_profiler=profiler,
            on_before_restart=guard.release if guard is not None else None,
        )

        class _ActivateBridge(QObject):
            activated = Signal(object)

        activate_bridge = _ActivateBridge(window)

        def _handle_activate(payload: object) -> None:
            if window is None or getattr(window, "_closing", False):
                return
            is_dict = isinstance(payload, dict)
            req_no_focus = bool(is_dict and payload.get("no_focus"))
            if not req_no_focus:
                window.bring_to_front()
            if is_dict:
                raw_root = str(payload.get("add_root") or "").strip()
                if raw_root:
                    window.add_and_scan_root(Path(raw_root))
                raw_sim = payload.get("find_similar")
                if isinstance(raw_sim, dict) and str(raw_sim.get("path") or "").strip():
                    window.handle_external_similar_request(raw_sim)

        activate_bridge.activated.connect(_handle_activate)
        window.show()
        if guard is not None:
            try:
                hwnd = int(window.winId()) if sys.platform == "win32" else 0
            except Exception:
                hwnd = 0
            guard.register_window(
                hwnd=hwnd,
                on_activate=lambda payload: activate_bridge.activated.emit(payload),
            )
        if add_root is not None:
            window.add_and_scan_root(add_root)
        if similar_request and str(similar_request.get("path") or "").strip():
            window.handle_external_similar_request(similar_request)
        rc = int(app.exec())
        for th in _active_critical_write_threads():
            th.join()
        force_exit = bool(fast_exit_if_lingering and _has_lingering_exit_blockers(window))
        return rc
    finally:
        if guard is not None:
            guard.release()
        if cleanup is not None:
            cleanup()
        if force_exit:
            for stream in (sys.stdout, sys.stderr):
                if stream is not None:
                    try:
                        stream.flush()
                    except Exception:
                        pass
            os._exit(rc)


def main(argv: list[str] | None = None) -> int:
    eff_argv = list(sys.argv[1:] if argv is None else argv)
    if eff_argv and eff_argv[0] == "--worker-daemon":
        restore_patch_boot_sentinel_if_pending()
        from audiosearch.agent.ipc_worker import run_headless_worker_cli

        return run_headless_worker_cli(eff_argv[1:])
    if len(eff_argv) >= 3 and eff_argv[0] == "--cli-redirect":
        restore_patch_boot_sentinel_if_pending()
        out_p, err_p = Path(eff_argv[1]), Path(eff_argv[2])
        from whistle_cli.cli import main as whistle_cli_main

        in_file_raw = os.environ.get("WHISTLE_CLI_STDIN_FILE", "").strip()
        in_p = Path(in_file_raw) if in_file_raw else None
        in_fh = None
        old_out, old_err, old_in = sys.stdout, sys.stderr, sys.stdin
        try:
            if in_p is not None and in_p.is_file():
                in_fh = in_p.open("r", encoding="utf-8", errors="replace")
                sys.stdin = in_fh
            with (
                out_p.open("w", encoding="utf-8", errors="replace") as out_fh,
                err_p.open("w", encoding="utf-8", errors="replace") as err_fh,
            ):
                sys.stdout, sys.stderr = out_fh, err_fh
                return int(whistle_cli_main(eff_argv[3:]))
        finally:
            sys.stdout, sys.stderr, sys.stdin = old_out, old_err, old_in
            if in_fh is not None:
                try:
                    in_fh.close()
                except OSError:
                    pass

    parser = argparse.ArgumentParser(prog="audiosearch-browser")
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--add-root", type=Path, default=None)
    parser.add_argument("--similar", type=Path, default=None)
    parser.add_argument("--similar-start", type=float, default=None)
    parser.add_argument("--similar-end", type=float, default=None)
    parser.add_argument("--no-focus", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(eff_argv)

    if args.db is not None:
        db_path = args.db
    elif args.data_dir is not None:
        db_path = args.data_dir / "library.sqlite3"
    else:
        db_path = default_db_path()

    if args.smoke_test:
        restore_patch_boot_sentinel_if_pending()
        code, report = run_smoke_test(db_path)
        print(json.dumps(report, ensure_ascii=False))
        return code

    similar_req: dict[str, Any] | None = None
    if args.similar is not None:
        similar_req = {
            "path": str(args.similar.resolve()),
            "start_sec": args.similar_start,
            "end_sec": args.similar_end,
            "mode": "cli",
        }

    return launch_browser(
        db_path=db_path,
        add_root=args.add_root,
        similar_request=similar_req,
        no_focus=bool(args.no_focus),
        argv=[],
    )


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
