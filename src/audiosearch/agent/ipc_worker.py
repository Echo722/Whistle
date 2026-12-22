"""Zero-port File IPC worker for whistle-cli (embedded in BrowserWindow or headless on-demand).

Uses the exact same firewall-free atomic JSON file exchange philosophy as ``reaper-cli``:
clients write ``<id>.req.json`` via ``os.replace`` into ``<data_dir>/ipc/`` and read ``.res.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from audiosearch.agent.search_service import WhistleAgentService

IPC_DIRNAME = "ipc"
HEARTBEAT_FILENAME = "worker.heartbeat.json"
DEFAULT_IDLE_TIMEOUT_SEC = 1200.0  # 20 minutes
POLL_INTERVAL_SEC = 0.02  # 20 ms
HEARTBEAT_INTERVAL_SEC = 2.0
_VALID_REQ_ID_RE = re.compile(r"\A[A-Za-z0-9_-]+\Z")


def ipc_dir_for_db(db_path: str | Path) -> Path:
    return Path(db_path).resolve().parent / IPC_DIRNAME


def _atomic_write_json(
    dst: Path, payload: dict[str, Any], *, indent: int | None = None
) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=indent, ensure_ascii=False), encoding="utf-8")
        for attempt in range(6):
            try:
                os.replace(tmp, dst)
                return
            except PermissionError:
                if os.name != "nt" or attempt == 5:
                    raise
                time.sleep(0.02 * (attempt + 1))
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid)
        )
        if not handle:
            return False
        try:
            code = ctypes.c_ulong(0)
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok and code.value == STILL_ACTIVE)
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def read_live_heartbeat(ipc_dir: Path, *, max_age_sec: float = 8.0) -> dict[str, Any] | None:
    hb_path = ipc_dir / HEARTBEAT_FILENAME
    if not hb_path.is_file():
        return None
    try:
        data = json.loads(hb_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        pid = int(data.get("pid") or 0)
        hb_ts = float(data.get("heartbeat_at") or 0.0)
        if (time.time() - hb_ts) > max_age_sec:
            return None
        if not _pid_is_alive(pid):
            return None
        return data
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _request_headless_yield(ipc_dir: Path, timeout: float = 2.5) -> None:
    """Ask a running headless worker to shut down so Desktop Whistle can take over IPC cleanly."""
    hb = read_live_heartbeat(ipc_dir)
    if hb is None or hb.get("owner") != "headless":
        return
    req_id = f"yield_{uuid.uuid4().hex}"
    req_path = ipc_dir / f"{req_id}.req.json"
    res_path = ipc_dir / f"{req_id}.res.json"
    try:
        _atomic_write_json(
            req_path, {"id": req_id, "action": "shutdown", "reason": "yield_to_desktop"}
        )
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if res_path.is_file():
                res_path.unlink(missing_ok=True)
                break
            if read_live_heartbeat(ipc_dir) is None:
                break
            time.sleep(0.03)
    except OSError:
        pass
    finally:
        req_path.unlink(missing_ok=True)
        res_path.unlink(missing_ok=True)


class WhistleIpcServer:
    """Background File IPC loop serving ``whistle-cli`` requests."""

    def __init__(
        self,
        service: WhistleAgentService,
        *,
        ipc_dir: Path | None = None,
        idle_timeout_sec: float | None = None,
    ) -> None:
        self.service = service
        self.ipc_dir = ipc_dir if ipc_dir is not None else ipc_dir_for_db(service.db_path)
        self.idle_timeout_sec = idle_timeout_sec
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_at = time.time()
        self._last_activity = time.monotonic()

    def _sweep_stale_files(self, max_age_sec: float = 300.0) -> None:
        if not self.ipc_dir.is_dir():
            return
        now = time.time()
        for p in self.ipc_dir.iterdir():
            if p.name == HEARTBEAT_FILENAME:
                continue
            if p.suffix in (".json", ".tmp"):
                try:
                    if (now - p.stat().st_mtime) > max_age_sec:
                        p.unlink(missing_ok=True)
                except OSError:
                    pass

    def _write_heartbeat(self) -> None:
        payload = {
            "pid": os.getpid(),
            "owner": self.service.owner,
            "db_path": str(self.service.db_path),
            "started_at": self._started_at,
            "heartbeat_at": time.time(),
            "idle_timeout_sec": self.idle_timeout_sec,
            "models_loaded": self.service.loaded_models(),
        }
        try:
            _atomic_write_json(self.ipc_dir / HEARTBEAT_FILENAME, payload)
        except OSError:
            pass

    def _remove_own_heartbeat(self) -> None:
        hb_path = self.ipc_dir / HEARTBEAT_FILENAME
        try:
            if hb_path.is_file():
                data = json.loads(hb_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and int(data.get("pid") or -1) == os.getpid():
                    hb_path.unlink(missing_ok=True)
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    def _dispatch(self, action: str, params: dict[str, Any]) -> Any:
        if action == "ping":
            return {
                "pong": True,
                "pid": os.getpid(),
                "owner": self.service.owner,
                "db_path": str(self.service.db_path),
                "models_loaded": self.service.loaded_models(),
            }
        if action == "status":
            return self.service.get_status()
        if action == "search":
            return self.service.search(params)
        if action == "similar":
            return self.service.find_similar(params)
        if action == "inspect":
            return self.service.inspect_items(params)
        if action == "preview":
            return self.service.prepare_previews(params)
        if action == "audition":
            return self.service.prepare_audition(params)
        if action == "unload_models":
            if self.service.owner == "headless":
                self.service.unload_gpu_models()
                return {"unloaded": True}
            return {"unloaded": False, "note": "desktop instance manages its own AI lifecycle"}
        if action == "shutdown":
            if self.service.owner == "headless":
                self._stop_event.set()
                return {"shutting_down": True}
            return {
                "shutting_down": False,
                "note": "desktop IPC stays active while Whistle window is open",
            }
        raise ValueError(f"Unknown IPC action: {action!r}")

    def _resolve_safe_res_path(self, req_id: str) -> Path | None:
        if not _VALID_REQ_ID_RE.fullmatch(req_id):
            return None
        try:
            ipc_root = self.ipc_dir.resolve()
            res_path = (ipc_root / f"{req_id}.res.json").resolve()
        except OSError:
            return None
        if res_path.parent != ipc_root:
            return None
        return res_path

    def _process_one_request(self, req_path: Path) -> bool:
        try:
            raw = req_path.read_text(encoding="utf-8")
        except OSError:
            return False
        except UnicodeDecodeError:
            try:
                req_path.unlink(missing_ok=True)
            except OSError:
                pass
            return False

        try:
            req = json.loads(raw)
        except (json.JSONDecodeError, RecursionError):
            try:
                req_path.unlink(missing_ok=True)
            except OSError:
                pass
            return False

        try:
            req_path.unlink()
        except OSError:
            # Another worker or caller already claimed/cleaned it.
            return False

        if not isinstance(req, dict):
            stem_id = req_path.stem.removesuffix(".req")
            res_path = self._resolve_safe_res_path(stem_id)
            if res_path is not None:
                try:
                    _atomic_write_json(
                        res_path,
                        {
                            "id": stem_id,
                            "ok": False,
                            "result": None,
                            "error": "ValueError: IPC request payload must be a JSON object",
                        },
                    )
                except OSError:
                    pass
            return False

        raw_id = req.get("id")
        if raw_id is None or raw_id == "":
            req_id = req_path.stem.removesuffix(".req")
        elif isinstance(raw_id, str):
            req_id = raw_id
        else:
            return False

        res_path = self._resolve_safe_res_path(req_id)
        if res_path is None:
            return False

        action = str(req.get("action") or "")
        params = req.get("params") if isinstance(req.get("params"), dict) else {}
        self._last_activity = time.monotonic()

        try:
            result = self._dispatch(action, params)
            resp = {"id": req_id, "ok": True, "result": result, "error": None}
        except Exception as exc:
            resp = {
                "id": req_id,
                "ok": False,
                "result": None,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=5),
            }
        try:
            _atomic_write_json(res_path, resp)
        except OSError:
            pass
        self._write_heartbeat()
        return True

    def serve_forever(self) -> None:
        self.ipc_dir.mkdir(parents=True, exist_ok=True)
        if self.service.owner == "desktop":
            _request_headless_yield(self.ipc_dir)
        self._sweep_stale_files()
        self._write_heartbeat()
        self._ready_event.set()
        last_hb = time.monotonic()

        try:
            while not self._stop_event.is_set():
                processed = False
                try:
                    entries = sorted(
                        (
                            p
                            for p in self.ipc_dir.iterdir()
                            if p.name.endswith(".req.json") and p.is_file()
                        ),
                        key=lambda p: p.stat().st_mtime_ns,
                    )
                except OSError:
                    entries = []

                for req_path in entries:
                    if self._stop_event.is_set():
                        break
                    if self._process_one_request(req_path):
                        processed = True

                now = time.monotonic()
                if (now - last_hb) >= HEARTBEAT_INTERVAL_SEC:
                    self._write_heartbeat()
                    last_hb = now

                if (
                    self.idle_timeout_sec is not None
                    and self.idle_timeout_sec > 0
                    and (now - self._last_activity) >= self.idle_timeout_sec
                ):
                    break

                if not processed:
                    self._stop_event.wait(POLL_INTERVAL_SEC)
        finally:
            self._remove_own_heartbeat()
            if hasattr(self.service, "close_current_thread"):
                try:
                    self.service.close_current_thread()
                except Exception:
                    pass
            elif hasattr(self.service.store, "close_current_thread"):
                try:
                    self.service.store.close_current_thread()
                except Exception:
                    pass

    def start_background(
        self,
        *,
        wait_ready: bool = True,
        pre_start: Callable[[], None] | None = None,
    ) -> threading.Thread:
        if self._thread is not None and self._thread.is_alive():
            return self._thread
        self._stop_event.clear()
        self._ready_event.clear()

        def _entry() -> None:
            if pre_start is not None:
                try:
                    pre_start()
                except Exception:
                    pass
            self.serve_forever()

        self._thread = threading.Thread(
            target=_entry,
            name="WhistleAgentIpcServer",
            daemon=True,
        )
        self._thread.start()
        if wait_ready:
            self._ready_event.wait(timeout=2.0)
        return self._thread

    def begin_shutdown(self) -> threading.Thread | None:
        self._stop_event.set()
        return self._thread

    def stop(self, timeout: float = 1.0) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._remove_own_heartbeat()


def _read_desktop_settings_profile(data_dir: Path) -> str | None:
    for fname in ("browser-settings.json", "settings.json"):
        cand = data_dir / fname
        if not cand.is_file():
            continue
        try:
            raw = json.loads(cand.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(raw, dict):
            prof = str(raw.get("ai_profile") or "").strip().lower()
            if prof in {"large", "small"}:
                return prof
    return None


def write_global_cli_config(
    *,
    db_path: Path,
    models_dir: Path | None = None,
    runner_exe: Path | None = None,
    runtime_kind: str | None = None,
    profile: str | None = None,
    appdata_dir: Path | None = None,
) -> Path | None:
    """Persist ``%APPDATA%/whistle-cli/config.json`` so CLI locates Whistle from any folder."""
    if appdata_dir is None and os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    if appdata_dir is not None:
        base = Path(appdata_dir)
    elif sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))

    cfg_path = base / "whistle-cli" / "config.json"
    existing: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            parsed = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            if isinstance(parsed, dict):
                existing = parsed
        except (OSError, json.JSONDecodeError):
            pass

    resolved_db = Path(db_path).resolve()
    data_dir = resolved_db.parent
    frozen = bool(getattr(sys, "frozen", False))
    kind = runtime_kind or ("frozen" if frozen else "venv")

    if runner_exe is None:
        if frozen:
            exe_dir = Path(sys.executable).resolve().parent
            cli_cand = exe_dir / ("whistle-cli.exe" if os.name == "nt" else "whistle-cli")
            runner_exe = cli_cand if cli_cand.is_file() else Path(sys.executable).resolve()
        else:
            runner_exe = Path(sys.executable).resolve()

    eff_profile = (profile or "").strip().lower()
    if eff_profile not in {"large", "small"}:
        eff_profile = (
            _read_desktop_settings_profile(data_dir)
            or str(existing.get("profile") or "").strip().lower()
        )
    if eff_profile not in {"large", "small"}:
        eff_profile = "large"

    if models_dir is None:
        from audiosearch.ai.indexer import resolve_hf_cache_root

        models_dir = resolve_hf_cache_root(resolved_db, profile=eff_profile)

    payload: dict[str, Any] = {
        **existing,
        "data_dir": str(data_dir),
        "db_path": str(resolved_db),
        "models_dir": str(models_dir) if models_dir is not None else "",
        "runtime_kind": kind,
        "runner_exe": str(runner_exe),
        "profile": eff_profile,
    }
    if kind == "frozen":
        payload["pythonpath"] = ""
    else:
        src_dir = Path(__file__).resolve().parents[2]
        if (src_dir / "audiosearch" / "__init__.py").is_file():
            payload["pythonpath"] = str(src_dir)
    try:
        _atomic_write_json(cfg_path, payload, indent=2)
        return cfg_path
    except OSError:
        return None


def run_headless_worker_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="audiosearch.agent.ipc_worker")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--profile", default="large")
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--idle-timeout", type=float, default=DEFAULT_IDLE_TIMEOUT_SEC)
    args = parser.parse_args(argv)

    db_path = args.db.resolve()
    ipc_dir = ipc_dir_for_db(db_path)
    ipc_dir.mkdir(parents=True, exist_ok=True)

    # Single-instance guard: exit if a live desktop or headless worker already owns ipc_dir.
    lock_path = ipc_dir / "headless.lock"
    lock_fh = lock_path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            lock_fh.seek(0)
            if lock_path.stat().st_size == 0:
                lock_fh.write(b"1")
                lock_fh.flush()
                lock_fh.seek(0)
            try:
                msvcrt.locking(lock_fh.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                return 0
        else:
            import fcntl

            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return 0

        existing = read_live_heartbeat(ipc_dir)
        if existing is not None and int(existing.get("pid") or -1) != os.getpid():
            return 0

        service = WhistleAgentService(
            db_path,
            profile=args.profile,
            hf_cache_root=args.models_dir,
            owner="headless",
        )
        server = WhistleIpcServer(
            service,
            ipc_dir=ipc_dir,
            idle_timeout_sec=args.idle_timeout,
        )
        try:
            server.serve_forever()
        finally:
            service.close()
    finally:
        try:
            lock_fh.close()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(run_headless_worker_cli())
