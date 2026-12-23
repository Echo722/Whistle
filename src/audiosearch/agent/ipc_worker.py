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
WORKER_LOCK_FILENAME = "worker.lock"
DESKTOP_YIELD_FILENAME = "desktop.yield"
DEFAULT_IDLE_TIMEOUT_SEC = 1200.0  # 20 minutes
POLL_INTERVAL_SEC = 0.02  # 20 ms
HEARTBEAT_INTERVAL_SEC = 2.0
SWEEP_INTERVAL_SEC = 60.0
_VALID_REQ_ID_RE = re.compile(r"\A[A-Za-z0-9_-]+\Z")
_KERNEL32_LOCK = threading.Lock()
_KERNEL32: Any | None = None


def _win32_kernel32():
    global _KERNEL32
    if _KERNEL32 is not None:
        return _KERNEL32
    with _KERNEL32_LOCK:
        if _KERNEL32 is not None:
            return _KERNEL32
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.GetExitCodeProcess.restype = wintypes.BOOL
        k32.GetProcessTimes.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
        ]
        k32.GetProcessTimes.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        _KERNEL32 = k32
        return k32


def _norm_path_key(path: str | Path) -> str:
    resolved = str(Path(path).resolve())
    return resolved.casefold() if os.name == "nt" else resolved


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


def _get_process_create_time(pid: int) -> int | None:
    if pid <= 0:
        return None
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        try:
            k32 = _win32_kernel32()
            handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return None
            try:
                creation = wintypes.FILETIME()
                exit_t = wintypes.FILETIME()
                kernel_t = wintypes.FILETIME()
                user_t = wintypes.FILETIME()
                ok = k32.GetProcessTimes(
                    handle,
                    ctypes.byref(creation),
                    ctypes.byref(exit_t),
                    ctypes.byref(kernel_t),
                    ctypes.byref(user_t),
                )
                if not ok:
                    return None
                return (int(creation.dwHighDateTime) << 32) | int(creation.dwLowDateTime)
            finally:
                k32.CloseHandle(handle)
        except Exception:
            return None
    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.is_file():
        try:
            raw = proc_stat.read_text(encoding="utf-8", errors="replace")
            rparen = raw.rfind(")")
            if rparen != -1:
                fields = raw[rparen + 2 :].split()
                if len(fields) > 19:
                    return int(fields[19])
        except (OSError, ValueError):
            return None
    return None


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        try:
            k32 = _win32_kernel32()
            handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                code = ctypes.c_ulong(0)
                ok = k32.GetExitCodeProcess(handle, ctypes.byref(code))
                return bool(ok and code.value == STILL_ACTIVE)
            finally:
                k32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _pid_matches_identity(pid: int, expected_create_time: object = None) -> bool:
    if not _pid_is_alive(pid):
        return False
    if expected_create_time is None:
        return True
    try:
        expected = int(expected_create_time)
    except (TypeError, ValueError):
        return True
    actual = _get_process_create_time(pid)
    if actual is None:
        return True
    return actual == expected


def _try_acquire_worker_lock(ipc_dir: Path) -> Any | None:
    ipc_dir.mkdir(parents=True, exist_ok=True)
    lock_path = ipc_dir / WORKER_LOCK_FILENAME
    try:
        lock_fh = lock_path.open("a+b")
    except OSError:
        return None
    try:
        if os.name == "nt":
            import msvcrt

            lock_fh.seek(0)
            if lock_path.stat().st_size == 0:
                lock_fh.write(b"1")
                lock_fh.flush()
                lock_fh.seek(0)
            msvcrt.locking(lock_fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock_fh
    except OSError:
        try:
            lock_fh.close()
        except OSError:
            pass
        return None


def _release_worker_lock(lock_fh: Any | None) -> None:
    if lock_fh is None:
        return
    try:
        if os.name == "nt":
            import msvcrt

            try:
                lock_fh.seek(0)
                msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
    finally:
        try:
            lock_fh.close()
        except OSError:
            pass


def _read_heartbeat_raw(ipc_dir: Path) -> dict[str, Any] | None:
    hb_path = ipc_dir / HEARTBEAT_FILENAME
    if not hb_path.is_file():
        return None
    try:
        data = json.loads(hb_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def read_live_heartbeat(
    ipc_dir: Path,
    *,
    max_age_sec: float = 8.0,
    expected_db_path: Path | None = None,
) -> dict[str, Any] | None:
    data = _read_heartbeat_raw(ipc_dir)
    if data is None:
        return None
    try:
        pid = int(data.get("pid") or 0)
        hb_ts = float(data.get("heartbeat_at") or 0.0)
        if (time.time() - hb_ts) > max_age_sec:
            return None
        if expected_db_path is not None:
            hb_db = str(data.get("db_path") or "").strip()
            if hb_db and _norm_path_key(hb_db) != _norm_path_key(expected_db_path):
                return None
        if not _pid_matches_identity(pid, data.get("proc_create_time")):
            return None
        return data
    except (OSError, ValueError, TypeError):
        return None


def _has_active_desktop_yield(ipc_dir: Path, *, max_age_sec: float = 30.0) -> bool:
    yield_path = ipc_dir / DESKTOP_YIELD_FILENAME
    if not yield_path.is_file():
        return False
    try:
        data = json.loads(yield_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return False
        ts = float(data.get("requested_at") or 0.0)
        if (time.time() - ts) > max_age_sec:
            yield_path.unlink(missing_ok=True)
            return False
        pid = int(data.get("pid") or 0)
        if not _pid_matches_identity(pid, data.get("proc_create_time")):
            yield_path.unlink(missing_ok=True)
            return False
        return True
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def _remove_own_desktop_yield(ipc_dir: Path, instance_token: str) -> None:
    yield_path = ipc_dir / DESKTOP_YIELD_FILENAME
    if not yield_path.is_file():
        return
    try:
        data = json.loads(yield_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("instance_token") == instance_token:
            yield_path.unlink(missing_ok=True)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass


def _request_headless_yield(
    ipc_dir: Path,
    timeout: float = 2.5,
    *,
    max_busy_timeout: float = 15.0,
    instance_token: str = "",
    stop_event: threading.Event | None = None,
) -> Any | None:
    """Coordinate graceful headless shutdown and acquire the shared ``worker.lock``."""
    lock_fh = _try_acquire_worker_lock(ipc_dir)
    if lock_fh is not None:
        return lock_fh

    yield_token = instance_token or uuid.uuid4().hex
    yield_path = ipc_dir / DESKTOP_YIELD_FILENAME
    try:
        _atomic_write_json(
            yield_path,
            {
                "pid": os.getpid(),
                "proc_create_time": _get_process_create_time(os.getpid()),
                "instance_token": yield_token,
                "requested_at": time.time(),
            },
        )
    except OSError:
        pass

    req_id = f"yield_{uuid.uuid4().hex}"
    req_path = ipc_dir / f"{req_id}.req.json"
    res_path = ipc_dir / f"{req_id}.res.json"
    sent_req = False
    hb = read_live_heartbeat(ipc_dir)
    if hb is None or hb.get("owner") == "headless":
        try:
            _atomic_write_json(
                req_path, {"id": req_id, "action": "shutdown", "reason": "yield_to_desktop"}
            )
            sent_req = True
        except OSError:
            pass

    start_mono = time.monotonic()
    base_deadline = start_mono + max(0.2, float(timeout))
    busy_deadline = start_mono + max(float(timeout), float(max_busy_timeout))
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                return None
            lock_fh = _try_acquire_worker_lock(ipc_dir)
            if lock_fh is not None:
                return lock_fh
            now = time.monotonic()
            cur_hb = read_live_heartbeat(ipc_dir)
            is_headless_busy = bool(
                cur_hb is not None
                and cur_hb.get("owner") == "headless"
                and cur_hb.get("busy") is True
            )
            if now >= (busy_deadline if is_headless_busy else base_deadline):
                return None
            time.sleep(0.03)
    finally:
        if sent_req:
            req_path.unlink(missing_ok=True)
            res_path.unlink(missing_ok=True)
        _remove_own_desktop_yield(ipc_dir, yield_token)


class WhistleIpcServer:
    """Background File IPC loop serving ``whistle-cli`` requests."""

    def __init__(
        self,
        service: WhistleAgentService,
        *,
        ipc_dir: Path | None = None,
        idle_timeout_sec: float | None = None,
        heartbeat_interval_sec: float = HEARTBEAT_INTERVAL_SEC,
        sweep_interval_sec: float = SWEEP_INTERVAL_SEC,
        _preacquired_lock: Any | None = None,
    ) -> None:
        self.service = service
        self.ipc_dir = ipc_dir if ipc_dir is not None else ipc_dir_for_db(service.db_path)
        self.idle_timeout_sec = idle_timeout_sec
        self._hb_interval_sec = max(0.05, float(heartbeat_interval_sec))
        self._sweep_interval_sec = max(1.0, float(sweep_interval_sec))
        self._stop_event = threading.Event()
        self._hb_stop = threading.Event()
        self._ready_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._hb_thread: threading.Thread | None = None
        self._started_at = time.time()
        self._last_activity = time.monotonic()
        self._instance_token = uuid.uuid4().hex
        self._proc_create_time = _get_process_create_time(os.getpid())
        self._busy_lock = threading.Lock()
        self._busy = False
        self._current_action = ""
        self._hb_lock = threading.Lock()
        self._worker_lock_fh: Any | None = _preacquired_lock
        self._owns_worker_lock = _preacquired_lock is None

    def _sweep_stale_files(self, max_age_sec: float = 300.0) -> None:
        if not self.ipc_dir.is_dir():
            return
        now = time.time()
        protected = {
            HEARTBEAT_FILENAME,
            WORKER_LOCK_FILENAME,
            DESKTOP_YIELD_FILENAME,
            "headless.lock",
            "desktop.instance.json",
            "desktop.activate.json",
            "desktop.lock",
        }
        try:
            entries = list(self.ipc_dir.iterdir())
        except OSError:
            return
        for p in entries:
            if p.name in protected:
                continue
            if p.name.endswith((".req.json", ".res.json", ".tmp")):
                try:
                    if (now - p.stat().st_mtime) > max_age_sec:
                        p.unlink(missing_ok=True)
                except OSError:
                    pass

    def _write_heartbeat(self) -> None:
        with self._hb_lock:
            if self._hb_stop.is_set():
                return
            with self._busy_lock:
                busy = self._busy
                active_action = self._current_action
            if self._stop_event.is_set() and not busy:
                return
            if self.service.owner == "headless":
                existing = _read_heartbeat_raw(self.ipc_dir)
                if (
                    existing is not None
                    and existing.get("owner") == "desktop"
                    and existing.get("instance_token") != self._instance_token
                    and _pid_matches_identity(
                        int(existing.get("pid") or 0),
                        existing.get("proc_create_time"),
                    )
                ):
                    return
            try:
                models = self.service.loaded_models()
            except Exception:
                models = []
            payload = {
                "pid": os.getpid(),
                "proc_create_time": self._proc_create_time,
                "instance_token": self._instance_token,
                "owner": self.service.owner,
                "db_path": str(self.service.db_path),
                "started_at": self._started_at,
                "heartbeat_at": time.time(),
                "busy": busy,
                "active_action": active_action,
                "idle_timeout_sec": self.idle_timeout_sec,
                "models_loaded": models,
            }
            try:
                _atomic_write_json(self.ipc_dir / HEARTBEAT_FILENAME, payload)
            except OSError:
                pass

    def _heartbeat_loop(self) -> None:
        while not self._hb_stop.wait(self._hb_interval_sec):
            if self.service.owner == "headless" and _has_active_desktop_yield(self.ipc_dir):
                self._stop_event.set()
            if self._stop_event.is_set():
                with self._busy_lock:
                    still_busy = self._busy
                if not still_busy:
                    return
            self._write_heartbeat()

    def _remove_own_heartbeat(self) -> None:
        hb_path = self.ipc_dir / HEARTBEAT_FILENAME
        with self._hb_lock:
            try:
                if not hb_path.is_file():
                    return
                data = json.loads(hb_path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    return
                hb_token = data.get("instance_token")
                if hb_token is not None:
                    if hb_token == self._instance_token:
                        hb_path.unlink(missing_ok=True)
                elif int(data.get("pid") or -1) == os.getpid():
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

        with self._busy_lock:
            self._busy = True
            self._current_action = action
        self._write_heartbeat()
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
        finally:
            with self._busy_lock:
                self._busy = False
                self._current_action = ""
            self._last_activity = time.monotonic()
        try:
            _atomic_write_json(res_path, resp)
        except OSError:
            pass
        self._write_heartbeat()
        return True

    def serve_forever(self) -> None:
        self.ipc_dir.mkdir(parents=True, exist_ok=True)
        if self.service.owner == "desktop":
            if self._worker_lock_fh is None:
                self._worker_lock_fh = _request_headless_yield(
                    self.ipc_dir,
                    instance_token=self._instance_token,
                    stop_event=self._stop_event,
                )
            if self._stop_event.is_set() or self._worker_lock_fh is None:
                if self._owns_worker_lock and self._worker_lock_fh is not None:
                    _release_worker_lock(self._worker_lock_fh)
                    self._worker_lock_fh = None
                self._ready_event.set()
                return
        elif self.service.owner == "headless":
            if _has_active_desktop_yield(self.ipc_dir):
                self._ready_event.set()
                return
            if self._worker_lock_fh is None:
                self._worker_lock_fh = _try_acquire_worker_lock(self.ipc_dir)
                if self._worker_lock_fh is None:
                    self._ready_event.set()
                    return

        self._sweep_stale_files()
        self._hb_stop.clear()
        self._write_heartbeat()
        self._hb_thread = threading.Thread(
            target=self._heartbeat_loop,
            name="WhistleIpcHeartbeat",
            daemon=True,
        )
        self._hb_thread.start()
        self._ready_event.set()
        last_sweep = time.monotonic()

        try:
            while not self._stop_event.is_set():
                if self.service.owner == "headless" and _has_active_desktop_yield(self.ipc_dir):
                    break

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
                    if self.service.owner == "headless" and _has_active_desktop_yield(
                        self.ipc_dir
                    ):
                        self._stop_event.set()
                        break
                    if self._process_one_request(req_path):
                        processed = True

                now = time.monotonic()
                if (now - last_sweep) >= self._sweep_interval_sec:
                    self._sweep_stale_files()
                    last_sweep = now

                if (
                    self.idle_timeout_sec is not None
                    and self.idle_timeout_sec > 0
                    and (now - self._last_activity) >= self.idle_timeout_sec
                ):
                    break

                if not processed:
                    self._stop_event.wait(POLL_INTERVAL_SEC)
        finally:
            self._hb_stop.set()
            hb_th = self._hb_thread
            self._hb_thread = None
            if hb_th is not None and hb_th.is_alive() and hb_th is not threading.current_thread():
                hb_th.join(timeout=1.0)
            self._remove_own_heartbeat()
            if self._owns_worker_lock and self._worker_lock_fh is not None:
                _release_worker_lock(self._worker_lock_fh)
                self._worker_lock_fh = None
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

    # Single-instance guard: share worker.lock with desktop & sibling headless workers.
    if _has_active_desktop_yield(ipc_dir):
        return 0
    lock_fh = _try_acquire_worker_lock(ipc_dir)
    if lock_fh is None:
        return 0
    try:
        existing = read_live_heartbeat(ipc_dir, expected_db_path=db_path)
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
            _preacquired_lock=lock_fh,
        )
        try:
            server.serve_forever()
        finally:
            service.close()
    finally:
        _release_worker_lock(lock_fh)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_headless_worker_cli())
