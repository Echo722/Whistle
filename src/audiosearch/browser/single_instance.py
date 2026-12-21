"""Zero-dependency per-library single-instance guard and window activation handoff."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import sys
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

_ERROR_ALREADY_EXISTS = 183
_WAIT_OBJECT_0 = 0
_EVENT_MODIFY_STATE = 0x0002
_SW_RESTORE = 9

INSTANCE_INFO_FILENAME = "desktop.instance.json"
ACTIVATE_REQ_FILENAME = "desktop.activate.json"
LOCK_FILENAME = "desktop.lock"
ACTIVATE_MAX_AGE_SEC = 30.0


def instance_key_for_db(db_path: str | Path) -> str:
    """Stable short hash identifying one Whistle library database path."""
    resolved = str(Path(db_path).resolve())
    norm = resolved.casefold() if os.name == "nt" else resolved
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def mutex_name_for_key(key: str) -> str:
    return f"Local\\WhistleDesktop_{key}"


def activate_event_name_for_key(key: str) -> str:
    return f"Local\\WhistleActivate_{key}"


def ipc_dir_for_db(db_path: str | Path) -> Path:
    return Path(db_path).resolve().parent / "ipc"


def _atomic_write_json(dst: Path, payload: dict[str, Any]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _win32_kernel32():
    return ctypes.WinDLL("kernel32", use_last_error=True)


def _win32_user32():
    return ctypes.WinDLL("user32", use_last_error=True)


def _hwnd_matches_pid(user32, hwnd: int, pid: int) -> bool:
    if hwnd <= 0 or pid <= 0:
        return False
    try:
        owner_pid = ctypes.c_ulong(0)
        tid = user32.GetWindowThreadProcessId(int(hwnd), ctypes.byref(owner_pid))
        return bool(tid and int(owner_pid.value) == int(pid))
    except Exception:
        return False


def _raise_win32_window(pid: int, hwnd: int) -> bool:
    if os.name != "nt":
        return False
    try:
        user32 = _win32_user32()
        if hwnd > 0 and pid > 0 and not _hwnd_matches_pid(user32, hwnd, pid):
            return False
        if pid > 0:
            user32.AllowSetForegroundWindow(int(pid))
        if hwnd > 0:
            if user32.IsIconic(int(hwnd)):
                user32.ShowWindow(int(hwnd), _SW_RESTORE)
            user32.SetForegroundWindow(int(hwnd))
            return True
    except Exception:
        return False
    return False


def notify_existing_instance(
    db_path: str | Path,
    *,
    add_root: Path | None = None,
    wait_window_sec: float = 0.2,
) -> bool:
    """Ask the running Whistle GUI instance for ``db_path`` to come to the foreground."""
    resolved_db = Path(db_path).resolve()
    key = instance_key_for_db(resolved_db)
    ipc_dir = ipc_dir_for_db(resolved_db)
    req_path = ipc_dir / ACTIVATE_REQ_FILENAME
    info_path = ipc_dir / INSTANCE_INFO_FILENAME

    payload: dict[str, Any] = {
        "requested_at": time.time(),
        "sender_pid": os.getpid(),
    }
    if add_root is not None:
        payload["add_root"] = str(Path(add_root).resolve())
    try:
        _atomic_write_json(req_path, payload)
    except OSError:
        pass

    notified = False
    if os.name == "nt":
        deadline = time.monotonic() + max(0.0, float(wait_window_sec))
        info = _read_json(info_path)
        while (info is None or not int(info.get("hwnd") or 0)) and time.monotonic() < deadline:
            time.sleep(0.025)
            info = _read_json(info_path)
        if info is not None:
            pid = int(info.get("pid") or 0)
            hwnd = int(info.get("hwnd") or 0)
            if pid > 0 or hwnd > 0:
                if _raise_win32_window(pid, hwnd):
                    notified = True
        try:
            k32 = _win32_kernel32()
            ev = k32.OpenEventW(_EVENT_MODIFY_STATE, False, activate_event_name_for_key(key))
            if ev:
                try:
                    if k32.SetEvent(ev):
                        notified = True
                finally:
                    k32.CloseHandle(ev)
        except Exception:
            pass
    else:
        notified = req_path.is_file()
    return notified


def _consume_early_launcher_mutex(key: str) -> int | None:
    early = getattr(sys, "_whistle_early_mutex", None)
    if isinstance(early, tuple) and len(early) == 2 and early[0] == key and early[1]:
        try:
            delattr(sys, "_whistle_early_mutex")
        except AttributeError:
            pass
        return int(early[1])
    return None


class SingleInstanceGuard:
    """Process-level single-instance lock scoped to one Whistle library ``db_path``."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.key = instance_key_for_db(self.db_path)
        self.ipc_dir = ipc_dir_for_db(self.db_path)
        self._acquired = False
        self._mutex_handle: int | None = None
        self._lock_fh: Any | None = None
        self._win_activate_event: int | None = None
        self._win_stop_event: int | None = None
        self._stop_event = threading.Event()
        self._listener_thread: threading.Thread | None = None
        self._on_activate: Callable[[dict[str, Any]], None] | None = None

    @property
    def acquired(self) -> bool:
        return self._acquired

    def try_acquire(self) -> bool:
        if self._acquired:
            return True

        if os.name == "nt":
            inherited = _consume_early_launcher_mutex(self.key)
            if inherited:
                self._mutex_handle = inherited
                self._acquired = True
                self._clear_stale_instance_info()
                return True
            k32 = _win32_kernel32()
            ctypes.set_last_error(0)
            handle = k32.CreateMutexW(None, False, mutex_name_for_key(self.key))
            err = ctypes.get_last_error()
            if not handle:
                return False
            if err == _ERROR_ALREADY_EXISTS:
                k32.CloseHandle(handle)
                return False
            self._mutex_handle = int(handle)
            self._acquired = True
            self._clear_stale_instance_info()
            return True

        import fcntl

        self.ipc_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.ipc_dir / LOCK_FILENAME
        fh = lock_path.open("a+b")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            return False
        self._lock_fh = fh
        self._acquired = True
        self._clear_stale_instance_info()
        return True

    def _clear_stale_instance_info(self) -> None:
        """Remove any leftover ``desktop.instance.json`` from a previously crashed process."""
        info_path = self.ipc_dir / INSTANCE_INFO_FILENAME
        try:
            info_path.unlink(missing_ok=True)
        except OSError:
            pass

    def register_window(
        self,
        *,
        hwnd: int | None = None,
        on_activate: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """Publish live window info and start listening for secondary-instance activation."""
        if not self._acquired:
            return
        self._on_activate = on_activate
        payload = {
            "pid": os.getpid(),
            "hwnd": int(hwnd or 0),
            "db_path": str(self.db_path),
            "started_at": time.time(),
        }
        try:
            _atomic_write_json(self.ipc_dir / INSTANCE_INFO_FILENAME, payload)
        except OSError:
            pass

        # Drain any fresh activation request queued while this instance was starting up.
        _existed, pending = self._pop_activate_payload()
        if pending is not None and on_activate is not None:
            try:
                on_activate(pending)
            except Exception:
                pass

        if on_activate is None or self._listener_thread is not None:
            return
        self._stop_event.clear()
        if os.name == "nt":
            try:
                k32 = _win32_kernel32()
                ev = k32.CreateEventW(None, False, False, activate_event_name_for_key(self.key))
                stop_ev = k32.CreateEventW(None, True, False, None)
                if ev and stop_ev:
                    self._win_activate_event = int(ev)
                    self._win_stop_event = int(stop_ev)
                else:
                    if ev:
                        k32.CloseHandle(ev)
                    if stop_ev:
                        k32.CloseHandle(stop_ev)
            except Exception:
                self._win_activate_event = None
                self._win_stop_event = None

        self._listener_thread = threading.Thread(
            target=self._listen_loop,
            name="WhistleSingleInstanceListener",
            daemon=True,
        )
        self._listener_thread.start()

    def _pop_activate_payload(
        self, *, max_age_sec: float = ACTIVATE_MAX_AGE_SEC
    ) -> tuple[bool, dict[str, Any] | None]:
        """Return ``(file_existed, fresh_payload_or_none)``."""
        req_path = self.ipc_dir / ACTIVATE_REQ_FILENAME
        if not req_path.is_file():
            return False, None
        data = _read_json(req_path)
        try:
            req_path.unlink(missing_ok=True)
        except OSError:
            pass
        if data is None:
            return True, None
        req_ts = data.get("requested_at")
        if req_ts is not None:
            try:
                age = time.time() - float(req_ts)
                if age > max_age_sec or age < -max_age_sec:
                    return True, None
            except (TypeError, ValueError):
                return True, None
        return True, data

    def _dispatch_activate(self, *, from_event: bool = False) -> None:
        cb = self._on_activate
        if cb is None or self._stop_event.is_set():
            return
        existed, payload = self._pop_activate_payload()
        if payload is None:
            if not from_event or existed:
                return
            payload = {}
        try:
            cb(payload)
        except Exception:
            pass

    def _listen_loop(self) -> None:
        if os.name == "nt" and self._win_activate_event and self._win_stop_event:
            k32 = _win32_kernel32()
            handles = (ctypes.c_void_p * 2)(self._win_stop_event, self._win_activate_event)
            while not self._stop_event.is_set():
                res = k32.WaitForMultipleObjects(2, handles, False, 500)
                if res == _WAIT_OBJECT_0:
                    return
                if res == _WAIT_OBJECT_0 + 1:
                    self._dispatch_activate(from_event=True)
                elif (self.ipc_dir / ACTIVATE_REQ_FILENAME).is_file():
                    self._dispatch_activate(from_event=False)
            return

        while not self._stop_event.wait(0.15):
            if (self.ipc_dir / ACTIVATE_REQ_FILENAME).is_file():
                self._dispatch_activate(from_event=False)

    def release(self) -> None:
        self._stop_event.set()
        if os.name == "nt" and self._win_stop_event:
            try:
                _win32_kernel32().SetEvent(self._win_stop_event)
            except Exception:
                pass
        if self._listener_thread is not None and self._listener_thread.is_alive():
            self._listener_thread.join(timeout=0.5)
        self._listener_thread = None

        if os.name == "nt":
            k32 = _win32_kernel32()
            for attr in ("_win_activate_event", "_win_stop_event"):
                h = getattr(self, attr)
                setattr(self, attr, None)
                if h:
                    try:
                        k32.CloseHandle(h)
                    except Exception:
                        pass

        info_path = self.ipc_dir / INSTANCE_INFO_FILENAME
        info = _read_json(info_path)
        if info is not None and int(info.get("pid") or -1) == os.getpid():
            try:
                info_path.unlink(missing_ok=True)
            except OSError:
                pass

        if self._mutex_handle is not None:
            h = self._mutex_handle
            self._mutex_handle = None
            try:
                _win32_kernel32().CloseHandle(h)
            except Exception:
                pass
        if self._lock_fh is not None:
            fh = self._lock_fh
            self._lock_fh = None
            try:
                fh.close()
            except OSError:
                pass
        self._acquired = False


__all__ = [
    "ACTIVATE_MAX_AGE_SEC",
    "ACTIVATE_REQ_FILENAME",
    "INSTANCE_INFO_FILENAME",
    "SingleInstanceGuard",
    "activate_event_name_for_key",
    "instance_key_for_db",
    "mutex_name_for_key",
    "notify_existing_instance",
]
