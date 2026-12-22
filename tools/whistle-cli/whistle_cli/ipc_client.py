"""Zero-port File IPC client, runtime config locator, and on-demand headless worker spawner.

100% Python 3.12+ standard library — zero external dependencies, zero network ports.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DATA_DIR_ENV = "WHISTLE_CLI_DATA_DIR"
LEGACY_DATA_DIR_ENV = "AUDIOSEARCH_DATA_DIR"
IPC_DIRNAME = "ipc"
HEARTBEAT_FILENAME = "worker.heartbeat.json"
POLL_INTERVAL_SEC = 0.02
DEFAULT_CALL_TIMEOUT_SEC = 120.0
DEFAULT_SPAWN_TIMEOUT_SEC = 15.0


class WorkerError(RuntimeError):
    """Raised when the Whistle runtime worker cannot be reached or returns an error."""


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    data_dir: Path
    db_path: Path
    models_dir: Path | None
    runtime_kind: str  # "venv" | "frozen"
    runner_exe: Path | None
    resolved_via: str
    pythonpath: Path | None = None
    profile: str = "large"


def config_base_dir() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base)


def config_path() -> Path:
    return config_base_dir() / "whistle-cli" / "config.json"


def _atomic_write_text(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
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


def read_saved_config() -> dict[str, Any] | None:
    p = config_path()
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def write_saved_config(payload: dict[str, Any], *, merge: bool = True) -> Path:
    p = config_path()
    merged: dict[str, Any] = {}
    if merge:
        existing = read_saved_config()
        if isinstance(existing, dict):
            merged.update(existing)
    merged.update(payload)
    _atomic_write_text(p, json.dumps(merged, indent=2, ensure_ascii=False))
    return p


def _infer_runner_near(data_dir: Path) -> tuple[str, Path | None]:
    """Guess ``(runtime_kind, runner_exe)`` from a Whistle repo or portable app folder."""
    if getattr(sys, "frozen", False):
        return "frozen", Path(sys.executable).resolve()

    parent = data_dir.resolve().parent
    # Case 1: Development repository (<repo>/.local -> <repo>/.venv/Scripts/python.exe)
    venv_py = (
        parent / ".venv" / "Scripts" / "python.exe"
        if os.name == "nt"
        else parent / ".venv" / "bin" / "python"
    )
    if venv_py.is_file():
        return "venv", venv_py

    # Case 2: Portable frozen directory (<Whistle>/data -> <Whistle>/whistle-cli.exe)
    cli_exe = parent / ("whistle-cli.exe" if os.name == "nt" else "whistle-cli")
    if cli_exe.is_file():
        return "frozen", cli_exe
    return "venv", None


_QWEN3_MODEL_REPO = "models--Qwen--Qwen3-Embedding-0.6B"
_CLAP2_LARGE_REPO = "models--laion--clap2-large-audioxl-s1B"
_CLAP2_SMALL_REPO = "models--laion--clap2-small-audioxl-s1B"
_SNAPSHOT_MARKER_FILES: frozenset[str] = frozenset(
    {"config.json", "open_clip_config.json", "tokenizer_config.json"}
)
_SNAPSHOT_WEIGHT_SUFFIXES: frozenset[str] = frozenset({".safetensors", ".bin", ".pt", ".pth"})


def _is_valid_snapshot_dir(path: Path) -> bool:
    """Return True when ``path`` is a non-empty HF snapshot with real config/weights."""
    try:
        if not path.is_dir():
            return False
        for entry in path.iterdir():
            if not entry.is_file():
                continue
            if (
                entry.name in _SNAPSHOT_MARKER_FILES
                or entry.suffix.lower() in _SNAPSHOT_WEIGHT_SUFFIXES
            ):
                return True
    except OSError:
        return False
    return False


def _normalize_hf_root(path: Path) -> Path:
    if (path / "hub").is_dir():
        return path
    if (path / "hf" / "hub").is_dir():
        return path / "hf"
    return path


def _has_valid_repo_snapshot(cache_root: Path, repo_name: str) -> bool:
    repo_dir = _normalize_hf_root(cache_root) / "hub" / repo_name
    snapshots = repo_dir / "snapshots"
    if not snapshots.is_dir():
        return False
    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        try:
            rev = ref_main.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            rev = ""
        if rev and _is_valid_snapshot_dir(snapshots / rev):
            return True
    try:
        return any(_is_valid_snapshot_dir(d) for d in snapshots.iterdir() if d.is_dir())
    except OSError:
        return False


def _target_audio_repos(profile: str | None) -> tuple[str, ...]:
    norm = _normalize_profile(profile)
    if norm == "small":
        return (_CLAP2_SMALL_REPO,)
    if norm == "large":
        return (_CLAP2_LARGE_REPO,)
    return (_CLAP2_LARGE_REPO, _CLAP2_SMALL_REPO)


def _has_dual_valid_snapshots(cache_root: Path, profile: str | None) -> bool:
    return _has_valid_repo_snapshot(cache_root, _QWEN3_MODEL_REPO) and any(
        _has_valid_repo_snapshot(cache_root, repo) for repo in _target_audio_repos(profile)
    )


def _has_any_valid_snapshot(cache_root: Path, repos: tuple[str, ...]) -> bool:
    return any(_has_valid_repo_snapshot(cache_root, repo) for repo in repos)


def _infer_models_dir(
    data_dir: Path,
    saved_models: str | None = None,
    *,
    profile: str | None = None,
) -> Path | None:
    env_m = os.environ.get("AUDIOSEARCH_MODELS_DIR", "").strip()
    if env_m:
        return Path(env_m).expanduser()

    raw_cands: list[Path] = []
    if saved_models:
        raw_cands.append(Path(saved_models).expanduser())
    raw_cands.extend([data_dir / "models" / "hf", data_dir.parent / "models" / "hf"])

    local_cands: list[Path] = []
    seen: set[str] = set()
    for cand in raw_cands:
        if not cand.is_dir():
            continue
        norm = _normalize_hf_root(cand)
        key = os.path.normcase(str(norm))
        if key in seen:
            continue
        seen.add(key)
        local_cands.append(norm)

    if not local_cands:
        return None

    env_hf = os.environ.get("HF_HOME", "").strip()
    hf_home = _normalize_hf_root(Path(env_hf).expanduser()) if env_hf else None

    for cand in local_cands:
        if _has_dual_valid_snapshots(cand, profile):
            return cand
    if hf_home is not None and _has_dual_valid_snapshots(hf_home, profile):
        return None

    target_repos = (_QWEN3_MODEL_REPO, *_target_audio_repos(profile))
    for cand in local_cands:
        if _has_any_valid_snapshot(cand, target_repos):
            return cand
    if hf_home is not None and _has_any_valid_snapshot(hf_home, target_repos):
        return None

    all_repos = (_QWEN3_MODEL_REPO, _CLAP2_LARGE_REPO, _CLAP2_SMALL_REPO)
    for cand in local_cands:
        if _has_any_valid_snapshot(cand, all_repos):
            return cand
    return None


def _normalize_profile(raw: Any) -> str | None:
    val = str(raw or "").strip().lower()
    return val if val in {"large", "small"} else None


def _read_settings_profile(data_dir: Path) -> str | None:
    """Read desktop ``ai_profile`` from ``browser-settings.json`` or ``settings.json``."""
    for fname in ("browser-settings.json", "settings.json"):
        p = data_dir / fname
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            prof = _normalize_profile(data.get("ai_profile"))
            if prof is not None:
                return prof
    return None


def _resolve_profile(
    data_dir: Path,
    saved: dict[str, Any],
    *,
    prefer_saved: bool = False,
) -> str:
    settings_prof = _read_settings_profile(data_dir)
    if settings_prof is not None:
        return settings_prof
    saved_prof = _normalize_profile(saved.get("profile"))
    if prefer_saved:
        return saved_prof or "large"
    if saved_prof is not None:
        saved_dir_raw = saved.get("data_dir") or (
            str(Path(saved["db_path"]).parent) if saved.get("db_path") else ""
        )
        if saved_dir_raw:
            try:
                if Path(saved_dir_raw).resolve() == data_dir.resolve():
                    return saved_prof
            except OSError:
                pass
    return "large"


def resolve_runtime_config(explicit_db: str | Path | None = None) -> RuntimeConfig:
    """Resolve Whistle database & worker runner path.

    Priority: ``--db`` > ``WHISTLE_CLI_DATA_DIR`` / ``AUDIOSEARCH_DATA_DIR`` >
    ``%APPDATA%/whistle-cli/config.json`` > frozen exe ``data/`` > ``./.local``.
    """
    saved = read_saved_config() or {}
    saved_runner = Path(saved["runner_exe"]) if saved.get("runner_exe") else None
    if saved_runner is not None and not saved_runner.is_file():
        saved_runner = None
    saved_py_path = Path(saved["pythonpath"]) if saved.get("pythonpath") else None
    if saved_py_path is not None and not saved_py_path.is_dir():
        saved_py_path = None
    saved_kind = str(saved.get("runtime_kind") or "venv")

    if explicit_db is not None:
        db_p = Path(explicit_db).expanduser().resolve()
        data_dir = db_p.parent
        kind, runner = _infer_runner_near(data_dir)
        profile = _resolve_profile(data_dir, saved, prefer_saved=False)
        return RuntimeConfig(
            data_dir=data_dir,
            db_path=db_p,
            models_dir=_infer_models_dir(data_dir, saved.get("models_dir"), profile=profile),
            runtime_kind=kind if runner is not None else saved_kind,
            runner_exe=runner or saved_runner,
            resolved_via="--db argument",
            pythonpath=saved_py_path,
            profile=profile,
        )

    for env_name in (DATA_DIR_ENV, LEGACY_DATA_DIR_ENV):
        env_val = os.environ.get(env_name, "").strip()
        if env_val:
            data_dir = Path(env_val).expanduser().resolve()
            db_p = data_dir / "library.sqlite3"
            kind, runner = _infer_runner_near(data_dir)
            profile = _resolve_profile(data_dir, saved, prefer_saved=False)
            return RuntimeConfig(
                data_dir=data_dir,
                db_path=db_p,
                models_dir=_infer_models_dir(data_dir, saved.get("models_dir"), profile=profile),
                runtime_kind=kind if runner is not None else saved_kind,
                runner_exe=runner or saved_runner,
                resolved_via=f"env {env_name}",
                pythonpath=saved_py_path,
                profile=profile,
            )

    if saved.get("db_path") or saved.get("data_dir"):
        db_p = (
            Path(saved["db_path"]).resolve()
            if saved.get("db_path")
            else (Path(saved["data_dir"]).resolve() / "library.sqlite3")
        )
        data_dir = db_p.parent
        kind, inferred_runner = _infer_runner_near(data_dir)
        runner = saved_runner or inferred_runner
        eff_kind = saved_kind if saved_runner is not None else kind
        profile = _resolve_profile(data_dir, saved, prefer_saved=True)
        return RuntimeConfig(
            data_dir=data_dir,
            db_path=db_p,
            models_dir=_infer_models_dir(data_dir, saved.get("models_dir"), profile=profile),
            runtime_kind=eff_kind,
            runner_exe=runner,
            resolved_via=f"config file {config_path()}",
            pythonpath=saved_py_path,
            profile=profile,
        )

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        data_dir = exe_dir / "data"
        profile = _resolve_profile(data_dir, {}, prefer_saved=False)
        return RuntimeConfig(
            data_dir=data_dir,
            db_path=data_dir / "library.sqlite3",
            models_dir=_infer_models_dir(data_dir, profile=profile),
            runtime_kind="frozen",
            runner_exe=Path(sys.executable).resolve(),
            resolved_via="portable executable directory",
            profile=profile,
        )

    cwd_local = (Path.cwd() / ".local").resolve()
    kind, runner = _infer_runner_near(cwd_local)
    profile = _resolve_profile(cwd_local, {}, prefer_saved=False)
    return RuntimeConfig(
        data_dir=cwd_local,
        db_path=cwd_local / "library.sqlite3",
        models_dir=_infer_models_dir(cwd_local, profile=profile),
        runtime_kind=kind,
        runner_exe=runner,
        resolved_via="cwd default (./.local)",
        profile=profile,
    )


_KERNEL32: Any | None = None


def _win32_kernel32():
    global _KERNEL32
    if _KERNEL32 is not None:
        return _KERNEL32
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


def get_process_create_time(pid: int) -> int | None:
    if pid <= 0:
        return None
    if os.name == "nt":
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


def pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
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


def pid_matches_identity(pid: int, expected_create_time: object = None) -> bool:
    if not pid_is_alive(pid):
        return False
    if expected_create_time is None:
        return True
    try:
        expected = int(expected_create_time)
    except (TypeError, ValueError):
        return True
    actual = get_process_create_time(pid)
    if actual is None:
        return True
    return actual == expected


def ipc_dir_for(cfg: RuntimeConfig) -> Path:
    return cfg.data_dir / IPC_DIRNAME


def _read_worker_log_tail(cfg: RuntimeConfig, *, max_lines: int = 15) -> str:
    log_p = cfg.data_dir / "logs" / "whistle-cli-worker.log"
    if not log_p.is_file():
        return ""
    try:
        lines = log_p.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except OSError:
        return ""


def get_worker_heartbeat(cfg: RuntimeConfig, *, max_age_sec: float = 8.0) -> dict[str, Any] | None:
    hb_file = ipc_dir_for(cfg) / HEARTBEAT_FILENAME
    if not hb_file.is_file():
        return None
    try:
        data = json.loads(hb_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        hb_db = str(data.get("db_path") or "").strip()
        if hb_db and _norm_path_key(hb_db) != _norm_path_key(cfg.db_path):
            return None
        pid = int(data.get("pid") or 0)
        hb_at = float(data.get("heartbeat_at") or 0.0)
        if (time.time() - hb_at) > max_age_sec:
            return None
        if not pid_matches_identity(pid, data.get("proc_create_time")):
            return None
        return data
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def spawn_headless_worker(
    cfg: RuntimeConfig,
    *,
    idle_timeout_sec: float = 1200.0,
    wait_ready_sec: float = DEFAULT_SPAWN_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Start a detached background Whistle worker process and wait until its heartbeat is live."""
    existing = get_worker_heartbeat(cfg)
    if existing is not None:
        return existing

    if cfg.runner_exe is None or not cfg.runner_exe.is_file():
        raise WorkerError(
            "Whistle runtime executable is not configured or missing. "
            "Launch Whistle Desktop once, or run: "
            "`whistle-cli configure --dir <path-to-Whistle-repo-or-app>`."
        )
    if not cfg.db_path.is_file():
        raise WorkerError(f"Whistle library database does not exist: {cfg.db_path}")

    eff_profile = _normalize_profile(getattr(cfg, "profile", None)) or "large"
    cmd: list[str]
    if cfg.runtime_kind == "frozen":
        subcmd = (
            "--worker-daemon"
            if cfg.runner_exe.stem.casefold() == "whistle"
            else "worker-daemon"
        )
        cmd = [
            str(cfg.runner_exe),
            subcmd,
            "--db",
            str(cfg.db_path),
            "--profile",
            eff_profile,
            "--idle-timeout",
            str(idle_timeout_sec),
        ]
    else:
        cmd = [
            str(cfg.runner_exe),
            "-m",
            "audiosearch.agent.ipc_worker",
            "--db",
            str(cfg.db_path),
            "--profile",
            eff_profile,
            "--idle-timeout",
            str(idle_timeout_sec),
        ]
    if cfg.models_dir is not None:
        cmd.extend(["--models-dir", str(cfg.models_dir)])

    env = os.environ.copy()
    env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    env.setdefault("TRANSFORMERS_VERBOSITY", "error")
    if cfg.pythonpath is not None and cfg.pythonpath.is_dir():
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{cfg.pythonpath}{os.pathsep}{existing_pp}" if existing_pp else str(cfg.pythonpath)
        )

    ipc_dir_for(cfg).mkdir(parents=True, exist_ok=True)
    log_dir = cfg.data_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "whistle-cli-worker.log"
    log_fh = log_path.open("ab")
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": log_fh,
        "stderr": subprocess.STDOUT,
        "cwd": str(cfg.data_dir.parent),
        "env": env,
    }
    if os.name == "nt":
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        CREATE_NO_WINDOW = 0x08000000
        popen_kwargs["creationflags"] = CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    else:
        popen_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
    finally:
        log_fh.close()

    deadline = time.monotonic() + wait_ready_sec
    while time.monotonic() < deadline:
        hb = get_worker_heartbeat(cfg)
        if hb is not None:
            return hb
        rc = proc.poll()
        if rc is not None:
            hb = get_worker_heartbeat(cfg)
            if hb is not None:
                return hb
            if rc != 0:
                tail = _read_worker_log_tail(cfg)
                detail = f"\n--- worker log ---\n{tail}" if tail else ""
                raise WorkerError(
                    f"Whistle background worker exited immediately with code {rc} "
                    f"(runner: {cfg.runner_exe}).{detail}"
                )
        time.sleep(0.05)

    raise WorkerError(
        f"Timed out after {wait_ready_sec:.1f}s waiting for Whistle background worker to start "
        f"(runner: {cfg.runner_exe})."
    )


def call_worker(
    action: str,
    params: dict[str, Any] | None = None,
    *,
    cfg: RuntimeConfig,
    timeout: float = DEFAULT_CALL_TIMEOUT_SEC,
    auto_spawn: bool = True,
) -> Any:
    """Send a File IPC request to the active Whistle worker and wait for ``<id>.res.json``."""
    ipc_dir = ipc_dir_for(cfg)
    ipc_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout

    for attempt in range(2):
        hb = get_worker_heartbeat(cfg)
        if hb is None:
            if not auto_spawn:
                raise WorkerError("Whistle worker is not running.")
            hb = spawn_headless_worker(cfg)
        worker_pid = int(hb.get("pid") or 0)
        worker_create_time = hb.get("proc_create_time")
        worker_token = hb.get("instance_token")

        req_id = uuid.uuid4().hex
        req_path = ipc_dir / f"{req_id}.req.json"
        res_path = ipc_dir / f"{req_id}.res.json"

        payload = {"id": req_id, "action": action, "params": params or {}}
        _atomic_write_text(req_path, json.dumps(payload, ensure_ascii=False))

        next_alive_check = time.monotonic() + 0.25
        retry_once = False
        while True:
            if res_path.is_file():
                try:
                    raw = res_path.read_text(encoding="utf-8")
                    data = json.loads(raw)
                except (OSError, json.JSONDecodeError):
                    time.sleep(POLL_INTERVAL_SEC)
                    continue
                try:
                    res_path.unlink(missing_ok=True)
                except OSError:
                    pass
                if not data.get("ok"):
                    err = data.get("error") or "Unknown Whistle worker error"
                    raise WorkerError(str(err))
                return data.get("result")

            now = time.monotonic()
            if worker_pid > 0 and now >= next_alive_check:
                next_alive_check = now + 0.5
                still_alive = pid_matches_identity(worker_pid, worker_create_time)
                if not still_alive and not res_path.is_file():
                    new_hb = get_worker_heartbeat(cfg)
                    if new_hb is not None and (
                        int(new_hb.get("pid") or 0) != worker_pid
                        or new_hb.get("instance_token") != worker_token
                    ):
                        worker_pid = int(new_hb.get("pid") or 0)
                        worker_create_time = new_hb.get("proc_create_time")
                        worker_token = new_hb.get("instance_token")
                        continue
                    try:
                        req_path.unlink()
                        unclaimed = True
                    except FileNotFoundError:
                        unclaimed = False
                    except OSError:
                        unclaimed = False
                    if not unclaimed and res_path.is_file():
                        continue
                    if unclaimed and attempt == 0 and auto_spawn and now < deadline:
                        retry_once = True
                        break
                    tail = _read_worker_log_tail(cfg)
                    detail = f"\n--- worker log ---\n{tail}" if tail else ""
                    raise WorkerError(
                        f"Whistle worker (pid={worker_pid}) exited unexpectedly "
                        f"during {action!r}.{detail}"
                    )

            if now > deadline:
                req_path.unlink(missing_ok=True)
                raise WorkerError(
                    f"Timed out after {timeout:.1f}s waiting for Whistle worker "
                    f"response (action={action!r})."
                )
            time.sleep(POLL_INTERVAL_SEC)

        if retry_once:
            continue

    raise WorkerError(f"Whistle worker request failed after retry (action={action!r}).")
