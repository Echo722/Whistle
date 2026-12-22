"""Installer for whistle-cli runtime config and Agent Skill (1:1 target parity with reaper-cli)."""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
from importlib import resources
from pathlib import Path

from whistle_cli.ipc_client import (
    _infer_models_dir,
    _normalize_profile,
    _resolve_profile,
    read_saved_config,
    write_saved_config,
)

SKILL_NAME = "whistle-cli"
SKILL_TARGETS = ("agents", "antigravity", "claude", "codex", "cursor", "gemini")


class InstallError(RuntimeError):
    pass


def skill_target_dir(target: str) -> Path:
    """Resolve the global skills root directory for a supported coding agent target."""
    home = Path.home()
    targets = {
        "agents": home / ".agents" / "skills",
        "antigravity": home / ".gemini" / "config" / "skills",
        "claude": home / ".claude" / "skills",
        "codex": home / ".codex" / "skills",
        "cursor": home / ".cursor" / "skills",
        "gemini": home / ".gemini" / "skills",
    }
    if target not in targets:
        raise InstallError(f"unknown skill target {target!r}; choose from {sorted(targets)}")
    return targets[target]


def install_skill(target: str = "agents", skills_dir: str | None = None) -> Path:
    """Copy bundled SKILL.md into the target agent's global skills folder."""
    root = Path(skills_dir).expanduser().resolve() if skills_dir else skill_target_dir(target)
    dst = root / SKILL_NAME / "SKILL.md"
    dst.parent.mkdir(parents=True, exist_ok=True)

    src = resources.files("whistle_cli").joinpath("skill_data", "SKILL.md")
    dst.write_bytes(src.read_bytes())

    print(f"installed skill : {dst}")
    print()
    print("Next steps:")
    print("  1. Verify library & worker config: whistle-cli doctor")
    print("  2. Start a new agent session so the skill is discovered.")
    return dst


def configure_whistle(
    *,
    whistle_dir: str | None = None,
    db_path: str | None = None,
    models_dir: str | None = None,
    profile: str | None = None,
) -> Path:
    """Detect Whistle repo or portable bundle and save ``%APPDATA%/whistle-cli/config.json``."""
    base_dir = Path(whistle_dir).expanduser().resolve() if whistle_dir else Path.cwd().resolve()

    resolved_db: Path | None = Path(db_path).expanduser().resolve() if db_path else None
    if resolved_db is None:
        for cand in (
            base_dir / ".local" / "library.sqlite3",
            base_dir / "data" / "library.sqlite3",
            base_dir / "library.sqlite3",
        ):
            if cand.is_file():
                resolved_db = cand.resolve()
                break
    if resolved_db is None:
        # Default to .local/library.sqlite3 if inside a repo, else data/library.sqlite3 if portable
        if (base_dir / "pyproject.toml").is_file():
            resolved_db = (base_dir / ".local" / "library.sqlite3").resolve()
        else:
            resolved_db = (base_dir / "data" / "library.sqlite3").resolve()

    data_dir = resolved_db.parent
    app_root = data_dir.parent

    # Detect runtime runner (portable whistle-cli.exe vs repo .venv python)
    def _find_venv_py(root: Path) -> Path | None:
        cand = (
            root / ".venv" / "Scripts" / "python.exe"
            if os.name == "nt"
            else root / ".venv" / "bin" / "python"
        )
        return cand.resolve() if cand.is_file() else None

    portable_cli = (
        base_dir / ("whistle-cli.exe" if os.name == "nt" else "whistle-cli")
        if (base_dir / ("whistle-cli.exe" if os.name == "nt" else "whistle-cli")).is_file()
        else app_root / ("whistle-cli.exe" if os.name == "nt" else "whistle-cli")
    )
    venv_py = _find_venv_py(base_dir) or _find_venv_py(app_root)
    if portable_cli.is_file():
        runtime_kind = "frozen"
        runner_exe = portable_cli.resolve()
    elif venv_py is not None:
        runtime_kind = "venv"
        runner_exe = venv_py
    else:
        raise InstallError(
            f"Could not find Whistle runtime (.venv python or whistle-cli.exe) "
            f"under {base_dir} or {app_root}. "
            "Pass --dir <path-to-AudioSearchTool-or-Whistle-folder>."
        )

    src_dir: Path | None = None
    for s_cand in (base_dir / "src", app_root / "src"):
        if (s_cand / "audiosearch" / "__init__.py").is_file():
            src_dir = s_cand.resolve()
            break

    saved_cfg = read_saved_config() or {}
    eff_profile = _normalize_profile(profile) or _resolve_profile(
        data_dir, saved_cfg, prefer_saved=False
    )

    resolved_models: Path | None = Path(models_dir).expanduser().resolve() if models_dir else None
    if resolved_models is None:
        inferred = _infer_models_dir(data_dir, profile=eff_profile)
        if inferred is not None:
            resolved_models = inferred.resolve()

    cfg_file = write_saved_config(
        {
            "data_dir": str(data_dir),
            "db_path": str(resolved_db),
            "models_dir": str(resolved_models) if resolved_models else "",
            "runtime_kind": runtime_kind,
            "runner_exe": str(runner_exe),
            "pythonpath": str(src_dir) if src_dir else "",
            "profile": eff_profile,
        }
    )
    print(f"config written  : {cfg_file}")
    print(f"library db      : {resolved_db} (exists: {resolved_db.is_file()})")
    print(f"runtime runner  : {runner_exe} ({runtime_kind})")
    print(f"models dir      : {resolved_models or '(auto/HF_HOME)'}")
    print(f"ai profile      : {eff_profile}")
    return cfg_file


def _norm_dir_key(p: str | Path) -> str:
    s = os.path.normpath(os.path.expandvars(str(p).strip().strip('"')))
    return s.rstrip("\\/").casefold() if os.name == "nt" else s.rstrip("/")


def _is_within_dir(candidate: Path, root: Path) -> bool:
    try:
        cand_norm = os.path.normcase(os.path.normpath(str(candidate.resolve())))
        root_norm = os.path.normcase(os.path.normpath(str(root.resolve())))
        return os.path.commonpath([cand_norm, root_norm]) == root_norm
    except (OSError, ValueError):
        return False


def _is_unsafe_python_or_venv_dir(directory: Path) -> bool:
    """Return True if ``directory`` belongs to a Python interpreter or virtualenv."""
    try:
        resolved = directory.resolve()
    except OSError:
        resolved = directory

    if any(part.casefold() == ".venv" for part in resolved.parts):
        return True
    try:
        if (resolved / "pyvenv.cfg").is_file() or (resolved.parent / "pyvenv.cfg").is_file():
            return True
    except OSError:
        pass

    virt_env = os.environ.get("VIRTUAL_ENV", "").strip()
    if virt_env and _is_within_dir(resolved, Path(virt_env)):
        return True

    if not getattr(sys, "frozen", False):
        exe_parent = Path(sys.executable).resolve().parent
        if _is_within_dir(resolved, exe_parent):
            return True
        prefix_p = Path(sys.prefix).resolve() if sys.prefix else None
        base_prefix_str = getattr(sys, "base_prefix", "")
        base_p = Path(base_prefix_str).resolve() if base_prefix_str else None
        if prefix_p is not None and (os.name == "nt" or prefix_p != base_p):
            if _is_within_dir(resolved, prefix_p):
                return True
        if base_p is not None:
            if os.name == "nt":
                if _is_within_dir(resolved, base_p):
                    return True
            else:
                base_keys = {_norm_dir_key(base_p), _norm_dir_key(base_p / "bin")}
                if _norm_dir_key(resolved) in base_keys:
                    return True

    return False


def _resolve_entry_path(entry: Path) -> Path:
    """Resolve only the parent directory so symlinked CLI launchers are not dereferenced."""
    try:
        return entry.parent.resolve() / entry.name
    except OSError:
        return entry


def _find_external_whistle_cli() -> Path | None:
    """Find ``whistle-cli`` on PATH, skipping any Python/virtualenv directories."""
    first = shutil.which("whistle-cli")
    if not first:
        return None
    first_p = _resolve_entry_path(Path(first))
    if not _is_unsafe_python_or_venv_dir(first_p.parent):
        return first_p

    cli_names = ("whistle-cli.exe", "whistle-cli.cmd") if os.name == "nt" else ("whistle-cli",)
    for raw_entry in os.environ.get("PATH", "").split(os.pathsep):
        cleaned = raw_entry.strip().strip('"')
        if not cleaned:
            continue
        entry_dir = Path(os.path.expandvars(cleaned))
        try:
            resolved_dir = entry_dir.resolve()
        except OSError:
            resolved_dir = entry_dir
        if _is_unsafe_python_or_venv_dir(resolved_dir):
            continue
        for cname in cli_names:
            cand = resolved_dir / cname
            try:
                if cand.is_file():
                    return cand
            except OSError:
                continue
    return None


def _resolve_setup_cli_dir(
    *,
    home: Path,
    portable_runner: Path | None = None,
) -> Path | None:
    """Locate the standalone ``whistle-cli`` bin directory safe to add to User PATH."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent

    cli_names = ("whistle-cli.exe", "whistle-cli.cmd") if os.name == "nt" else ("whistle-cli",)
    cli_names_cf = {n.casefold() for n in cli_names}

    # 1. If launched directly via an external whistle-cli binary outside Python/.venv
    argv0 = sys.argv[0] if sys.argv else ""
    if argv0:
        try:
            argv_p = Path(argv0).expanduser()
            if argv_p.name.casefold() in cli_names_cf and argv_p.is_file():
                argv_dir = argv_p.parent.resolve()
                if not _is_unsafe_python_or_venv_dir(argv_dir):
                    return argv_dir
        except OSError:
            pass

    # 2. Standard `uv tool install` target (~/.local/bin) when whistle-cli is present
    local_bin = home / ".local" / "bin"
    if not _is_unsafe_python_or_venv_dir(local_bin):
        for cname in cli_names:
            try:
                if (local_bin / cname).is_file():
                    return local_bin.resolve()
            except OSError:
                continue

    # 3. External whistle-cli on PATH (excluding .venv / sys.prefix / Python dirs)
    ext_cli = _find_external_whistle_cli()
    if ext_cli is not None:
        return ext_cli.parent

    # 4. Portable frozen runner discovered by configure_whistle (e.g. --dir D:\Whistle)
    if portable_runner is not None:
        try:
            if portable_runner.is_file():
                pdir = portable_runner.parent.resolve()
                if not _is_unsafe_python_or_venv_dir(pdir):
                    return pdir
        except OSError:
            pass

    return None


def _add_dir_to_win32_user_path(target_dir: Path) -> bool:
    if sys.platform != "win32":
        return False
    import winreg

    resolved_str = str(target_dir.resolve())
    target_key = os.path.normpath(resolved_str).rstrip("\\/").casefold()
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ) as key:
            raw_val, reg_type = winreg.QueryValueEx(key, "Path")
            raw_path = str(raw_val or "")
    except FileNotFoundError:
        raw_path, reg_type = "", int(winreg.REG_EXPAND_SZ)

    entries = [e.strip() for e in raw_path.split(";") if e.strip()]
    if any(
        os.path.normpath(os.path.expandvars(e.strip('"'))).rstrip("\\/").casefold() == target_key
        for e in entries
    ):
        return False

    entries.append(resolved_str)
    eff_type = (
        int(reg_type)
        if reg_type in (winreg.REG_SZ, winreg.REG_EXPAND_SZ)
        else int(winreg.REG_EXPAND_SZ)
    )
    with winreg.CreateKeyEx(
        winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_SET_VALUE
    ) as key:
        winreg.SetValueEx(key, "Path", 0, eff_type, ";".join(entries))

    try:
        res = ctypes.c_size_t(0)
        ctypes.windll.user32.SendMessageTimeoutW(
            0xFFFF, 0x001A, 0, "Environment", 0x0002, 1000, ctypes.byref(res)
        )
    except Exception:
        pass
    return True


def setup_all(
    *,
    whistle_dir: str | None = None,
    db_path: str | None = None,
    models_dir: str | None = None,
) -> None:
    """One-command setup: bind config.json, add CLI dir to User PATH, and install all Skills."""
    if whistle_dir is None and getattr(sys, "frozen", False):
        whistle_dir = str(Path(sys.executable).resolve().parent)
    configure_whistle(whistle_dir=whistle_dir, db_path=db_path, models_dir=models_dir)

    saved_cfg = read_saved_config() or {}
    portable_runner: Path | None = None
    if saved_cfg.get("runtime_kind") == "frozen" and saved_cfg.get("runner_exe"):
        portable_runner = Path(str(saved_cfg["runner_exe"]))

    home = Path.home()
    cli_dir = _resolve_setup_cli_dir(home=home, portable_runner=portable_runner)
    if cli_dir is not None:
        if _add_dir_to_win32_user_path(cli_dir):
            print(f"user PATH added : {cli_dir}")
        else:
            print(f"user PATH ok    : {cli_dir}")
        write_saved_config({"cli_bin_dir": str(cli_dir)})
    else:
        print(
            "user PATH skip  : no standalone whistle-cli found outside Python/.venv; "
            "run `uv tool install --force ./tools/whistle-cli` or deploy from Whistle Settings."
        )
    skill_bytes = resources.files("whistle_cli").joinpath("skill_data", "SKILL.md").read_bytes()
    auto_targets = [
        ("agents", True, home / ".agents" / "skills"),
        ("codex", (home / ".codex").is_dir(), home / ".codex" / "skills"),
        (
            "antigravity",
            (home / ".gemini" / "config").is_dir(),
            home / ".gemini" / "config" / "skills",
        ),
        ("claude", (home / ".claude").is_dir(), home / ".claude" / "skills"),
        ("cursor", (home / ".cursor").is_dir(), home / ".cursor" / "skills"),
        ("gemini", (home / ".gemini").is_dir(), home / ".gemini" / "skills"),
    ]
    for name, enabled, root in auto_targets:
        if not enabled:
            continue
        dst = root / SKILL_NAME / "SKILL.md"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(skill_bytes)
        print(f"installed skill : [{name}] {dst}")
