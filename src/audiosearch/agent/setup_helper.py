"""One-click GUI & CLI onboarding helper for whistle-cli (User PATH + config.json + Agent Skills).

Designed so sound designers using portable ``Whistle-win64.zip`` can deploy ``whistle-cli`` and
``SKILL.md`` across all installed AI coding agents with a single button click inside Settings.
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

SKILL_NAME = "whistle-cli"


@dataclass(frozen=True, slots=True)
class CliIntegrationStatus:
    configured: bool
    config_matches_db: bool
    cli_on_path: bool
    cli_exe_path: str
    installed_targets: tuple[str, ...]
    needs_repair: bool
    summary_text: str


@dataclass(frozen=True, slots=True)
class CliSetupReport:
    config_file: Path
    cli_exe_path: str
    path_updated: bool
    path_dir_added: str
    installed_skills: tuple[tuple[str, Path], ...]
    notes: tuple[str, ...]


def _default_appdata_dir() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base)


def _norm_dir_key(p: str | Path) -> str:
    s = os.path.normpath(os.path.expandvars(str(p).strip().strip('"')))
    return s.rstrip("\\/").casefold() if os.name == "nt" else s.rstrip("/")


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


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
    if _safe_is_file(resolved / "pyvenv.cfg") or _safe_is_file(resolved.parent / "pyvenv.cfg"):
        return True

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
            if _safe_is_file(cand):
                return cand
    return None


def _read_bundled_skill_bytes() -> bytes:
    try:
        ref = resources.files("whistle_cli").joinpath("skill_data", "SKILL.md")
        data = ref.read_bytes()
        if data:
            return data
    except Exception:
        pass

    # Fallback for source-tree runs when whistle_cli is not yet on sys.path
    here = Path(__file__).resolve()
    repo_root = here.parents[3]
    cand = repo_root / "tools" / "whistle-cli" / "whistle_cli" / "skill_data" / "SKILL.md"
    if _safe_is_file(cand):
        return cand.read_bytes()
    raise FileNotFoundError("Bundled whistle-cli SKILL.md could not be located.")


def _read_win32_user_path() -> tuple[str, int]:
    if sys.platform != "win32":
        return os.environ.get("PATH", ""), 0
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ) as key:
            val, reg_type = winreg.QueryValueEx(key, "Path")
            return str(val or ""), int(reg_type)
    except FileNotFoundError:
        return "", int(winreg.REG_EXPAND_SZ)


def _write_win32_user_path(new_path_str: str, reg_type: int | None = None) -> None:
    if sys.platform != "win32":
        return
    import winreg

    eff_type = (
        int(reg_type)
        if reg_type in (winreg.REG_SZ, winreg.REG_EXPAND_SZ)
        else int(winreg.REG_EXPAND_SZ)
    )
    with winreg.CreateKeyEx(
        winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_SET_VALUE
    ) as key:
        winreg.SetValueEx(key, "Path", 0, eff_type, new_path_str)

    # Broadcast WM_SETTINGCHANGE with a bounded 1s timeout so GUI never stalls on hung windows.
    try:
        HWND_BROADCAST = 0xFFFF
        WM_SETTINGCHANGE = 0x001A
        SMTO_ABORTIFHUNG = 0x0002
        result = ctypes.c_size_t(0)
        ctypes.windll.user32.SendMessageTimeoutW(
            HWND_BROADCAST,
            WM_SETTINGCHANGE,
            0,
            "Environment",
            SMTO_ABORTIFHUNG,
            1000,
            ctypes.byref(result),
        )
    except Exception:
        pass


def ensure_dir_on_user_path(
    target_dir: Path,
    *,
    previous_dir: str | Path | None = None,
    read_user_path: Callable[[], tuple[str, int]] = _read_win32_user_path,
    write_user_path: Callable[[str, int], None] = _write_win32_user_path,
) -> bool:
    """Ensure ``target_dir`` is in User PATH (pruning stale ``previous_dir`` if folder moved)."""
    resolved_str = str(target_dir.resolve())
    target_key = _norm_dir_key(resolved_str)
    prev_key = _norm_dir_key(previous_dir) if previous_dir else ""

    # Always keep current process PATH updated as well.
    cur_proc_parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p.strip()]
    if all(_norm_dir_key(p) != target_key for p in cur_proc_parts):
        os.environ["PATH"] = f"{resolved_str}{os.pathsep}{os.environ.get('PATH', '')}".strip(
            os.pathsep
        )

    if sys.platform != "win32":
        return False

    raw_user_path, reg_type = read_user_path()
    entries = [e.strip() for e in raw_user_path.split(";") if e.strip()]

    cleaned: list[str] = []
    has_target = False
    changed = False
    for entry in entries:
        ekey = _norm_dir_key(entry)
        if ekey == target_key:
            if not has_target:
                cleaned.append(entry)
                has_target = True
            else:
                changed = True
            continue
        # Drop old Whistle directory if the portable folder was moved/deleted.
        if (
            prev_key
            and ekey == prev_key
            and not Path(os.path.expandvars(entry.strip('"'))).exists()
        ):
            changed = True
            continue
        cleaned.append(entry)

    if not has_target:
        cleaned.append(resolved_str)
        changed = True

    if changed:
        write_user_path(";".join(cleaned), reg_type)
    return changed


def detect_skill_destinations(home_dir: Path | None = None) -> list[tuple[str, Path]]:
    """Return ``(target_name, skills_root_dir)`` for ``.agents`` plus any installed AI clients."""
    home = Path(home_dir) if home_dir is not None else Path.home()
    out: list[tuple[str, Path]] = [("agents", home / ".agents" / "skills")]

    optional_clients = (
        ("codex", home / ".codex", home / ".codex" / "skills"),
        ("antigravity", home / ".gemini" / "config", home / ".gemini" / "config" / "skills"),
        ("claude", home / ".claude", home / ".claude" / "skills"),
        ("cursor", home / ".cursor", home / ".cursor" / "skills"),
        ("gemini", home / ".gemini", home / ".gemini" / "skills"),
    )
    for name, probe_dir, skills_root in optional_clients:
        try:
            is_dir = probe_dir.is_dir()
        except OSError:
            is_dir = False
        if is_dir:
            out.append((name, skills_root))
    return out


def inspect_cli_integration_status(
    db_path: str | Path,
    *,
    home_dir: Path | None = None,
    appdata_dir: Path | None = None,
    read_user_path: Callable[[], tuple[str, int]] = _read_win32_user_path,
) -> CliIntegrationStatus:
    """Fast (<5 ms) zero-subprocess check of whistle-cli PATH, config.json, and installed Skills."""
    home = Path(home_dir) if home_dir is not None else Path.home()
    appdata = Path(appdata_dir) if appdata_dir is not None else _default_appdata_dir()
    try:
        resolved_db = Path(db_path).resolve()
    except OSError:
        resolved_db = Path(db_path)

    cfg_file = appdata / "whistle-cli" / "config.json"
    cfg_data: dict[str, Any] = {}
    if _safe_is_file(cfg_file):
        try:
            parsed = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
            if isinstance(parsed, dict):
                cfg_data = parsed
        except (OSError, json.JSONDecodeError):
            pass

    configured = bool(cfg_data.get("db_path") and cfg_data.get("runner_exe"))
    cfg_db_matches = False
    runner_exists = False
    if configured:
        try:
            cfg_db_matches = Path(str(cfg_data["db_path"])).resolve() == resolved_db
        except OSError:
            cfg_db_matches = False
        runner_exists = _safe_is_file(Path(str(cfg_data["runner_exe"])))

    # Check both current process PATH and persistent Windows User PATH
    is_frozen = bool(getattr(sys, "frozen", False))
    cli_names = ("whistle-cli.exe", "whistle-cli.cmd") if os.name == "nt" else ("whistle-cli",)
    if is_frozen:
        which_hit = shutil.which("whistle-cli")
    else:
        ext_hit = _find_external_whistle_cli()
        which_hit = str(ext_hit) if ext_hit is not None else None

    user_path_read_failed = False
    try:
        user_path_raw, _ = read_user_path()
    except OSError:
        user_path_raw = ""
        user_path_read_failed = True

    user_path_hit: str | None = None
    for raw_entry in user_path_raw.split(os.pathsep):
        cleaned = raw_entry.strip().strip('"').strip()
        if not cleaned:
            continue
        expanded = os.path.expandvars(cleaned).strip().strip('"').strip()
        if not expanded:
            continue
        entry_dir = Path(expanded)
        if not is_frozen and _is_unsafe_python_or_venv_dir(entry_dir):
            continue
        for cname in cli_names:
            cand = entry_dir / cname
            if _safe_is_file(cand):
                user_path_hit = str(cand)
                break
        if user_path_hit:
            break

    cli_exe = user_path_hit or which_hit or ""
    cli_on_path = bool(cli_exe and _safe_is_file(Path(cli_exe)))

    installed_targets: list[str] = []
    for name, skills_root in detect_skill_destinations(home):
        if _safe_is_file(skills_root / SKILL_NAME / "SKILL.md"):
            installed_targets.append(name)

    needs_repair = user_path_read_failed or not (
        configured and cfg_db_matches and runner_exists and cli_on_path and installed_targets
    )

    if not needs_repair:
        targets_str = ", ".join(installed_targets)
        summary = f"当前状态：已就绪 · whistle-cli 已加入 PATH · 已部署 Skill ({targets_str})"
    elif user_path_read_failed:
        summary = (
            "当前状态：无法读取系统用户 PATH（权限受限或注册表异常），"
            "请检查环境权限后点击右侧按钮重试部署"
        )
    elif configured and (not runner_exists or not cfg_db_matches):
        summary = "当前状态：检测到曲库或程序目录变更，点击右侧按钮一键修复路径与 Skill"
    else:
        summary = (
            "当前状态：尚未完成全局部署（点击右侧一键将 whistle-cli 加入 PATH 并安装 AI Skill）"
        )

    return CliIntegrationStatus(
        configured=configured,
        config_matches_db=cfg_db_matches,
        cli_on_path=cli_on_path,
        cli_exe_path=cli_exe,
        installed_targets=tuple(installed_targets),
        needs_repair=needs_repair,
        summary_text=summary,
    )


def _read_desktop_settings_profile(data_dir: Path) -> str | None:
    for fname in ("browser-settings.json", "settings.json"):
        cand = data_dir / fname
        if not _safe_is_file(cand):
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


def _resolve_profile_for_dir(
    data_dir: Path,
    existing_cfg: dict[str, Any],
    *,
    explicit_profile: str | None = None,
) -> str:
    explicit = str(explicit_profile or "").strip().lower()
    if explicit in {"large", "small"}:
        return explicit
    local_prof = _read_desktop_settings_profile(data_dir)
    if local_prof is not None:
        return local_prof
    saved_prof = str(existing_cfg.get("profile") or "").strip().lower()
    if saved_prof in {"large", "small"}:
        saved_dir_raw = existing_cfg.get("data_dir") or (
            str(Path(existing_cfg["db_path"]).parent) if existing_cfg.get("db_path") else ""
        )
        if not saved_dir_raw:
            return saved_prof
        try:
            if Path(saved_dir_raw).resolve() == data_dir.resolve():
                return saved_prof
        except OSError:
            pass
    return "large"


def _build_portable_cmd_shim(runner_exe: Path) -> str:
    """Build a fast Windows ``.cmd`` shim with atomic temp dir, safe stdin & UTF-8."""
    escaped_runner = str(runner_exe).replace("%", "%%")
    invoke_prefix = "call " if runner_exe.suffix.lower() in (".cmd", ".bat") else ""
    ps_stdin_copy = (
        "if ([Console]::IsInputRedirected) { "
        "$fs=[IO.File]::Create($env:WCLI_IN); "
        "try { [Console]::OpenStandardInput().CopyTo($fs) } finally { $fs.Dispose() } }"
    )
    lines = [
        "@echo off",
        "setlocal DisableDelayedExpansion",
        "chcp 65001 >nul 2>nul",
        f'set "WCLI_RUNNER={escaped_runner}"',
        'set "WHISTLE_CLI_STDIN_FILE="',
        'set "WCLI_STDIN=0"',
        'set "WCLI_PREV_AF=0"',
        ":wcli_argloop",
        'set "WCLI_ARG="',
        "set WCLI_ARG=%1",
        "if not defined WCLI_ARG goto :wcli_argdone",
        "setlocal EnableDelayedExpansion",
        'set "WCLI_NEXT_AF=0"',
        'set "WCLI_HIT=0"',
        'set "WCLI_STOP=0"',
        'if "!WCLI_ARG!"=="--" set "WCLI_STOP=1"',
        'if "!WCLI_ARG!"==""--"" set "WCLI_STOP=1"',
        'if "!WCLI_PREV_AF!"=="1" (',
        '  if "!WCLI_ARG!"=="-" set "WCLI_HIT=1"',
        '  if "!WCLI_ARG!"==""-"" set "WCLI_HIT=1"',
        ")",
        'if "!WCLI_ARG!"=="--args-file" set "WCLI_NEXT_AF=1"',
        'if "!WCLI_ARG!"==""--args-file"" set "WCLI_NEXT_AF=1"',
        'if "!WCLI_ARG!"==""--args-file=-"" set "WCLI_HIT=1"',
        'for /f "tokens=1-3" %%A in ("!WCLI_STOP! !WCLI_NEXT_AF! !WCLI_HIT!") do (',
        "  endlocal",
        '  if "%%C"=="1" (',
        '    set "WCLI_STDIN=1"',
        "    goto :wcli_argdone",
        "  )",
        '  if "%%A"=="1" goto :wcli_argdone',
        '  set "WCLI_PREV_AF=%%B"',
        ")",
        "shift",
        "goto :wcli_argloop",
        ":wcli_argdone",
        'set "WCLI_TMP=%TEMP%"',
        'if not defined WCLI_TMP set "WCLI_TMP=%TMP%"',
        'if not defined WCLI_TMP set "WCLI_TMP=."',
        'set "WCLI_T=%TIME::=%"',
        'set "WCLI_T=%WCLI_T:.=%"',
        'set "WCLI_T=%WCLI_T:,=%"',
        'set "WCLI_T=%WCLI_T:/=%"',
        'set "WCLI_T=%WCLI_T: =0%"',
        'set "WCLI_DIR="',
        "set /a WCLI_N=0",
        ":wcli_mkd",
        "set /a WCLI_N+=1",
        'set "WCLI_ID=%WCLI_T%-%RANDOM%-%WCLI_N%"',
        'set "WCLI_CAND=%WCLI_TMP%\\wcli-%WCLI_ID%"',
        'mkdir "%WCLI_CAND%" 2>nul && goto :wcli_gotd',
        "if %WCLI_N% lss 256 goto :wcli_mkd",
        "exit /b 1",
        ":wcli_gotd",
        'set "WCLI_DIR=%WCLI_CAND%"',
        'set "WCLI_OUT=%WCLI_DIR%\\wcli-out-%WCLI_ID%.txt"',
        'set "WCLI_ERR=%WCLI_DIR%\\wcli-err-%WCLI_ID%.txt"',
        'set "WCLI_IN=%WCLI_DIR%\\wcli-in-%WCLI_ID%.bin"',
        (
            'if "%WCLI_STDIN%"=="1" '
            "powershell -NoProfile -ExecutionPolicy Bypass -Command "
            f'"{ps_stdin_copy}"'
        ),
        'if exist "%WCLI_IN%" set "WHISTLE_CLI_STDIN_FILE=%WCLI_IN%"',
        'set "PYTHONUTF8=1"',
        'set "PYTHONIOENCODING=utf-8"',
        f'{invoke_prefix}"%WCLI_RUNNER%" --cli-redirect "%WCLI_OUT%" "%WCLI_ERR%" %*',
        'set "WCLI_RC=%ERRORLEVEL%"',
        'if exist "%WCLI_OUT%" type "%WCLI_OUT%"',
        'if exist "%WCLI_ERR%" type "%WCLI_ERR%" 1>&2',
        'rd /s /q "%WCLI_DIR%" >nul 2>nul',
        "exit /b %WCLI_RC%",
    ]
    return "\r\n".join(lines) + "\r\n"


def _build_portable_ps1_shim(runner_exe: Path) -> str:
    """Build a Windows PowerShell 5.1+ shim with CRT arg quoting, pipeline stdin/stdout & UTF-8."""
    ps_runner = str(runner_exe).replace("'", "''")
    lines = [
        "function Quote-WinArg([string]$s) {",
        "  if ($null -eq $s -or $s.Length -eq 0) { return '\"\"' }",
        "  if ($s -notmatch '[\\s\"]') { return $s }",
        "  $sb = New-Object System.Text.StringBuilder",
        "  [void]$sb.Append('\"')",
        "  $bs = 0",
        "  for ($i = 0; $i -lt $s.Length; $i++) {",
        "    $ch = $s[$i]",
        "    if ($ch -eq '\\') {",
        "      $bs++",
        "    } elseif ($ch -eq '\"') {",
        "      if ($bs -gt 0) { [void]$sb.Append('\\', $bs * 2); $bs = 0 }",
        "      [void]$sb.Append('\\\"')",
        "    } else {",
        "      if ($bs -gt 0) { [void]$sb.Append('\\', $bs); $bs = 0 }",
        "      [void]$sb.Append($ch)",
        "    }",
        "  }",
        "  if ($bs -gt 0) { [void]$sb.Append('\\', $bs * 2) }",
        "  [void]$sb.Append('\"')",
        "  return $sb.ToString()",
        "}",
        f"$runner = '{ps_runner}'",
        '$id = [guid]::NewGuid().ToString("N")',
        '$out = Join-Path $env:TEMP "wcli-out-$id.txt"',
        '$err = Join-Path $env:TEMP "wcli-err-$id.txt"',
        "$inFile = $null",
        "$utf8NoBom = New-Object System.Text.UTF8Encoding($false)",
        "$wantsStdin = $false",
        "for ($i = 0; $i -lt $args.Count; $i++) {",
        "  $tok = [string]$args[$i]",
        '  if ($tok -ceq "--") { break }',
        '  if ($tok -ceq "--args-file=-") { $wantsStdin = $true; break }',
        (
            '  if ($tok -ceq "--args-file" -and ($i + 1) -lt $args.Count '
            '-and ([string]$args[$i + 1]) -ceq "-") { $wantsStdin = $true; break }'
        ),
        "}",
        "try {",
        "  $psi = New-Object System.Diagnostics.ProcessStartInfo",
        "  $psi.FileName = $runner",
        '  $allArgs = @("--cli-redirect", $out, $err)',
        "  foreach ($a in $args) { $allArgs += [string]$a }",
        "  $quoted = foreach ($a in $allArgs) { Quote-WinArg $a }",
        "  $psi.Arguments = ($quoted -join ' ')",
        "  $psi.UseShellExecute = $false",
        "  $psi.CreateNoWindow = $true",
        '  $psi.EnvironmentVariables["PYTHONUTF8"] = "1"',
        '  $psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8"',
        '  [void]$psi.EnvironmentVariables.Remove("WHISTLE_CLI_STDIN_FILE")',
        (
            "  $isPsPipeline = $MyInvocation.ExpectingInput "
            "-and -not [string]::IsNullOrEmpty($MyInvocation.Line)"
        ),
        "  if ($isPsPipeline) {",
        '    $inFile = Join-Path $env:TEMP "wcli-in-$id.bin"',
        "    $piped = @(Get-Variable -Name input -ValueOnly)",
        '    $joined = ($piped | ForEach-Object { [string]$_ }) -join "`n"',
        "    [IO.File]::WriteAllText($inFile, $joined, $utf8NoBom)",
        '    $psi.EnvironmentVariables["WHISTLE_CLI_STDIN_FILE"] = $inFile',
        "  } elseif ($wantsStdin -and [Console]::IsInputRedirected) {",
        '    $inFile = Join-Path $env:TEMP "wcli-in-$id.bin"',
        "    $inStream = [Console]::OpenStandardInput()",
        "    $fs = [IO.File]::Create($inFile)",
        "    try { $inStream.CopyTo($fs) } finally { $fs.Dispose() }",
        '    $psi.EnvironmentVariables["WHISTLE_CLI_STDIN_FILE"] = $inFile',
        "  }",
        "  $p = [System.Diagnostics.Process]::Start($psi)",
        "  $p.WaitForExit()",
        "  [Console]::OutputEncoding = $utf8NoBom",
        "  if (Test-Path -LiteralPath $out) {",
        "    $text = [IO.File]::ReadAllText($out, $utf8NoBom)",
        "    if ($text.Length -gt 0) {",
        '      $text = $text -replace "`r`n", "`n"',
        '      if ($text.EndsWith("`n")) { $text = $text.Substring(0, $text.Length - 1) }',
        "      Write-Output $text",
        "    }",
        "  }",
        "  if (Test-Path -LiteralPath $err) {",
        "    $errText = [IO.File]::ReadAllText($err, $utf8NoBom)",
        "    if ($errText.Length -gt 0) {",
        "      [Console]::Error.Write($errText)",
        "      [Console]::Error.Flush()",
        "    }",
        "  }",
        "  exit $p.ExitCode",
        "} finally {",
        "  if (Test-Path -LiteralPath $out) {",
        "    Remove-Item -LiteralPath $out -Force -ErrorAction SilentlyContinue",
        "  }",
        "  if (Test-Path -LiteralPath $err) {",
        "    Remove-Item -LiteralPath $err -Force -ErrorAction SilentlyContinue",
        "  }",
        "  if ($null -ne $inFile -and (Test-Path -LiteralPath $inFile)) {",
        "    Remove-Item -LiteralPath $inFile -Force -ErrorAction SilentlyContinue",
        "  }",
        "}",
    ]
    return "\r\n".join(lines) + "\r\n"


def deploy_cli_and_skills(
    db_path: str | Path,
    *,
    models_dir: Path | None = None,
    profile: str | None = None,
    home_dir: Path | None = None,
    appdata_dir: Path | None = None,
    frozen_exe_dir: Path | None = None,
    read_user_path: Callable[[], tuple[str, int]] = _read_win32_user_path,
    write_user_path: Callable[[str, int], None] = _write_win32_user_path,
) -> CliSetupReport:
    """One-click deployment: bind config.json, register User PATH, and install Agent Skills."""
    home = Path(home_dir) if home_dir is not None else Path.home()
    appdata = Path(appdata_dir) if appdata_dir is not None else _default_appdata_dir()
    resolved_db = Path(db_path).resolve()
    data_dir = resolved_db.parent

    cfg_file = appdata / "whistle-cli" / "config.json"
    existing_cfg: dict[str, Any] = {}
    prev_cli_dir = ""
    if _safe_is_file(cfg_file):
        try:
            old = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
            if isinstance(old, dict):
                existing_cfg = old
                prev_cli_dir = str(old.get("cli_bin_dir") or "")
        except (OSError, json.JSONDecodeError):
            pass

    notes: list[str] = []
    is_frozen = frozen_exe_dir is not None or bool(getattr(sys, "frozen", False))
    cli_bin_name = "whistle-cli.exe" if os.name == "nt" else "whistle-cli"

    if is_frozen:
        exe_dir = (
            Path(frozen_exe_dir).resolve()
            if frozen_exe_dir is not None
            else Path(sys.executable).resolve().parent
        )
        cli_cand = exe_dir / cli_bin_name
        gui_cand = exe_dir / ("Whistle.exe" if os.name == "nt" else "Whistle")
        runner_exe = (
            cli_cand
            if _safe_is_file(cli_cand)
            else (gui_cand if _safe_is_file(gui_cand) else Path(sys.executable).resolve())
        )
        runtime_kind = "frozen"
        pythonpath_str = ""
        if _safe_is_file(cli_cand):
            cli_bin_dir = exe_dir
            cli_exe_path = str(cli_cand)
        elif os.name == "nt":
            # Hot-patched v0.2.x portable bundle (before full zip rebuild): create console shim
            local_bin = home / ".local" / "bin"
            local_bin.mkdir(parents=True, exist_ok=True)
            ps_shim = local_bin / "whistle-cli.ps1"
            cmd_shim = local_bin / "whistle-cli.cmd"
            ps_shim.write_text(_build_portable_ps1_shim(runner_exe), encoding="utf-8-sig")
            cmd_shim.write_text(_build_portable_cmd_shim(runner_exe), encoding="utf-8")
            cli_bin_dir = local_bin
            cli_exe_path = str(cmd_shim)
            notes.append("已为在线热更新版自动生成 whistle-cli 命令行桥接器")
        else:
            cli_bin_dir = exe_dir
            cli_exe_path = str(runner_exe)
    else:
        runtime_kind = "venv"
        runner_exe = Path(sys.executable).resolve()
        here = Path(__file__).resolve()
        src_dir = here.parents[2]
        repo_root = src_dir.parent
        pythonpath_str = (
            str(src_dir) if _safe_is_file(src_dir / "audiosearch" / "__init__.py") else ""
        )

        local_bin = home / ".local" / "bin"
        local_cli = local_bin / cli_bin_name
        existing_which = _find_external_whistle_cli()
        pkg_dir = repo_root / "tools" / "whistle-cli"
        uv_exe = shutil.which("uv")
        allow_uv_install = home_dir is None or home.resolve() == Path.home().resolve()

        if (
            allow_uv_install
            and not _safe_is_file(local_cli)
            and existing_which is None
            and uv_exe
            and pkg_dir.is_dir()
        ):
            popen_kw: dict[str, Any] = {
                "capture_output": True,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "timeout": 30,
            }
            if os.name == "nt":
                popen_kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
            try:
                proc = subprocess.run(
                    [uv_exe, "tool", "install", "--force", str(pkg_dir)],
                    **popen_kw,
                )
                if proc.returncode == 0 and _safe_is_file(local_cli):
                    notes.append("已通过 uv 自动编译安装 whistle-cli 可执行文件")
            except (OSError, subprocess.SubprocessError):
                pass

        if _safe_is_file(local_cli):
            cli_bin_dir = local_bin
            cli_exe_path = str(local_cli)
        elif existing_which is not None:
            cli_exe_path = str(existing_which)
            cli_bin_dir = existing_which.parent
        else:
            # Pure fallback shim if neither frozen nor uv is available
            local_bin.mkdir(parents=True, exist_ok=True)
            if os.name == "nt":
                shim = local_bin / "whistle-cli.cmd"
                pp = f"{src_dir}{os.pathsep}{pkg_dir}".replace("%", "%%")
                runner_escaped = str(runner_exe).replace("%", "%%")
                shim.write_text(
                    "@echo off\r\n"
                    "set PYTHONUTF8=1\r\n"
                    "set PYTHONIOENCODING=utf-8\r\n"
                    f'set "PYTHONPATH={pp};%PYTHONPATH%"\r\n'
                    f'"{runner_escaped}" -m whistle_cli %*\r\n',
                    encoding="utf-8",
                )
                cli_exe_path = str(shim)
            else:
                shim = local_bin / "whistle-cli"
                shim.write_text(
                    "#!/usr/bin/env sh\n"
                    f'PYTHONPATH="{src_dir}:{pkg_dir}:$PYTHONPATH" '
                    f'exec "{runner_exe}" -m whistle_cli "$@"\n',
                    encoding="utf-8",
                )
                shim.chmod(0o755)
                cli_exe_path = str(shim)
            cli_bin_dir = local_bin
            notes.append("已生成本地命令行启动垫片")

    eff_profile = _resolve_profile_for_dir(data_dir, existing_cfg, explicit_profile=profile)

    if models_dir is None:
        from audiosearch.ai.indexer import resolve_hf_cache_root

        models_dir = resolve_hf_cache_root(resolved_db, profile=eff_profile)

    path_updated = ensure_dir_on_user_path(
        cli_bin_dir,
        previous_dir=prev_cli_dir or None,
        read_user_path=read_user_path,
        write_user_path=write_user_path,
    )

    cfg_payload = {
        **existing_cfg,
        "data_dir": str(data_dir),
        "db_path": str(resolved_db),
        "models_dir": str(models_dir) if models_dir is not None else "",
        "runtime_kind": runtime_kind,
        "runner_exe": str(runner_exe),
        "pythonpath": pythonpath_str,
        "cli_bin_dir": str(cli_bin_dir),
        "profile": eff_profile,
    }
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_cfg = cfg_file.with_name(f".{cfg_file.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp_cfg.write_text(json.dumps(cfg_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        for attempt in range(6):
            try:
                os.replace(tmp_cfg, cfg_file)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 5:
                    raise
                time.sleep(0.02 * (attempt + 1))
    except Exception:
        tmp_cfg.unlink(missing_ok=True)
        raise

    skill_bytes = _read_bundled_skill_bytes()
    installed_skills: list[tuple[str, Path]] = []
    for target_name, skills_root in detect_skill_destinations(home):
        dst = skills_root / SKILL_NAME / "SKILL.md"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(skill_bytes)
        installed_skills.append((target_name, dst))

    return CliSetupReport(
        config_file=cfg_file,
        cli_exe_path=cli_exe_path,
        path_updated=path_updated,
        path_dir_added=str(cli_bin_dir),
        installed_skills=tuple(installed_skills),
        notes=tuple(notes),
    )
