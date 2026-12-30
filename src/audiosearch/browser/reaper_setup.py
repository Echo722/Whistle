"""One-click installer and health inspector for REAPER Spot bridge script."""

from __future__ import annotations

import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPT_FILENAME = "audiosearch_spot_bridge.lua"
SIMILAR_SCRIPT_FILENAME = "whistle_find_similar.lua"
SCRIPT_SUBDIR = "AudioSearchTool"
STARTUP_MARKER_BEGIN = "-- >>> AudioSearchTool Spot Bridge (auto-managed) >>>"
STARTUP_MARKER_END = "-- <<< AudioSearchTool Spot Bridge <<<"

STARTUP_SNIPPET = "\n".join(
    [
        STARTUP_MARKER_BEGIN,
        "do",
        '  local _as_script = reaper.GetResourcePath() .. "/Scripts/audiosearch_spot_bridge.lua"',
        "  if reaper.file_exists(_as_script) then",
        "    pcall(dofile, _as_script)",
        "  end",
        "end",
        STARTUP_MARKER_END,
    ]
)

_MARKER_BLOCK_RE = re.compile(
    rf"(?:\r?\n)*{re.escape(STARTUP_MARKER_BEGIN)}.*?{re.escape(STARTUP_MARKER_END)}(?:\r?\n)*",
    re.DOTALL,
)
_LEGACY_STARTUP_LINE_RE = re.compile(
    r"^[ \t]*(?:pcall\s*\(\s*dofile\b|dofile\s*\()[^\r\n]*audiosearch_spot_bridge\.lua[^\r\n]*\r?$",
    re.MULTILINE,
)
_LEGACY_SUBDIR_REF_RE = re.compile(
    r"AudioSearchTool[\\/]+audiosearch_spot_bridge\.lua",
    re.IGNORECASE,
)


def _read_text_strict_encoding(path: Path) -> tuple[str, str]:
    """Decode text file trying strict UTF-8 first, then Windows ``mbcs``/GBK."""
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig"), "utf-8-sig"
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    if os.name == "nt":
        try:
            return raw.decode("mbcs"), "mbcs"
        except UnicodeDecodeError:
            pass
    for enc in ("gb18030", "gbk"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            pass
    raise UnicodeDecodeError("utf-8", raw, 0, len(raw), f"无法识别文件编码：{path.name}")


def _read_text_tolerant(path: Path) -> str:
    """Read-only decode trying strict UTF-8 -> mbcs/gb18030 before lossy UTF-8 fallback."""
    try:
        text, _enc = _read_text_strict_encoding(path)
        return text
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8-sig", errors="replace")


def _cleanup_legacy_script(legacy_dest: Path) -> None:
    if legacy_dest.is_file():
        try:
            legacy_dest.unlink(missing_ok=True)
        except OSError:
            pass
    legacy_dir = legacy_dest.parent
    if legacy_dir.is_dir():
        try:
            next(legacy_dir.iterdir())
        except StopIteration:
            try:
                legacy_dir.rmdir()
            except OSError:
                pass
        except OSError:
            pass


@dataclass(frozen=True, slots=True)
class ReaperBridgeInstallState:
    reaper_dir: Path
    reaper_dir_exists: bool
    script_dest: Path
    script_installed: bool
    script_up_to_date: bool
    startup_lua_path: Path
    startup_registered: bool
    similar_script_dest: Path | None = None
    similar_script_installed: bool = False
    similar_script_up_to_date: bool = False


@dataclass(frozen=True, slots=True)
class ReaperMediaCopyState:
    ini_path: Path
    ini_exists: bool
    status: str  # "enabled" | "disabled" | "unknown"
    copyimpmedia_raw: int | None = None
    miscopts_raw: int | None = None
    project_override: str = "global"  # "global" | "force_copy" | "force_no_copy" | "unknown"
    source: str = "ini"  # "live_bridge" | "ini" | "none"
    reason: str = ""


def _find_bundled_reaper_script(filename: str) -> Path | None:
    """Locate a bundled REAPER Lua script across patch, frozen, package, and repo paths."""
    candidates: list[Path] = []
    patch_dir = os.environ.get("WHISTLE_PATCH_DIR", "").strip()
    if patch_dir:
        base = Path(patch_dir)
        candidates.append(base / "reaper" / filename)
        candidates.append(base / "audiosearch" / "browser" / "resources" / filename)
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        base = Path(str(meipass))
        candidates.append(base / "reaper" / filename)
        candidates.append(base / "audiosearch" / "browser" / "resources" / filename)
    candidates.append(Path(__file__).resolve().parent / "resources" / filename)
    candidates.append(Path(__file__).resolve().parents[3] / "reaper" / filename)
    for cand in candidates:
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    return None


def find_bundled_spot_script() -> Path | None:
    """Locate bundled ``audiosearch_spot_bridge.lua`` across patch, frozen, package, and repo paths."""
    return _find_bundled_reaper_script(SCRIPT_FILENAME)


def find_bundled_similar_script() -> Path | None:
    """Locate bundled ``whistle_find_similar.lua`` across patch, frozen, package, and repo paths."""
    return _find_bundled_reaper_script(SIMILAR_SCRIPT_FILENAME)


def default_reaper_resource_dir() -> Path:
    """Return the active REAPER resource directory (checking standard and portable installs)."""
    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        standard = Path(appdata) / "REAPER" if appdata else Path.home() / "AppData" / "Roaming" / "REAPER"
        candidates = [standard, Path("C:/REAPER"), Path("D:/REAPER"), Path("E:/REAPER")]
        for cand in candidates:
            try:
                if (cand / "reaper.ini").is_file():
                    return cand
            except OSError:
                continue
        return standard
    return Path.home() / ".config" / "REAPER"


def _has_startup_registration(text: str) -> bool:
    if STARTUP_MARKER_BEGIN in text and STARTUP_MARKER_END in text:
        return True
    return bool(_LEGACY_STARTUP_LINE_RE.search(text))


def _upsert_startup_block(existing_text: str, enable: bool) -> str:
    """Remove any managed/legacy AudioSearchTool entry from ``__startup.lua`` and optionally append it."""
    stripped = _MARKER_BLOCK_RE.sub("\n\n", existing_text)
    stripped = _LEGACY_STARTUP_LINE_RE.sub("", stripped)
    stripped = re.sub(r"(?:\r?\n){3,}", "\n\n", stripped)
    cleaned = stripped.strip("\r\n")
    if not enable:
        return f"{cleaned}\n" if cleaned else ""
    if not cleaned:
        return f"{STARTUP_SNIPPET}\n"
    return f"{cleaned}\n\n{STARTUP_SNIPPET}\n"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f"{path.name}.tmp.{os.getpid()}"
    try:
        tmp.write_bytes(data)
        for attempt in range(6):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt >= 5:
                    raise
                time.sleep(0.02 * (attempt + 1))
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def inspect_reaper_install(
    reaper_dir: Path | None = None,
    *,
    source_script: Path | None = None,
    source_similar_script: Path | None = None,
) -> ReaperBridgeInstallState:
    """Inspect current installation and ``__startup.lua`` state for REAPER Spot bridge."""
    resolved_dir = Path(reaper_dir) if reaper_dir is not None else default_reaper_resource_dir()
    src = source_script or find_bundled_spot_script()
    sim_src = source_similar_script or find_bundled_similar_script()
    primary_dest = resolved_dir / "Scripts" / SCRIPT_FILENAME
    legacy_dest = resolved_dir / "Scripts" / SCRIPT_SUBDIR / SCRIPT_FILENAME
    script_dest = primary_dest if primary_dest.is_file() or not legacy_dest.is_file() else legacy_dest
    similar_dest = resolved_dir / "Scripts" / SIMILAR_SCRIPT_FILENAME
    startup_lua_path = resolved_dir / "Scripts" / "__startup.lua"

    reaper_dir_exists = resolved_dir.is_dir()
    script_installed = script_dest.is_file()
    script_up_to_date = False
    if script_installed and src is not None and src.is_file():
        try:
            script_up_to_date = script_dest.read_bytes() == src.read_bytes()
        except OSError:
            script_up_to_date = False

    similar_installed = similar_dest.is_file()
    similar_up_to_date = False
    if similar_installed and sim_src is not None and sim_src.is_file():
        try:
            similar_up_to_date = similar_dest.read_bytes() == sim_src.read_bytes()
        except OSError:
            similar_up_to_date = False

    startup_registered = False
    if startup_lua_path.is_file():
        try:
            startup_text = _read_text_tolerant(startup_lua_path)
            startup_registered = _has_startup_registration(startup_text)
        except OSError:
            startup_registered = False

    return ReaperBridgeInstallState(
        reaper_dir=resolved_dir,
        reaper_dir_exists=reaper_dir_exists,
        script_dest=script_dest,
        script_installed=script_installed,
        script_up_to_date=script_up_to_date,
        startup_lua_path=startup_lua_path,
        startup_registered=startup_registered,
        similar_script_dest=similar_dest,
        similar_script_installed=similar_installed,
        similar_script_up_to_date=similar_up_to_date,
    )


def install_reaper_bridge(
    reaper_dir: Path,
    *,
    enable_startup: bool = True,
    source_script: Path | None = None,
    source_similar_script: Path | None = None,
) -> ReaperBridgeInstallState:
    """Install or update Spot bridge + smart Find Similar Lua scripts and manage ``__startup.lua``."""
    src = source_script or find_bundled_spot_script()
    if src is None or not src.is_file():
        raise FileNotFoundError("未找到内置 REAPER 桥接脚本 audiosearch_spot_bridge.lua")
    sim_src = source_similar_script or find_bundled_similar_script()

    resolved_dir = Path(reaper_dir)
    primary_dest = resolved_dir / "Scripts" / SCRIPT_FILENAME
    legacy_dest = resolved_dir / "Scripts" / SCRIPT_SUBDIR / SCRIPT_FILENAME
    similar_dest = resolved_dir / "Scripts" / SIMILAR_SCRIPT_FILENAME
    startup_lua_path = resolved_dir / "Scripts" / "__startup.lua"
    src_bytes = src.read_bytes()
    sim_bytes = sim_src.read_bytes() if (sim_src is not None and sim_src.is_file()) else None

    primary_up_to_date = False
    if primary_dest.is_file():
        try:
            primary_up_to_date = primary_dest.read_bytes() == src_bytes
        except OSError:
            primary_up_to_date = False

    similar_up_to_date = True if sim_bytes is None else False
    if sim_bytes is not None and similar_dest.is_file():
        try:
            similar_up_to_date = similar_dest.read_bytes() == sim_bytes
        except OSError:
            similar_up_to_date = False

    existing = ""
    startup_encoding = "utf-8"
    if startup_lua_path.is_file():
        try:
            existing, startup_encoding = _read_text_strict_encoding(startup_lua_path)
        except UnicodeDecodeError as exc:
            raise ValueError(
                "无法识别 __startup.lua 的文本编码，已中止修改以避免破坏现有启动脚本"
            ) from exc

    has_managed_block = STARTUP_MARKER_BEGIN in existing and STARTUP_MARKER_END in existing
    existing_norm = existing.replace("\r\n", "\n")
    managed_block_outdated = (
        bool(enable_startup) and has_managed_block and (STARTUP_SNIPPET not in existing_norm)
    )
    has_legacy_subdir_ref = bool(_LEGACY_SUBDIR_REF_RE.search(existing))
    startup_registered = _has_startup_registration(existing)
    legacy_present = legacy_dest.exists()

    if (
        primary_up_to_date
        and similar_up_to_date
        and not legacy_present
        and startup_registered == bool(enable_startup)
        and not managed_block_outdated
        and (not enable_startup or has_managed_block or not has_legacy_subdir_ref)
    ):
        return inspect_reaper_install(
            resolved_dir, source_script=src, source_similar_script=sim_src
        )

    if not primary_up_to_date:
        _atomic_write_bytes(primary_dest, src_bytes)

    if sim_bytes is not None and not similar_up_to_date:
        _atomic_write_bytes(similar_dest, sim_bytes)

    if legacy_present:
        _cleanup_legacy_script(legacy_dest)

    needs_startup_update = (
        (startup_registered != bool(enable_startup))
        or managed_block_outdated
        or (bool(enable_startup) and not has_managed_block and has_legacy_subdir_ref)
    )
    if needs_startup_update:
        updated = _upsert_startup_block(existing, enable=enable_startup)
        if updated != existing:
            if updated:
                _atomic_write_bytes(startup_lua_path, updated.encode(startup_encoding))
            elif startup_lua_path.is_file():
                startup_lua_path.unlink(missing_ok=True)

    return inspect_reaper_install(
        resolved_dir, source_script=src, source_similar_script=sim_src
    )


def uninstall_reaper_bridge(
    reaper_dir: Path,
    *,
    source_script: Path | None = None,
    source_similar_script: Path | None = None,
) -> ReaperBridgeInstallState:
    """Uninstall Spot bridge + Find Similar scripts and remove managed ``__startup.lua`` entries."""
    resolved_dir = Path(reaper_dir)
    primary_dest = resolved_dir / "Scripts" / SCRIPT_FILENAME
    similar_dest = resolved_dir / "Scripts" / SIMILAR_SCRIPT_FILENAME
    legacy_dest = resolved_dir / "Scripts" / SCRIPT_SUBDIR / SCRIPT_FILENAME
    startup_lua_path = resolved_dir / "Scripts" / "__startup.lua"

    if startup_lua_path.is_file():
        try:
            existing, startup_encoding = _read_text_strict_encoding(startup_lua_path)
        except UnicodeDecodeError as exc:
            raise ValueError(
                "无法识别 __startup.lua 的文本编码，已中止修改以避免破坏现有启动脚本"
            ) from exc
        cleaned = _upsert_startup_block(existing, enable=False)
        if cleaned != existing:
            if cleaned:
                _atomic_write_bytes(startup_lua_path, cleaned.encode(startup_encoding))
            else:
                startup_lua_path.unlink(missing_ok=True)

    if primary_dest.is_file():
        primary_dest.unlink(missing_ok=True)
    if similar_dest.is_file():
        similar_dest.unlink(missing_ok=True)
    _cleanup_legacy_script(legacy_dest)

    return inspect_reaper_install(
        resolved_dir,
        source_script=source_script,
        source_similar_script=source_similar_script,
    )


def evaluate_reaper_media_copy(
    copyimpmedia: int | None,
    miscopts: int | None,
) -> tuple[str, str, str]:
    """Evaluate effective media-copy status from ``copyimpmedia`` and ``miscopts`` bitfields."""
    if miscopts is not None:
        proj_mode = (miscopts >> 1) & 3
        if proj_mode == 1:
            return ("enabled", "force_copy", "project_force_copy")
        if proj_mode == 2:
            return ("disabled", "force_no_copy", "project_force_no_copy")

    override = "unknown" if miscopts is None else "global"
    if copyimpmedia is None:
        return ("unknown", override, "unknown")
    if bool(copyimpmedia & 1):
        return ("enabled", override, "global_enabled")
    return ("disabled", override, "global_disabled")


def inspect_reaper_copy_imported_media(
    reaper_dir: Path | None = None,
) -> ReaperMediaCopyState:
    """Read-only check of ``copyimpmedia`` and ``miscopts`` in ``reaper.ini``."""
    resolved_dir = Path(reaper_dir) if reaper_dir is not None else default_reaper_resource_dir()
    ini_path = resolved_dir / "reaper.ini"
    if not ini_path.is_file():
        return ReaperMediaCopyState(
            ini_path=ini_path,
            ini_exists=False,
            status="unknown",
            copyimpmedia_raw=None,
            miscopts_raw=None,
            project_override="unknown",
            source="none",
            reason="missing_ini",
        )
    try:
        text = _read_text_tolerant(ini_path)
    except OSError:
        return ReaperMediaCopyState(
            ini_path=ini_path,
            ini_exists=False,
            status="unknown",
            copyimpmedia_raw=None,
            miscopts_raw=None,
            project_override="unknown",
            source="none",
            reason="missing_ini",
        )

    in_reaper = False
    saw_reaper_section = False
    copy_seen = False
    copy_raw: int | None = None
    copy_invalid = False
    misc_seen = False
    misc_raw: int | None = None
    misc_invalid = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            in_reaper = line.casefold() == "[reaper]"
            if in_reaper:
                saw_reaper_section = True
            continue
        if not in_reaper or "=" not in line:
            continue
        key, value = line.split("=", 1)
        kl = key.strip().casefold()
        if kl == "copyimpmedia":
            copy_seen = True
            try:
                copy_raw = int(value.strip())
                copy_invalid = False
            except ValueError:
                copy_raw = None
                copy_invalid = True
        elif kl == "miscopts":
            misc_seen = True
            try:
                misc_raw = int(value.strip())
                misc_invalid = False
            except ValueError:
                misc_raw = None
                misc_invalid = True

    if not saw_reaper_section:
        return ReaperMediaCopyState(
            ini_path=ini_path,
            ini_exists=True,
            status="unknown",
            copyimpmedia_raw=None,
            miscopts_raw=None,
            project_override="unknown",
            source="ini",
            reason="invalid_ini",
        )

    eff_copy = None if copy_invalid else (copy_raw if copy_seen else 0)
    eff_misc = None if misc_invalid else (misc_raw if misc_seen else 0)
    status, project_override, reason = evaluate_reaper_media_copy(eff_copy, eff_misc)
    return ReaperMediaCopyState(
        ini_path=ini_path,
        ini_exists=True,
        status=status,
        copyimpmedia_raw=eff_copy,
        miscopts_raw=eff_misc,
        project_override=project_override,
        source="ini",
        reason=reason,
    )


def resolve_reaper_media_copy_state(
    reaper_dir: Path | None = None,
    *,
    spot_status: Any | None = None,
) -> ReaperMediaCopyState:
    """Resolve effective media-copy state, preferring live Spot bridge values when connected."""
    ini_state = inspect_reaper_copy_imported_media(reaper_dir)
    if spot_status is not None and getattr(spot_status, "connected", False):
        live_copy = getattr(spot_status, "copyimpmedia", None)
        live_misc = getattr(spot_status, "miscopts", None)
        if live_copy is not None or live_misc is not None:
            eff_copy = live_copy if live_copy is not None else ini_state.copyimpmedia_raw
            eff_misc = live_misc if live_misc is not None else ini_state.miscopts_raw
            status, project_override, reason = evaluate_reaper_media_copy(eff_copy, eff_misc)
            return ReaperMediaCopyState(
                ini_path=ini_state.ini_path,
                ini_exists=ini_state.ini_exists,
                status=status,
                copyimpmedia_raw=eff_copy,
                miscopts_raw=eff_misc,
                project_override=project_override,
                source="live_bridge",
                reason=reason,
            )
    return ini_state


__all__ = [
    "ReaperBridgeInstallState",
    "ReaperMediaCopyState",
    "SCRIPT_FILENAME",
    "SIMILAR_SCRIPT_FILENAME",
    "SCRIPT_SUBDIR",
    "STARTUP_MARKER_BEGIN",
    "STARTUP_MARKER_END",
    "STARTUP_SNIPPET",
    "default_reaper_resource_dir",
    "evaluate_reaper_media_copy",
    "find_bundled_similar_script",
    "find_bundled_spot_script",
    "inspect_reaper_copy_imported_media",
    "inspect_reaper_install",
    "install_reaper_bridge",
    "resolve_reaper_media_copy_state",
    "uninstall_reaper_bridge",
]
