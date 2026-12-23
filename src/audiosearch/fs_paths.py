"""Windows extended-length path (``\\\\?\\``) helpers and safe filesystem I/O primitives.

Database rows, UI labels, CSV exports, and external DAW/Explorer hand-offs always keep
clean, human-readable paths. Only the OS filesystem I/O boundary converts long Windows
paths (``>= 240`` characters, or explicitly requested) to Win32 extended-length form
(``\\\\?\\X:\\...`` or ``\\\\?\\UNC\\server\\share\\...``) so Whistle works seamlessly
even when ``HKLM\\SYSTEM\\CurrentControlSet\\Control\\FileSystem\\LongPathsEnabled``
is left at the Windows default ``0``.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

# Leave headroom below the 248-char directory / 260-char MAX_PATH limits so sibling
# temporary filenames (e.g. ``.whistle.tmp.<uuid>``) are covered automatically.
EXTENDED_PATH_THRESHOLD = 240


def is_extended_path(path_str: str) -> bool:
    """Return True if ``path_str`` already carries a Win32 extended/device prefix."""
    return path_str.startswith(("\\\\?\\", "\\\\.\\"))


def strip_extended_prefix(path: str | Path) -> str:
    """Strip ``\\\\?\\`` or ``\\\\?\\UNC\\`` prefix, preserving normal readable paths."""
    raw = os.fspath(path)
    if raw.startswith("\\\\?\\UNC\\"):
        return f"\\\\{raw[8:]}"
    if raw.startswith("\\\\?\\"):
        return raw[4:]
    return raw


def _apply_win32_extended_prefix(norm_abs: str) -> str:
    if not norm_abs or is_extended_path(norm_abs):
        return norm_abs
    if norm_abs.startswith("\\\\"):
        return f"\\\\?\\UNC\\{norm_abs[2:]}"
    if len(norm_abs) >= 3 and norm_abs[1] == ":" and norm_abs[2] == "\\":
        return f"\\\\?\\{norm_abs}"
    return norm_abs


def to_fs_path(path: str | Path, *, always_on_win: bool = False) -> str:
    """Convert ``path`` to a Win32 extended-length path when needed for OS I/O.

    On non-Windows platforms this returns ``os.fspath(path)`` unchanged.
    On Windows, relative or slash-mixed paths are normalized before prefixing because
    the ``\\\\?\\`` namespace bypasses Win32 path normalization.
    """
    raw = os.fspath(path)
    if not raw or os.name != "nt":
        return raw
    if is_extended_path(raw):
        return raw
    if os.path.isabs(raw):
        if not always_on_win and len(raw) < EXTENDED_PATH_THRESHOLD:
            return raw
        norm = os.path.normpath(raw)
        if not always_on_win and len(norm) < EXTENDED_PATH_THRESHOLD:
            return raw
        return _apply_win32_extended_prefix(norm)
    abs_path = os.path.abspath(raw)
    if not always_on_win and len(abs_path) < EXTENDED_PATH_THRESHOLD:
        return raw
    return _apply_win32_extended_prefix(os.path.normpath(abs_path))


def to_win32_extended_path(path: str | Path) -> str:
    """Unconditionally convert a Windows path to ``\\\\?\\`` / ``\\\\?\\UNC\\`` form."""
    return to_fs_path(path, always_on_win=True)


def to_win32_short_path(path: str | Path) -> str | None:
    """Resolve an 8.3 short path via ``GetShortPathNameW`` for legacy Win32 consumers."""
    if os.name != "nt":
        return None
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetShortPathNameW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_uint,
        ]
        kernel32.GetShortPathNameW.restype = ctypes.c_uint
        src = to_win32_extended_path(path)
        need = int(kernel32.GetShortPathNameW(src, None, 0))
        if need <= 0:
            return None
        buf = ctypes.create_unicode_buffer(need + 1)
        written = int(kernel32.GetShortPathNameW(src, buf, len(buf)))
        if written <= 0:
            return None
        short = strip_extended_prefix(buf.value)
        return short or None
    except Exception:
        return None


def safe_path_exists(path: str | Path) -> bool:
    """Check filesystem existence safely (handles offline drives and >260-char Windows paths)."""
    try:
        return Path(to_fs_path(path)).exists()
    except OSError:
        return False


def safe_is_dir(path: str | Path) -> bool:
    """Return True if ``path`` exists and is a directory without raising OSError."""
    try:
        return Path(to_fs_path(path)).is_dir()
    except OSError:
        return False


def safe_is_file(path: str | Path) -> bool:
    """Return True if ``path`` exists and is a regular file without raising OSError."""
    try:
        return Path(to_fs_path(path)).is_file()
    except OSError:
        return False


def safe_stat(path: str | Path, *, follow_symlinks: bool = True) -> os.stat_result:
    """``Path.stat`` with automatic Windows extended-length path handling."""
    return Path(to_fs_path(path)).stat(follow_symlinks=follow_symlinks)


def safe_open(path: str | Path, mode: str = "rb", *args: Any, **kwargs: Any) -> Any:
    """``Path.open`` with automatic Windows extended-length path handling."""
    return Path(to_fs_path(path)).open(mode, *args, **kwargs)


def safe_scandir(path: str | Path):
    """``os.scandir`` with automatic Windows extended-length path handling."""
    return os.scandir(to_fs_path(path))


def safe_realpath(path: str | Path) -> str:
    """``os.path.realpath`` with extended-path input and clean non-prefixed output."""
    resolved = os.path.realpath(to_fs_path(path))
    return strip_extended_prefix(resolved)


def safe_replace(src: str | Path, dst: str | Path) -> None:
    """``os.replace`` with automatic Windows extended-length path handling."""
    os.replace(to_fs_path(src), to_fs_path(dst))


def safe_rename(src: str | Path, dst: str | Path) -> None:
    """``os.rename`` with automatic Windows extended-length path handling."""
    os.rename(to_fs_path(src), to_fs_path(dst))


def safe_access(path: str | Path, mode: int) -> bool:
    """``os.access`` with automatic Windows extended-length path handling."""
    return os.access(to_fs_path(path), mode)


def safe_unlink(path: str | Path, *, missing_ok: bool = False) -> None:
    """``os.unlink`` with automatic Windows extended-length path handling."""
    try:
        os.unlink(to_fs_path(path))
    except FileNotFoundError:
        if not missing_ok:
            raise


__all__ = [
    "EXTENDED_PATH_THRESHOLD",
    "is_extended_path",
    "safe_access",
    "safe_is_dir",
    "safe_is_file",
    "safe_open",
    "safe_path_exists",
    "safe_realpath",
    "safe_rename",
    "safe_replace",
    "safe_scandir",
    "safe_stat",
    "safe_unlink",
    "strip_extended_prefix",
    "to_fs_path",
    "to_win32_extended_path",
    "to_win32_short_path",
]
