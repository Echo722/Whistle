"""Quadruple-safe explicit metadata writer & batch undo for WAV, MP3, FLAC, OGG, OPUS, and AIFF.

Safety guarantees:
1. Audio data never modified: pre-write & post-write SHA-256 over audio frames/chunks must match.
2. Unknown chunks & non-INFO LISTs (e.g., ``LIST/adtl``) are preserved byte-for-byte in WAV.
3. Same-directory temporary file + flush/fsync + verification + atomic ``os.replace``.
4. Pre-write backup into ``.local/metadata-backups/<batch_id>/`` + ``write_batches`` audit + undo.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import stat
import struct
import threading
import time
import uuid
import xml.etree.ElementTree as ElementTree
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

from audiosearch.catalog.embedded import (
    BEXT_FIXED_BYTES,
    MAX_METADATA_CHUNK_BYTES,
    EmbeddedStatus,
    parse_embedded_stream,
    parse_ixml_bytes_safe,
    read_embedded_metadata,
)
from audiosearch.fs_paths import (
    safe_open,
    safe_stat,
    safe_unlink,
    to_fs_path,
)
from audiosearch.library.metadata_fields import (
    EDITABLE_FIELD_KEYS,
    FIELD_SPEC_MAP,
    extract_canonical_from_raw,
)
from audiosearch.library.scanner import _read_non_wav_tags
from audiosearch.library.store import LibraryStore

SUPPORTED_WRITE_EXTS = frozenset({"wav", "mp3", "flac", "ogg", "opus", "aif", "aiff"})
_COPY_BUF_BYTES = 1024 * 1024
_MPEG_WALK_BUF_BYTES = 256 * 1024
_RIFF_MAX_PAYLOAD = 0xFFFFFFF0
_WIN_REPLACE_BACKOFFS = (0.02, 0.04, 0.06, 0.08, 0.10)
_BATCH_LOCK_FILENAME = "write.lock"
_PLAN_FILENAME = "plan.json"
_PROGRESS_FILENAME = "progress.jsonl"
_LARGE_BATCH_JOURNAL_THRESHOLD = 10
_OGG_AUDIO_HASH_VERSION = 2
_O_BINARY = getattr(os, "O_BINARY", 0)
_INFO_MANAGED_TAGS = frozenset(
    {b"INAM", b"IART", b"ICMT", b"IGNR", b"ISBJ", b"IKEY", b"ISRC"}
)
_UNSET: Any = object()
_ACTIVE_WRITE_BATCHES_LOCK = threading.Lock()
_ACTIVE_WRITE_BATCHES: set[str] = set()
_DEFAULT_OS_REPLACE = os.replace
_WIN_KERNEL32: Any = None
_WIN_FILE_RENAME_STRUCT: Any = None
_WIN_FILE_RENAME_NAME_OFFSET: int = 0
_WIN_GENERIC_READ = 0x80000000
_WIN_DELETE = 0x00010000
_WIN_SYNCHRONIZE = 0x00100000
_WIN_FILE_SHARE_READ = 0x01
_WIN_FILE_SHARE_WRITE = 0x02
_WIN_FILE_SHARE_DELETE = 0x04
_WIN_OPEN_EXISTING = 3
_WIN_FILE_ATTRIBUTE_NORMAL = 0x80
_WIN_FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
_WIN_FILE_RENAME_INFO_EX = 22
_WIN_RENAME_FLAGS_POSIX_REPLACE = 0x01 | 0x02


def _win_long_path(path: Path) -> str:
    return to_fs_path(os.path.abspath(str(path)))


def _get_win_kernel32() -> tuple[Any, Any, int, int]:
    """Lazily initialize private Win32 kernel32 handle and FILE_RENAME_INFO layout."""
    global _WIN_KERNEL32, _WIN_FILE_RENAME_STRUCT, _WIN_FILE_RENAME_NAME_OFFSET
    import ctypes
    import ctypes.wintypes as wt

    if _WIN_KERNEL32 is None:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.argtypes = [
            wt.LPCWSTR,
            wt.DWORD,
            wt.DWORD,
            wt.LPVOID,
            wt.DWORD,
            wt.DWORD,
            wt.HANDLE,
        ]
        k32.CreateFileW.restype = wt.HANDLE
        k32.SetFileInformationByHandle.argtypes = [
            wt.HANDLE,
            wt.DWORD,
            wt.LPVOID,
            wt.DWORD,
        ]
        k32.SetFileInformationByHandle.restype = wt.BOOL
        k32.CloseHandle.argtypes = [wt.HANDLE]
        k32.CloseHandle.restype = wt.BOOL

        class _FileRenameInfoHdr(ctypes.Structure):
            _fields_ = [
                ("Flags", wt.DWORD),
                ("RootDirectory", wt.HANDLE),
                ("FileNameLength", wt.DWORD),
                ("FileName", wt.WCHAR * 1),
            ]

        _WIN_KERNEL32 = k32
        _WIN_FILE_RENAME_STRUCT = _FileRenameInfoHdr
        _WIN_FILE_RENAME_NAME_OFFSET = int(_FileRenameInfoHdr.FileName.offset)
    return (
        _WIN_KERNEL32,
        _WIN_FILE_RENAME_STRUCT,
        _WIN_FILE_RENAME_NAME_OFFSET,
        int(wt.HANDLE(-1).value),
    )


def _win_guarded_replace_atomic(
    src: Path,
    dst: Path,
    expected_version: tuple[int, int, int, int],
) -> None:
    """Replace ``dst`` with ``src`` while holding a deny-write guard handle on ``dst``.

    Opening ``dst`` with ``FILE_SHARE_READ | FILE_SHARE_DELETE`` (explicitly omitting
    ``FILE_SHARE_WRITE``) blocks external writers for the entire verification + POSIX
    rename window (``FileRenameInfoEx`` with ``REPLACE_IF_EXISTS | POSIX_SEMANTICS``),
    eliminating the post-hash TOCTOU gap. Falls back cleanly to ``os.replace`` only if
    the filesystem/OS reports ``FileRenameInfoEx`` unsupported.
    """
    import ctypes
    import msvcrt

    k32, rename_cls, name_off, invalid_handle = _get_win_kernel32()
    dst_win = _win_long_path(dst)
    h_guard = k32.CreateFileW(
        dst_win,
        _WIN_GENERIC_READ,
        _WIN_FILE_SHARE_READ | _WIN_FILE_SHARE_DELETE,
        None,
        _WIN_OPEN_EXISTING,
        _WIN_FILE_ATTRIBUTE_NORMAL,
        None,
    )
    if h_guard == invalid_handle:
        err = ctypes.get_last_error()
        if err in (2, 3):
            raise AudioIntegrityError(
                f"替换前目标文件已不存在或不可访问（winerror={err}），已中止替换"
            )
        raise ctypes.WinError(err)

    fd_guard = -1
    try:
        fd_guard = msvcrt.open_osfhandle(h_guard, os.O_RDONLY)
    except BaseException:
        k32.CloseHandle(h_guard)
        raise

    fallback_needed = False
    try:
        try:
            st_guard = os.fstat(fd_guard)
            st_path = safe_stat(dst)
        except OSError as exc:
            if _is_windows_sharing_lock_error(exc):
                raise
            raise AudioIntegrityError(
                f"替换前目标文件不可访问（{exc}），已中止替换"
            ) from exc
        if (
            _file_version_key(st_guard) != expected_version
            or _file_version_key(st_path) != expected_version
        ):
            raise AudioIntegrityError(
                "目标文件在替换前已被外部修改，已中止并保留外部改动"
            )

        src_win = _win_long_path(src)
        h_src = k32.CreateFileW(
            src_win,
            _WIN_DELETE | _WIN_SYNCHRONIZE,
            _WIN_FILE_SHARE_READ | _WIN_FILE_SHARE_WRITE | _WIN_FILE_SHARE_DELETE,
            None,
            _WIN_OPEN_EXISTING,
            _WIN_FILE_FLAG_OPEN_REPARSE_POINT,
            None,
        )
        if h_src == invalid_handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            name_u16 = dst_win.encode("utf-16-le")
            buf = ctypes.create_string_buffer(name_off + len(name_u16) + 2)
            hdr = rename_cls.from_buffer(buf)
            hdr.Flags = _WIN_RENAME_FLAGS_POSIX_REPLACE
            hdr.RootDirectory = None
            hdr.FileNameLength = len(name_u16)
            ctypes.memmove(
                ctypes.addressof(buf) + name_off,
                name_u16 + b"\x00\x00",
                len(name_u16) + 2,
            )
            ok = k32.SetFileInformationByHandle(
                h_src, _WIN_FILE_RENAME_INFO_EX, buf, ctypes.sizeof(buf)
            )
            if not ok:
                err = ctypes.get_last_error()
                if err in (1, 50, 87):
                    fallback_needed = True
                else:
                    raise ctypes.WinError(err)
        finally:
            k32.CloseHandle(h_src)
        if not fallback_needed:
            return
    finally:
        if fd_guard >= 0:
            os.close(fd_guard)
            fd_guard = -1

    # Fallback only when OS/FS lacks FileRenameInfoEx POSIX semantics.
    try:
        st_fallback = safe_stat(dst)
    except OSError as exc:
        if _is_windows_sharing_lock_error(exc):
            raise
        raise AudioIntegrityError(
            f"替换前目标文件不可访问（{exc}），已中止替换"
        ) from exc
    if _file_version_key(st_fallback) != expected_version:
        raise AudioIntegrityError("目标文件在替换前已被外部修改，已中止并保留外部改动")
    os.replace(to_fs_path(src), to_fs_path(dst))


def _file_version_key(st: os.stat_result) -> tuple[int, int, int, int]:
    """Return file identity & version tuple ``(dev, ino, size, mtime_ns)``."""
    return (int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))


def _is_windows_sharing_lock_error(exc: OSError) -> bool:
    """Return True if ``exc`` represents a Windows sharing/lock violation."""
    winerr = getattr(exc, "winerror", None)
    return isinstance(exc, PermissionError) or winerr in (5, 32, 33)


def _sanitize_progress_log(progress_path: Path) -> None:
    """Remove incomplete/corrupt lines from ``progress.jsonl`` and ensure trailing newline."""
    try:
        fd = os.open(str(progress_path), os.O_RDONLY | _O_BINARY)
    except FileNotFoundError:
        return
    try:
        parts: list[bytes] = []
        while True:
            buf = os.read(fd, 1_048_576)
            if not buf:
                break
            parts.append(buf)
        raw = b"".join(parts)
    finally:
        os.close(fd)
    if not raw:
        return

    valid_lines: list[bytes] = []
    prefix_all_valid = True
    valid_prefix_bytes = 0
    all_valid = True
    offset = 0
    for raw_line in raw.splitlines(keepends=True):
        has_nl = raw_line.endswith(b"\n")
        stripped = raw_line.strip()
        if not stripped:
            if prefix_all_valid and has_nl:
                valid_prefix_bytes = offset + len(raw_line)
            elif not has_nl:
                all_valid = False
                prefix_all_valid = False
            offset += len(raw_line)
            continue
        is_valid = False
        try:
            obj = json.loads(stripped.decode("utf-8"))
            is_valid = isinstance(obj, dict)
        except Exception:
            is_valid = False
        if is_valid and has_nl:
            valid_lines.append(stripped + b"\n")
            if prefix_all_valid:
                valid_prefix_bytes = offset + len(raw_line)
        elif is_valid and not has_nl:
            valid_lines.append(stripped + b"\n")
            all_valid = False
            prefix_all_valid = False
        else:
            all_valid = False
            prefix_all_valid = False
        offset += len(raw_line)

    if all_valid and raw.endswith(b"\n"):
        return

    # Fast path: only a corrupt/partial tail after a clean newline-terminated prefix ->
    # truncate in place so recovery works even on nearly full volumes.
    prefix_valid_count = sum(
        1 for ln in raw[:valid_prefix_bytes].splitlines() if ln.strip()
    )
    if not all_valid and prefix_valid_count == len(valid_lines):
        wfd = os.open(str(progress_path), os.O_RDWR | _O_BINARY)
        try:
            os.ftruncate(wfd, valid_prefix_bytes)
            os.fsync(wfd)
        finally:
            os.close(wfd)
        return

    cleaned = b"".join(valid_lines)
    tmp = progress_path.with_name(
        f".{progress_path.name}.{uuid.uuid4().hex[:8]}.tmp"
    )
    try:
        _write_bytes_fsync_fast(tmp, cleaned)
        _replace_file_atomic(tmp, progress_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _append_progress_record(progress_path: Path, record: dict[str, Any]) -> None:
    """Append one compact JSONL progress line with ``os.fsync`` (O(1) write)."""
    line = (
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    fd = os.open(
        str(progress_path),
        os.O_RDWR | os.O_CREAT | _O_BINARY,
        0o666,
    )
    try:
        st = os.fstat(fd)
        if st.st_size > 0:
            os.lseek(fd, st.st_size - 1, os.SEEK_SET)
            if os.read(fd, 1) != b"\n":
                line = b"\n" + line
        os.lseek(fd, 0, os.SEEK_END)
        mv = memoryview(line)
        written = 0
        total = len(mv)
        while written < total:
            n = os.write(fd, mv[written:])
            if n <= 0:
                raise OSError("short write while appending progress journal")
            written += n
        os.fsync(fd)
    finally:
        os.close(fd)


def _read_progress_journal(
    progress_path: Path, batch_id: str
) -> tuple[list[dict[str, Any]], bool]:
    """Read valid JSONL progress records for ``batch_id``; returns ``(records, exists)``."""
    try:
        fd = os.open(str(progress_path), os.O_RDONLY | _O_BINARY)
    except FileNotFoundError:
        return [], False
    except OSError:
        return [], False
    try:
        parts: list[bytes] = []
        while True:
            buf = os.read(fd, 1_048_576)
            if not buf:
                break
            parts.append(buf)
        raw = b"".join(parts)
    finally:
        os.close(fd)
    records: list[dict[str, Any]] = []
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line.decode("utf-8"))
        except Exception:
            # Tolerate a truncated trailing line from a crash mid-append.
            continue
        if not isinstance(obj, dict):
            continue
        rec_bid = obj.get("batch_id")
        if rec_bid is not None and str(rec_bid) != batch_id:
            continue
        records.append(obj)
    return records, True


def _read_small_bytes_fast(
    path: Path,
    max_bytes: int = _COPY_BUF_BYTES,
    *,
    post_stat_out: list[os.stat_result] | None = None,
) -> tuple[bytes | None, os.stat_result]:
    """Single-open fast read for files ``<= max_bytes`` using raw OS descriptors."""
    fd = os.open(to_fs_path(path), os.O_RDONLY | _O_BINARY)
    try:
        st = os.fstat(fd)
        size = st.st_size
        if size > max_bytes:
            return None, st
        if size == 0:
            if post_stat_out is not None:
                post_stat_out.append(os.fstat(fd))
            return b"", st
        chunks: list[bytes] = []
        rem = size
        while rem > 0:
            buf = os.read(fd, rem)
            if not buf:
                break
            chunks.append(buf)
            rem -= len(buf)
        raw = chunks[0] if len(chunks) == 1 else b"".join(chunks)
        if post_stat_out is not None:
            post_stat_out.append(os.fstat(fd))
        return raw, st
    finally:
        os.close(fd)


def _read_json_file_fast(path: Path) -> Any:
    """Read and parse a UTF-8 JSON file with minimal OS syscalls."""
    fd = os.open(to_fs_path(path), os.O_RDONLY | _O_BINARY)
    try:
        first = os.read(fd, 1_048_576)
        if len(first) < 1_048_576:
            raw = first
        else:
            parts = [first]
            while True:
                buf = os.read(fd, 1_048_576)
                if not buf:
                    break
                parts.append(buf)
            raw = b"".join(parts)
    finally:
        os.close(fd)
    return json.loads(raw.decode("utf-8"))


def _write_bytes_fsync_fast(path: Path, data: bytes | bytearray) -> None:
    """Write ``data`` to ``path`` via raw OS fd with ``os.fsync`` in minimal syscalls."""
    fd = os.open(to_fs_path(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | _O_BINARY, 0o666)
    try:
        mv = memoryview(data)
        total = len(mv)
        written = 0
        while written < total:
            n = os.write(fd, mv[written:])
            if n <= 0:
                raise OSError("short write while persisting file")
            written += n
        os.fsync(fd)
    finally:
        os.close(fd)


def _lock_fd_nonblocking(fd: int) -> None:
    """Acquire an OS-level non-blocking exclusive lock on ``fd`` (auto-released on exit/crash)."""
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_fd(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


def _acquire_batch_file_lock(batch_dir: Path) -> tuple[int, Path]:
    lock_path = batch_dir / _BATCH_LOCK_FILENAME
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
    try:
        _lock_fd_nonblocking(fd)
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        except OSError:
            pass
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    return fd, lock_path


def _release_batch_file_lock(fd: int, lock_path: Path, *, unlink: bool = True) -> None:
    try:
        _unlock_fd(fd)
    except OSError:
        pass
    try:
        os.close(fd)
    except OSError:
        pass
    if unlink:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def _is_batch_file_lock_held(batch_dir: Path) -> bool:
    lock_path = batch_dir / _BATCH_LOCK_FILENAME
    try:
        fd = os.open(str(lock_path), os.O_RDWR)
    except FileNotFoundError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        return getattr(exc, "winerror", None) in (5, 32, 33)
    try:
        _lock_fd_nonblocking(fd)
    except OSError:
        try:
            os.close(fd)
        except OSError:
            pass
        return True
    _release_batch_file_lock(fd, lock_path, unlink=False)
    return False


def is_write_batch_active(batch_id: str, backup_dir: str | Path) -> bool:
    """Return True if ``batch_id`` currently has an active writer/undoer in this or any process."""
    with _ACTIVE_WRITE_BATCHES_LOCK:
        if batch_id in _ACTIVE_WRITE_BATCHES:
            return True
    if not str(backup_dir or "").strip():
        return False
    return _is_batch_file_lock_held(Path(backup_dir))


def _planned_item_confirmed_untouched(pitem: dict[str, Any], path: Path) -> bool:
    """Return True only when ``path`` still matches its pre-write ``(size, mtime_ns)`` exactly."""
    sz_before = pitem.get("file_size_before")
    mt_before = pitem.get("file_mtime_ns_before")
    if sz_before is None or mt_before is None or not str(path or "").strip():
        return False
    try:
        st = path.stat()
    except OSError:
        return False
    return int(st.st_size) == int(sz_before) and int(st.st_mtime_ns) == int(mt_before)


def _read_json_dict_if_matches_batch(path: Path, batch_id: str) -> dict[str, Any] | None:
    try:
        raw = _read_json_file_fast(path)
    except Exception:
        return None
    if isinstance(raw, dict) and str(raw.get("batch_id", "")) == batch_id:
        return raw
    return None


def _load_batch_plan_and_manifest(
    batch_id: str, batch_dir: Path
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], bool, bool, bool, bool]:
    """Load ``manifest.json``, ``plan.json``, and ``progress.jsonl`` for ``batch_id``.

    Returns ``(manifest, merged_planned, has_meta, manifest_exists, has_prog, has_write_prog)``.
    """
    manifest = _read_json_dict_if_matches_batch(batch_dir / "manifest.json", batch_id)
    manifest_exists = manifest is not None
    plan_data = _read_json_dict_if_matches_batch(batch_dir / _PLAN_FILENAME, batch_id)
    progress_records, has_progress = _read_progress_journal(
        batch_dir / _PROGRESS_FILENAME, batch_id
    )

    if manifest is None and plan_data is None and not progress_records:
        return None, [], False, False, has_progress, False

    merged_by_fid: dict[int, dict[str, Any]] = {}
    ordered_fids: list[int] = []
    for src in (plan_data, manifest):
        if src is None:
            continue
        raw_planned = src.get("planned")
        if not isinstance(raw_planned, list):
            continue
        for pitem in raw_planned:
            if not isinstance(pitem, dict):
                continue
            try:
                fid = int(pitem["file_id"])
            except (KeyError, TypeError, ValueError):
                continue
            if fid not in merged_by_fid:
                ordered_fids.append(fid)
                merged_by_fid[fid] = dict(pitem)
            else:
                merged_by_fid[fid].update(pitem)
    merged_planned = [merged_by_fid[fid] for fid in ordered_fids]

    entries_by_fid: dict[int, dict[str, Any]] = {}
    ordered_entry_fids: list[int] = []
    manifest_entry_fids: set[int] = set()
    if manifest is not None and isinstance(manifest.get("entries"), list):
        for raw_entry in manifest["entries"]:
            if not isinstance(raw_entry, dict):
                continue
            try:
                fid = int(raw_entry["file_id"])
            except (KeyError, TypeError, ValueError):
                continue
            e_copy = dict(raw_entry)
            if fid not in entries_by_fid:
                ordered_entry_fids.append(fid)
            entries_by_fid[fid] = e_copy
            manifest_entry_fids.add(fid)

    untouched_fids: set[int] = set()
    for pitem in merged_planned:
        if str(pitem.get("state") or "") == "aborted_untouched":
            try:
                ufid = int(pitem["file_id"])
                if ufid not in entries_by_fid:
                    untouched_fids.add(ufid)
            except (KeyError, TypeError, ValueError):
                pass

    if manifest is not None and isinstance(manifest.get("untouched_file_ids"), list):
        for raw_uid in manifest["untouched_file_ids"]:
            try:
                ufid = int(raw_uid)
            except (TypeError, ValueError):
                continue
            if ufid not in entries_by_fid:
                untouched_fids.add(ufid)
                if ufid in merged_by_fid:
                    merged_by_fid[ufid]["state"] = "aborted_untouched"

    for rec in progress_records:
        op = str(rec.get("op") or "")
        if op == "written" and isinstance(rec.get("entry"), dict):
            e_copy = dict(rec["entry"])
            try:
                fid = int(e_copy["file_id"])
            except (KeyError, TypeError, ValueError):
                continue
            if fid not in entries_by_fid:
                ordered_entry_fids.append(fid)
                entries_by_fid[fid] = e_copy
            untouched_fids.discard(fid)
            if fid in merged_by_fid and merged_by_fid[fid].get("state") == "planned":
                merged_by_fid[fid]["state"] = "written"
        elif op == "rolled_back":
            try:
                fid = int(rec["file_id"])
            except (KeyError, TypeError, ValueError):
                continue
            if fid not in manifest_entry_fids:
                entries_by_fid.pop(fid, None)
                if fid in ordered_entry_fids:
                    ordered_entry_fids.remove(fid)
                untouched_fids.add(fid)
            if fid in merged_by_fid:
                merged_by_fid[fid]["state"] = "aborted_untouched"
        elif op in ("failed", "skipped") and rec.get("touched_disk") is False:
            try:
                fid = int(rec["file_id"])
            except (KeyError, TypeError, ValueError):
                continue
            if fid not in entries_by_fid:
                untouched_fids.add(fid)
                if fid in merged_by_fid:
                    merged_by_fid[fid]["state"] = "aborted_untouched"
        elif op == "reverted":
            try:
                fid = int(rec["file_id"])
            except (KeyError, TypeError, ValueError):
                continue
            if fid in entries_by_fid:
                entries_by_fid[fid]["reverted"] = True
            elif isinstance(rec.get("entry"), dict):
                e_copy = dict(rec["entry"])
                e_copy["reverted"] = True
                ordered_entry_fids.append(fid)
                entries_by_fid[fid] = e_copy
            untouched_fids.discard(fid)
            if fid in merged_by_fid:
                merged_by_fid[fid]["state"] = "reverted"

    merged_entries = [entries_by_fid[fid] for fid in ordered_entry_fids]
    manifest_out: dict[str, Any]
    if manifest is None:
        created_at_val = (
            plan_data.get("created_at", 0.0) if isinstance(plan_data, dict) else 0.0
        )
        manifest_out = {
            "batch_id": batch_id,
            "created_at": created_at_val,
            "entries": merged_entries,
        }
    else:
        manifest_out = dict(manifest)
        manifest_out["entries"] = merged_entries
    final_untouched = sorted(untouched_fids - set(entries_by_fid.keys()))
    if final_untouched:
        manifest_out["untouched_file_ids"] = final_untouched
    has_write_progress = any(
        str(rec.get("op") or "") in ("written", "rolled_back", "failed", "skipped")
        for rec in progress_records
    )
    return (
        manifest_out,
        merged_planned,
        True,
        manifest_exists,
        has_progress,
        has_write_progress,
    )


def _inspect_pending_manifest_recoverable(batch_id: str, batch_dir: Path) -> bool:
    """Return True if an interrupted ``pending`` batch has valid manifest/plan & backups."""
    if not str(batch_dir or "").strip():
        return False
    manifest, merged_planned, has_meta, _m_exists, _has_prog, _has_wprog = (
        _load_batch_plan_and_manifest(batch_id, batch_dir)
    )
    if not has_meta or manifest is None:
        return False
    entries = manifest.get("entries")
    if not isinstance(entries, list):
        return False

    recorded_backup_files: set[str] = set()
    recorded_file_ids: set[int] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if "file_id" in entry:
            try:
                recorded_file_ids.add(int(entry["file_id"]))
            except (TypeError, ValueError):
                pass
        backup_name = str(entry.get("backup_file") or "").strip()
        if backup_name and Path(backup_name).name == backup_name:
            recorded_backup_files.add(backup_name)
        if entry.get("reverted"):
            continue
        if backup_name and Path(backup_name).name == backup_name:
            try:
                if stat.S_ISREG((batch_dir / backup_name).stat().st_mode):
                    return True
            except OSError:
                continue

    aborted_untouched_fids: set[int] = set()
    for pitem in merged_planned:
        if str(pitem.get("state") or "") == "aborted_untouched":
            try:
                ufid = int(pitem["file_id"])
                if ufid not in recorded_file_ids:
                    aborted_untouched_fids.add(ufid)
            except (KeyError, TypeError, ValueError):
                pass
    for raw_u in manifest.get("untouched_file_ids") or ():
        try:
            ufid = int(raw_u)
            if ufid not in recorded_file_ids:
                aborted_untouched_fids.add(ufid)
        except (TypeError, ValueError):
            pass

    # Check for unrecorded per-file backups in batch_dir (e.g. manifest flush hit ENOSPC).
    try:
        with os.scandir(batch_dir) as it:
            for d_entry in it:
                name = d_entry.name
                if not name.lower().endswith(".json"):
                    continue
                if (
                    name in ("manifest.json", _PLAN_FILENAME, _PROGRESS_FILENAME)
                    or name.startswith(".")
                ):
                    continue
                if name in recorded_backup_files:
                    continue
                stem = name[:-5]
                if stem.isdigit() and int(stem) in aborted_untouched_fids:
                    continue
                try:
                    if not d_entry.is_file(follow_symlinks=False):
                        continue
                    brec = _read_json_file_fast(Path(d_entry.path))
                except Exception:
                    return True
                if not isinstance(brec, dict):
                    continue
                fid_raw = brec.get("file_id")
                if fid_raw is not None:
                    try:
                        fid_int = int(fid_raw)
                        if fid_int in recorded_file_ids or fid_int in aborted_untouched_fids:
                            continue
                    except (TypeError, ValueError):
                        pass
                if "payload" in brec and "audio_sha256" in brec:
                    return True
    except OSError:
        pass

    # Also treat as recoverable/needing reconciliation if any planned target changed on disk.
    for pitem in merged_planned:
        if str(pitem.get("state") or "") == "aborted_untouched":
            continue
        try:
            fid = int(pitem["file_id"])
        except (KeyError, TypeError, ValueError):
            continue
        if fid in recorded_file_ids or fid in aborted_untouched_fids:
            continue
        raw_p = str(pitem.get("path") or "").strip()
        if not raw_p or not _planned_item_confirmed_untouched(pitem, Path(raw_p)):
            return True
    return False


def is_write_batch_recoverable(batch: Any) -> bool:
    """Return True if ``batch`` can currently be undone safely (including interrupted pending)."""
    if batch is None:
        return False
    batch_id = str(getattr(batch, "batch_id", "") or "").strip()
    backup_dir = str(getattr(batch, "backup_dir", "") or "").strip()
    status = str(getattr(batch, "status", "") or "")
    if not batch_id or not backup_dir or is_write_batch_active(batch_id, backup_dir):
        return False
    if status in ("committed", "partial_reverted"):
        return True
    if status == "pending":
        return _inspect_pending_manifest_recoverable(batch_id, Path(backup_dir))
    return False


@contextmanager
def _active_write_batch(batch_id: str, batch_dir: Path) -> Iterator[None]:
    """Track ``batch_id`` in-process and hold ``write.lock`` for the duration of disk work."""
    with _ACTIVE_WRITE_BATCHES_LOCK:
        if batch_id in _ACTIVE_WRITE_BATCHES:
            raise RuntimeError(f"批次 {batch_id} 正在执行写回或撤销，请勿重复操作")
        _ACTIVE_WRITE_BATCHES.add(batch_id)
    lock_fd: int | None = None
    lock_path: Path | None = None
    try:
        try:
            lock_fd, lock_path = _acquire_batch_file_lock(batch_dir)
        except OSError as exc:
            raise RuntimeError(f"批次 {batch_id} 正在被其他进程占用：{exc}") from exc
        yield
    finally:
        if lock_fd is not None and lock_path is not None:
            _release_batch_file_lock(lock_fd, lock_path, unlink=True)
        with _ACTIVE_WRITE_BATCHES_LOCK:
            _ACTIVE_WRITE_BATCHES.discard(batch_id)


def _make_temp_sibling_path(path: Path) -> Path:
    """Create a sibling temp path staying within filesystem filename limits (255)."""
    prefix = f".audiosearch_tmp_{uuid.uuid4().hex[:10]}_"
    name = path.name
    candidate = f"{prefix}{name}"
    if os.name == "nt":
        if len(candidate) <= 255:
            return path.with_name(candidate)
        budget = max(1, 255 - len(prefix))
        return path.with_name(f"{prefix}{name[-budget:]}")
    if len(candidate.encode("utf-8")) <= 255:
        return path.with_name(candidate)
    return path.with_name(f"{prefix.rstrip('_')}{path.suffix}")


def _ensure_mtime_advanced(path: Path, old_mtime_ns: int) -> None:
    """Ensure ``path`` mtime_ns strictly increases after a content-modifying rewrite."""
    try:
        st = safe_stat(path)
        if st.st_mtime_ns <= old_mtime_ns:
            target_ns = max(time.time_ns(), old_mtime_ns + 1_000_000)
            os.utime(to_fs_path(path), ns=(max(st.st_atime_ns, target_ns), target_ns))
    except OSError:
        pass


def _replace_file_atomic(
    src: Path,
    dst: Path,
    *,
    pre_replace_check: Callable[[], None] | None = None,
    expected_version: tuple[int, int, int, int] | None = None,
) -> None:
    """Atomically replace ``dst`` with ``src``, retrying transient Windows sharing locks.

    When ``pre_replace_check`` is supplied, it runs immediately before every attempt
    (initial and each retry). On Windows, when ``expected_version`` is provided and
    ``os.replace`` has not been monkeypatched, a deny-write guard handle and POSIX
    ``FileRenameInfoEx`` replace eliminate the post-check write window.
    """
    if os.name != "nt":
        if pre_replace_check is not None:
            pre_replace_check()
        os.replace(src, dst)
        return
    use_win_guard = expected_version is not None and os.replace is _DEFAULT_OS_REPLACE
    attempts = len(_WIN_REPLACE_BACKOFFS) + 1
    for attempt in range(attempts):
        try:
            if pre_replace_check is not None:
                pre_replace_check()
            if use_win_guard:
                assert expected_version is not None
                _win_guarded_replace_atomic(src, dst, expected_version)
            elif os.replace is _DEFAULT_OS_REPLACE:
                os.replace(to_fs_path(src), to_fs_path(dst))
            else:
                os.replace(src, dst)
            return
        except OSError as exc:
            if not _is_windows_sharing_lock_error(exc):
                raise
            if attempt >= len(_WIN_REPLACE_BACKOFFS):
                raise
            time.sleep(_WIN_REPLACE_BACKOFFS[attempt])

_XML10_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")

_USER_TAG_TO_FIELD: tuple[tuple[str, str], ...] = (
    ("DESCRIPTION", "description"),
    ("KEYWORDS", "keywords"),
    ("CATID", "cat_id"),
    ("CATEGORY", "category"),
    ("SUBCATEGORY", "subcategory"),
    ("FXNAME", "fx_name"),
    ("LIBRARY", "library"),
    ("DESIGNER", "designer"),
    ("NOTES", "notes"),
)
_FIELD_TO_USER_TAG: dict[str, str] = {fld: tag for tag, fld in _USER_TAG_TO_FIELD}

_VORBIS_FIELD_TO_KEYS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("description", ("DESCRIPTION", "COMMENT")),
    ("keywords", ("KEYWORDS",)),
    ("cat_id", ("CATID",)),
    ("category", ("CATEGORY", "GENRE")),
    ("subcategory", ("SUBCATEGORY",)),
    ("fx_name", ("FXNAME", "TITLE")),
    ("library", ("LIBRARY", "ALBUM")),
    ("designer", ("DESIGNER", "ARTIST")),
    ("notes", ("NOTES",)),
)

_ID3_MANAGED_TXXX: tuple[str, ...] = (
    "KEYWORDS",
    "CATID",
    "CATEGORY",
    "SUBCATEGORY",
    "FXNAME",
    "LIBRARY",
    "DESIGNER",
    "NOTES",
    "DESCRIPTION",
)
_ID3_MANAGED_TXXX_SET = frozenset(_ID3_MANAGED_TXXX)

_MPEG1_L1_BR = (0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 0)
_MPEG1_L2_BR = (0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 0)
_MPEG1_L3_BR = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0)
_MPEG2_L1_BR = (0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256, 0)
_MPEG2_L23_BR = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0)
_MPEG_SR: dict[int, tuple[int, int, int]] = {
    3: (44100, 48000, 32000),  # MPEG 1
    2: (22050, 24000, 16000),  # MPEG 2
    0: (11025, 12000, 8000),  # MPEG 2.5
}


class AudioIntegrityError(RuntimeError):
    """Raised when post-write audio bitstream hash differs from pre-write hash."""


@dataclass(frozen=True, slots=True)
class FieldDiff:
    field: str
    label: str
    before: str
    after: str


@dataclass(frozen=True, slots=True)
class FileWritePreview:
    file_id: int
    path: Path
    filename: str
    ext: str
    diffs: tuple[FieldDiff, ...]
    target_values: dict[str, str]
    audio_sha256: str
    dirty_updates: dict[str, str] = field(default_factory=dict)
    file_size_before: int | None = None
    file_mtime_ns_before: int | None = None
    before_canonical: dict[str, str] | None = None


@dataclass(frozen=True, slots=True)
class SkippedWriteItem:
    file_id: int
    filename: str
    path: str
    reason: str


@dataclass(frozen=True, slots=True)
class WriteBackPreview:
    items: tuple[FileWritePreview, ...]
    skipped: tuple[SkippedWriteItem, ...]


@dataclass(frozen=True, slots=True)
class WriteFileOutcome:
    file_id: int
    filename: str
    path: str
    success: bool
    message: str
    audio_sha256_before: str = ""
    audio_sha256_after: str = ""


@dataclass(frozen=True, slots=True)
class WriteBatchResult:
    batch_id: str
    status: str
    backup_dir: str
    succeeded: tuple[WriteFileOutcome, ...]
    failed: tuple[WriteFileOutcome, ...]
    skipped: tuple[SkippedWriteItem, ...]


@dataclass(frozen=True, slots=True)
class UndoBatchResult:
    batch_id: str
    status: str
    restored: tuple[WriteFileOutcome, ...]
    failed: tuple[WriteFileOutcome, ...]


# --------------------------------------------------------------------------- hashing
def _stream_hash(stream: BinaryIO, start: int, length: int) -> str:
    h = hashlib.sha256()
    stream.seek(start)
    remaining = length
    while remaining > 0:
        chunk = stream.read(min(_COPY_BUF_BYTES, remaining))
        if not chunk:
            raise ValueError("音频流意外截断，无法完成完整性校验")
        h.update(chunk)
        remaining -= len(chunk)
    return h.hexdigest()


def _hash_wav_data_from_bytes(raw: bytes, filename: str) -> str:
    size_total = len(raw)
    if size_total < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"仅支持标准 RIFF/WAVE 文件写回与校验：{filename}")
    mv = memoryview(raw)
    pos = 12
    while pos + 8 <= size_total:
        cid = raw[pos : pos + 4]
        csize = struct.unpack_from("<I", raw, pos + 4)[0]
        body_start = pos + 8
        if cid == b"data":
            if csize == 0xFFFFFFFF or body_start + csize > size_total:
                raise ValueError("WAV data chunk 长度无效或被截断")
            return hashlib.sha256(mv[body_start : body_start + csize]).hexdigest()
        pos = body_start + csize + (csize & 1)
    raise ValueError(f"未找到 WAV data chunk：{filename}")


def _hash_wav_data_chunk_impl(
    path: Path, *, post_stat_out: list[os.stat_result] | None = None
) -> str:
    raw, st = _read_small_bytes_fast(path, _COPY_BUF_BYTES, post_stat_out=post_stat_out)
    if raw is not None:
        return _hash_wav_data_from_bytes(raw, path.name)
    size_total = st.st_size
    with safe_open(path, "rb") as fh:
        hdr = fh.read(12)
        if len(hdr) < 12 or hdr[:4] != b"RIFF" or hdr[8:12] != b"WAVE":
            raise ValueError(f"仅支持标准 RIFF/WAVE 文件写回与校验：{path.name}")
        pos = 12
        while pos + 8 <= size_total:
            fh.seek(pos)
            ch = fh.read(8)
            if len(ch) < 8:
                break
            cid = ch[:4]
            csize = struct.unpack("<I", ch[4:8])[0]
            body_start = pos + 8
            if cid == b"data":
                if csize == 0xFFFFFFFF or body_start + csize > size_total:
                    raise ValueError("WAV data chunk 长度无效或被截断")
                digest = _stream_hash(fh, body_start, csize)
                if post_stat_out is not None:
                    post_stat_out.append(os.fstat(fh.fileno()))
                return digest
            pos = body_start + csize + (csize & 1)
    raise ValueError(f"未找到 WAV data chunk：{path.name}")


def hash_wav_data_chunk(path: Path) -> str:
    """Compute SHA-256 of the exact RIFF/WAVE ``data`` chunk payload."""
    return _hash_wav_data_chunk_impl(path)


def _hash_aiff_ssnd_chunk_impl(
    path: Path, *, post_stat_out: list[os.stat_result] | None = None
) -> str:
    size_total = safe_stat(path).st_size
    with safe_open(path, "rb") as fh:
        hdr = fh.read(12)
        if len(hdr) < 12 or hdr[:4] != b"FORM" or hdr[8:12] not in (b"AIFF", b"AIFC"):
            raise ValueError(f"仅支持标准 FORM/AIFF 文件：{path.name}")
        pos = 12
        while pos + 8 <= size_total:
            fh.seek(pos)
            ch = fh.read(8)
            if len(ch) < 8:
                break
            cid = ch[:4]
            csize = struct.unpack(">I", ch[4:8])[0]
            body_start = pos + 8
            if cid == b"SSND":
                if body_start + csize > size_total:
                    raise ValueError("AIFF SSND chunk 长度无效或被截断")
                digest = _stream_hash(fh, body_start, csize)
                if post_stat_out is not None:
                    post_stat_out.append(os.fstat(fh.fileno()))
                return digest
            pos = body_start + csize + (csize & 1)
    raise ValueError(f"未找到 AIFF SSND chunk：{path.name}")


def hash_aiff_ssnd_chunk(path: Path) -> str:
    """Compute SHA-256 of the exact FORM/AIFF ``SSND`` chunk payload."""
    return _hash_aiff_ssnd_chunk_impl(path)


def _hash_flac_audio_frames_impl(
    path: Path, *, post_stat_out: list[os.stat_result] | None = None
) -> str:
    size_total = safe_stat(path).st_size
    with safe_open(path, "rb") as fh:
        if fh.read(4) != b"fLaC":
            raise ValueError(f"不是有效的 FLAC 文件：{path.name}")
        pos = 4
        while pos + 4 <= size_total:
            fh.seek(pos)
            bh = fh.read(4)
            if len(bh) < 4:
                break
            is_last = bool(bh[0] & 0x80)
            block_len = int.from_bytes(bh[1:4], "big")
            pos += 4 + block_len
            if pos > size_total:
                raise ValueError("FLAC metadata block 超出文件末尾")
            if is_last:
                digest = _stream_hash(fh, pos, size_total - pos)
                if post_stat_out is not None:
                    post_stat_out.append(os.fstat(fh.fileno()))
                return digest
    raise ValueError(f"FLAC 元数据块结构不完整：{path.name}")


def hash_flac_audio_frames(path: Path) -> str:
    """Compute SHA-256 of all FLAC audio frames after the final metadata block."""
    return _hash_flac_audio_frames_impl(path)


# --------------------------------------------------------------------------- MP3 layout & hashing
def _mp3_id3v2_info(fh: BinaryIO, size_total: int) -> tuple[int, int | None]:
    """Return ``(v2_end_offset, first_v2_major_version)`` for consecutive ID3v2 headers."""
    start = 0
    first_ver: int | None = None
    while start + 10 <= size_total:
        fh.seek(start)
        hdr = fh.read(10)
        if len(hdr) < 10 or hdr[:3] != b"ID3":
            break
        vmaj = hdr[3]
        flags = hdr[5]
        raw_sz = hdr[6:10]
        if any(b & 0x80 for b in raw_sz):
            break
        tag_sz = (raw_sz[0] << 21) | (raw_sz[1] << 14) | (raw_sz[2] << 7) | raw_sz[3]
        step = 10 + tag_sz + (10 if (flags & 0x10) else 0)
        if start + step > size_total:
            break
        if first_ver is None:
            first_ver = int(vmaj)
        start += step
    return start, first_ver


def _mpeg_frame_size(hdr: bytes) -> int | None:
    """Compute exact byte length of one MPEG audio frame from its 4-byte header."""
    if len(hdr) < 4:
        return None
    b0, b1, b2 = hdr[0], hdr[1], hdr[2]
    if b0 != 0xFF or (b1 & 0xE0) != 0xE0:
        return None
    ver = (b1 >> 3) & 0x03
    layer = (b1 >> 1) & 0x03
    if ver == 1 or layer == 0:
        return None
    br_idx = (b2 >> 4) & 0x0F
    sr_idx = (b2 >> 2) & 0x03
    if br_idx in (0, 15) or sr_idx == 3:
        return None
    pad = (b2 >> 1) & 0x01
    sr = _MPEG_SR[ver][sr_idx]
    if ver == 3:
        if layer == 3:
            br_kbps = _MPEG1_L1_BR[br_idx]
        elif layer == 2:
            br_kbps = _MPEG1_L2_BR[br_idx]
        else:
            br_kbps = _MPEG1_L3_BR[br_idx]
    else:
        br_kbps = _MPEG2_L1_BR[br_idx] if layer == 3 else _MPEG2_L23_BR[br_idx]
    if br_kbps <= 0:
        return None
    br = br_kbps * 1000
    if layer == 3:
        size = (12 * br // sr + pad) * 4
    elif layer == 2 or ver == 3:
        size = 144 * br // sr + pad
    else:
        size = 72 * br // sr + pad
    return size if size >= 4 else None


def _is_plausible_id3v1(block: bytes) -> bool:
    """Structural plausibility check for a 128-byte ID3v1 tag."""
    if len(block) != 128 or block[:3] != b"TAG":
        return False
    genre = block[127]
    if genre > 191 and genre != 255:
        return False
    year_raw = block[93:97].split(b"\x00", 1)[0].strip(b" ")
    if year_raw and (len(year_raw) != 4 or not all(48 <= b <= 57 for b in year_raw)):
        return False
    for field_slice in (block[3:33], block[33:63], block[63:93], block[97:125]):
        head = field_slice.split(b"\x00", 1)[0]
        for byte in head:
            if byte < 0x20 and byte not in (0x09, 0x0A, 0x0D):
                return False
    return True


def _apev2_size_before(fh: BinaryIO, start: int, end: int) -> int:
    """Return total APEv2 tag byte size ending at ``end``, or 0 if none."""
    if end - start < 32:
        return 0
    fh.seek(end - 32)
    ape = fh.read(32)
    if len(ape) != 32 or ape[:8] != b"APETAGEX":
        return 0
    ape_ver, ape_size, _item_count, ape_flags = struct.unpack("<IIII", ape[8:24])
    if ape_ver not in (1000, 2000) or ape_size < 32 or (ape_flags & (1 << 29)):
        return 0
    if ape[24:32] != b"\x00" * 8:
        return 0
    has_header = bool(ape_flags & (1 << 31))
    total_ape = ape_size + (32 if has_header else 0)
    if not (32 <= total_ape <= end - start):
        return 0
    if has_header:
        fh.seek(end - total_ape)
        if fh.read(8) != b"APETAGEX":
            return 0
    return total_ape


def _mpeg_frame_boundary_check(
    fh: BinaryIO, start: int, end: int, target_offset: int
) -> str:
    """Check whether valid MPEG frames straddle ``target_offset`` or end cleanly at it."""
    scan_limit = min(start + 4096, end)
    fh.seek(start)
    probe = fh.read(min(scan_limit - start + 4096, end - start))
    sync_pos: int | None = None
    probe_limit = min(scan_limit - start, max(0, len(probe) - 4))
    for i in range(probe_limit):
        if probe[i] != 0xFF or (probe[i + 1] & 0xE0) != 0xE0:
            continue
        fsz = _mpeg_frame_size(probe[i : i + 4])
        if fsz is None:
            continue
        abs_pos = start + i
        if abs_pos + fsz > end:
            continue
        if abs_pos + fsz in (end, target_offset):
            sync_pos = abs_pos
            break
        if i + fsz + 4 <= len(probe):
            if _mpeg_frame_size(probe[i + fsz : i + fsz + 4]) is not None:
                sync_pos = abs_pos
                break
        elif abs_pos + fsz + 4 <= end:
            fh.seek(abs_pos + fsz)
            if _mpeg_frame_size(fh.read(4)) is not None:
                sync_pos = abs_pos
                break

    if sync_pos is None:
        return "unknown"

    pos = sync_pos
    buf = b""
    buf_start = -1
    frames_walked = 0
    while pos + 4 <= end:
        if buf_start < 0 or pos < buf_start or pos + 4 > buf_start + len(buf):
            fh.seek(pos)
            buf = fh.read(min(_MPEG_WALK_BUF_BYTES, end - pos))
            buf_start = pos
            if len(buf) < 4:
                break
        rel = pos - buf_start
        fsz = _mpeg_frame_size(buf[rel : rel + 4])
        if fsz is None or pos + fsz > end:
            break
        frames_walked += 1
        if pos < target_offset < pos + fsz:
            return "straddles"
        pos += fsz
        if pos == target_offset:
            return "exact_end"
        if pos > target_offset:
            break
    if frames_walked > 0 and pos == target_offset:
        return "exact_end"
    return "unknown"


def _inspect_mp3_tail(
    fh: BinaryIO,
    start: int,
    size_total: int,
    *,
    has_id3v1: bool | None = None,
) -> tuple[bool, int, int | None, bool]:
    """Return ``(detected_v1, audio_end, v1_offset, has_apev2)``.

    Supports ``[Audio][APEv2][ID3v1]``, ``[Audio][ID3v1][APEv2]``, and ``[Audio][APEv2]``.
    """
    trailing_ape_sz = _apev2_size_before(fh, start, size_total)
    tail_end = size_total - trailing_ape_sz if trailing_ape_sz > 0 else size_total

    if has_id3v1 is False:
        detected_v1 = False
    elif has_id3v1 is True:
        detected_v1 = False
        if tail_end - start >= 128:
            fh.seek(tail_end - 128)
            if fh.read(3) == b"TAG":
                detected_v1 = True
    else:
        detected_v1 = False
        if tail_end - start >= 128:
            fh.seek(tail_end - 128)
            block = fh.read(128)
            if len(block) == 128 and block[:3] == b"TAG":
                target = tail_end - 128
                if _apev2_size_before(fh, start, target) > 0:
                    detected_v1 = True
                else:
                    verdict = _mpeg_frame_boundary_check(fh, start, tail_end, target)
                    if verdict == "straddles":
                        detected_v1 = False
                    elif verdict == "exact_end":
                        detected_v1 = True
                    else:
                        detected_v1 = _is_plausible_id3v1(block)

    v1_offset: int | None = (tail_end - 128) if detected_v1 else None
    end = v1_offset if v1_offset is not None else tail_end
    pre_ape_sz = _apev2_size_before(fh, start, end)
    if pre_ape_sz > 0:
        end -= pre_ape_sz
    has_apev2 = (trailing_ape_sz > 0) or (pre_ape_sz > 0)
    return detected_v1, end, v1_offset, has_apev2


def _detect_mp3_tail(
    fh: BinaryIO,
    start: int,
    size_total: int,
    *,
    has_id3v1: bool | None = None,
) -> tuple[bool, int]:
    """Return ``(detected_has_id3v1, audio_end)`` stripping real ID3v1 and APEv2 only."""
    detected_v1, end, _v1_offset, _has_apev2 = _inspect_mp3_tail(
        fh, start, size_total, has_id3v1=has_id3v1
    )
    return detected_v1, end


def _hash_mp3_audio_frames_impl(
    path: Path,
    *,
    has_id3v1: bool | None = None,
    post_stat_out: list[os.stat_result] | None = None,
) -> str:
    size_total = safe_stat(path).st_size
    with safe_open(path, "rb") as fh:
        start, _v2_ver = _mp3_id3v2_info(fh, size_total)
        _has_v1, end = _detect_mp3_tail(fh, start, size_total, has_id3v1=has_id3v1)
        if end <= start:
            raise ValueError(f"未找到有效 MP3 音频帧：{path.name}")
        digest = _stream_hash(fh, start, end - start)
        if post_stat_out is not None:
            post_stat_out.append(os.fstat(fh.fileno()))
        return digest


def hash_mp3_audio_frames(path: Path, *, has_id3v1: bool | None = None) -> str:
    """Compute SHA-256 of MPEG audio bitstream, ignoring ID3v2, verified ID3v1, and APEv2."""
    return _hash_mp3_audio_frames_impl(path, has_id3v1=has_id3v1)


def _hash_ogg_audio_packets_impl(
    path: Path, *, post_stat_out: list[os.stat_result] | None = None
) -> str:
    """Stream-hash Ogg packets per bitstream serial, excluding Vorbis/Opus comment headers."""
    h = hashlib.sha256()
    file_size = safe_stat(path).st_size
    # serial -> [packet_buf, packet_idx, comment_skipped]
    streams: dict[int, list[Any]] = {}
    found_page = False

    def _finish_packet(serial: int, state: list[Any]) -> None:
        buf: bytearray = state[0]
        p_idx: int = state[1]
        skipped: bool = state[2]
        is_comment = (
            not skipped
            and p_idx == 1
            and (buf.startswith(b"\x03vorbis") or buf.startswith(b"OpusTags"))
        )
        if is_comment:
            state[2] = True
        else:
            h.update(struct.pack("<II", serial, len(buf)))
            h.update(buf)
        state[1] = p_idx + 1
        buf.clear()

    with safe_open(path, "rb") as fh:
        while True:
            hdr = fh.read(27)
            if not hdr:
                break
            if len(hdr) < 27:
                raise ValueError(f"Ogg 文件末尾存在截断或多余字节（{len(hdr)}B）：{path.name}")
            if hdr[:4] != b"OggS" or hdr[4] != 0:
                raise ValueError(f"不是有效的 Ogg 流：{path.name}")
            found_page = True
            header_type = hdr[5]
            serial = struct.unpack("<I", hdr[14:18])[0]
            n_segs = hdr[26]

            seg_table = fh.read(n_segs)
            if len(seg_table) < n_segs:
                raise ValueError("Ogg 页段表超出文件末尾")
            payload_len = sum(seg_table)
            payload = fh.read(payload_len)
            if len(payload) < payload_len:
                raise ValueError("Ogg 页载荷超出文件末尾")

            if header_type & 0x02:
                # Beginning of logical stream (supports chained streams reusing a serial).
                prev_state = streams.get(serial)
                if prev_state is not None and prev_state[0]:
                    _finish_packet(serial, prev_state)
                streams[serial] = [bytearray(), 0, False]

            state = streams.get(serial)
            if state is None:
                state = [bytearray(), 0, False]
                streams[serial] = state

            offset = 0
            for seg_len in seg_table:
                state[0].extend(payload[offset : offset + seg_len])
                offset += seg_len
                if seg_len < 255:
                    _finish_packet(serial, state)

            if header_type & 0x04:
                if state[0]:
                    _finish_packet(serial, state)
                streams.pop(serial, None)

        if fh.tell() != file_size:
            raise ValueError(f"Ogg 文件未完整消费（{fh.tell()} != {file_size}）：{path.name}")
        if post_stat_out is not None:
            post_stat_out.append(os.fstat(fh.fileno()))

    if not found_page:
        raise ValueError(f"未找到 Ogg 页面：{path.name}")
    for serial in sorted(streams):
        state = streams[serial]
        if state[0]:
            _finish_packet(serial, state)
    return h.hexdigest()


def hash_ogg_audio_packets(path: Path) -> str:
    """Stream-hash Ogg packets per bitstream serial, excluding Vorbis/Opus comment headers."""
    return _hash_ogg_audio_packets_impl(path)


def _hash_ogg_audio_packets_v1(
    path: Path, *, post_stat_out: list[os.stat_result] | None = None
) -> str:
    """Legacy v1 Ogg packet SHA-256 (092a95a): single logical stream without serial prefix."""
    h = hashlib.sha256()
    packet_idx = 0
    packet_buf = bytearray()
    found_page = False
    with safe_open(path, "rb") as fh:
        while True:
            hdr = fh.read(27)
            if len(hdr) < 27:
                break
            if hdr[:4] != b"OggS":
                raise ValueError(f"不是有效的 Ogg 流：{path.name}")
            found_page = True
            n_segs = hdr[26]
            seg_table = fh.read(n_segs)
            if len(seg_table) < n_segs:
                raise ValueError("Ogg 页段表超出文件末尾")
            payload_len = sum(seg_table)
            payload = fh.read(payload_len)
            if len(payload) < payload_len:
                raise ValueError("Ogg 页载荷超出文件末尾")
            offset = 0
            for seg_len in seg_table:
                packet_buf.extend(payload[offset : offset + seg_len])
                offset += seg_len
                if seg_len < 255:
                    if packet_idx != 1:
                        h.update(struct.pack("<I", len(packet_buf)))
                        h.update(packet_buf)
                    packet_idx += 1
                    packet_buf.clear()
        if post_stat_out is not None:
            post_stat_out.append(os.fstat(fh.fileno()))
    if not found_page:
        raise ValueError(f"未找到 Ogg 页面：{path.name}")
    if packet_buf and packet_idx != 1:
        h.update(struct.pack("<I", len(packet_buf)))
        h.update(packet_buf)
    return h.hexdigest()


def compute_audio_hash(
    path: Path, ext: str, *, mp3_has_id3v1: bool | None = None
) -> str:
    ext_low = ext.lower().lstrip(".")
    if ext_low == "wav":
        return hash_wav_data_chunk(path)
    if ext_low == "flac":
        return hash_flac_audio_frames(path)
    if ext_low == "mp3":
        return hash_mp3_audio_frames(path, has_id3v1=mp3_has_id3v1)
    if ext_low in ("ogg", "oga", "opus"):
        return hash_ogg_audio_packets(path)
    if ext_low in ("aif", "aiff"):
        return hash_aiff_ssnd_chunk(path)
    raise ValueError(f"不支持写回的文件格式：.{ext_low}")


def _wav_fast_hash_enabled() -> bool:
    return (
        hash_wav_data_chunk is _DEFAULT_HASH_WAV_DATA_CHUNK
        and compute_audio_hash is _DEFAULT_COMPUTE_AUDIO_HASH
    )


def _wav_fast_meta_enabled() -> bool:
    return read_embedded_metadata is _DEFAULT_READ_EMBEDDED_METADATA


_DEFAULT_HASH_WAV_DATA_CHUNK = hash_wav_data_chunk
_DEFAULT_HASH_AIFF_SSND_CHUNK = hash_aiff_ssnd_chunk
_DEFAULT_HASH_FLAC_AUDIO_FRAMES = hash_flac_audio_frames
_DEFAULT_HASH_MP3_AUDIO_FRAMES = hash_mp3_audio_frames
_DEFAULT_HASH_OGG_AUDIO_PACKETS = hash_ogg_audio_packets
_DEFAULT_COMPUTE_AUDIO_HASH = compute_audio_hash
_DEFAULT_READ_EMBEDDED_METADATA = read_embedded_metadata


def _verify_target_unchanged_before_replace(
    path: Path,
    ext: str,
    *,
    expected_stat: os.stat_result | None,
    expected_audio_hash: str | None,
    mp3_has_id3v1: bool | None = None,
    ogg_mode: str | None = None,
) -> None:
    """Re-verify target file identity/version and live audio hash before replace.

    Re-checks both open-handle ``fstat`` and ``os.stat(path)`` immediately after
    streaming the hash so edits to already-read regions during hashing abort cleanly.
    """
    ext_low = ext.lower().lstrip(".")
    post_fh_stats: list[os.stat_result] = []
    try:
        if ext_low == "wav":
            raw_now, st_now = _read_small_bytes_fast(
                path, _COPY_BUF_BYTES, post_stat_out=post_fh_stats
            )
        else:
            raw_now = None
            st_now = safe_stat(path)
    except OSError as exc:
        if os.name == "nt" and _is_windows_sharing_lock_error(exc):
            raise
        raise AudioIntegrityError(
            f"替换前目标文件不可访问（{exc}），已中止替换"
        ) from exc

    ref_version = (
        _file_version_key(expected_stat)
        if expected_stat is not None
        else _file_version_key(st_now)
    )
    if expected_stat is not None and _file_version_key(st_now) != ref_version:
        raise AudioIntegrityError("目标文件在替换前已被外部修改，已中止并保留外部改动")

    if expected_audio_hash is not None:
        try:
            if ext_low == "wav":
                if raw_now is not None and _wav_fast_hash_enabled():
                    cur_hash = _hash_wav_data_from_bytes(raw_now, path.name)
                elif _wav_fast_hash_enabled():
                    cur_hash = _hash_wav_data_chunk_impl(path, post_stat_out=post_fh_stats)
                else:
                    cur_hash = hash_wav_data_chunk(path)
            elif ext_low == "mp3":
                if (
                    hash_mp3_audio_frames is _DEFAULT_HASH_MP3_AUDIO_FRAMES
                    and compute_audio_hash is _DEFAULT_COMPUTE_AUDIO_HASH
                ):
                    cur_hash = _hash_mp3_audio_frames_impl(
                        path, has_id3v1=mp3_has_id3v1, post_stat_out=post_fh_stats
                    )
                else:
                    cur_hash = hash_mp3_audio_frames(path, has_id3v1=mp3_has_id3v1)
            elif ext_low == "flac":
                if (
                    hash_flac_audio_frames is _DEFAULT_HASH_FLAC_AUDIO_FRAMES
                    and compute_audio_hash is _DEFAULT_COMPUTE_AUDIO_HASH
                ):
                    cur_hash = _hash_flac_audio_frames_impl(
                        path, post_stat_out=post_fh_stats
                    )
                else:
                    cur_hash = hash_flac_audio_frames(path)
            elif ext_low in ("aif", "aiff"):
                if (
                    hash_aiff_ssnd_chunk is _DEFAULT_HASH_AIFF_SSND_CHUNK
                    and compute_audio_hash is _DEFAULT_COMPUTE_AUDIO_HASH
                ):
                    cur_hash = _hash_aiff_ssnd_chunk_impl(
                        path, post_stat_out=post_fh_stats
                    )
                else:
                    cur_hash = hash_aiff_ssnd_chunk(path)
            elif ext_low in ("ogg", "oga", "opus"):
                if ogg_mode == "v1":
                    cur_hash = _hash_ogg_audio_packets_v1(
                        path, post_stat_out=post_fh_stats
                    )
                elif (
                    hash_ogg_audio_packets is _DEFAULT_HASH_OGG_AUDIO_PACKETS
                    and compute_audio_hash is _DEFAULT_COMPUTE_AUDIO_HASH
                ):
                    cur_hash = _hash_ogg_audio_packets_impl(
                        path, post_stat_out=post_fh_stats
                    )
                else:
                    cur_hash = hash_ogg_audio_packets(path)
            else:
                cur_hash = compute_audio_hash(path, ext_low, mp3_has_id3v1=mp3_has_id3v1)
        except OSError as exc:
            if os.name == "nt" and _is_windows_sharing_lock_error(exc):
                raise
            raise AudioIntegrityError(
                f"替换前目标文件不可访问（{exc}），已中止替换"
            ) from exc

        try:
            st_post = safe_stat(path)
        except OSError as exc:
            if os.name == "nt" and _is_windows_sharing_lock_error(exc):
                raise
            raise AudioIntegrityError(
                f"替换前目标文件不可访问（{exc}），已中止替换"
            ) from exc

        for st_fh in post_fh_stats:
            if _file_version_key(st_fh) != ref_version:
                raise AudioIntegrityError(
                    "目标文件在最终校验读取期间已被外部修改，已中止并保留外部改动"
                )
        if _file_version_key(st_post) != ref_version:
            raise AudioIntegrityError(
                "目标文件在最终校验读取期间已被外部修改，已中止并保留外部改动"
            )
        if cur_hash != expected_audio_hash:
            raise AudioIntegrityError(
                "目标文件音频内容在替换前已被外部修改"
                f"（{expected_audio_hash[:12]} != {cur_hash[:12]}），已中止并保留外部改动"
            )


# --------------------------------------------------------------------------- WAV chunk helpers
def _utf8_prefix(text: str, max_bytes: int) -> bytes:
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return raw
    cut = raw[:max_bytes]
    while cut:
        try:
            cut.decode("utf-8")
            return cut
        except UnicodeDecodeError:
            cut = cut[:-1]
    return b""


def _pad_chunk_slot(chunk_id: bytes, body: bytes) -> bytes:
    pad = b"\x00" if (len(body) & 1) else b""
    return chunk_id + struct.pack("<I", len(body)) + body + pad


def _walk_riff_chunks_bytes(raw: bytes, filename: str) -> list[tuple[bytes, int, int]]:
    file_size = len(raw)
    if file_size < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"仅支持标准 RIFF/WAVE 文件写回：{filename}")
    chunks: list[tuple[bytes, int, int]] = []
    pos = 12
    while pos + 8 <= file_size:
        cid = raw[pos : pos + 4]
        csize = struct.unpack_from("<I", raw, pos + 4)[0]
        body_start = pos + 8
        if body_start + csize > file_size:
            raise ValueError(f"WAV chunk {_safe_cid(cid)} 长度超出文件末尾")
        chunks.append((cid, body_start, csize))
        pos = body_start + csize + (csize & 1)
    return chunks


def _walk_riff_chunks_fh(
    fh: BinaryIO, file_size: int, filename: str
) -> list[tuple[bytes, int, int]]:
    fh.seek(0)
    hdr = fh.read(12)
    if len(hdr) < 12 or hdr[:4] != b"RIFF" or hdr[8:12] != b"WAVE":
        raise ValueError(f"仅支持标准 RIFF/WAVE 文件写回：{filename}")
    chunks: list[tuple[bytes, int, int]] = []
    pos = 12
    while pos + 8 <= file_size:
        fh.seek(pos)
        ch = fh.read(8)
        if len(ch) < 8:
            break
        cid = ch[:4]
        csize = struct.unpack("<I", ch[4:8])[0]
        body_start = pos + 8
        if body_start + csize > file_size:
            raise ValueError(f"WAV chunk {_safe_cid(cid)} 长度超出文件末尾")
        chunks.append((cid, body_start, csize))
        pos = body_start + csize + (csize & 1)
    return chunks


def _walk_riff_chunks(path: Path) -> list[tuple[bytes, int, int]]:
    raw, st = _read_small_bytes_fast(path, _COPY_BUF_BYTES)
    if raw is not None:
        return _walk_riff_chunks_bytes(raw, path.name)
    with safe_open(path, "rb") as fh:
        return _walk_riff_chunks_fh(fh, st.st_size, path.name)


def _safe_cid(cid: bytes) -> str:
    return cid.decode("ascii", errors="replace")


def _sanitize_xml_text(value: str) -> str:
    """Remove XML 1.0 illegal control characters before serializing into iXML."""
    return _XML10_ILLEGAL_RE.sub("", str(value or "")).strip()


def _build_bext_body(
    existing_body: bytes | None,
    canonical: dict[str, str],
    *,
    modified_fields: set[str] | None = None,
) -> bytes | None:
    update_desc = modified_fields is None or "description" in modified_fields
    update_orig = modified_fields is None or "designer" in modified_fields

    if existing_body is None:
        desc = canonical.get("description", "").strip() if update_desc else ""
        orig = canonical.get("designer", "").strip() if update_orig else ""
        if not desc and not orig:
            return None
        fixed = bytearray(BEXT_FIXED_BYTES)
        struct.pack_into("<H", fixed, 346, 1)  # BWF v1
        fixed[0:256] = _utf8_prefix(desc, 256).ljust(256, b"\x00")
        fixed[256:288] = _utf8_prefix(orig, 32).ljust(32, b"\x00")
        return bytes(fixed)

    # Preserve existing fixed-field offsets even when existing bext is shorter than 602 bytes.
    fixed = bytearray(BEXT_FIXED_BYTES)
    copy_len = min(len(existing_body), BEXT_FIXED_BYTES)
    fixed[:copy_len] = existing_body[:copy_len]
    coding_history = (
        existing_body[BEXT_FIXED_BYTES:] if len(existing_body) > BEXT_FIXED_BYTES else b""
    )

    if update_desc:
        desc = canonical.get("description", "").strip()
        fixed[0:256] = _utf8_prefix(desc, 256).ljust(256, b"\x00")
    if update_orig:
        orig = canonical.get("designer", "").strip()
        fixed[256:288] = _utf8_prefix(orig, 32).ljust(32, b"\x00")
    if coding_history and not coding_history.endswith(b"\x00"):
        coding_history += b"\x00"
    return bytes(fixed) + coding_history


def _build_bext_body_legacy_v1(
    existing_body: bytes | None, canonical: dict[str, str]
) -> bytes:
    """Reproduce legacy ``092a95a`` bext serialization for exact undo verification."""
    if existing_body is not None and len(existing_body) >= BEXT_FIXED_BYTES:
        fixed = bytearray(existing_body[:BEXT_FIXED_BYTES])
        coding_history = existing_body[BEXT_FIXED_BYTES:]
    else:
        fixed = bytearray(BEXT_FIXED_BYTES)
        struct.pack_into("<H", fixed, 346, 1)  # BWF v1
        coding_history = b""

    desc = (
        canonical.get("description", "").strip()
        or canonical.get("fx_name", "").strip()
    )
    orig = (
        canonical.get("designer", "").strip()
        or canonical.get("library", "").strip()
    )
    fixed[0:256] = _utf8_prefix(desc, 256).ljust(256, b"\x00")
    fixed[256:288] = _utf8_prefix(orig, 32).ljust(32, b"\x00")
    if coding_history and not coding_history.endswith(b"\x00"):
        coding_history += b"\x00"
    return bytes(fixed) + coding_history


def _parse_existing_list_info(body: bytes | None) -> dict[bytes, bytes]:
    out: dict[bytes, bytes] = {}
    if not body or len(body) < 4 or body[:4] != b"INFO":
        return out
    pos = 4
    while pos + 8 <= len(body):
        tag = body[pos : pos + 4]
        sz = struct.unpack("<I", body[pos + 4 : pos + 8])[0]
        start = pos + 8
        end = min(len(body), start + sz)
        out[tag] = body[start:end]
        pos = start + sz + (sz & 1)
    return out


def _build_list_info_body(
    existing_body: bytes | None,
    canonical: dict[str, str],
    *,
    modified_fields: set[str] | None = None,
) -> bytes | None:
    subtags = _parse_existing_list_info(existing_body)
    mapping: tuple[tuple[bytes, str], ...] = (
        (b"INAM", "fx_name"),
        (b"IART", "designer"),
        (b"ICMT", "description"),
        (b"IGNR", "category"),
        (b"ISBJ", "subcategory"),
        (b"IKEY", "keywords"),
        (b"ISRC", "library"),
    )
    for tag, field_key in mapping:
        if modified_fields is not None and field_key not in modified_fields:
            continue
        val = canonical.get(field_key, "").strip()
        if val:
            subtags[tag] = val.encode("utf-8") + b"\x00"
        else:
            subtags.pop(tag, None)

    if not subtags:
        return None
    parts = [b"INFO"]
    for tag, val_bytes in subtags.items():
        parts.append(_pad_chunk_slot(tag, val_bytes))
    return b"".join(parts)


def _find_child(parent: ElementTree.Element, name_upper: str) -> ElementTree.Element | None:
    for child in parent:
        if child.tag.rsplit("}", 1)[-1].upper() == name_upper:
            return child
    return None


def _set_or_remove_xml_child(parent: ElementTree.Element, tag_name: str, value: str) -> None:
    existing = _find_child(parent, tag_name.upper())
    cleaned = _sanitize_xml_text(value)
    if cleaned:
        if existing is None:
            existing = ElementTree.SubElement(parent, tag_name)
        existing.text = cleaned
    elif existing is not None:
        parent.remove(existing)


def _build_ixml_body(
    existing_body: bytes | None,
    canonical: dict[str, str],
    *,
    modified_fields: set[str] | None = None,
) -> bytes | None:
    root: ElementTree.Element | None = None
    if existing_body is not None:
        stripped = existing_body.rstrip(b"\x00")
        if stripped:
            try:
                parsed = parse_ixml_bytes_safe(existing_body)
            except Exception as exc:
                raise ValueError(
                    f"既有 iXML 块解析失败（{exc}），为避免丢失原有生产元数据已中止写回"
                ) from exc
            if parsed.tag.rsplit("}", 1)[-1].upper() != "BWFXML":
                raise ValueError(
                    f"既有 iXML 根元素不是 BWFXML（{parsed.tag}），为避免覆盖已中止写回"
                )
            root = parsed

    if root is None:
        root = ElementTree.Element("BWFXML")
        ver = ElementTree.SubElement(root, "IXML_VERSION")
        ver.text = "1.50"

    if modified_fields is None or "library" in modified_fields:
        _set_or_remove_xml_child(root, "PROJECT", canonical.get("library", ""))
    if modified_fields is None or "description" in modified_fields:
        _set_or_remove_xml_child(root, "NOTE", canonical.get("description", ""))

    user_el = _find_child(root, "USER")
    created_user = False
    if user_el is None:
        user_el = ElementTree.Element("USER")
        created_user = True

    for xml_tag, field_key in _USER_TAG_TO_FIELD:
        if modified_fields is not None and field_key not in modified_fields:
            continue
        _set_or_remove_xml_child(user_el, xml_tag, canonical.get(field_key, ""))

    if len(user_el) > 0:
        if created_user:
            root.append(user_el)
    elif not created_user:
        root.remove(user_el)

    has_any_content = any(
        child.tag.rsplit("}", 1)[-1].upper() != "IXML_VERSION" for child in root
    )
    if not has_any_content:
        return None
    return ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)


def _build_ixml_body_legacy_v1(
    existing_body: bytes | None, canonical: dict[str, str]
) -> bytes | None:
    """Reproduce legacy ``092a95a`` iXML serialization for exact undo verification."""
    root: ElementTree.Element | None = None
    if existing_body:
        raw = existing_body[3:] if existing_body[:3] == b"\xef\xbb\xbf" else existing_body
        # 092a95a called ElementTree.fromstring(raw.decode("utf-8")) without stripping
        # trailing NUL padding, so any NUL byte or non-UTF-8 input reset root to None.
        if b"\x00" not in raw:
            try:
                raw.decode("utf-8")
                parsed = parse_ixml_bytes_safe(raw)
                if parsed.tag.rsplit("}", 1)[-1].upper() == "BWFXML":
                    root = parsed
            except Exception:
                root = None

    if root is None:
        root = ElementTree.Element("BWFXML")
        ver = ElementTree.SubElement(root, "IXML_VERSION")
        ver.text = "1.50"

    def _set_or_remove_v1(
        parent: ElementTree.Element, tag_name: str, value: str
    ) -> None:
        existing = _find_child(parent, tag_name.upper())
        cleaned = str(value or "").strip()
        if cleaned:
            if existing is None:
                existing = ElementTree.SubElement(parent, tag_name)
            existing.text = cleaned
        elif existing is not None:
            parent.remove(existing)

    _set_or_remove_v1(root, "PROJECT", canonical.get("library", ""))
    _set_or_remove_v1(root, "NOTE", canonical.get("description", ""))

    user_el = _find_child(root, "USER")
    if user_el is None:
        user_el = ElementTree.Element("USER")
        root.append(user_el)

    for xml_tag, field_key in _USER_TAG_TO_FIELD:
        _set_or_remove_v1(user_el, xml_tag, canonical.get(field_key, ""))

    if len(user_el) == 0:
        root.remove(user_el)

    has_any_content = any(
        child.tag.rsplit("}", 1)[-1].upper() != "IXML_VERSION" for child in root
    )
    if not has_any_content:
        return None
    return ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)


@dataclass(frozen=True, slots=True)
class _WavManagedLayout:
    bext_body: bytes | None
    info_body: bytes | None
    ixml_body: bytes | None
    data_idx: int | None
    first_idx: dict[str, int | None]
    has_following: dict[str, bool]
    counts: dict[str, int]
    second_sha256: dict[str, str | None]


def _compute_wav_chunk_ops(
    layout: _WavManagedLayout,
    *,
    new_bext: bytes | None,
    new_info: bytes | None,
    new_ixml: bytes | None,
) -> dict[str, dict[str, Any]]:
    """Record per-chunk write action, counts, and slot anchors for loss-free WAV undo."""
    old_map = {
        "bext": layout.bext_body,
        "info": layout.info_body,
        "ixml": layout.ixml_body,
    }
    new_map = {
        "bext": new_bext,
        "info": new_info,
        "ixml": new_ixml,
    }
    actions: dict[str, str] = {}
    for kind in ("bext", "info", "ixml"):
        old_b = old_map[kind]
        new_b = new_map[kind]
        if old_b is None and new_b is None:
            actions[kind] = "unchanged"
        elif old_b is None and new_b is not None:
            actions[kind] = "inserted"
        elif old_b is not None and new_b is None:
            actions[kind] = "deleted"
        elif old_b == new_b:
            actions[kind] = "unchanged"
        else:
            actions[kind] = "updated"

    deleted_indices = {
        layout.first_idx[k]
        for k in ("bext", "info", "ixml")
        if actions[k] == "deleted" and layout.first_idx[k] is not None
    }
    ops: dict[str, dict[str, Any]] = {}
    for kind in ("bext", "info", "ixml"):
        act = actions[kind]
        orig_count = int(layout.counts.get(kind, 0))
        if act == "inserted":
            post_count = orig_count + 1
        elif act == "deleted":
            post_count = max(0, orig_count - 1)
        else:
            post_count = orig_count
        entry: dict[str, Any] = {
            "action": act,
            "orig_count": orig_count,
            "post_count": post_count,
        }
        orig_idx = layout.first_idx[kind]
        if orig_idx is not None:
            stable_pos = orig_idx - sum(1 for di in deleted_indices if di < orig_idx)
            entry["orig_index"] = orig_idx
            entry["stable_pos"] = stable_pos
            entry["after_data"] = bool(layout.data_idx is not None and orig_idx > layout.data_idx)
            entry["before_same_kind"] = bool(layout.has_following[kind])
        if act == "deleted":
            sec_sha = layout.second_sha256.get(kind)
            if sec_sha is not None:
                entry["next_sibling_sha256"] = sec_sha
        ops[kind] = entry
    return ops


def _extract_ixml_tag_sets(body: bytes) -> tuple[bool, set[str]]:
    """Return ``(has_managed_fields, unmanaged_tag_keys)`` for an iXML chunk body."""
    root = parse_ixml_bytes_safe(body)
    if root.tag.rsplit("}", 1)[-1].upper() != "BWFXML":
        raise ValueError(f"iXML 根元素非 BWFXML：{root.tag}")
    managed_user_tags = {xml_tag.upper() for xml_tag, _fld in _USER_TAG_TO_FIELD}
    has_managed = False
    unmanaged: set[str] = set()
    for child in root:
        cname = child.tag.rsplit("}", 1)[-1].upper()
        if cname == "IXML_VERSION":
            continue
        if cname in ("PROJECT", "NOTE"):
            if (child.text or "").strip():
                has_managed = True
            continue
        if cname == "USER":
            for sub in child:
                sname = sub.tag.rsplit("}", 1)[-1].upper()
                if sname in managed_user_tags:
                    if (sub.text or "").strip():
                        has_managed = True
                else:
                    unmanaged.add(f"USER:{sname}")
            continue
        unmanaged.add(cname)
    return has_managed, unmanaged


def _infer_legacy_wav_chunk_ops(
    backup_rec: dict[str, Any],
    cur_layout: _WavManagedLayout,
    *,
    old_bext: bytes | None,
    old_info: bytes | None,
    old_ixml: bytes | None,
) -> dict[str, dict[str, Any]]:
    """Infer safe per-chunk undo actions for legacy WAV backups lacking ``chunk_ops``."""
    after_raw = backup_rec.get("after_canonical")
    after_canon: dict[str, str] | None = (
        {str(k): str(v) for k, v in after_raw.items()}
        if isinstance(after_raw, dict)
        else None
    )
    dirty_raw = backup_rec.get("dirty_updates")
    mod_fields: set[str] | None = (
        {str(k) for k in dirty_raw.keys() if str(k) in FIELD_SPEC_MAP}
        if isinstance(dirty_raw, dict)
        else None
    )

    exp_bext: Any = _UNSET
    exp_info: Any = _UNSET
    exp_ixml: Any = _UNSET
    legacy_v1_bext: Any = _UNSET
    legacy_v1_ixml: Any = _UNSET
    if after_canon is not None:
        exp_bext = _build_bext_body(old_bext, after_canon, modified_fields=mod_fields)
        if mod_fields is None:
            legacy_v1_bext = _build_bext_body_legacy_v1(old_bext, after_canon)
            try:
                legacy_v1_ixml = _build_ixml_body_legacy_v1(old_ixml, after_canon)
            except Exception:
                legacy_v1_ixml = _UNSET
        exp_info = _build_list_info_body(old_info, after_canon, modified_fields=mod_fields)
        try:
            exp_ixml = _build_ixml_body(old_ixml, after_canon, modified_fields=mod_fields)
        except Exception:
            exp_ixml = _UNSET

    ops: dict[str, dict[str, Any]] = {}
    cur_map = {
        "bext": cur_layout.bext_body,
        "info": cur_layout.info_body,
        "ixml": cur_layout.ixml_body,
    }
    old_map = {"bext": old_bext, "info": old_info, "ixml": old_ixml}
    exp_map = {"bext": exp_bext, "info": exp_info, "ixml": exp_ixml}

    for kind in ("bext", "info", "ixml"):
        old_b = old_map[kind]
        cur_b = cur_map[kind]
        exp_b = exp_map[kind]

        if old_b is None:
            if cur_b is None:
                ops[kind] = {"action": "unchanged"}
            elif kind == "bext":
                if (
                    exp_b is not _UNSET
                    and exp_b is not None
                    and cur_b == exp_b
                ) or (
                    legacy_v1_bext is not _UNSET
                    and cur_b == legacy_v1_bext
                ):
                    ops[kind] = {"action": "inserted"}
                elif exp_b is None and legacy_v1_bext is _UNSET:
                    # Write never inserted this chunk; do not delete an unrelated chunk on disk.
                    ops[kind] = {"action": "unchanged"}
                elif exp_b is not _UNSET or legacy_v1_bext is not _UNSET:
                    raise ValueError(
                        "旧版 WAV 备份缺少 chunk_ops 且当前 bext 块与写后状态不一致，"
                        "存在覆盖外部编辑冲突风险，已拒绝撤销"
                    )
                else:
                    ops[kind] = {"action": "inserted"}
            elif exp_b is None:
                # Write never inserted this chunk; do not delete an unrelated chunk on disk.
                ops[kind] = {"action": "unchanged"}
            else:
                if kind == "info" and exp_b is not _UNSET:
                    cur_tags = _parse_existing_list_info(cur_b)
                    exp_tags = _parse_existing_list_info(exp_b)
                    extra_unmanaged = (
                        set(cur_tags.keys()) - _INFO_MANAGED_TAGS - set(exp_tags.keys())
                    )
                    if extra_unmanaged:
                        raise ValueError(
                            "旧版 WAV 备份缺少 chunk_ops 且当前 LIST/INFO 含非受管字段，"
                            "存在覆盖幸存块冲突风险，已拒绝撤销"
                        )
                ops[kind] = {"action": "inserted"}
            continue

        if cur_b is None:
            ops[kind] = {"action": "deleted", "after_data": False}
            continue

        if cur_b == old_b:
            ops[kind] = {"action": "unchanged"}
            continue

        if exp_b is None:
            # Proven deletion of the original first chunk: cur_b is an independent survivor.
            ops[kind] = {"action": "deleted", "before_same_kind": True}
            continue

        if exp_b is not _UNSET and cur_b == exp_b:
            ops[kind] = {"action": "updated"}
            continue

        if kind == "bext" and legacy_v1_bext is not _UNSET and cur_b == legacy_v1_bext:
            ops[kind] = {"action": "updated"}
            continue

        if (
            kind == "ixml"
            and legacy_v1_ixml is not _UNSET
            and legacy_v1_ixml is not None
            and cur_b == legacy_v1_ixml
        ):
            ops[kind] = {"action": "updated"}
            continue

        if kind == "info":
            cur_tags = _parse_existing_list_info(cur_b)
            old_tags = _parse_existing_list_info(old_b)
            if exp_b is not _UNSET and cur_tags == _parse_existing_list_info(exp_b):
                ops[kind] = {"action": "updated"}
                continue
            cur_managed = set(cur_tags.keys()) & _INFO_MANAGED_TAGS
            cur_unmanaged = set(cur_tags.keys()) - _INFO_MANAGED_TAGS
            old_unmanaged = set(old_tags.keys()) - _INFO_MANAGED_TAGS
            if not cur_managed and not old_unmanaged and exp_b is _UNSET:
                ops[kind] = {"action": "deleted", "before_same_kind": True}
            elif exp_b is _UNSET and cur_managed and cur_unmanaged.issubset(old_unmanaged):
                ops[kind] = {"action": "updated"}
            else:
                raise ValueError(
                    "旧版 WAV 备份缺少 chunk_ops 且当前 LIST/INFO 块与写后状态不一致，"
                    "存在覆盖幸存块冲突风险，已拒绝撤销"
                )
        elif kind == "ixml":
            try:
                cur_has_m, cur_unm = _extract_ixml_tag_sets(cur_b)
                _old_has_m, old_unm = _extract_ixml_tag_sets(old_b)
            except Exception as exc:
                raise ValueError(
                    f"旧版 WAV 备份缺少 chunk_ops 且 iXML 解析失败，已拒绝覆盖：{exc}"
                ) from exc
            if not cur_has_m and not old_unm and exp_b is _UNSET:
                ops[kind] = {"action": "deleted", "before_same_kind": True}
            elif exp_b is _UNSET and cur_unm.issubset(old_unm):
                ops[kind] = {"action": "updated"}
            else:
                raise ValueError(
                    "旧版 WAV 备份缺少 chunk_ops 且当前 iXML 块与写后状态不一致，"
                    "存在覆盖幸存块冲突风险，已拒绝撤销"
                )
        else:
            old_pad = (
                old_b.ljust(BEXT_FIXED_BYTES, b"\x00")
                if len(old_b) < BEXT_FIXED_BYTES
                else old_b
            )
            cur_pad = (
                cur_b.ljust(BEXT_FIXED_BYTES, b"\x00")
                if len(cur_b) < BEXT_FIXED_BYTES
                else cur_b
            )
            if exp_b is _UNSET and cur_pad[288:].rstrip(b"\x00") == old_pad[288:].rstrip(b"\x00"):
                ops[kind] = {"action": "updated"}
            else:
                raise ValueError(
                    "旧版 WAV 备份缺少 chunk_ops 且当前 bext 块与写后状态不一致，"
                    "存在覆盖幸存块冲突风险，已拒绝撤销"
                )
    return ops


def _is_wav_already_restored(
    cur_layout: _WavManagedLayout,
    *,
    old_bext: bytes | None,
    old_info: bytes | None,
    old_ixml: bytes | None,
    chunk_ops: dict[str, dict[str, Any]] | None,
    cur_file_size: int | None = None,
    expected_file_size_before: int | None = None,
) -> bool:
    """Return True iff live WAV managed chunks already match the restored pre-write layout."""
    cur_map = {
        "bext": cur_layout.bext_body,
        "info": cur_layout.info_body,
        "ixml": cur_layout.ixml_body,
    }
    old_map = {"bext": old_bext, "info": old_info, "ixml": old_ixml}
    needs_size_confirm = False
    for kind in ("bext", "info", "ixml"):
        if cur_map[kind] != old_map[kind]:
            return False
        if chunk_ops is not None:
            op = chunk_ops.get(kind) or {}
            raw_orig_count = op.get("orig_count")
            if isinstance(raw_orig_count, int):
                if cur_layout.counts.get(kind, 0) != raw_orig_count:
                    return False
            elif op.get("action") == "deleted" and op.get("before_same_kind") is True:
                if not cur_layout.has_following[kind]:
                    return False
                needs_size_confirm = True
    if needs_size_confirm:
        if expected_file_size_before is None or cur_file_size is None:
            return False
        if int(cur_file_size) != int(expected_file_size_before):
            return False
    return True


def _write_wav_chunks_atomic(
    path: Path,
    *,
    new_bext: bytes | None,
    new_info: bytes | None,
    new_ixml: bytes | None,
    drop_absent_managed: bool = False,
    verify_embedded: bool = True,
    chunk_ops: dict[str, dict[str, Any]] | None = None,
    expected_audio_hash: str | None = None,
    expected_stat: os.stat_result | None = None,
    expected_file_size_before: int | None = None,
    verify_meta_out: list[Any] | None = None,
) -> None:
    """Rebuild RIFF/WAVE file atomically preserving all unknown chunks and exact ``data`` stream."""
    tmp_path = _make_temp_sibling_path(path)
    out_items: list[tuple[str, bytes, int, int, bytes | None]] = []

    src_fh: BinaryIO | None = None
    try:
        # Always read fresh live file bytes/stat from disk; never reuse pre-backup snapshots.
        raw_mem, st = _read_small_bytes_fast(path, _COPY_BUF_BYTES)
        if expected_stat is not None and _file_version_key(st) != _file_version_key(
            expected_stat
        ):
            raise AudioIntegrityError("目标 WAV 文件在写回前已被外部修改，已中止并保留外部改动")

        file_size = st.st_size
        old_mtime_ns = st.st_mtime_ns
        orig_mode = stat.S_IMODE(st.st_mode)

        if raw_mem is not None:
            chunks = _walk_riff_chunks_bytes(raw_mem, path.name)
            if _wav_fast_hash_enabled():
                pre_hash = _hash_wav_data_from_bytes(raw_mem, path.name)
            else:
                pre_hash = hash_wav_data_chunk(path)
        else:
            src_fh = safe_open(path, "rb")
            chunks = _walk_riff_chunks_fh(src_fh, file_size, path.name)
            if _wav_fast_hash_enabled():
                data_span: tuple[int, int] | None = None
                for cid, off, sz in chunks:
                    if cid == b"data":
                        if sz == 0xFFFFFFFF or off + sz > file_size:
                            raise ValueError("WAV data chunk 长度无效或被截断")
                        data_span = (off, sz)
                        break
                if data_span is None:
                    raise ValueError(f"未找到 WAV data chunk：{path.name}")
                pre_hash = _stream_hash(src_fh, data_span[0], data_span[1])
            else:
                pre_hash = hash_wav_data_chunk(path)

        if expected_audio_hash is not None and pre_hash != expected_audio_hash:
            raise AudioIntegrityError(
                "目标 WAV 音频内容在写回前已被外部修改"
                f"（{expected_audio_hash[:12]} != {pre_hash[:12]}），已中止并保留外部改动"
            )

        first_bext_idx: int | None = None
        first_info_idx: int | None = None
        first_ixml_idx: int | None = None
        chunk_kinds: list[str | None] = []
        for idx, (cid, offset, size) in enumerate(chunks):
            kind: str | None = None
            if cid == b"bext":
                kind = "bext"
                if first_bext_idx is None:
                    first_bext_idx = idx
            elif cid == b"iXML":
                kind = "ixml"
                if first_ixml_idx is None:
                    first_ixml_idx = idx
            elif cid == b"LIST" and size >= 4:
                if raw_mem is not None:
                    head4 = raw_mem[offset : offset + 4]
                else:
                    assert src_fh is not None
                    src_fh.seek(offset)
                    head4 = src_fh.read(4)
                if head4 == b"INFO":
                    kind = "info"
                    if first_info_idx is None:
                        first_info_idx = idx
            chunk_kinds.append(kind)

        if chunk_ops is not None:
            # Slot-aware undo: never overwrite a surviving sibling chunk when restoring a deletion.
            body_by_kind = {"bext": new_bext, "info": new_info, "ixml": new_ixml}
            cid_by_kind = {"bext": b"bext", "info": b"LIST", "ixml": b"iXML"}
            first_idx_by_kind = {
                "bext": first_bext_idx,
                "info": first_info_idx,
                "ixml": first_ixml_idx,
            }
            actions = {
                k: str((chunk_ops.get(k) or {}).get("action") or "unchanged")
                for k in ("bext", "info", "ixml")
            }

            base_items: list[tuple[str, bytes, int, int, bytes | None]] = []
            base_data_idx: int | None = None
            base_first_surviving: dict[str, int] = {}
            base_kind_counts: dict[str, int] = {}
            updated_handled: set[str] = set()

            for idx, (cid, offset, size) in enumerate(chunks):
                kind = chunk_kinds[idx]
                if kind is not None and idx == first_idx_by_kind[kind]:
                    act = actions[kind]
                    if act == "inserted":
                        continue
                    if act == "updated":
                        updated_handled.add(kind)
                        old_body = body_by_kind[kind]
                        if old_body is not None:
                            base_items.append(("mem", cid_by_kind[kind], 0, 0, old_body))
                            base_kind_counts[kind] = base_kind_counts.get(kind, 0) + 1
                        continue
                if cid == b"data" and base_data_idx is None:
                    base_data_idx = len(base_items)
                if kind is not None:
                    if kind not in base_first_surviving:
                        base_first_surviving[kind] = len(base_items)
                    base_kind_counts[kind] = base_kind_counts.get(kind, 0) + 1
                base_items.append(("copy", cid, offset, size, None))

            def _base_item_matches_body(item_idx: int, expected_body: bytes) -> bool:
                mode, _icid, off, csz, mem_b = base_items[item_idx]
                if mode == "mem":
                    return mem_b == expected_body
                if csz != len(expected_body):
                    return False
                if raw_mem is not None:
                    return raw_mem[off : off + csz] == expected_body
                assert src_fh is not None
                src_fh.seek(off)
                return src_fh.read(csz) == expected_body

            to_insert: list[tuple[int, int, int, bytes, bytes]] = []
            ambiguous_inserts: list[tuple[int, int, int, bytes, bytes]] = []
            for order_fallback, kind in enumerate(("bext", "info", "ixml")):
                act = actions[kind]
                old_body = body_by_kind[kind]
                if old_body is None:
                    continue
                if act != "deleted" and not (act == "updated" and kind not in updated_handled):
                    continue
                op = chunk_ops.get(kind) or {}
                is_ambiguous = False
                # Anti-duplicate guard for idempotent retry undo when the block is already present.
                if kind in base_first_surviving and _base_item_matches_body(
                    base_first_surviving[kind], old_body
                ):
                    raw_orig_count = op.get("orig_count")
                    if isinstance(raw_orig_count, int):
                        if base_kind_counts.get(kind, 0) >= raw_orig_count:
                            continue
                    elif op.get("before_same_kind") is not True:
                        continue
                    elif base_kind_counts.get(kind, 0) >= 2:
                        is_ambiguous = True
                raw_sp = op.get("stable_pos")
                if isinstance(raw_sp, int):
                    pos = max(0, min(raw_sp, len(base_items)))
                elif op.get("after_data") is False and base_data_idx is not None:
                    pos = base_data_idx
                else:
                    pos = len(base_items)
                if op.get("after_data") is True and base_data_idx is not None:
                    pos = max(pos, base_data_idx + 1)
                elif op.get("after_data") is False and base_data_idx is not None:
                    pos = min(pos, base_data_idx)
                if op.get("before_same_kind") is True and kind in base_first_surviving:
                    pos = min(pos, base_first_surviving[kind])
                raw_oi = op.get("orig_index")
                oi = raw_oi if isinstance(raw_oi, int) else order_fallback
                rec_ins = (pos, oi, order_fallback, cid_by_kind[kind], old_body)
                if is_ambiguous:
                    ambiguous_inserts.append(rec_ins)
                else:
                    to_insert.append(rec_ins)

            if ambiguous_inserts:
                if expected_file_size_before is None:
                    raise ValueError(
                        "旧版 WAV 备份缺少 orig_count 且缺少写前文件大小记录，"
                        "无法确认重复块是否已完整还原，已拒绝撤销"
                    )
                base_file_size = 12
                for mode, _bcid, _boff, bsz, bbody in base_items:
                    item_sz = len(bbody) if mode == "mem" and bbody is not None else bsz
                    base_file_size += 8 + item_sz + (item_sz & 1)
                definite_ins_bytes = sum(
                    8 + len(ib) + (len(ib) & 1) for _p, _oi, _fb, _c, ib in to_insert
                )
                ambiguous_ins_bytes = sum(
                    8 + len(ib) + (len(ib) & 1)
                    for _p, _oi, _fb, _c, ib in ambiguous_inserts
                )
                deficit = int(expected_file_size_before) - (
                    base_file_size + definite_ins_bytes
                )
                if deficit == ambiguous_ins_bytes:
                    to_insert.extend(ambiguous_inserts)
                elif deficit != 0:
                    raise ValueError(
                        "旧版 WAV 备份缺少 orig_count 且当前文件大小与写前布局不匹配"
                        f"（差值 {deficit} != 预期 {ambiguous_ins_bytes}），"
                        "无法确认重复块是否已完整还原，已拒绝撤销"
                    )

            to_insert.sort(key=lambda t: (t[0], t[1], t[2]))
            inserts_at: dict[int, list[tuple[str, bytes, int, int, bytes | None]]] = {}
            for pos, _oi, _fb, ins_cid, ins_body in to_insert:
                inserts_at.setdefault(pos, []).append(("mem", ins_cid, 0, 0, ins_body))

            for b_idx, item in enumerate(base_items):
                if b_idx in inserts_at:
                    out_items.extend(inserts_at[b_idx])
                out_items.append(item)
            if len(base_items) in inserts_at:
                out_items.extend(inserts_at[len(base_items)])
        else:
            handled_bext = False
            handled_info = False
            handled_ixml = False
            for idx, (cid, offset, size) in enumerate(chunks):
                if idx == first_bext_idx:
                    handled_bext = True
                    if new_bext is not None:
                        out_items.append(("mem", b"bext", 0, 0, new_bext))
                        continue
                    if drop_absent_managed:
                        continue
                    out_items.append(("copy", cid, offset, size, None))
                    continue
                if idx == first_ixml_idx:
                    handled_ixml = True
                    if new_ixml is not None:
                        out_items.append(("mem", b"iXML", 0, 0, new_ixml))
                        continue
                    if drop_absent_managed:
                        continue
                    out_items.append(("copy", cid, offset, size, None))
                    continue
                if idx == first_info_idx:
                    handled_info = True
                    if new_info is not None:
                        out_items.append(("mem", b"LIST", 0, 0, new_info))
                        continue
                    if drop_absent_managed:
                        continue
                    out_items.append(("copy", cid, offset, size, None))
                    continue
                if cid == b"data":
                    if first_bext_idx is None and not handled_bext and new_bext is not None:
                        out_items.append(("mem", b"bext", 0, 0, new_bext))
                        handled_bext = True
                    if first_info_idx is None and not handled_info and new_info is not None:
                        out_items.append(("mem", b"LIST", 0, 0, new_info))
                        handled_info = True
                    if first_ixml_idx is None and not handled_ixml and new_ixml is not None:
                        out_items.append(("mem", b"iXML", 0, 0, new_ixml))
                        handled_ixml = True
                out_items.append(("copy", cid, offset, size, None))

            if not handled_bext and new_bext is not None:
                out_items.append(("mem", b"bext", 0, 0, new_bext))
            if not handled_info and new_info is not None:
                out_items.append(("mem", b"LIST", 0, 0, new_info))
            if not handled_ixml and new_ixml is not None:
                out_items.append(("mem", b"iXML", 0, 0, new_ixml))

        riff_payload = 4  # b"WAVE"
        for mode, _cid, _off, csize, body in out_items:
            sz = len(body) if mode == "mem" and body is not None else csize
            riff_payload += 8 + sz + (sz & 1)
        if riff_payload > _RIFF_MAX_PAYLOAD:
            raise ValueError("写入后 RIFF 体积超过 4GB 上限（需 RF64），已中止写回")

        try:
            if raw_mem is not None:
                out_buf = bytearray(8 + riff_payload)
                out_buf[0:4] = b"RIFF"
                struct.pack_into("<I", out_buf, 4, riff_payload)
                out_buf[8:12] = b"WAVE"
                pos_out = 12
                for mode, cid, offset, csize, body in out_items:
                    if mode == "mem":
                        assert body is not None
                        slot = _pad_chunk_slot(cid, body)
                        out_buf[pos_out : pos_out + len(slot)] = slot
                        pos_out += len(slot)
                    else:
                        out_buf[pos_out : pos_out + 4] = cid
                        struct.pack_into("<I", out_buf, pos_out + 4, csize)
                        pos_out += 8
                        out_buf[pos_out : pos_out + csize] = raw_mem[offset : offset + csize]
                        pos_out += csize
                        if csize & 1:
                            out_buf[pos_out] = 0
                            pos_out += 1
                _write_bytes_fsync_fast(tmp_path, out_buf)
            else:
                assert src_fh is not None
                with safe_open(tmp_path, "wb") as dst:
                    pending = bytearray()
                    pending.extend(b"RIFF")
                    pending.extend(struct.pack("<I", riff_payload))
                    pending.extend(b"WAVE")
                    for mode, cid, offset, csize, body in out_items:
                        if mode == "mem":
                            assert body is not None
                            pending.extend(_pad_chunk_slot(cid, body))
                            if len(pending) >= _COPY_BUF_BYTES:
                                dst.write(pending)
                                pending.clear()
                        else:
                            pending.extend(cid)
                            pending.extend(struct.pack("<I", csize))
                            if csize <= 262_144:
                                src_fh.seek(offset)
                                buf = src_fh.read(csize)
                                if len(buf) < csize:
                                    raise ValueError("复制原始 chunk 时文件意外结束")
                                pending.extend(buf)
                                if csize & 1:
                                    pending.append(0)
                                if len(pending) >= _COPY_BUF_BYTES:
                                    dst.write(pending)
                                    pending.clear()
                            else:
                                if pending:
                                    dst.write(pending)
                                    pending.clear()
                                src_fh.seek(offset)
                                rem = csize
                                while rem > 0:
                                    buf = src_fh.read(min(_COPY_BUF_BYTES, rem))
                                    if not buf:
                                        raise ValueError("复制原始 chunk 时文件意外结束")
                                    dst.write(buf)
                                    rem -= len(buf)
                                if csize & 1:
                                    pending.append(0)
                    if pending:
                        dst.write(pending)
                    dst.flush()
                    os.fsync(dst.fileno())
        except Exception:
            try:
                safe_unlink(tmp_path, missing_ok=True)
            except OSError:
                pass
            raise
    finally:
        if src_fh is not None:
            src_fh.close()

    try:
        fast_hash = _wav_fast_hash_enabled()
        fast_meta = _wav_fast_meta_enabled()
        tmp_raw: bytes | None = None
        if fast_hash or (verify_embedded and fast_meta):
            tmp_raw, _tmp_st = _read_small_bytes_fast(tmp_path, _COPY_BUF_BYTES)
        if fast_hash and tmp_raw is not None:
            post_hash = _hash_wav_data_from_bytes(tmp_raw, tmp_path.name)
        else:
            post_hash = hash_wav_data_chunk(tmp_path)
        if post_hash != pre_hash:
            raise AudioIntegrityError(
                f"WAV 音频数据块写前后哈希不一致（{pre_hash[:12]} != {post_hash[:12]}），"
                "已中止并回滚"
            )
        if verify_embedded:
            if fast_meta and tmp_raw is not None:
                verify_meta = parse_embedded_stream(io.BytesIO(tmp_raw), file_size=len(tmp_raw))
            else:
                verify_meta = read_embedded_metadata(tmp_path)
            if verify_meta.status in (
                EmbeddedStatus.MALFORMED,
                EmbeddedStatus.FAILED,
                EmbeddedStatus.PARTIAL,
            ):
                raise ValueError(f"写回后 WAV 元数据自检未通过：{'; '.join(verify_meta.notes)}")
            if verify_meta_out is not None:
                verify_meta_out.append(verify_meta)
        if os.name != "nt":
            try:
                os.chmod(tmp_path, orig_mode)
            except OSError:
                pass
        _replace_file_atomic(
            tmp_path,
            path,
            pre_replace_check=lambda: _verify_target_unchanged_before_replace(
                path,
                "wav",
                expected_stat=st,
                expected_audio_hash=pre_hash,
            ),
            expected_version=_file_version_key(st),
        )
        _ensure_mtime_advanced(path, old_mtime_ns)
    except Exception:
        try:
            safe_unlink(tmp_path, missing_ok=True)
        except OSError:
            pass
        raise


def _inspect_wav_managed_chunks_impl(
    path: Path, *, with_hash: bool = False
) -> tuple[
    _WavManagedLayout,
    str | None,
    os.stat_result,
    bytes | None,
    list[tuple[bytes, int, int]],
]:
    bext_body: bytes | None = None
    info_body: bytes | None = None
    ixml_body: bytes | None = None
    data_idx: int | None = None
    data_span: tuple[int, int] | None = None
    first_idx: dict[str, int | None] = {"bext": None, "info": None, "ixml": None}
    has_following: dict[str, bool] = {"bext": False, "info": False, "ixml": False}
    counts: dict[str, int] = {"bext": 0, "info": 0, "ixml": 0}
    second_sha256: dict[str, str | None] = {"bext": None, "info": None, "ixml": None}
    data_hash: str | None = None

    raw_mem, st = _read_small_bytes_fast(path, _COPY_BUF_BYTES)
    file_size = st.st_size
    fh: BinaryIO | None = None
    try:
        if raw_mem is not None:
            chunks = _walk_riff_chunks_bytes(raw_mem, path.name)
        else:
            fh = safe_open(path, "rb")
            chunks = _walk_riff_chunks_fh(fh, file_size, path.name)

        def _hash_chunk_body(off_c: int, sz_c: int) -> str:
            if raw_mem is not None:
                return hashlib.sha256(
                    memoryview(raw_mem)[off_c : off_c + sz_c]
                ).hexdigest()
            assert fh is not None
            return _stream_hash(fh, off_c, sz_c)

        for idx, (cid, off, sz) in enumerate(chunks):
            if cid == b"data" and data_idx is None:
                data_idx = idx
                data_span = (off, sz)
            elif cid == b"bext":
                counts["bext"] += 1
                if first_idx["bext"] is None:
                    if sz > MAX_METADATA_CHUNK_BYTES:
                        raise ValueError(
                            f"WAV chunk bext 超过大小上限（{sz} > {MAX_METADATA_CHUNK_BYTES}）"
                        )
                    first_idx["bext"] = idx
                    if raw_mem is not None:
                        bext_body = raw_mem[off : off + sz]
                    else:
                        assert fh is not None
                        fh.seek(off)
                        bext_body = fh.read(sz)
                else:
                    has_following["bext"] = True
                    if counts["bext"] == 2:
                        second_sha256["bext"] = _hash_chunk_body(off, sz)
            elif cid == b"iXML":
                counts["ixml"] += 1
                if first_idx["ixml"] is None:
                    if sz > MAX_METADATA_CHUNK_BYTES:
                        raise ValueError(
                            f"WAV chunk iXML 超过大小上限（{sz} > {MAX_METADATA_CHUNK_BYTES}）"
                        )
                    first_idx["ixml"] = idx
                    if raw_mem is not None:
                        ixml_body = raw_mem[off : off + sz]
                    else:
                        assert fh is not None
                        fh.seek(off)
                        ixml_body = fh.read(sz)
                else:
                    has_following["ixml"] = True
                    if counts["ixml"] == 2:
                        second_sha256["ixml"] = _hash_chunk_body(off, sz)
            elif cid == b"LIST" and sz >= 4:
                if raw_mem is not None:
                    head4 = raw_mem[off : off + 4]
                else:
                    assert fh is not None
                    fh.seek(off)
                    head4 = fh.read(4)
                if head4 == b"INFO":
                    counts["info"] += 1
                    if first_idx["info"] is None:
                        if sz > MAX_METADATA_CHUNK_BYTES:
                            raise ValueError(
                                "WAV chunk LIST/INFO 超过大小上限"
                                f"（{sz} > {MAX_METADATA_CHUNK_BYTES}）"
                            )
                        first_idx["info"] = idx
                        if raw_mem is not None:
                            info_body = raw_mem[off : off + sz]
                        else:
                            assert fh is not None
                            fh.seek(off)
                            info_body = fh.read(sz)
                    else:
                        has_following["info"] = True
                        if counts["info"] == 2:
                            second_sha256["info"] = _hash_chunk_body(off, sz)

        if with_hash:
            if data_span is None:
                raise ValueError(f"未找到 WAV data chunk：{path.name}")
            d_off, d_sz = data_span
            if d_sz == 0xFFFFFFFF or d_off + d_sz > file_size:
                raise ValueError("WAV data chunk 长度无效或被截断")
            if raw_mem is not None:
                data_hash = hashlib.sha256(memoryview(raw_mem)[d_off : d_off + d_sz]).hexdigest()
            else:
                assert fh is not None
                data_hash = _stream_hash(fh, d_off, d_sz)
    finally:
        if fh is not None:
            fh.close()

    return (
        _WavManagedLayout(
            bext_body=bext_body,
            info_body=info_body,
            ixml_body=ixml_body,
            data_idx=data_idx,
            first_idx=first_idx,
            has_following=has_following,
            counts=counts,
            second_sha256=second_sha256,
        ),
        data_hash,
        st,
        raw_mem,
        chunks,
    )


def _inspect_wav_managed_chunks(path: Path) -> _WavManagedLayout:
    layout, _hash, _st, _raw, _chunks = _inspect_wav_managed_chunks_impl(path, with_hash=False)
    return layout


def _read_wav_managed_chunks(path: Path) -> tuple[bytes | None, bytes | None, bytes | None]:
    layout = _inspect_wav_managed_chunks(path)
    return layout.bext_body, layout.info_body, layout.ixml_body


# --------------------------------------------------------------------------- mutagen writers
def _serialize_id3_frames(tags: Any) -> list[dict[str, Any]]:
    frames_out: list[dict[str, Any]] = []
    for frame in tags.values():
        fid = str(getattr(frame, "FrameID", ""))
        if fid == "TXXX":
            frames_out.append(
                {
                    "fid": "TXXX",
                    "desc": str(frame.desc),
                    "text": [str(x) for x in frame.text],
                    "encoding": int(frame.encoding),
                }
            )
        elif fid == "COMM":
            frames_out.append(
                {
                    "fid": "COMM",
                    "lang": str(frame.lang),
                    "desc": str(frame.desc),
                    "text": [str(x) for x in frame.text],
                    "encoding": int(frame.encoding),
                }
            )
        elif fid in ("TIT2", "TPE1", "TALB", "TCON"):
            frames_out.append(
                {
                    "fid": fid,
                    "text": [str(x) for x in frame.text],
                    "encoding": int(frame.encoding),
                }
            )
    return frames_out


def _serialize_mutagen_backup(path: Path, ext: str) -> dict[str, Any]:
    import mutagen
    from mutagen.aiff import AIFF
    from mutagen.flac import FLAC
    from mutagen.oggopus import OggOpus
    from mutagen.oggvorbis import OggVorbis

    ext_low = ext.lower().lstrip(".")
    if ext_low == "mp3":
        size_total = safe_stat(path).st_size
        with safe_open(path, "rb") as fh:
            v2_end, v2_major = _mp3_id3v2_info(fh, size_total)
            has_v1, _audio_end, v1_offset, has_apev2 = _inspect_mp3_tail(
                fh, v2_end, size_total
            )
            v2_bytes: bytes | None = None
            if v2_end > 0:
                fh.seek(0)
                v2_bytes = fh.read(v2_end)
            v1_bytes: bytes | None = None
            if has_v1 and v1_offset is not None:
                fh.seek(v1_offset)
                v1_bytes = fh.read(128)
        return {
            "kind": "mp3_raw",
            "had_v2": v2_end > 0,
            "v2_version": v2_major,
            "v2_b64": None if v2_bytes is None else base64.b64encode(v2_bytes).decode("ascii"),
            "had_v1": has_v1,
            "v1_b64": None if v1_bytes is None else base64.b64encode(v1_bytes).decode("ascii"),
            "had_tags": (v2_end > 0) or has_v1 or has_apev2,
        }

    if ext_low in ("aif", "aiff"):
        aiff = AIFF(to_fs_path(path))
        if not aiff.tags:
            return {"kind": "id3", "had_tags": False, "v2_version": None, "frames": []}
        ver_tuple = getattr(aiff.tags, "version", None)
        v2_ver = int(ver_tuple[1]) if ver_tuple and len(ver_tuple) >= 2 else 4
        return {
            "kind": "id3",
            "had_tags": True,
            "v2_version": v2_ver,
            "frames": _serialize_id3_frames(aiff.tags),
        }

    cls_map = {"flac": FLAC, "ogg": OggVorbis, "opus": OggOpus}
    loader = cls_map.get(ext_low)
    audio = loader(to_fs_path(path)) if loader else mutagen.File(to_fs_path(path))
    if audio is None or not getattr(audio, "tags", None):
        return {"kind": "vorbis", "had_tags": False, "items": []}
    items: list[tuple[str, list[str]]] = []
    for k in audio.tags.keys():
        val = audio.tags.get(k)
        if isinstance(val, (list, tuple)):
            items.append((str(k), [str(x) for x in val]))
        elif val is not None:
            items.append((str(k), [str(val)]))
    return {"kind": "vorbis", "had_tags": True, "items": items}


def _delete_id3_txxx_ci(tags: Any, descs_upper: set[str] | frozenset[str]) -> None:
    """Case-insensitively remove TXXX frames whose normalized desc is in ``descs_upper``."""
    keys_to_del = [
        k
        for k, frame in list(tags.items())
        if str(getattr(frame, "FrameID", "")).upper() == "TXXX"
        and str(getattr(frame, "desc", "") or "").strip().upper() in descs_upper
    ]
    for k in keys_to_del:
        del tags[k]


def _delete_id3_main_comm(tags: Any) -> None:
    """Remove only primary default-language empty-desc COMM frames, preserving iTun*/other COMM."""
    keys_to_del = []
    for k, frame in list(tags.items()):
        if str(getattr(frame, "FrameID", "")).upper() != "COMM":
            continue
        desc_clean = str(getattr(frame, "desc", "") or "").strip()
        lang_clean = str(getattr(frame, "lang", "") or "").strip("\x00 ").lower()
        if desc_clean.casefold() in ("", "id3v1 comment") and lang_clean in ("eng", "xxx", ""):
            keys_to_del.append(k)
    for k in keys_to_del:
        del tags[k]


def _apply_id3_canonical(
    tags: Any,
    canonical: dict[str, str],
    *,
    modified_fields: set[str] | None = None,
) -> None:
    from mutagen.id3 import COMM, TALB, TCON, TIT2, TPE1, TXXX

    def _touched(field_key: str) -> bool:
        return modified_fields is None or field_key in modified_fields

    if _touched("description"):
        _delete_id3_txxx_ci(tags, {"DESCRIPTION"})
        _delete_id3_main_comm(tags)
        desc = canonical.get("description", "").strip()
        if desc:
            tags.add(COMM(encoding=3, lang="eng", desc="", text=[desc]))
            tags.add(TXXX(encoding=3, desc="DESCRIPTION", text=[desc]))

    paired_std: tuple[tuple[str, str, str, Any], ...] = (
        ("fx_name", "FXNAME", "TIT2", TIT2),
        ("designer", "DESIGNER", "TPE1", TPE1),
        ("library", "LIBRARY", "TALB", TALB),
        ("category", "CATEGORY", "TCON", TCON),
    )
    for field_key, txxx_desc, frame_id, frame_cls in paired_std:
        if not _touched(field_key):
            continue
        _delete_id3_txxx_ci(tags, {txxx_desc})
        tags.delall(frame_id)
        val = canonical.get(field_key, "").strip()
        if val:
            tags.add(frame_cls(encoding=3, text=[val]))
            tags.add(TXXX(encoding=3, desc=txxx_desc, text=[val]))

    for field_key, txxx_desc in (
        ("keywords", "KEYWORDS"),
        ("cat_id", "CATID"),
        ("subcategory", "SUBCATEGORY"),
        ("notes", "NOTES"),
    ):
        if not _touched(field_key):
            continue
        _delete_id3_txxx_ci(tags, {txxx_desc})
        val = canonical.get(field_key, "").strip()
        if val:
            tags.add(TXXX(encoding=3, desc=txxx_desc, text=[val]))


def _restore_id3_from_backup(tags: Any, backup_data: dict[str, Any]) -> None:
    from mutagen.id3 import COMM, TALB, TCON, TIT2, TPE1, TXXX

    _delete_id3_txxx_ci(tags, _ID3_MANAGED_TXXX_SET)
    tags.delall("COMM")
    tags.delall("TIT2")
    tags.delall("TPE1")
    tags.delall("TALB")
    tags.delall("TCON")

    cls_map = {"TIT2": TIT2, "TPE1": TPE1, "TALB": TALB, "TCON": TCON}
    for fr in backup_data.get("frames", []):
        fid = fr["fid"]
        if fid == "TXXX":
            tags.add(
                TXXX(encoding=int(fr.get("encoding", 3)), desc=fr["desc"], text=fr["text"])
            )
        elif fid == "COMM":
            tags.add(
                COMM(
                    encoding=int(fr.get("encoding", 3)),
                    lang=fr.get("lang", "eng"),
                    desc=fr.get("desc", ""),
                    text=fr["text"],
                )
            )
        elif fid in cls_map:
            tags.add(cls_map[fid](encoding=int(fr.get("encoding", 3)), text=fr["text"]))


def _apply_vorbis_canonical(
    tags: Any,
    canonical: dict[str, str],
    *,
    modified_fields: set[str] | None = None,
) -> None:
    for field_key, vorbis_keys in _VORBIS_FIELD_TO_KEYS:
        if modified_fields is not None and field_key not in modified_fields:
            continue
        for k in vorbis_keys:
            if k in tags:
                del tags[k]
        val = canonical.get(field_key, "").strip()
        if val:
            for k in vorbis_keys:
                tags[k] = [val]


def _clear_id3v1_cleared_slots(
    orig_v1: bytes,
    canonical: dict[str, str],
    modified_fields: set[str] | None,
) -> bytes:
    """Zero only explicitly cleared canonical slots in a 128-byte ID3v1 footer."""
    v1_buf = bytearray(orig_v1)

    def _is_cleared(field_key: str) -> bool:
        return (modified_fields is None or field_key in modified_fields) and not canonical.get(
            field_key, ""
        ).strip()

    if _is_cleared("fx_name"):
        v1_buf[3:33] = b"\x00" * 30
    if _is_cleared("designer"):
        v1_buf[33:63] = b"\x00" * 30
    if _is_cleared("library"):
        v1_buf[63:93] = b"\x00" * 30
    if _is_cleared("description"):
        if v1_buf[125] == 0 and v1_buf[126] != 0:
            v1_buf[97:125] = b"\x00" * 28
        else:
            v1_buf[97:127] = b"\x00" * 30
    if _is_cleared("category"):
        v1_buf[127] = 255
    return bytes(v1_buf)


def _serialize_id3v2_bytes(id3: Any, target_v2_version: int) -> bytes:
    """Serialize an ID3 object into raw ID3v2 header bytes without touching any audio file."""
    if len(id3) == 0:
        return b""
    ver = 4 if int(target_v2_version) == 4 else 3
    if ver == 3:
        id3.update_to_v23()
    buf = io.BytesIO()
    id3.save(buf, v1=0, v2_version=ver)
    return buf.getvalue()


def _write_mp3_atomic(
    path: Path,
    *,
    canonical: dict[str, str] | None = None,
    modified_fields: set[str] | None = None,
    restore_backup: dict[str, Any] | None = None,
    mp3_has_id3v1: bool | None = None,
    expected_audio_hash: str | None = None,
    expected_stat: os.stat_result | None = None,
) -> None:
    """Rewrite MP3 ID3 tags by stream-copying the exact MPEG audio payload bit-for-bit."""
    from mutagen.id3 import ID3, ParseID3v1

    orig_st = safe_stat(path)
    if expected_stat is not None and _file_version_key(orig_st) != _file_version_key(
        expected_stat
    ):
        raise AudioIntegrityError("目标 MP3 文件在写回前已被外部修改，已中止并保留外部改动")
    size_total = orig_st.st_size
    old_mtime_ns = orig_st.st_mtime_ns
    with safe_open(path, "rb") as fh:
        v2_end, v2_major = _mp3_id3v2_info(fh, size_total)
        detected_v1, _audio_end, v1_offset, _has_apev2 = _inspect_mp3_tail(
            fh, v2_end, size_total, has_id3v1=mp3_has_id3v1
        )
        orig_v2_bytes = b""
        if v2_end > 0:
            fh.seek(0)
            orig_v2_bytes = fh.read(v2_end)
        orig_v1_bytes = b""
        if detected_v1 and v1_offset is not None:
            fh.seek(v1_offset)
            orig_v1_bytes = fh.read(128)

    pre_hash = hash_mp3_audio_frames(path, has_id3v1=detected_v1)
    if expected_audio_hash is not None and pre_hash != expected_audio_hash:
        raise AudioIntegrityError(
            "目标 MP3 音频内容在写回前已被外部修改"
            f"（{expected_audio_hash[:12]} != {pre_hash[:12]}），已中止并保留外部改动"
        )
    audio_copy_end = v1_offset if (detected_v1 and v1_offset is not None) else size_total
    trailing_start = (
        v1_offset + 128 if (detected_v1 and v1_offset is not None) else size_total
    )
    tmp_path = _make_temp_sibling_path(path)

    try:
        if restore_backup is not None:
            if restore_backup.get("kind") == "mp3_raw":
                v2_b64 = restore_backup.get("v2_b64")
                v1_b64 = restore_backup.get("v1_b64")
                out_v2 = base64.b64decode(v2_b64) if v2_b64 is not None else b""
                out_v1 = base64.b64decode(v1_b64) if v1_b64 is not None else b""
                post_has_v1 = bool(restore_backup.get("had_v1", False))
            else:
                # Backward compatibility with legacy frame-list backups.
                if not restore_backup.get("had_tags", False):
                    out_v2 = b""
                else:
                    id3 = ID3(io.BytesIO(orig_v2_bytes)) if orig_v2_bytes else ID3()
                    _restore_id3_from_backup(id3, restore_backup)
                    target_v2 = int(restore_backup.get("v2_version") or 3)
                    out_v2 = _serialize_id3v2_bytes(id3, target_v2)
                out_v1 = orig_v1_bytes
                post_has_v1 = detected_v1
        else:
            assert canonical is not None
            if orig_v2_bytes:
                id3 = ID3(io.BytesIO(orig_v2_bytes))
            elif detected_v1 and orig_v1_bytes:
                id3 = ID3()
                parsed_v1 = ParseID3v1(orig_v1_bytes, v2_version=3)
                if parsed_v1:
                    for frame in parsed_v1.values():
                        id3.add(frame)
            else:
                id3 = ID3()
            _apply_id3_canonical(id3, canonical, modified_fields=modified_fields)
            target_v2 = 4 if v2_major == 4 else 3
            out_v2 = _serialize_id3v2_bytes(id3, target_v2)
            if detected_v1:
                out_v1 = _clear_id3v1_cleared_slots(
                    orig_v1_bytes, canonical, modified_fields
                )
            else:
                out_v1 = b""
            post_has_v1 = detected_v1

        with safe_open(path, "rb") as src, safe_open(tmp_path, "wb") as dst:
            if out_v2:
                dst.write(out_v2)
            src.seek(v2_end)
            rem = audio_copy_end - v2_end
            while rem > 0:
                buf = src.read(min(_COPY_BUF_BYTES, rem))
                if not buf:
                    raise ValueError("复制 MP3 音频帧时文件意外结束")
                dst.write(buf)
                rem -= len(buf)
            if out_v1:
                dst.write(out_v1)
            if detected_v1 and trailing_start < size_total:
                src.seek(trailing_start)
                rem_tail = size_total - trailing_start
                while rem_tail > 0:
                    buf = src.read(min(_COPY_BUF_BYTES, rem_tail))
                    if not buf:
                        raise ValueError("复制 MP3 尾部标签时文件意外结束")
                    dst.write(buf)
                    rem_tail -= len(buf)
            dst.flush()
            os.fsync(dst.fileno())

        try:
            shutil.copymode(to_fs_path(path), to_fs_path(tmp_path))
        except OSError:
            pass

        post_hash = hash_mp3_audio_frames(tmp_path, has_id3v1=post_has_v1)
        if post_hash != pre_hash:
            raise AudioIntegrityError(
                f"MP3 音频帧写前后哈希不一致（{pre_hash[:12]} != {post_hash[:12]}），已中止并回滚"
            )
        _ensure_mtime_advanced(tmp_path, old_mtime_ns)
        _replace_file_atomic(
            tmp_path,
            path,
            pre_replace_check=lambda: _verify_target_unchanged_before_replace(
                path,
                "mp3",
                expected_stat=orig_st,
                expected_audio_hash=pre_hash,
                mp3_has_id3v1=detected_v1,
            ),
            expected_version=_file_version_key(orig_st),
        )
        _ensure_mtime_advanced(path, old_mtime_ns)
    except Exception:
        try:
            safe_unlink(tmp_path, missing_ok=True)
        except OSError:
            pass
        raise


def _write_mutagen_atomic(
    path: Path,
    ext: str,
    *,
    canonical: dict[str, str] | None = None,
    modified_fields: set[str] | None = None,
    restore_backup: dict[str, Any] | None = None,
    mp3_has_id3v1: bool | None = None,
    expected_audio_hash: str | None = None,
    expected_stat: os.stat_result | None = None,
    ogg_mode: str | None = None,
) -> None:
    from mutagen.aiff import AIFF
    from mutagen.flac import FLAC
    from mutagen.oggopus import OggOpus
    from mutagen.oggvorbis import OggVorbis

    ext_low = ext.lower().lstrip(".")
    if ext_low == "mp3":
        _write_mp3_atomic(
            path,
            canonical=canonical,
            modified_fields=modified_fields,
            restore_backup=restore_backup,
            mp3_has_id3v1=mp3_has_id3v1,
            expected_audio_hash=expected_audio_hash,
            expected_stat=expected_stat,
        )
        return

    orig_st = safe_stat(path)
    if expected_stat is not None and _file_version_key(orig_st) != _file_version_key(
        expected_stat
    ):
        raise AudioIntegrityError(
            f"目标 {ext_low.upper()} 文件在写回前已被外部修改，已中止并保留外部改动"
        )
    old_mtime_ns = orig_st.st_mtime_ns
    pre_hash = compute_audio_hash(path, ext_low)
    if expected_audio_hash is not None and pre_hash != expected_audio_hash:
        raise AudioIntegrityError(
            f"目标 {ext_low.upper()} 音频内容在写回前已被外部修改"
            f"（{expected_audio_hash[:12]} != {pre_hash[:12]}），已中止并保留外部改动"
        )
    tmp_path = _make_temp_sibling_path(path)

    try:
        shutil.copyfile(to_fs_path(path), to_fs_path(tmp_path))
        try:
            shutil.copymode(to_fs_path(path), to_fs_path(tmp_path))
        except OSError:
            pass
        if ext_low in ("aif", "aiff"):
            aiff = AIFF(to_fs_path(tmp_path))
            orig_ver_tuple = getattr(aiff.tags, "version", None) if aiff.tags else None
            orig_v2_ver = (
                int(orig_ver_tuple[1])
                if orig_ver_tuple and len(orig_ver_tuple) >= 2
                else None
            )
            if restore_backup is not None:
                if not restore_backup.get("had_tags", False):
                    aiff.delete()
                else:
                    if aiff.tags is None:
                        aiff.add_tags()
                    _restore_id3_from_backup(aiff.tags, restore_backup)
                    target_v2 = int(restore_backup.get("v2_version") or orig_v2_ver or 3)
                    target_v2 = 4 if target_v2 == 4 else 3
                    if target_v2 == 3:
                        aiff.tags.update_to_v23()
                    aiff.save(v2_version=target_v2)
            else:
                assert canonical is not None
                if aiff.tags is None:
                    aiff.add_tags()
                _apply_id3_canonical(aiff.tags, canonical, modified_fields=modified_fields)
                target_v2 = 4 if orig_v2_ver == 4 else 3
                if target_v2 == 3:
                    aiff.tags.update_to_v23()
                aiff.save(v2_version=target_v2)
        else:
            cls_map = {"flac": FLAC, "ogg": OggVorbis, "oga": OggVorbis, "opus": OggOpus}
            audio = cls_map[ext_low](to_fs_path(tmp_path))
            if audio.tags is None:
                audio.add_tags()
            assert audio.tags is not None
            if restore_backup is not None:
                if not restore_backup.get("had_tags", False):
                    audio.delete()
                else:
                    audio.tags.clear()
                    for k, vals in restore_backup.get("items", []):
                        audio.tags[k] = list(vals)
                    audio.save()
            else:
                assert canonical is not None
                _apply_vorbis_canonical(audio.tags, canonical, modified_fields=modified_fields)
                audio.save()

        with safe_open(tmp_path, "rb+") as sync_fh:
            sync_fh.flush()
            os.fsync(sync_fh.fileno())

        post_hash = compute_audio_hash(tmp_path, ext_low)
        if post_hash != pre_hash:
            raise AudioIntegrityError(
                f"{ext_low.upper()} 音频帧写前后哈希不一致（{pre_hash[:12]} != {post_hash[:12]}），"
                "已中止并回滚"
            )
        _ensure_mtime_advanced(tmp_path, old_mtime_ns)
        _replace_file_atomic(
            tmp_path,
            path,
            pre_replace_check=lambda: _verify_target_unchanged_before_replace(
                path,
                ext_low,
                expected_stat=orig_st,
                expected_audio_hash=pre_hash,
                ogg_mode=ogg_mode if ogg_mode == "v2" else None,
            ),
            expected_version=_file_version_key(orig_st),
        )
        _ensure_mtime_advanced(path, old_mtime_ns)
    except Exception:
        try:
            safe_unlink(tmp_path, missing_ok=True)
        except OSError:
            pass
        raise


# --------------------------------------------------------------------------- sync & disk baseline
def _mp3_has_real_tags(path: Path) -> bool:
    """Return True iff an MP3 has ID3v2, verified (non-audio) ID3v1, or valid APEv2 tags."""
    try:
        size_total = safe_stat(path).st_size
        with safe_open(path, "rb") as fh:
            v2_end, _v2_ver = _mp3_id3v2_info(fh, size_total)
            if v2_end > 0:
                return True
            has_v1, _audio_end, _v1_offset, has_apev2 = _inspect_mp3_tail(
                fh, 0, size_total
            )
            return has_v1 or has_apev2
    except OSError:
        return False


def _embedded_meta_to_snapshot(meta: Any) -> tuple[str, str, list[tuple[str, str]]]:
    bext_dict: dict[str, str] = {}
    ixml_dict: dict[str, str] = {}
    emb_fields: list[tuple[str, str]] = []
    seen_sources: set[str] = set()
    for item in meta.values:
        if item.source not in seen_sources:
            seen_sources.add(item.source)
            emb_fields.append((item.source, item.value))
        if item.family == "bext":
            bext_dict.setdefault(item.field, item.value)
        elif item.family == "ixml":
            ixml_dict.setdefault(item.source, item.value)
    return (
        json.dumps(bext_dict, ensure_ascii=False),
        json.dumps(ixml_dict, ensure_ascii=False),
        emb_fields,
    )


def _read_disk_metadata_snapshot(
    path: Path, ext: str
) -> tuple[str, str, list[tuple[str, str]]]:
    """Read freshly written metadata from ``path`` for DB resync."""
    ext_low = ext.lower().lstrip(".")
    if ext_low == "wav":
        return _embedded_meta_to_snapshot(read_embedded_metadata(path))
    if ext_low == "mp3" and not _mp3_has_real_tags(path):
        emb_fields: list[tuple[str, str]] = []
    else:
        _d, _p, emb_fields = _read_non_wav_tags(path)
    return "{}", "{}", emb_fields


def _read_disk_canonical_baseline(path: Path, ext: str) -> dict[str, str]:
    """Read the true embedded canonical baseline directly from disk (never DB cache)."""
    _bext_json, _ixml_json, emb_fields = _read_disk_metadata_snapshot(path, ext)
    disk_rows = [(fname, fval, "embedded", 0) for fname, fval in emb_fields]
    canon = extract_canonical_from_raw(None, disk_rows, allow_record_fallback=False)
    return {k: canon[k][0] for k in EDITABLE_FIELD_KEYS}


def _write_json_atomic(target: Path, data: dict[str, Any]) -> None:
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    raw = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    try:
        _write_bytes_fsync_fast(tmp, raw)
        _replace_file_atomic(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _restore_payload_to_path(
    path: Path,
    ext: str,
    payload: dict[str, Any],
    *,
    mp3_has_id3v1: bool | None = None,
    expected_audio_hash: str | None = None,
    expected_stat: os.stat_result | None = None,
    ogg_mode: str | None = None,
    backup_rec: dict[str, Any] | None = None,
) -> None:
    if payload["format"] == "wav":
        old_bext = (
            base64.b64decode(payload["bext_b64"])
            if payload.get("bext_b64") is not None
            else None
        )
        old_info = (
            base64.b64decode(payload["info_b64"])
            if payload.get("info_b64") is not None
            else None
        )
        old_ixml = (
            base64.b64decode(payload["ixml_b64"])
            if payload.get("ixml_b64") is not None
            else None
        )
        raw_chunk_ops = payload.get("chunk_ops")
        chunk_ops = raw_chunk_ops if isinstance(raw_chunk_ops, dict) else None
        if chunk_ops is None and backup_rec is not None:
            cur_layout = _inspect_wav_managed_chunks(path)
            chunk_ops = _infer_legacy_wav_chunk_ops(
                backup_rec,
                cur_layout,
                old_bext=old_bext,
                old_info=old_info,
                old_ixml=old_ixml,
            )
        raw_sz_before = (
            backup_rec.get("file_size_before") if isinstance(backup_rec, dict) else None
        )
        expected_sz_before = (
            int(raw_sz_before)
            if isinstance(raw_sz_before, int) and not isinstance(raw_sz_before, bool)
            else None
        )
        _write_wav_chunks_atomic(
            path,
            new_bext=old_bext,
            new_info=old_info,
            new_ixml=old_ixml,
            drop_absent_managed=True,
            verify_embedded=False,
            chunk_ops=chunk_ops,
            expected_audio_hash=expected_audio_hash,
            expected_stat=expected_stat,
            expected_file_size_before=expected_sz_before,
        )
    else:
        _write_mutagen_atomic(
            path,
            ext,
            restore_backup=payload["tags"],
            mp3_has_id3v1=mp3_has_id3v1,
            expected_audio_hash=expected_audio_hash,
            expected_stat=expected_stat,
            ogg_mode=ogg_mode,
        )


# --------------------------------------------------------------------------- public API
def _stat_writable_file(path: Path) -> tuple[os.stat_result | None, str | None]:
    """Single-stat writability probe returning ``(stat_result, error_reason)``."""
    try:
        st = safe_stat(path)
    except OSError:
        return None, "missing"
    if not stat.S_ISREG(st.st_mode) or not (st.st_mode & stat.S_IWRITE):
        return None, "readonly"
    if os.name != "nt" and not os.access(path, os.W_OK | os.R_OK):
        return None, "readonly"
    return st, None


def _is_writable_file(path: Path) -> bool:
    st, _err = _stat_writable_file(path)
    return st is not None


def build_write_back_preview(
    store: LibraryStore,
    file_ids: list[int] | None = None,
) -> WriteBackPreview:
    """Compute a Dry-run diff preview directly against the online file's disk metadata."""
    target_ids = (
        list(dict.fromkeys(int(x) for x in file_ids))
        if file_ids is not None
        else store.dirty_file_ids()
    )
    if not target_ids:
        return WriteBackPreview(items=(), skipped=())

    recs = store.get_files_by_ids(target_ids)
    meta_rows_by_id = store.get_metadata_field_rows_batch(target_ids)
    items: list[FileWritePreview] = []
    skipped: list[SkippedWriteItem] = []

    for fid in target_ids:
        rec = recs.get(fid)
        if rec is None:
            continue
        raw_rows = meta_rows_by_id.get(fid, [])
        dirty_updates = {f: v for f, v, _src, d in raw_rows if d and f in FIELD_SPEC_MAP}
        if not dirty_updates:
            skipped.append(
                SkippedWriteItem(fid, rec.filename, str(rec.full_path), "无待写回修改")
            )
            continue

        ext_low = rec.ext.lower().lstrip(".")
        if ext_low not in SUPPORTED_WRITE_EXTS:
            skipped.append(
                SkippedWriteItem(
                    fid, rec.filename, str(rec.full_path), f"暂不支持写回格式 .{ext_low}"
                )
            )
            continue

        if not rec.is_available:
            skipped.append(
                SkippedWriteItem(fid, rec.filename, str(rec.full_path), "文件离线或不存在")
            )
            continue

        if ext_low == "wav":
            try:
                raw_wav, st_preview = _read_small_bytes_fast(rec.full_path, _COPY_BUF_BYTES)
            except OSError:
                skipped.append(
                    SkippedWriteItem(fid, rec.filename, str(rec.full_path), "文件离线或不存在")
                )
                continue
            if (
                not stat.S_ISREG(st_preview.st_mode)
                or not (st_preview.st_mode & stat.S_IWRITE)
                or (os.name != "nt" and not os.access(rec.full_path, os.W_OK | os.R_OK))
            ):
                skipped.append(
                    SkippedWriteItem(
                        fid, rec.filename, str(rec.full_path), "文件为只读或无写入权限"
                    )
                )
                continue
            try:
                if raw_wav is not None and _wav_fast_meta_enabled():
                    meta_obj = parse_embedded_stream(io.BytesIO(raw_wav), file_size=len(raw_wav))
                    _bj, _ij, emb_fields = _embedded_meta_to_snapshot(meta_obj)
                    disk_rows = [(fn, fv, "embedded", 0) for fn, fv in emb_fields]
                    canon = extract_canonical_from_raw(
                        None, disk_rows, allow_record_fallback=False
                    )
                    before_canonical = {k: canon[k][0] for k in EDITABLE_FIELD_KEYS}
                else:
                    before_canonical = _read_disk_canonical_baseline(rec.full_path, ext_low)
            except Exception as exc:
                skipped.append(
                    SkippedWriteItem(
                        fid, rec.filename, str(rec.full_path), f"读取磁盘基线失败：{exc}"
                    )
                )
                continue
            try:
                if raw_wav is not None and _wav_fast_hash_enabled():
                    audio_sha = _hash_wav_data_from_bytes(raw_wav, rec.full_path.name)
                else:
                    audio_sha = compute_audio_hash(rec.full_path, ext_low)
            except Exception as exc:
                skipped.append(
                    SkippedWriteItem(
                        fid, rec.filename, str(rec.full_path), f"音频校验准备失败：{exc}"
                    )
                )
                continue
        else:
            st_preview, write_err = _stat_writable_file(rec.full_path)
            if write_err == "missing" or st_preview is None:
                reason = "文件离线或不存在" if write_err == "missing" else "文件为只读或无写入权限"
                skipped.append(
                    SkippedWriteItem(fid, rec.filename, str(rec.full_path), reason)
                )
                continue

            try:
                before_canonical = _read_disk_canonical_baseline(rec.full_path, ext_low)
            except Exception as exc:
                skipped.append(
                    SkippedWriteItem(
                        fid, rec.filename, str(rec.full_path), f"读取磁盘基线失败：{exc}"
                    )
                )
                continue

            try:
                audio_sha = compute_audio_hash(rec.full_path, ext_low)
            except Exception as exc:
                skipped.append(
                    SkippedWriteItem(
                        fid, rec.filename, str(rec.full_path), f"音频校验准备失败：{exc}"
                    )
                )
                continue

        target_values = dict(before_canonical)
        target_values.update(dirty_updates)

        diffs: list[FieldDiff] = []
        for field_key, after_val in dirty_updates.items():
            spec = FIELD_SPEC_MAP[field_key]
            before_val = before_canonical.get(field_key, "")
            if before_val != after_val or after_val:
                diffs.append(
                    FieldDiff(
                        field=field_key,
                        label=spec.label_zh,
                        before=before_val,
                        after=after_val,
                    )
                )

        items.append(
            FileWritePreview(
                file_id=fid,
                path=rec.full_path,
                filename=rec.filename,
                ext=ext_low,
                diffs=tuple(diffs),
                target_values=target_values,
                audio_sha256=audio_sha,
                dirty_updates=dict(dirty_updates),
                file_size_before=int(st_preview.st_size),
                file_mtime_ns_before=int(st_preview.st_mtime_ns),
                before_canonical=before_canonical,
            )
        )

    return WriteBackPreview(items=tuple(items), skipped=tuple(skipped))


class _ManifestFlushError(RuntimeError):
    """Wrap an underlying manifest flush failure so the batch aborts immediately."""

    def __init__(self, original: Exception) -> None:
        super().__init__(str(original))
        self.original = original


def _verify_audio_hash_match(
    path: Path,
    ext: str,
    expected_sha: str,
    *,
    ogg_hash_ver: Any = None,
    mp3_had_v1: bool | None = None,
) -> tuple[bool, str | None, str]:
    """Verify current audio stream matches ``expected_sha``.

    Returns ``(matched, resolved_ogg_mode, pre_v2_sha_or_cur_sha)`` where
    ``resolved_ogg_mode`` is ``"v2"``, ``"v1"``, or ``None`` (non-Ogg).
    """
    ext_low = ext.lower().lstrip(".")
    if ext_low not in ("ogg", "oga", "opus"):
        cur_sha = compute_audio_hash(path, ext_low, mp3_has_id3v1=mp3_had_v1)
        return cur_sha == expected_sha, None, cur_sha

    ver_int = None if ogg_hash_ver is None else int(ogg_hash_ver)
    if ver_int == 2:
        cur_v2 = compute_audio_hash(path, ext_low)
        return cur_v2 == expected_sha, "v2", cur_v2
    if ver_int == 1:
        cur_v1 = _hash_ogg_audio_packets_v1(path)
        if cur_v1 != expected_sha:
            return False, "v1", cur_v1
        return True, "v1", compute_audio_hash(path, ext_low)
    if ver_int is None:
        cur_v2 = compute_audio_hash(path, ext_low)
        if cur_v2 == expected_sha:
            return True, "v2", cur_v2
        cur_v1 = _hash_ogg_audio_packets_v1(path)
        if cur_v1 == expected_sha:
            return True, "v1", cur_v2
        return False, None, cur_v2
    raise ValueError(f"不支持的 Ogg 音频哈希版本：{ogg_hash_ver}")


def _is_mutagen_already_restored(
    path: Path, ext: str, backup_tags: dict[str, Any]
) -> bool:
    """Return True iff live non-WAV tags already match ``backup_tags``."""
    try:
        current = _serialize_mutagen_backup(path, ext)
    except Exception:
        return False
    kind = backup_tags.get("kind")
    if kind == "mp3_raw" and current.get("kind") == "mp3_raw":
        return (
            bool(current.get("had_v2")) == bool(backup_tags.get("had_v2"))
            and current.get("v2_b64") == backup_tags.get("v2_b64")
            and bool(current.get("had_v1")) == bool(backup_tags.get("had_v1"))
            and current.get("v1_b64") == backup_tags.get("v1_b64")
        )
    if kind == "vorbis" and current.get("kind") == "vorbis":
        if not backup_tags.get("had_tags", False):
            return not current.get("had_tags", False)
        return current.get("items") == backup_tags.get("items")
    if kind == "id3" and current.get("kind") == "id3":
        if not backup_tags.get("had_tags", False):
            return not current.get("had_tags", False)
        return current.get("frames") == backup_tags.get("frames")
    return False


def _is_file_already_in_restored_state(
    path: Path,
    ext: str,
    payload: dict[str, Any],
    expected_sha: str,
    *,
    ogg_hash_ver: Any = None,
    mp3_had_v1: bool | None = None,
    backup_rec: dict[str, Any] | None = None,
) -> tuple[bool, str | None, tuple[bytes, os.stat_result] | None]:
    """Check if ``path`` already matches the pre-write restored layout & intact audio hash.

    Returns ``(already_restored, post_sha, optional_wav_bytes_and_stat)``.
    """
    ext_low = ext.lower().lstrip(".")
    if payload.get("format") == "wav":
        try:
            cur_layout, cur_hash, cur_st, cur_raw, _chunks = (
                _inspect_wav_managed_chunks_impl(path, with_hash=True)
            )
            if not _wav_fast_hash_enabled():
                cur_hash = hash_wav_data_chunk(path)
        except Exception:
            return False, None, None
        if cur_hash != expected_sha:
            return False, None, None
        old_bext = (
            base64.b64decode(payload["bext_b64"])
            if payload.get("bext_b64") is not None
            else None
        )
        old_info = (
            base64.b64decode(payload["info_b64"])
            if payload.get("info_b64") is not None
            else None
        )
        old_ixml = (
            base64.b64decode(payload["ixml_b64"])
            if payload.get("ixml_b64") is not None
            else None
        )
        raw_chunk_ops = payload.get("chunk_ops")
        chunk_ops = raw_chunk_ops if isinstance(raw_chunk_ops, dict) else None
        raw_sz_before = (
            backup_rec.get("file_size_before") if isinstance(backup_rec, dict) else None
        )
        expected_sz_before = (
            int(raw_sz_before)
            if isinstance(raw_sz_before, int) and not isinstance(raw_sz_before, bool)
            else None
        )
        if not _is_wav_already_restored(
            cur_layout,
            old_bext=old_bext,
            old_info=old_info,
            old_ixml=old_ixml,
            chunk_ops=chunk_ops,
            cur_file_size=int(cur_st.st_size),
            expected_file_size_before=expected_sz_before,
        ):
            return False, None, None
        wav_box = (cur_raw, cur_st) if cur_raw is not None else None
        return True, cur_hash, wav_box

    tags_backup = payload.get("tags")
    if not isinstance(tags_backup, dict):
        return False, None, None
    try:
        matched, ogg_mode, pre_v2_sha = _verify_audio_hash_match(
            path,
            ext_low,
            expected_sha,
            ogg_hash_ver=ogg_hash_ver,
            mp3_had_v1=mp3_had_v1,
        )
    except Exception:
        return False, None, None
    if not matched:
        return False, None, None
    if not _is_mutagen_already_restored(path, ext_low, tags_backup):
        return False, None, None
    post_sha = expected_sha if ogg_mode == "v1" else pre_v2_sha
    return True, post_sha, None


def _verify_and_restore_audio(
    path: Path,
    ext: str,
    payload: dict[str, Any],
    expected_sha: str,
    *,
    ogg_hash_ver: Any = None,
    mp3_had_v1: bool | None = None,
    orig_stat: os.stat_result | None = None,
    post_wav_out: list[tuple[bytes, os.stat_result]] | None = None,
    backup_rec: dict[str, Any] | None = None,
) -> str:
    """Verify pre-restore audio hash, restore payload, and verify post-restore audio integrity."""
    ext_low = ext.lower().lstrip(".")
    fast_wav_hash = ext_low == "wav" and _wav_fast_hash_enabled()
    if fast_wav_hash:
        raw_mem, st_read = _read_small_bytes_fast(path, _COPY_BUF_BYTES)
        orig_stat = st_read
        if raw_mem is not None:
            cur_sha = _hash_wav_data_from_bytes(raw_mem, path.name)
            matched = cur_sha == expected_sha
            ogg_mode = None
            pre_v2_sha = cur_sha
        else:
            matched, ogg_mode, pre_v2_sha = _verify_audio_hash_match(
                path,
                ext_low,
                expected_sha,
                ogg_hash_ver=ogg_hash_ver,
                mp3_had_v1=mp3_had_v1,
            )
    else:
        if orig_stat is None:
            orig_stat = safe_stat(path)
        matched, ogg_mode, pre_v2_sha = _verify_audio_hash_match(
            path,
            ext_low,
            expected_sha,
            ogg_hash_ver=ogg_hash_ver,
            mp3_had_v1=mp3_had_v1,
        )
    if not matched:
        raise AudioIntegrityError(
            "文件音频内容已与备份记录不一致，为防覆盖外部修改已拒绝撤销"
        )
    _restore_payload_to_path(
        path,
        ext_low,
        payload,
        mp3_has_id3v1=mp3_had_v1,
        expected_audio_hash=pre_v2_sha,
        expected_stat=orig_stat,
        ogg_mode=ogg_mode,
        backup_rec=backup_rec,
    )
    if ogg_mode == "v1":
        post_v2 = compute_audio_hash(path, ext_low)
        post_v1 = _hash_ogg_audio_packets_v1(path)
        if post_v2 != pre_v2_sha or post_v1 != expected_sha:
            raise AudioIntegrityError("撤销后音频哈希校验失败")
        return post_v1
    if fast_wav_hash:
        post_raw, post_st = _read_small_bytes_fast(path, _COPY_BUF_BYTES)
        if post_raw is not None:
            post_sha = _hash_wav_data_from_bytes(post_raw, path.name)
            if post_sha != expected_sha:
                raise AudioIntegrityError("撤销后音频哈希校验失败")
            if post_wav_out is not None:
                post_wav_out.append((post_raw, post_st))
            return post_sha
    post_sha = compute_audio_hash(path, ext_low, mp3_has_id3v1=mp3_had_v1)
    if post_sha != expected_sha:
        raise AudioIntegrityError("撤销后音频哈希校验失败")
    return post_sha


def _backup_record_confirmed_untouched(
    backup_rec: dict[str, Any], path: Path, ext: str
) -> bool:
    """Return True only when ``path`` provably has not been modified since ``backup_rec``."""
    if not _planned_item_confirmed_untouched(backup_rec, path):
        return False
    before_raw = backup_rec.get("before_canonical")
    if not isinstance(before_raw, dict):
        return False
    try:
        disk_canon = _read_disk_canonical_baseline(path, ext)
    except Exception:
        return False
    expected_non_empty = {
        str(k): str(v) for k, v in before_raw.items() if str(k) in FIELD_SPEC_MAP and str(v)
    }
    actual_non_empty = {k: v for k, v in disk_canon.items() if v}
    return actual_non_empty == expected_non_empty


def _backup_record_matches_expected_written_state(
    backup_rec: dict[str, Any], path: Path, ext: str
) -> bool:
    """Return True iff ``path`` matches the expected post-write state of ``backup_rec``."""
    after_raw = backup_rec.get("after_canonical")
    if not isinstance(after_raw, dict):
        return False
    ext_low = ext.lower().lstrip(".")
    after_canon = {str(k): str(v) for k, v in after_raw.items() if str(k) in FIELD_SPEC_MAP}
    dirty_raw = backup_rec.get("dirty_updates")
    mod_fields: set[str] | None = (
        {str(k) for k in dirty_raw.keys() if str(k) in FIELD_SPEC_MAP}
        if isinstance(dirty_raw, dict)
        else None
    )

    payload = backup_rec.get("payload")
    if ext_low == "wav" and isinstance(payload, dict) and payload.get("format") == "wav":
        raw_chunk_ops = payload.get("chunk_ops")
        chunk_ops = raw_chunk_ops if isinstance(raw_chunk_ops, dict) else None
        has_post_counts = chunk_ops is not None and all(
            isinstance((chunk_ops.get(k) or {}).get("post_count"), int)
            for k in ("bext", "info", "ixml")
        )
        try:
            cur_layout = _inspect_wav_managed_chunks(path)
            old_bext = (
                base64.b64decode(payload["bext_b64"])
                if payload.get("bext_b64") is not None
                else None
            )
            old_info = (
                base64.b64decode(payload["info_b64"])
                if payload.get("info_b64") is not None
                else None
            )
            old_ixml = (
                base64.b64decode(payload["ixml_b64"])
                if payload.get("ixml_b64") is not None
                else None
            )
            exp_bext = _build_bext_body(old_bext, after_canon, modified_fields=mod_fields)
            exp_info = _build_list_info_body(old_info, after_canon, modified_fields=mod_fields)
            exp_ixml = _build_ixml_body(old_ixml, after_canon, modified_fields=mod_fields)
            specs = (
                ("bext", cur_layout.bext_body, exp_bext, old_bext),
                ("info", cur_layout.info_body, exp_info, old_info),
                ("ixml", cur_layout.ixml_body, exp_ixml, old_ixml),
            )
            all_match = True
            for kind, cur_b, exp_b, old_b in specs:
                op = (chunk_ops.get(kind) or {}) if chunk_ops is not None else {}
                post_count = op.get("post_count")
                if isinstance(post_count, int):
                    if cur_layout.counts.get(kind, 0) != post_count:
                        all_match = False
                        break
                if exp_b is None:
                    if isinstance(post_count, int):
                        if post_count == 0:
                            if cur_b is not None:
                                all_match = False
                                break
                        else:
                            if cur_b is None:
                                all_match = False
                                break
                            next_sha = op.get("next_sibling_sha256")
                            if isinstance(next_sha, str) and next_sha:
                                if hashlib.sha256(cur_b).hexdigest() != next_sha:
                                    all_match = False
                                    break
                            elif cur_b == old_b:
                                all_match = False
                                break
                    elif old_b is None:
                        if cur_b is not None:
                            all_match = False
                            break
                    elif cur_b is not None:
                        all_match = False
                        break
                elif cur_b != exp_b:
                    all_match = False
                    break
            if has_post_counts:
                return all_match
            if all_match:
                return True
        except Exception:
            if has_post_counts:
                return False

    try:
        disk_canon = _read_disk_canonical_baseline(path, ext_low)
    except Exception:
        return False
    norm_fn = _sanitize_xml_text if ext_low == "wav" else (lambda s: str(s or "").strip())
    expected_non_empty = {
        k: norm_fn(v) for k, v in after_canon.items() if norm_fn(v)
    }
    actual_non_empty = {
        k: norm_fn(v) for k, v in disk_canon.items() if k in FIELD_SPEC_MAP and norm_fn(v)
    }
    return actual_non_empty == expected_non_empty


def execute_write_back(
    store: LibraryStore,
    file_ids: list[int] | None = None,
    *,
    backup_root: Path | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> WriteBatchResult:
    """Back up existing metadata, write atomically with pre/post audio SHA-256 checks, and log."""
    preview = build_write_back_preview(store, file_ids)
    b_root = backup_root or (store.db_path.parent / "metadata-backups")
    batch_id = time.strftime("batch_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    batch_dir = b_root / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)

    if not preview.items:
        return WriteBatchResult(
            batch_id=batch_id,
            status="empty",
            backup_dir=str(batch_dir),
            succeeded=(),
            failed=(),
            skipped=preview.skipped,
        )

    with _active_write_batch(batch_id, batch_dir):
        store.create_write_batch(
            batch_id,
            file_count=len(preview.items),
            backup_dir=str(batch_dir),
            status="pending",
        )

        manifest_path = batch_dir / "manifest.json"
        plan_path = batch_dir / _PLAN_FILENAME
        progress_path = batch_dir / _PROGRESS_FILENAME
        created_at = time.time()
        manifest_entries: list[dict[str, Any]] = []
        planned_entries: list[dict[str, Any]] = []
        planned_by_id: dict[int, dict[str, Any]] = {}
        for item in preview.items:
            sz0 = item.file_size_before
            mt0 = item.file_mtime_ns_before
            if sz0 is None or mt0 is None:
                try:
                    st0 = safe_stat(item.path)
                    sz0 = int(st0.st_size)
                    mt0 = int(st0.st_mtime_ns)
                except OSError:
                    sz0 = None
                    mt0 = None
            p_entry: dict[str, Any] = {
                "file_id": item.file_id,
                "filename": item.filename,
                "path": str(item.path),
                "ext": item.ext,
                "backup_file": f"{item.file_id}.json",
                "audio_sha256": item.audio_sha256,
                "file_size_before": sz0,
                "file_mtime_ns_before": mt0,
                "state": "planned",
            }
            if item.ext in ("ogg", "oga", "opus"):
                p_entry["ogg_hash_version"] = _OGG_AUDIO_HASH_VERSION
            planned_entries.append(p_entry)
            planned_by_id[item.file_id] = p_entry
        manifest_dirty = False
        manifest_completed = False
        untouched_file_ids: list[int] = []
        untouched_set: set[int] = set()
        total = len(preview.items)
        use_progress_journal = total > _LARGE_BATCH_JOURNAL_THRESHOLD

        # WAL plan: persist full batch intent ONCE BEFORE touching the first audio file.
        try:
            _write_json_atomic(
                plan_path,
                {
                    "batch_id": batch_id,
                    "created_at": created_at,
                    "planned": planned_entries,
                },
            )
        except Exception:
            try:
                store.update_write_batch_status(batch_id, "failed", file_count=0)
            except Exception:
                pass
            raise

        def _flush_manifest(*, completed: bool = False) -> None:
            nonlocal manifest_dirty, manifest_completed
            payload_m: dict[str, Any] = {
                "batch_id": batch_id,
                "created_at": created_at,
                "entries": manifest_entries,
            }
            if untouched_file_ids:
                payload_m["untouched_file_ids"] = list(untouched_file_ids)
            if completed:
                payload_m["completed"] = True
            try:
                _write_json_atomic(manifest_path, payload_m)
            except Exception as flush_exc:
                raise _ManifestFlushError(flush_exc) from flush_exc
            manifest_dirty = False
            manifest_completed = completed

        def _record_progress(record: dict[str, Any]) -> None:
            nonlocal manifest_dirty
            try:
                _append_progress_record(progress_path, record)
            except Exception as flush_exc:
                raise _ManifestFlushError(flush_exc) from flush_exc
            manifest_dirty = True

        def _mark_untouched(fid: int, op_name: str, *, log_journal: bool = True) -> None:
            nonlocal manifest_dirty
            p_item = planned_by_id.get(fid)
            if p_item is not None:
                p_item["state"] = "aborted_untouched"
            added_new = fid not in untouched_set
            if added_new:
                untouched_set.add(fid)
                untouched_file_ids.append(fid)
                manifest_dirty = True
            if not log_journal or not added_new:
                return
            if use_progress_journal:
                _record_progress(
                    {
                        "batch_id": batch_id,
                        "op": op_name,
                        "file_id": fid,
                        "touched_disk": False,
                    }
                )
            else:
                _flush_manifest(completed=False)

        succeeded: list[WriteFileOutcome] = []
        failed: list[WriteFileOutcome] = []
        skipped_list: list[SkippedWriteItem] = list(preview.skipped)

        try:
            for idx, item in enumerate(preview.items, start=1):
                if on_progress is not None:
                    on_progress(idx, total, item.filename)

                plan_item = planned_by_id[item.file_id]
                # Re-validate live DB record & dirty fields AFTER on_progress and BEFORE disk I/O.
                rec = store.get_file(item.file_id)
                if rec is None:
                    _mark_untouched(item.file_id, "failed")
                    failed.append(
                        WriteFileOutcome(
                            item.file_id,
                            item.filename,
                            str(item.path),
                            False,
                            "库记录已不存在",
                        )
                    )
                    continue
                target_path = rec.full_path
                target_filename = rec.filename
                if not rec.is_available:
                    _mark_untouched(item.file_id, "failed")
                    failed.append(
                        WriteFileOutcome(
                            item.file_id,
                            target_filename,
                            str(target_path),
                            False,
                            "文件离线或不存在",
                        )
                    )
                    continue

                raw_rows = store.get_metadata_field_rows(item.file_id)
                dirty_updates = {
                    f: v for f, v, _src, d in raw_rows if d and f in FIELD_SPEC_MAP
                }
                if not dirty_updates:
                    _mark_untouched(item.file_id, "skipped")
                    skipped_list.append(
                        SkippedWriteItem(
                            item.file_id,
                            target_filename,
                            str(target_path),
                            "待写回修改已取消或已同步",
                        )
                    )
                    continue
                modified_fields = set(dirty_updates.keys())
                same_path = target_path == item.path
                if not same_path:
                    plan_item["path"] = str(target_path)
                    plan_item["filename"] = target_filename

                pre_hash = item.audio_sha256
                replaced_on_disk = False
                backup_written = False
                backup_file = batch_dir / f"{item.file_id}.json"
                manifest_entry: dict[str, Any] | None = None
                backup_payload: dict[str, Any] | None = None
                mp3_had_v1: bool | None = None
                verify_meta_box: list[Any] = []

                try:
                    # Re-read fresh audio hash & layout; reuse preview baseline only if unchanged.
                    new_bext: bytes | None = None
                    new_info: bytes | None = None
                    new_ixml: bytes | None = None
                    st_pre: os.stat_result | None = None
                    if item.ext == "wav":
                        wav_layout, wav_hash, st_pre, _wav_raw, _wav_chunks = (
                            _inspect_wav_managed_chunks_impl(target_path, with_hash=True)
                        )
                        assert wav_hash is not None
                        pre_hash = wav_hash
                        pre_size = int(st_pre.st_size)
                        pre_mtime_ns = int(st_pre.st_mtime_ns)
                        plan_item["file_size_before"] = pre_size
                        plan_item["file_mtime_ns_before"] = pre_mtime_ns
                        if (
                            same_path
                            and item.before_canonical is not None
                            and pre_size == item.file_size_before
                            and pre_mtime_ns == item.file_mtime_ns_before
                            and pre_hash == item.audio_sha256
                        ):
                            before_canonical = dict(item.before_canonical)
                        else:
                            before_canonical = _read_disk_canonical_baseline(
                                target_path, item.ext
                            )
                        target_values = dict(before_canonical)
                        target_values.update(dirty_updates)
                        new_bext = _build_bext_body(
                            wav_layout.bext_body,
                            target_values,
                            modified_fields=modified_fields,
                        )
                        new_info = _build_list_info_body(
                            wav_layout.info_body,
                            target_values,
                            modified_fields=modified_fields,
                        )
                        new_ixml = _build_ixml_body(
                            wav_layout.ixml_body,
                            target_values,
                            modified_fields=modified_fields,
                        )
                        chunk_ops = _compute_wav_chunk_ops(
                            wav_layout,
                            new_bext=new_bext,
                            new_info=new_info,
                            new_ixml=new_ixml,
                        )
                        backup_payload = {
                            "format": "wav",
                            "bext_b64": (
                                None
                                if wav_layout.bext_body is None
                                else base64.b64encode(wav_layout.bext_body).decode("ascii")
                            ),
                            "info_b64": (
                                None
                                if wav_layout.info_body is None
                                else base64.b64encode(wav_layout.info_body).decode("ascii")
                            ),
                            "ixml_b64": (
                                None
                                if wav_layout.ixml_body is None
                                else base64.b64encode(wav_layout.ixml_body).decode("ascii")
                            ),
                            "chunk_ops": chunk_ops,
                        }
                    else:
                        st_pre = safe_stat(target_path)
                        pre_size = int(st_pre.st_size)
                        pre_mtime_ns = int(st_pre.st_mtime_ns)
                        plan_item["file_size_before"] = pre_size
                        plan_item["file_mtime_ns_before"] = pre_mtime_ns
                        tag_backup = _serialize_mutagen_backup(target_path, item.ext)
                        if item.ext == "mp3":
                            mp3_had_v1 = bool(tag_backup.get("had_v1", False))
                        pre_hash = compute_audio_hash(
                            target_path, item.ext, mp3_has_id3v1=mp3_had_v1
                        )
                        if (
                            same_path
                            and item.before_canonical is not None
                            and pre_size == item.file_size_before
                            and pre_mtime_ns == item.file_mtime_ns_before
                            and pre_hash == item.audio_sha256
                        ):
                            before_canonical = dict(item.before_canonical)
                        else:
                            before_canonical = _read_disk_canonical_baseline(
                                target_path, item.ext
                            )
                        target_values = dict(before_canonical)
                        target_values.update(dirty_updates)
                        backup_payload = {
                            "format": "mutagen",
                            "tags": tag_backup,
                        }

                    backup_record: dict[str, Any] = {
                        "file_id": item.file_id,
                        "filename": target_filename,
                        "path": str(target_path),
                        "ext": item.ext,
                        "audio_sha256": pre_hash,
                        "file_size_before": pre_size,
                        "file_mtime_ns_before": pre_mtime_ns,
                        "before_canonical": {k: v for k, v in before_canonical.items() if v},
                        "after_canonical": dict(target_values),
                        "dirty_updates": dict(dirty_updates),
                        "payload": backup_payload,
                    }
                    if item.ext in ("ogg", "oga", "opus"):
                        backup_record["ogg_hash_version"] = _OGG_AUDIO_HASH_VERSION
                    _write_json_atomic(backup_file, backup_record)
                    backup_written = True

                    if item.ext == "wav":
                        # Never pass cached pre-backup bytes: re-read & verify live disk file.
                        _write_wav_chunks_atomic(
                            target_path,
                            new_bext=new_bext,
                            new_info=new_info,
                            new_ixml=new_ixml,
                            drop_absent_managed=True,
                            verify_embedded=True,
                            expected_audio_hash=pre_hash,
                            expected_stat=st_pre,
                            verify_meta_out=verify_meta_box,
                        )
                    else:
                        _write_mutagen_atomic(
                            target_path,
                            item.ext,
                            canonical=target_values,
                            modified_fields=modified_fields,
                            mp3_has_id3v1=mp3_had_v1,
                            expected_audio_hash=pre_hash,
                            expected_stat=st_pre,
                        )

                    replaced_on_disk = True
                    manifest_entry = {
                        "file_id": item.file_id,
                        "filename": target_filename,
                        "path": str(target_path),
                        "backup_file": backup_file.name,
                        "reverted": False,
                    }
                    if item.ext in ("ogg", "oga", "opus"):
                        manifest_entry["ogg_hash_version"] = _OGG_AUDIO_HASH_VERSION
                    manifest_entries.append(manifest_entry)
                    plan_item["state"] = "written"
                    if use_progress_journal:
                        _record_progress(
                            {
                                "batch_id": batch_id,
                                "op": "written",
                                "entry": manifest_entry,
                            }
                        )
                    else:
                        manifest_dirty = True
                        _flush_manifest(completed=(idx == total))

                    post_st: os.stat_result | None = None
                    if item.ext == "wav" and _wav_fast_hash_enabled():
                        post_raw, post_st = _read_small_bytes_fast(
                            target_path, _COPY_BUF_BYTES
                        )
                        if post_raw is not None:
                            post_hash = _hash_wav_data_from_bytes(post_raw, target_path.name)
                        else:
                            post_hash = hash_wav_data_chunk(target_path)
                    else:
                        post_hash = compute_audio_hash(
                            target_path, item.ext, mp3_has_id3v1=mp3_had_v1
                        )
                    if post_hash != pre_hash:
                        # Auto-rollback immediately when post-replace verification diverges.
                        rolled_back = False
                        try:
                            assert backup_payload is not None
                            _restore_payload_to_path(
                                target_path,
                                item.ext,
                                backup_payload,
                                mp3_has_id3v1=mp3_had_v1,
                            )
                            rolled_back = True
                        except Exception:
                            rolled_back = False
                        if rolled_back and manifest_entry in manifest_entries:
                            manifest_entries.remove(manifest_entry)
                            _mark_untouched(item.file_id, "rolled_back", log_journal=False)
                            try:
                                backup_file.unlink(missing_ok=True)
                            except OSError:
                                pass
                            if use_progress_journal:
                                _record_progress(
                                    {
                                        "batch_id": batch_id,
                                        "op": "rolled_back",
                                        "file_id": item.file_id,
                                    }
                                )
                            else:
                                manifest_dirty = True
                                _flush_manifest(completed=False)
                        raise AudioIntegrityError(
                            f"写回后音频校验不一致（{pre_hash[:12]} != {post_hash[:12]}）"
                            + ("，已从备份自动回滚" if rolled_back else "，自动回滚失败")
                        )

                    st = post_st if post_st is not None else safe_stat(target_path)
                    if verify_meta_box:
                        bext_json, ixml_json, emb_fields = _embedded_meta_to_snapshot(
                            verify_meta_box[0]
                        )
                    else:
                        bext_json, ixml_json, emb_fields = _read_disk_metadata_snapshot(
                            target_path, item.ext
                        )
                    write_conflicts: list[str] = []
                    store.sync_file_after_metadata_write(
                        item.file_id,
                        size_bytes=int(st.st_size),
                        mtime_ns=int(st.st_mtime_ns),
                        bext_json=bext_json,
                        ixml_json=ixml_json,
                        embedded_fields=emb_fields,
                        canonical_values={},
                        fallback_package="",
                        keep_dirty=False,
                        clear_dirty_values=dirty_updates,
                        conflicts_out=write_conflicts,
                    )
                    if write_conflicts:
                        conflict_desc = "、".join(
                            f"{FIELD_SPEC_MAP[f].label_zh}({f})"
                            if f in FIELD_SPEC_MAP
                            else f
                            for f in write_conflicts
                        )
                        ok_msg = (
                            "写回完成且音频哈希校验通过"
                            f"（检测到并发编辑，已保留最新待写回字段：{conflict_desc}）"
                        )
                    else:
                        ok_msg = "写回完成且音频哈希校验通过"
                    succeeded.append(
                        WriteFileOutcome(
                            file_id=item.file_id,
                            filename=target_filename,
                            path=str(target_path),
                            success=True,
                            message=ok_msg,
                            audio_sha256_before=pre_hash,
                            audio_sha256_after=post_hash,
                        )
                    )
                except _ManifestFlushError:
                    # Manifest/journal cannot be persisted (e.g. ENOSPC): abort remaining at once.
                    raise
                except Exception as exc:
                    if not replaced_on_disk:
                        if backup_written:
                            try:
                                backup_file.unlink(missing_ok=True)
                            except OSError:
                                pass
                        _mark_untouched(item.file_id, "failed")
                    elif manifest_entry is not None and manifest_dirty and not use_progress_journal:
                        _flush_manifest(completed=False)
                    failed.append(
                        WriteFileOutcome(
                            file_id=item.file_id,
                            filename=target_filename,
                            path=str(target_path),
                            success=False,
                            message=str(exc),
                            audio_sha256_before=pre_hash,
                        )
                    )

            for p_entry in planned_entries:
                if p_entry.get("state") == "planned":
                    _mark_untouched(int(p_entry["file_id"]), "skipped", log_journal=False)
            if use_progress_journal or manifest_dirty or not manifest_completed:
                _flush_manifest(completed=True)
                if use_progress_journal:
                    try:
                        progress_path.unlink(missing_ok=True)
                    except OSError:
                        pass
        except _ManifestFlushError as exc:
            raise exc.original from exc

        final_status = "committed" if (succeeded or manifest_entries) else "failed"
        store.update_write_batch_status(batch_id, final_status, file_count=len(succeeded))
        return WriteBatchResult(
            batch_id=batch_id,
            status=final_status,
            backup_dir=str(batch_dir),
            succeeded=tuple(succeeded),
            failed=tuple(failed),
            skipped=tuple(skipped_list),
        )


def undo_write_batch(
    store: LibraryStore,
    batch_id: str,
    *,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> UndoBatchResult:
    """Restore pre-write file metadata from backup with pre/post audio SHA-256 verification."""
    batch = store.get_write_batch(batch_id)
    if batch is None:
        raise ValueError(f"未找到写回批次：{batch_id}")
    if batch.status == "reverted":
        raise ValueError("该批次已撤销")

    backup_dir_raw = str(batch.backup_dir or "").strip()
    if is_write_batch_active(batch_id, backup_dir_raw):
        raise ValueError("该批次正在写回或撤销中，仅支持撤销已完成的批次")
    if not backup_dir_raw:
        raise ValueError(
            f"批次 {batch_id} 缺少有效的备份目录，仅支持撤销包含完整备份的批次"
        )

    batch_dir = Path(backup_dir_raw)
    if batch.status == "pending":
        if not _inspect_pending_manifest_recoverable(batch_id, batch_dir):
            raise ValueError(
                f"批次状态为 {batch.status!r}，"
                "仅支持撤销已写入、部分撤销或有完整备份清单的中断批次"
            )
    elif batch.status not in ("committed", "partial_reverted"):
        raise ValueError(
            f"批次状态为 {batch.status!r}，仅支持撤销已写入或部分撤销的批次"
        )

    manifest_path = batch_dir / "manifest.json"
    progress_path = batch_dir / _PROGRESS_FILENAME
    with _active_write_batch(batch_id, batch_dir):
        (
            manifest,
            planned_list,
            has_meta,
            manifest_exists,
            has_progress_log,
            has_write_progress,
        ) = _load_batch_plan_and_manifest(batch_id, batch_dir)
        if not has_meta or manifest is None:
            raise FileNotFoundError(f"备份清单不存在：{manifest_path}")
        entries = list(manifest.get("entries", []))
        planned_by_fid: dict[int, dict[str, Any]] = {}
        for pitem in planned_list:
            try:
                planned_by_fid[int(pitem["file_id"])] = pitem
            except (KeyError, TypeError, ValueError):
                continue

        # Only reconcile plan.json and orphan backups when there is concrete interruption evidence.
        # Normally committed batches treat manifest.json["entries"] as the sole authority.
        has_unresolved_plan = any(
            str(p.get("state") or "") == "planned" for p in planned_list
        )
        is_interrupted = (
            batch.status == "pending"
            or not manifest_exists
            or bool(manifest.get("interrupted"))
            or (has_write_progress and not bool(manifest.get("completed")))
            or (
                batch.status == "partial_reverted"
                and bool(planned_list)
                and not bool(manifest.get("completed"))
                and has_unresolved_plan
            )
        )

        restored: list[WriteFileOutcome] = []
        failed: list[WriteFileOutcome] = []
        previously_reverted = any(bool(e.get("reverted")) for e in entries)

        recorded_fids: set[int] = set()
        recorded_backup_files: set[str] = set()
        for entry in entries:
            if "file_id" in entry:
                try:
                    recorded_fids.add(int(entry["file_id"]))
                except (TypeError, ValueError):
                    pass
            bname = str(entry.get("backup_file") or "").strip()
            if bname and Path(bname).name == bname:
                recorded_backup_files.add(bname)

        # Collect work items: (entry_dict_or_none, fid, path_str, filename, backup_name, is_unrec)
        work_items: list[tuple[dict[str, Any] | None, int, str, str, str, bool]] = []
        for entry in entries:
            if entry.get("reverted"):
                continue
            work_items.append(
                (
                    entry,
                    int(entry["file_id"]),
                    str(entry.get("path") or ""),
                    str(entry.get("filename") or ""),
                    str(entry.get("backup_file") or ""),
                    False,
                )
            )

        aborted_untouched_fids: set[int] = set()
        for pitem in planned_list:
            if str(pitem.get("state") or "") == "aborted_untouched":
                try:
                    ufid = int(pitem["file_id"])
                    if ufid not in recorded_fids:
                        aborted_untouched_fids.add(ufid)
                except (KeyError, TypeError, ValueError):
                    pass
        for raw_u in manifest.get("untouched_file_ids") or ():
            try:
                ufid = int(raw_u)
                if ufid not in recorded_fids:
                    aborted_untouched_fids.add(ufid)
            except (TypeError, ValueError):
                pass

        covered_unrec_fids: set[int] = set()
        if is_interrupted:
            # Reconcile unrecorded backup files present in batch_dir (e.g. manifest flush ENOSPC).
            dir_jsons: list[Path] = []
            try:
                with os.scandir(batch_dir) as it:
                    for d_entry in it:
                        name = d_entry.name
                        if not name.lower().endswith(".json"):
                            continue
                        if (
                            name in ("manifest.json", _PLAN_FILENAME, _PROGRESS_FILENAME)
                            or name.startswith(".")
                        ):
                            continue
                        if name in recorded_backup_files:
                            continue
                        stem = name[:-5]
                        if stem.isdigit() and int(stem) in aborted_untouched_fids:
                            continue
                        try:
                            if d_entry.is_file(follow_symlinks=False):
                                dir_jsons.append(Path(d_entry.path))
                        except OSError:
                            continue
                dir_jsons.sort(key=lambda p: p.name)
            except OSError:
                dir_jsons = []

            for cand in dir_jsons:
                try:
                    brec = _read_json_file_fast(cand)
                    if not isinstance(brec, dict) or "file_id" not in brec:
                        raise ValueError("备份结构缺少 file_id")
                    fid = int(brec["file_id"])
                except Exception as exc:
                    failed.append(
                        WriteFileOutcome(
                            0,
                            cand.name,
                            str(cand),
                            False,
                            f"未入清单的备份文件无法解析，无法确认恢复状态：{exc}",
                        )
                    )
                    continue
                if (
                    fid in recorded_fids
                    or fid in covered_unrec_fids
                    or fid in aborted_untouched_fids
                ):
                    continue
                covered_unrec_fids.add(fid)
                p_info = planned_by_fid.get(fid) or {}
                path_str = str(brec.get("path") or p_info.get("path") or "")
                fname = str(
                    brec.get("filename")
                    or p_info.get("filename")
                    or (Path(path_str).name if path_str else cand.name)
                )
                work_items.append((None, fid, path_str, fname, cand.name, True))

        # Batch-load all live FileRecords once instead of 2*N separate SQLite lookups.
        lookup_fids_raw: list[int] = [fid for _e, fid, *_ in work_items if fid > 0]
        if is_interrupted:
            lookup_fids_raw.extend(
                int(pitem["file_id"])
                for pitem in planned_list
                if isinstance(pitem.get("file_id"), int)
                or (isinstance(pitem.get("file_id"), str) and pitem["file_id"].isdigit())
            )
        lookup_fids = list(dict.fromkeys(lookup_fids_raw))
        live_recs = store.get_files_by_ids(lookup_fids) if lookup_fids else {}

        newly_confirmed_untouched: list[int] = []
        if is_interrupted:
            # Reconcile planned items that have neither a manifest entry nor a backup file.
            for pitem in planned_list:
                if str(pitem.get("state") or "") == "aborted_untouched":
                    continue
                try:
                    fid = int(pitem["file_id"])
                except (KeyError, TypeError, ValueError):
                    continue
                if (
                    fid in recorded_fids
                    or fid in covered_unrec_fids
                    or fid in aborted_untouched_fids
                ):
                    continue
                rec_now = live_recs.get(fid)
                p_path = (
                    rec_now.full_path
                    if rec_now is not None
                    else Path(str(pitem.get("path") or ""))
                )
                p_name = (
                    rec_now.filename
                    if rec_now is not None
                    else str(pitem.get("filename") or p_path.name)
                )
                if _planned_item_confirmed_untouched(pitem, p_path):
                    pitem["state"] = "aborted_untouched"
                    aborted_untouched_fids.add(fid)
                    newly_confirmed_untouched.append(fid)
                    continue
                failed.append(
                    WriteFileOutcome(
                        fid,
                        p_name,
                        str(p_path),
                        False,
                        "文件已变更或无法确认未修改，且缺少对应备份文件，无法标记为全部撤销",
                    )
                )

        total = len(work_items)
        use_undo_journal = total > _LARGE_BATCH_JOURNAL_THRESHOLD
        manifest_needs_final_flush = (
            has_progress_log or (not manifest_exists) or bool(newly_confirmed_untouched)
        )
        if has_progress_log:
            _sanitize_progress_log(progress_path)
        if use_undo_journal and newly_confirmed_untouched:
            for ufid in newly_confirmed_untouched:
                try:
                    _append_progress_record(
                        progress_path,
                        {
                            "batch_id": batch_id,
                            "op": "skipped",
                            "file_id": ufid,
                            "touched_disk": False,
                        },
                    )
                except OSError:
                    break

        def _flush_manifest() -> None:
            nonlocal manifest_needs_final_flush
            out_m: dict[str, Any] = {
                "batch_id": batch_id,
                "created_at": manifest.get("created_at", 0.0),
                "entries": entries,
            }
            entry_fid_set = {
                int(e["file_id"]) for e in entries if e.get("file_id") is not None
            }
            persisted_untouched_set: set[int] = set()
            for p_item in planned_list:
                if str(p_item.get("state") or "") == "aborted_untouched":
                    try:
                        ufid = int(p_item["file_id"])
                        if ufid not in entry_fid_set:
                            persisted_untouched_set.add(ufid)
                    except (KeyError, TypeError, ValueError):
                        pass
            for raw_u in manifest.get("untouched_file_ids") or ():
                try:
                    ufid = int(raw_u)
                    if ufid not in entry_fid_set:
                        persisted_untouched_set.add(ufid)
                except (TypeError, ValueError):
                    pass
            if persisted_untouched_set:
                out_m["untouched_file_ids"] = sorted(persisted_untouched_set)
            if is_interrupted:
                out_m["interrupted"] = True
            else:
                out_m["completed"] = True
            _write_json_atomic(manifest_path, out_m)
            manifest_needs_final_flush = False

        def _persist_reverted_entry(entry_obj: dict[str, Any]) -> None:
            nonlocal manifest_needs_final_flush
            if use_undo_journal:
                _append_progress_record(
                    progress_path,
                    {
                        "batch_id": batch_id,
                        "op": "reverted",
                        "file_id": int(entry_obj["file_id"]),
                        "entry": entry_obj,
                    },
                )
                manifest_needs_final_flush = True
            else:
                _flush_manifest()

        for idx, (entry, fid, fallback_path_str, fallback_fname, backup_name, is_unrec) in (
            enumerate(work_items, start=1)
        ):
            rec_now = live_recs.get(fid)
            if rec_now is not None:
                path = rec_now.full_path
                filename = rec_now.filename
            else:
                path = Path(fallback_path_str)
                filename = fallback_fname or path.name

            if on_progress is not None:
                on_progress(idx, total, filename)

            backup_path = batch_dir / backup_name
            if not backup_name:
                failed.append(
                    WriteFileOutcome(fid, filename, str(path), False, "缺少备份数据")
                )
                continue

            try:
                backup_rec = _read_json_file_fast(backup_path)
            except FileNotFoundError:
                failed.append(
                    WriteFileOutcome(fid, filename, str(path), False, "缺少备份数据")
                )
                continue
            except OSError as exc:
                failed.append(
                    WriteFileOutcome(fid, filename, str(path), False, f"读取备份失败：{exc}")
                )
                continue
            except Exception as exc:
                failed.append(
                    WriteFileOutcome(fid, filename, str(path), False, f"备份数据损坏：{exc}")
                )
                continue

            try:
                ext = str(backup_rec["ext"]).lower().lstrip(".")
                expected_sha = str(backup_rec["audio_sha256"])
                payload = backup_rec["payload"]
            except Exception as exc:
                failed.append(
                    WriteFileOutcome(fid, filename, str(path), False, f"备份数据损坏：{exc}")
                )
                continue

            mp3_had_v1: bool | None = None
            if ext == "mp3" and isinstance(payload, dict) and payload.get("format") == "mutagen":
                tags_info = payload.get("tags") or {}
                if "had_v1" in tags_info:
                    mp3_had_v1 = bool(tags_info["had_v1"])

            ogg_hash_ver = backup_rec.get("ogg_hash_version")
            if ogg_hash_ver is None and entry is not None:
                ogg_hash_ver = entry.get("ogg_hash_version")
            if ogg_hash_ver is None:
                ogg_hash_ver = backup_rec.get("audio_hash_version")

            # For unrecorded backups, if disk file is provably unchanged since backup,
            # verify audio integrity and record clean reconciliation without unnecessary rewrites.
            if is_unrec and _backup_record_confirmed_untouched(backup_rec, path, ext):
                try:
                    matched, _mode, _sha = _verify_audio_hash_match(
                        path,
                        ext,
                        expected_sha,
                        ogg_hash_ver=ogg_hash_ver,
                        mp3_had_v1=mp3_had_v1,
                    )
                    if not matched:
                        raise AudioIntegrityError(
                            "文件音频内容已与备份记录不一致，为防覆盖外部修改已拒绝撤销"
                        )
                    rec_entry: dict[str, Any] = {
                        "file_id": fid,
                        "filename": filename,
                        "path": str(path),
                        "backup_file": backup_name,
                        "reverted": True,
                    }
                    if ext in ("ogg", "oga", "opus") and ogg_hash_ver is not None:
                        rec_entry["ogg_hash_version"] = ogg_hash_ver
                    entries.append(rec_entry)
                    if fid in planned_by_fid:
                        planned_by_fid[fid]["state"] = "aborted_untouched"
                    _persist_reverted_entry(rec_entry)
                    continue
                except Exception as exc:
                    failed.append(WriteFileOutcome(fid, filename, str(path), False, str(exc)))
                    continue

            st_cur, _werr = _stat_writable_file(path)
            if st_cur is None:
                failed.append(
                    WriteFileOutcome(
                        fid, filename, str(path), False, "文件不存在或无写入权限"
                    )
                )
                continue

            try:
                post_wav_box: list[tuple[bytes, os.stat_result]] = []
                # Idempotency guard: if a previous undo already restored disk before manifest/DB
                # finished, skip disk rewrite and complete DB + manifest updates cleanly.
                already_restored, already_sha, already_wav = _is_file_already_in_restored_state(
                    path,
                    ext,
                    payload,
                    expected_sha,
                    ogg_hash_ver=ogg_hash_ver,
                    mp3_had_v1=mp3_had_v1,
                    backup_rec=backup_rec,
                )
                if already_restored and already_sha is not None:
                    post_sha = already_sha
                    if already_wav is not None:
                        post_wav_box.append(already_wav)
                else:
                    if is_interrupted and not _backup_record_matches_expected_written_state(
                        backup_rec, path, ext
                    ):
                        if is_unrec:
                            raise ValueError(
                                "未入清单备份与磁盘当前元数据不一致"
                                "（可能已由后续批次写入），为防覆盖已拒绝撤销"
                            )
                        raise ValueError(
                            "中断批次备份与磁盘当前元数据不一致"
                            "（可能已由后续批次写入），为防覆盖已拒绝撤销"
                        )
                    post_sha = _verify_and_restore_audio(
                        path,
                        ext,
                        payload,
                        expected_sha,
                        ogg_hash_ver=ogg_hash_ver,
                        mp3_had_v1=mp3_had_v1,
                        orig_stat=st_cur,
                        post_wav_out=post_wav_box,
                        backup_rec=backup_rec,
                    )

                if post_wav_box and _wav_fast_meta_enabled():
                    post_raw_w, st = post_wav_box[0]
                    bext_json, ixml_json, emb_fields = _embedded_meta_to_snapshot(
                        parse_embedded_stream(io.BytesIO(post_raw_w), file_size=len(post_raw_w))
                    )
                else:
                    st = safe_stat(path)
                    bext_json, ixml_json, emb_fields = _read_disk_metadata_snapshot(path, ext)
                conflict_fields: list[str] = []
                if rec_now is not None:
                    if isinstance(backup_rec.get("dirty_updates"), dict):
                        restore_dirty = {
                            str(k): str(v)
                            for k, v in backup_rec["dirty_updates"].items()
                            if str(k) in FIELD_SPEC_MAP
                        }
                    else:
                        restore_dirty = {
                            str(k): str(v)
                            for k, v in (backup_rec.get("after_canonical") or {}).items()
                            if str(k) in FIELD_SPEC_MAP and str(v).strip()
                        }
                    store.sync_file_after_metadata_write(
                        fid,
                        size_bytes=int(st.st_size),
                        mtime_ns=int(st.st_mtime_ns),
                        bext_json=bext_json,
                        ixml_json=ixml_json,
                        embedded_fields=emb_fields,
                        canonical_values=restore_dirty,
                        fallback_package="",
                        keep_dirty=bool(restore_dirty),
                        preserve_existing_dirty=True,
                        conflicts_out=conflict_fields,
                    )

                if entry is not None:
                    entry["reverted"] = True
                    persisted_entry = entry
                else:
                    new_entry: dict[str, Any] = {
                        "file_id": fid,
                        "filename": filename,
                        "path": str(path),
                        "backup_file": backup_name,
                        "reverted": True,
                    }
                    if ext in ("ogg", "oga", "opus") and ogg_hash_ver is not None:
                        new_entry["ogg_hash_version"] = ogg_hash_ver
                    entries.append(new_entry)
                    persisted_entry = new_entry
                if fid in planned_by_fid:
                    planned_by_fid[fid]["state"] = "reverted"
                _persist_reverted_entry(persisted_entry)
                if conflict_fields:
                    conflict_desc = "、".join(
                        f"{FIELD_SPEC_MAP[f].label_zh}({f})"
                        if f in FIELD_SPEC_MAP
                        else f
                        for f in conflict_fields
                    )
                    outcome_msg = (
                        "已撤销写回并恢复原文件元数据"
                        f"（保留后续编辑字段：{conflict_desc}）"
                    )
                else:
                    outcome_msg = "已撤销写回并恢复原文件元数据"
                restored.append(
                    WriteFileOutcome(
                        fid,
                        filename,
                        str(path),
                        True,
                        outcome_msg,
                        audio_sha256_before=expected_sha,
                        audio_sha256_after=post_sha,
                    )
                )
            except Exception as exc:
                failed.append(WriteFileOutcome(fid, filename, str(path), False, str(exc)))

        if manifest_needs_final_flush or (is_interrupted and bool(failed)):
            try:
                _flush_manifest()
            except Exception as exc:
                failed.append(
                    WriteFileOutcome(
                        0,
                        manifest_path.name,
                        str(manifest_path),
                        False,
                        f"更新备份清单失败：{exc}",
                    )
                )
        if (use_undo_journal or has_progress_log) and not manifest_needs_final_flush:
            try:
                progress_path.unlink(missing_ok=True)
            except OSError:
                pass

        if not failed:
            final_status = "reverted"
        elif restored or previously_reverted:
            final_status = "partial_reverted"
        else:
            final_status = batch.status

        if final_status != batch.status:
            store.update_write_batch_status(batch_id, final_status)
        return UndoBatchResult(
            batch_id=batch_id,
            status=final_status,
            restored=tuple(restored),
            failed=tuple(failed),
        )


__all__ = [
    "AudioIntegrityError",
    "FieldDiff",
    "FileWritePreview",
    "SUPPORTED_WRITE_EXTS",
    "SkippedWriteItem",
    "UndoBatchResult",
    "WriteBackPreview",
    "WriteBatchResult",
    "WriteFileOutcome",
    "build_write_back_preview",
    "compute_audio_hash",
    "execute_write_back",
    "hash_aiff_ssnd_chunk",
    "hash_flac_audio_frames",
    "hash_mp3_audio_frames",
    "hash_ogg_audio_packets",
    "hash_wav_data_chunk",
    "is_write_batch_active",
    "is_write_batch_recoverable",
    "undo_write_batch",
]
