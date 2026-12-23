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
    parse_ixml_bytes_safe,
    read_embedded_metadata,
)
from audiosearch.library.metadata_fields import (
    EDITABLE_FIELD_KEYS,
    FIELD_SPEC_MAP,
    extract_canonical_from_raw,
)
from audiosearch.library.scanner import _read_non_wav_tags
from audiosearch.library.store import LibraryStore, safe_path_exists

SUPPORTED_WRITE_EXTS = frozenset({"wav", "mp3", "flac", "ogg", "opus", "aif", "aiff"})
_COPY_BUF_BYTES = 1024 * 1024
_MPEG_WALK_BUF_BYTES = 256 * 1024
_RIFF_MAX_PAYLOAD = 0xFFFFFFF0
_WIN_REPLACE_BACKOFFS = (0.02, 0.04, 0.06, 0.08, 0.10)
_BATCH_LOCK_FILENAME = "write.lock"
_OGG_AUDIO_HASH_VERSION = 2
_ACTIVE_WRITE_BATCHES_LOCK = threading.Lock()
_ACTIVE_WRITE_BATCHES: set[str] = set()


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
    if not safe_path_exists(lock_path):
        return False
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


def _inspect_pending_manifest_recoverable(batch_id: str, batch_dir: Path) -> bool:
    """Return True if an interrupted ``pending`` batch has valid manifest & backup entries."""
    if not str(batch_dir or "").strip():
        return False
    manifest_path = batch_dir / "manifest.json"
    if not safe_path_exists(manifest_path):
        return False
    try:
        if not manifest_path.is_file():
            return False
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(manifest, dict) or str(manifest.get("batch_id", "")) != batch_id:
        return False
    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        return False
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("reverted"):
            continue
        backup_name = str(entry.get("backup_file") or "").strip()
        if not backup_name or Path(backup_name).name != backup_name:
            continue
        backup_path = batch_dir / backup_name
        try:
            if safe_path_exists(backup_path) and backup_path.is_file():
                return True
        except OSError:
            continue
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


def _ensure_mtime_advanced(path: Path, old_mtime_ns: int) -> None:
    """Ensure ``path`` mtime_ns strictly increases after a content-modifying rewrite."""
    try:
        st = path.stat()
        if st.st_mtime_ns <= old_mtime_ns:
            target_ns = max(time.time_ns(), old_mtime_ns + 1_000_000)
            os.utime(path, ns=(max(st.st_atime_ns, target_ns), target_ns))
    except OSError:
        pass


def _replace_file_atomic(src: Path, dst: Path) -> None:
    """Atomically replace ``dst`` with ``src``, retrying transient Windows sharing locks."""
    if os.name != "nt":
        os.replace(src, dst)
        return
    for delay in _WIN_REPLACE_BACKOFFS:
        try:
            os.replace(src, dst)
            return
        except OSError as exc:
            winerr = getattr(exc, "winerror", None)
            if not isinstance(exc, PermissionError) and winerr not in (5, 32):
                raise
            time.sleep(delay)
    os.replace(src, dst)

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


def hash_wav_data_chunk(path: Path) -> str:
    """Compute SHA-256 of the exact RIFF/WAVE ``data`` chunk payload."""
    size_total = path.stat().st_size
    with path.open("rb") as fh:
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
                return _stream_hash(fh, body_start, csize)
            pos = body_start + csize + (csize & 1)
    raise ValueError(f"未找到 WAV data chunk：{path.name}")


def hash_aiff_ssnd_chunk(path: Path) -> str:
    """Compute SHA-256 of the exact FORM/AIFF ``SSND`` chunk payload."""
    size_total = path.stat().st_size
    with path.open("rb") as fh:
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
                return _stream_hash(fh, body_start, csize)
            pos = body_start + csize + (csize & 1)
    raise ValueError(f"未找到 AIFF SSND chunk：{path.name}")


def hash_flac_audio_frames(path: Path) -> str:
    """Compute SHA-256 of all FLAC audio frames after the final metadata block."""
    size_total = path.stat().st_size
    with path.open("rb") as fh:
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
                return _stream_hash(fh, pos, size_total - pos)
    raise ValueError(f"FLAC 元数据块结构不完整：{path.name}")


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


def hash_mp3_audio_frames(path: Path, *, has_id3v1: bool | None = None) -> str:
    """Compute SHA-256 of MPEG audio bitstream, ignoring ID3v2, verified ID3v1, and APEv2."""
    size_total = path.stat().st_size
    with path.open("rb") as fh:
        start, _v2_ver = _mp3_id3v2_info(fh, size_total)
        _has_v1, end = _detect_mp3_tail(fh, start, size_total, has_id3v1=has_id3v1)
        if end <= start:
            raise ValueError(f"未找到有效 MP3 音频帧：{path.name}")
        return _stream_hash(fh, start, end - start)


def hash_ogg_audio_packets(path: Path) -> str:
    """Stream-hash Ogg packets per bitstream serial, excluding Vorbis/Opus comment headers."""
    h = hashlib.sha256()
    file_size = path.stat().st_size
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

    with path.open("rb") as fh:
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

    if not found_page:
        raise ValueError(f"未找到 Ogg 页面：{path.name}")
    for serial in sorted(streams):
        state = streams[serial]
        if state[0]:
            _finish_packet(serial, state)
    return h.hexdigest()


def _hash_ogg_audio_packets_v1(path: Path) -> str:
    """Legacy v1 Ogg packet SHA-256 (092a95a): single logical stream without serial prefix."""
    h = hashlib.sha256()
    packet_idx = 0
    packet_buf = bytearray()
    found_page = False
    with path.open("rb") as fh:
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


def _walk_riff_chunks(path: Path) -> list[tuple[bytes, int, int]]:
    file_size = path.stat().st_size
    with path.open("rb") as fh:
        hdr = fh.read(12)
        if len(hdr) < 12 or hdr[:4] != b"RIFF" or hdr[8:12] != b"WAVE":
            raise ValueError(f"仅支持标准 RIFF/WAVE 文件写回：{path.name}")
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


def _write_wav_chunks_atomic(
    path: Path,
    *,
    new_bext: bytes | None,
    new_info: bytes | None,
    new_ixml: bytes | None,
    drop_absent_managed: bool = False,
    verify_embedded: bool = True,
) -> None:
    """Rebuild RIFF/WAVE file atomically preserving all unknown chunks and exact ``data`` stream."""
    old_mtime_ns = path.stat().st_mtime_ns
    pre_hash = hash_wav_data_chunk(path)
    chunks = _walk_riff_chunks(path)
    tmp_path = path.with_name(f".audiosearch_tmp_{uuid.uuid4().hex[:10]}_{path.name}")

    out_items: list[tuple[str, bytes, int, int, bytes | None]] = []
    # Locate the first existing occurrence of each managed chunk across the whole file
    # (whether before or after `data`) so updates/removals happen in place without duplication.
    first_bext_idx: int | None = None
    first_info_idx: int | None = None
    first_ixml_idx: int | None = None
    handled_bext = False
    handled_info = False
    handled_ixml = False

    with path.open("rb") as src:
        for idx, (cid, offset, size) in enumerate(chunks):
            if cid == b"bext" and first_bext_idx is None:
                first_bext_idx = idx
            elif cid == b"iXML" and first_ixml_idx is None:
                first_ixml_idx = idx
            elif cid == b"LIST" and first_info_idx is None and size >= 4:
                src.seek(offset)
                if src.read(4) == b"INFO":
                    first_info_idx = idx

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
            with tmp_path.open("wb") as dst:
                dst.write(b"RIFF")
                dst.write(struct.pack("<I", riff_payload))
                dst.write(b"WAVE")
                for mode, cid, offset, csize, body in out_items:
                    if mode == "mem":
                        assert body is not None
                        dst.write(_pad_chunk_slot(cid, body))
                    else:
                        dst.write(cid)
                        dst.write(struct.pack("<I", csize))
                        src.seek(offset)
                        rem = csize
                        while rem > 0:
                            buf = src.read(min(_COPY_BUF_BYTES, rem))
                            if not buf:
                                raise ValueError("复制原始 chunk 时文件意外结束")
                            dst.write(buf)
                            rem -= len(buf)
                        if csize & 1:
                            dst.write(b"\x00")
                dst.flush()
                os.fsync(dst.fileno())
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    try:
        post_hash = hash_wav_data_chunk(tmp_path)
        if post_hash != pre_hash:
            raise AudioIntegrityError(
                f"WAV 音频数据块写前后哈希不一致（{pre_hash[:12]} != {post_hash[:12]}），"
                "已中止并回滚"
            )
        if verify_embedded:
            verify_meta = read_embedded_metadata(tmp_path)
            if verify_meta.status in (
                EmbeddedStatus.MALFORMED,
                EmbeddedStatus.FAILED,
                EmbeddedStatus.PARTIAL,
            ):
                raise ValueError(f"写回后 WAV 元数据自检未通过：{'; '.join(verify_meta.notes)}")
        try:
            shutil.copymode(path, tmp_path)
        except OSError:
            pass
        _ensure_mtime_advanced(tmp_path, old_mtime_ns)
        _replace_file_atomic(tmp_path, path)
        _ensure_mtime_advanced(path, old_mtime_ns)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _read_wav_managed_chunks(path: Path) -> tuple[bytes | None, bytes | None, bytes | None]:
    chunks = _walk_riff_chunks(path)
    bext_body: bytes | None = None
    info_body: bytes | None = None
    ixml_body: bytes | None = None
    with path.open("rb") as fh:
        for cid, off, sz in chunks:
            if cid == b"bext" and bext_body is None:
                if sz > MAX_METADATA_CHUNK_BYTES:
                    raise ValueError(
                        f"WAV chunk bext 超过大小上限（{sz} > {MAX_METADATA_CHUNK_BYTES}）"
                    )
                fh.seek(off)
                bext_body = fh.read(sz)
            elif cid == b"iXML" and ixml_body is None:
                if sz > MAX_METADATA_CHUNK_BYTES:
                    raise ValueError(
                        f"WAV chunk iXML 超过大小上限（{sz} > {MAX_METADATA_CHUNK_BYTES}）"
                    )
                fh.seek(off)
                ixml_body = fh.read(sz)
            elif cid == b"LIST" and info_body is None and sz >= 4:
                fh.seek(off)
                lt = fh.read(4)
                if lt == b"INFO":
                    if sz > MAX_METADATA_CHUNK_BYTES:
                        raise ValueError(
                            f"WAV chunk LIST/INFO 超过大小上限（{sz} > {MAX_METADATA_CHUNK_BYTES}）"
                        )
                    fh.seek(off)
                    info_body = fh.read(sz)
    return bext_body, info_body, ixml_body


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
        size_total = path.stat().st_size
        with path.open("rb") as fh:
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
        aiff = AIFF(str(path))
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
    audio = loader(str(path)) if loader else mutagen.File(str(path))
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
) -> None:
    """Rewrite MP3 ID3 tags by stream-copying the exact MPEG audio payload bit-for-bit."""
    from mutagen.id3 import ID3, ParseID3v1

    orig_st = path.stat()
    size_total = orig_st.st_size
    old_mtime_ns = orig_st.st_mtime_ns
    with path.open("rb") as fh:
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
    audio_copy_end = v1_offset if (detected_v1 and v1_offset is not None) else size_total
    trailing_start = (
        v1_offset + 128 if (detected_v1 and v1_offset is not None) else size_total
    )
    tmp_path = path.with_name(f".audiosearch_tmp_{uuid.uuid4().hex[:10]}_{path.name}")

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

        with path.open("rb") as src, tmp_path.open("wb") as dst:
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
            shutil.copymode(path, tmp_path)
        except OSError:
            pass

        post_hash = hash_mp3_audio_frames(tmp_path, has_id3v1=post_has_v1)
        if post_hash != pre_hash:
            raise AudioIntegrityError(
                f"MP3 音频帧写前后哈希不一致（{pre_hash[:12]} != {post_hash[:12]}），已中止并回滚"
            )
        _ensure_mtime_advanced(tmp_path, old_mtime_ns)
        _replace_file_atomic(tmp_path, path)
        _ensure_mtime_advanced(path, old_mtime_ns)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_mutagen_atomic(
    path: Path,
    ext: str,
    *,
    canonical: dict[str, str] | None = None,
    modified_fields: set[str] | None = None,
    restore_backup: dict[str, Any] | None = None,
    mp3_has_id3v1: bool | None = None,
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
        )
        return

    old_mtime_ns = path.stat().st_mtime_ns
    pre_hash = compute_audio_hash(path, ext_low)
    tmp_path = path.with_name(f".audiosearch_tmp_{uuid.uuid4().hex[:10]}_{path.name}")

    try:
        shutil.copyfile(path, tmp_path)
        try:
            shutil.copymode(path, tmp_path)
        except OSError:
            pass
        if ext_low in ("aif", "aiff"):
            aiff = AIFF(str(tmp_path))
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
            audio = cls_map[ext_low](str(tmp_path))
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

        with tmp_path.open("rb+") as sync_fh:
            sync_fh.flush()
            os.fsync(sync_fh.fileno())

        post_hash = compute_audio_hash(tmp_path, ext_low)
        if post_hash != pre_hash:
            raise AudioIntegrityError(
                f"{ext_low.upper()} 音频帧写前后哈希不一致（{pre_hash[:12]} != {post_hash[:12]}），"
                "已中止并回滚"
            )
        _ensure_mtime_advanced(tmp_path, old_mtime_ns)
        _replace_file_atomic(tmp_path, path)
        _ensure_mtime_advanced(path, old_mtime_ns)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


# --------------------------------------------------------------------------- sync & disk baseline
def _mp3_has_real_tags(path: Path) -> bool:
    """Return True iff an MP3 has ID3v2, verified (non-audio) ID3v1, or valid APEv2 tags."""
    try:
        size_total = path.stat().st_size
        with path.open("rb") as fh:
            v2_end, _v2_ver = _mp3_id3v2_info(fh, size_total)
            if v2_end > 0:
                return True
            has_v1, _audio_end, _v1_offset, has_apev2 = _inspect_mp3_tail(
                fh, 0, size_total
            )
            return has_v1 or has_apev2
    except OSError:
        return False


def _read_disk_metadata_snapshot(
    path: Path, ext: str
) -> tuple[str, str, list[tuple[str, str]]]:
    """Read freshly written metadata from ``path`` for DB resync."""
    ext_low = ext.lower().lstrip(".")
    bext_dict: dict[str, str] = {}
    ixml_dict: dict[str, str] = {}
    emb_fields: list[tuple[str, str]] = []
    if ext_low == "wav":
        meta = read_embedded_metadata(path)
        seen_sources: set[str] = set()
        for item in meta.values:
            if item.source not in seen_sources:
                seen_sources.add(item.source)
                emb_fields.append((item.source, item.value))
            if item.family == "bext":
                bext_dict.setdefault(item.field, item.value)
            elif item.family == "ixml":
                ixml_dict.setdefault(item.source, item.value)
    elif ext_low == "mp3" and not _mp3_has_real_tags(path):
        emb_fields = []
    else:
        _d, _p, emb_fields = _read_non_wav_tags(path)
    return (
        json.dumps(bext_dict, ensure_ascii=False),
        json.dumps(ixml_dict, ensure_ascii=False),
        emb_fields,
    )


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
        with tmp.open("wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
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
        _write_wav_chunks_atomic(
            path,
            new_bext=old_bext,
            new_info=old_info,
            new_ixml=old_ixml,
            drop_absent_managed=True,
            verify_embedded=False,
        )
    else:
        _write_mutagen_atomic(
            path,
            ext,
            restore_backup=payload["tags"],
            mp3_has_id3v1=mp3_has_id3v1,
        )


# --------------------------------------------------------------------------- public API
def _is_writable_file(path: Path) -> bool:
    try:
        st = path.stat()
        if not stat.S_ISREG(st.st_mode):
            return False
        if not (st.st_mode & stat.S_IWRITE):
            return False
        return os.access(path, os.W_OK | os.R_OK)
    except OSError:
        return False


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
    items: list[FileWritePreview] = []
    skipped: list[SkippedWriteItem] = []

    for fid in target_ids:
        rec = recs.get(fid)
        if rec is None:
            continue
        raw_rows = store.get_metadata_field_rows(fid)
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

        if not rec.is_available or not safe_path_exists(rec.full_path):
            skipped.append(
                SkippedWriteItem(fid, rec.filename, str(rec.full_path), "文件离线或不存在")
            )
            continue

        if not _is_writable_file(rec.full_path):
            skipped.append(
                SkippedWriteItem(fid, rec.filename, str(rec.full_path), "文件为只读或无写入权限")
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

        try:
            audio_sha = compute_audio_hash(rec.full_path, ext_low)
        except Exception as exc:
            skipped.append(
                SkippedWriteItem(
                    fid, rec.filename, str(rec.full_path), f"音频校验准备失败：{exc}"
                )
            )
            continue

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
            )
        )

    return WriteBackPreview(items=tuple(items), skipped=tuple(skipped))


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
        created_at = time.time()
        manifest_entries: list[dict[str, Any]] = []
        manifest_dirty = True

        def _flush_manifest() -> None:
            nonlocal manifest_dirty
            _write_json_atomic(
                manifest_path,
                {
                    "batch_id": batch_id,
                    "created_at": created_at,
                    "entries": manifest_entries,
                },
            )
            manifest_dirty = False

        succeeded: list[WriteFileOutcome] = []
        failed: list[WriteFileOutcome] = []
        total = len(preview.items)

        for idx, item in enumerate(preview.items, start=1):
            if on_progress is not None:
                on_progress(idx, total, item.filename)

            rec = store.get_file(item.file_id)
            if rec is None:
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

            raw_rows = store.get_metadata_field_rows(item.file_id)
            dirty_updates = {f: v for f, v, _src, d in raw_rows if d and f in FIELD_SPEC_MAP}
            if not dirty_updates:
                dirty_updates = dict(item.dirty_updates)
            modified_fields = set(dirty_updates.keys())

            pre_hash = item.audio_sha256
            replaced_on_disk = False
            manifest_entry: dict[str, Any] | None = None
            backup_payload: dict[str, Any] | None = None
            mp3_had_v1: bool | None = None

            try:
                # Re-read true disk baseline & fresh audio hash right before touching the file.
                before_canonical = _read_disk_canonical_baseline(item.path, item.ext)
                target_values = dict(before_canonical)
                target_values.update(dirty_updates)

                if item.ext == "wav":
                    pre_hash = hash_wav_data_chunk(item.path)
                    old_bext, old_info, old_ixml = _read_wav_managed_chunks(item.path)
                    backup_payload = {
                        "format": "wav",
                        "bext_b64": (
                            None
                            if old_bext is None
                            else base64.b64encode(old_bext).decode("ascii")
                        ),
                        "info_b64": (
                            None
                            if old_info is None
                            else base64.b64encode(old_info).decode("ascii")
                        ),
                        "ixml_b64": (
                            None
                            if old_ixml is None
                            else base64.b64encode(old_ixml).decode("ascii")
                        ),
                    }
                else:
                    tag_backup = _serialize_mutagen_backup(item.path, item.ext)
                    if item.ext == "mp3":
                        mp3_had_v1 = bool(tag_backup.get("had_v1", False))
                    pre_hash = compute_audio_hash(
                        item.path, item.ext, mp3_has_id3v1=mp3_had_v1
                    )
                    backup_payload = {
                        "format": "mutagen",
                        "tags": tag_backup,
                    }

                backup_file = batch_dir / f"{item.file_id}.json"
                backup_record: dict[str, Any] = {
                    "file_id": item.file_id,
                    "path": str(item.path),
                    "ext": item.ext,
                    "audio_sha256": pre_hash,
                    "before_canonical": {k: v for k, v in before_canonical.items() if v},
                    "after_canonical": dict(target_values),
                    "dirty_updates": dict(dirty_updates),
                    "payload": backup_payload,
                }
                if item.ext in ("ogg", "oga", "opus"):
                    backup_record["ogg_hash_version"] = _OGG_AUDIO_HASH_VERSION
                _write_json_atomic(backup_file, backup_record)

                if item.ext == "wav":
                    new_bext = _build_bext_body(
                        old_bext, target_values, modified_fields=modified_fields
                    )
                    new_info = _build_list_info_body(
                        old_info, target_values, modified_fields=modified_fields
                    )
                    new_ixml = _build_ixml_body(
                        old_ixml, target_values, modified_fields=modified_fields
                    )
                    _write_wav_chunks_atomic(
                        item.path,
                        new_bext=new_bext,
                        new_info=new_info,
                        new_ixml=new_ixml,
                        drop_absent_managed=True,
                        verify_embedded=True,
                    )
                else:
                    _write_mutagen_atomic(
                        item.path,
                        item.ext,
                        canonical=target_values,
                        modified_fields=modified_fields,
                        mp3_has_id3v1=mp3_had_v1,
                    )

                replaced_on_disk = True
                manifest_entry = {
                    "file_id": item.file_id,
                    "filename": item.filename,
                    "path": str(item.path),
                    "backup_file": backup_file.name,
                    "reverted": False,
                }
                if item.ext in ("ogg", "oga", "opus"):
                    manifest_entry["ogg_hash_version"] = _OGG_AUDIO_HASH_VERSION
                manifest_entries.append(manifest_entry)
                manifest_dirty = True
                _flush_manifest()

                post_hash = compute_audio_hash(item.path, item.ext, mp3_has_id3v1=mp3_had_v1)
                if post_hash != pre_hash:
                    # Auto-rollback from backup immediately when post-replace verification diverges.
                    rolled_back = False
                    try:
                        assert backup_payload is not None
                        _restore_payload_to_path(
                            item.path, item.ext, backup_payload, mp3_has_id3v1=mp3_had_v1
                        )
                        rolled_back = True
                    except Exception:
                        rolled_back = False
                    if rolled_back and manifest_entry in manifest_entries:
                        manifest_entries.remove(manifest_entry)
                        manifest_dirty = True
                        _flush_manifest()
                    raise AudioIntegrityError(
                        f"写回后音频校验不一致（{pre_hash[:12]} != {post_hash[:12]}）"
                        + ("，已从备份自动回滚" if rolled_back else "，自动回滚失败")
                    )

                st = item.path.stat()
                bext_json, ixml_json, emb_fields = _read_disk_metadata_snapshot(
                    item.path, item.ext
                )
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
                    clear_dirty_fields=modified_fields,
                )
                succeeded.append(
                    WriteFileOutcome(
                        file_id=item.file_id,
                        filename=item.filename,
                        path=str(item.path),
                        success=True,
                        message="写回完成且音频哈希校验通过",
                        audio_sha256_before=pre_hash,
                        audio_sha256_after=post_hash,
                    )
                )
            except Exception as exc:
                if replaced_on_disk and manifest_entry is not None and manifest_dirty:
                    try:
                        _flush_manifest()
                    except Exception:
                        pass
                failed.append(
                    WriteFileOutcome(
                        file_id=item.file_id,
                        filename=item.filename,
                        path=str(item.path),
                        success=False,
                        message=str(exc),
                        audio_sha256_before=pre_hash,
                    )
                )

        if manifest_dirty:
            _flush_manifest()
        final_status = "committed" if (succeeded or manifest_entries) else "failed"
        store.update_write_batch_status(batch_id, final_status, file_count=len(succeeded))
        return WriteBatchResult(
            batch_id=batch_id,
            status=final_status,
            backup_dir=str(batch_dir),
            succeeded=tuple(succeeded),
            failed=tuple(failed),
            skipped=preview.skipped,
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
    if not safe_path_exists(manifest_path):
        raise FileNotFoundError(f"备份清单不存在：{manifest_path}")

    with _active_write_batch(batch_id, batch_dir):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = list(manifest.get("entries", []))
        restored: list[WriteFileOutcome] = []
        failed: list[WriteFileOutcome] = []
        pending_entries = [e for e in entries if not e.get("reverted")]
        total = len(pending_entries)
        previously_reverted = any(bool(e.get("reverted")) for e in entries)

        def _flush_manifest() -> None:
            manifest["entries"] = entries
            _write_json_atomic(manifest_path, manifest)

        for idx, entry in enumerate(pending_entries, start=1):
            fid = int(entry["file_id"])
            rec_now = store.get_file(fid)
            if rec_now is not None:
                path = rec_now.full_path
                filename = rec_now.filename
            else:
                path = Path(str(entry["path"]))
                filename = str(entry["filename"])

            if on_progress is not None:
                on_progress(idx, total, filename)

            backup_path = batch_dir / str(entry["backup_file"])
            if not safe_path_exists(backup_path):
                failed.append(
                    WriteFileOutcome(fid, filename, str(path), False, "缺少备份数据")
                )
                continue

            backup_rec = json.loads(backup_path.read_text(encoding="utf-8"))
            ext = str(backup_rec["ext"]).lower().lstrip(".")
            expected_sha = str(backup_rec["audio_sha256"])

            if not _is_writable_file(path):
                failed.append(
                    WriteFileOutcome(
                        fid, filename, str(path), False, "文件不存在或无写入权限"
                    )
                )
                continue

            try:
                payload = backup_rec["payload"]
                mp3_had_v1: bool | None = None
                if ext == "mp3" and payload.get("format") == "mutagen":
                    tags_info = payload.get("tags") or {}
                    if "had_v1" in tags_info:
                        mp3_had_v1 = bool(tags_info["had_v1"])

                is_ogg_family = ext in ("ogg", "oga", "opus")
                ogg_hash_ver = (
                    backup_rec.get("ogg_hash_version")
                    or entry.get("ogg_hash_version")
                    or backup_rec.get("audio_hash_version")
                )
                use_legacy_ogg_v1 = is_ogg_family and ogg_hash_ver is None

                if use_legacy_ogg_v1:
                    cur_v1_sha = _hash_ogg_audio_packets_v1(path)
                    if cur_v1_sha != expected_sha:
                        raise AudioIntegrityError(
                            "文件音频内容已与备份记录不一致，为防覆盖外部修改已拒绝撤销"
                        )
                    pre_restore_v2_sha = compute_audio_hash(path, ext)
                    _restore_payload_to_path(
                        path, ext, payload, mp3_has_id3v1=mp3_had_v1
                    )
                    post_v2_sha = compute_audio_hash(path, ext)
                    post_v1_sha = _hash_ogg_audio_packets_v1(path)
                    if post_v2_sha != pre_restore_v2_sha or post_v1_sha != expected_sha:
                        raise AudioIntegrityError("撤销后音频哈希校验失败")
                    post_sha = post_v1_sha
                else:
                    cur_sha = compute_audio_hash(path, ext, mp3_has_id3v1=mp3_had_v1)
                    if cur_sha != expected_sha:
                        raise AudioIntegrityError(
                            "文件音频内容已与备份记录不一致，为防覆盖外部修改已拒绝撤销"
                        )
                    _restore_payload_to_path(
                        path, ext, payload, mp3_has_id3v1=mp3_had_v1
                    )
                    post_sha = compute_audio_hash(path, ext, mp3_has_id3v1=mp3_had_v1)
                    if post_sha != expected_sha:
                        raise AudioIntegrityError("撤销后音频哈希校验失败")

                st = path.stat()
                bext_json, ixml_json, emb_fields = _read_disk_metadata_snapshot(path, ext)
                conflict_fields: list[str] = []
                rec_after = store.get_file(fid)
                if rec_after is not None:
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

                entry["reverted"] = True
                _flush_manifest()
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
