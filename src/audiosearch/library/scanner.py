"""Incremental background audio library scanner with pause/resume/cancel."""

from __future__ import annotations

import errno
import json
import logging
import os
import sqlite3
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from audiosearch.audioio.errors import DecodeError, UnsupportedFormatError
from audiosearch.audioio.video import VIDEO_EXTENSIONS, is_video_path, probe_video
from audiosearch.audioio.wav import read_wav_info
from audiosearch.catalog.embedded import EmbeddedMetadata, read_embedded_metadata
from audiosearch.fs_paths import (
    safe_is_dir as _fs_safe_is_dir,
)
from audiosearch.fs_paths import (
    safe_open,
    safe_realpath,
    safe_scandir,
    safe_stat,
    strip_extended_prefix,
    to_fs_path,
)
from audiosearch.library.metadata_fields import EDITABLE_FIELD_KEYS, FIELD_SPEC_MAP
from audiosearch.library.natural_sort import natural_path_sort_key_with_leaf, natural_sort_key
from audiosearch.library.schema import (
    FTS_STAT1_POISON_THRESHOLD,
    MIN_FILES_FOR_ANALYZE,
    VIDEO_PROBE_VERSION,
    _probe_table_rows_at_least,
    ensure_schema,
    fts_stat1_row_estimate,
    has_files_stat1,
    is_sqlite_stat1_truncated,
    open_connection,
    refresh_fts_stats,
    repair_fts_stat1_if_poisoned,
)
from audiosearch.library.search_syntax import _escape_like
from audiosearch.library.store import safe_path_exists

AUDIO_EXTENSIONS = frozenset({".wav", ".aif", ".aiff", ".flac", ".ogg", ".mp3", ".opus"})
MEDIA_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS
BATCH_SIZE = 500
MAX_SCAN_DEPTH = 64
_PROGRESS_INTERVAL_SEC = 0.15
_MAX_SKIP_REASONS = 100
_logger = logging.getLogger(__name__)
_FTS_ANALYZE_MILESTONES: tuple[int, ...] = (1_000, 5_000, 20_000)
_FTS_ANALYZE_REPEAT_STEP = 50_000
_FTS_HEALTHY_STAT_CAP = 500


def _next_fts_analyze_target(written: int, *, fts_stat_est: int = 0) -> int:
    if fts_stat_est >= _FTS_HEALTHY_STAT_CAP:
        return sys.maxsize
    for m in _FTS_ANALYZE_MILESTONES:
        if written < m:
            return m
    base = _FTS_ANALYZE_MILESTONES[-1]
    steps = ((written - base) // _FTS_ANALYZE_REPEAT_STEP) + 1
    return base + steps * _FTS_ANALYZE_REPEAT_STEP


def _is_case_insensitive_fs() -> bool:
    return os.name == "nt"


def _is_ignored_temp_name(name: str) -> bool:
    return name.startswith("._") or name.startswith(".audiosearch_tmp_")


def _is_missing_path_error(exc: OSError) -> bool:
    return (
        isinstance(exc, FileNotFoundError)
        or getattr(exc, "errno", None) in (errno.ENOENT, errno.ENOTDIR)
        or getattr(exc, "winerror", None) in (2, 3, 267)
    )


def _safe_var_chunk_size(conn: sqlite3.Connection, default: int = 500) -> int:
    try:
        lim = int(conn.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER))
        if lim > 0:
            return max(1, min(default, lim - 8))
    except (AttributeError, sqlite3.Error, ValueError):
        pass
    return default


@contextmanager
def _write_tx_if_root_matches(
    conn: sqlite3.Connection,
    root_id: int,
    expected_root_path: str,
) -> Iterator[bool]:
    """Acquire write lock and yield True iff ``roots.path`` still equals ``expected_root_path``."""
    nested = conn.in_transaction
    if nested:
        conn.execute("SAVEPOINT retry_root_guard")
    else:
        conn.execute("BEGIN IMMEDIATE")
    settled = False
    try:
        row = conn.execute(
            "SELECT path FROM roots WHERE id = ?", (int(root_id),)
        ).fetchone()
        if row is None or str(row["path"]) != expected_root_path:
            if nested:
                conn.execute("ROLLBACK TO SAVEPOINT retry_root_guard")
                conn.execute("RELEASE SAVEPOINT retry_root_guard")
            else:
                conn.rollback()
            settled = True
            yield False
            return
        yield True
        if nested:
            conn.execute("RELEASE SAVEPOINT retry_root_guard")
        else:
            conn.commit()
        settled = True
    except BaseException:
        if not settled:
            try:
                if nested:
                    conn.execute("ROLLBACK TO SAVEPOINT retry_root_guard")
                    conn.execute("RELEASE SAVEPOINT retry_root_guard")
                else:
                    conn.rollback()
            except sqlite3.Error:
                pass
        raise


def _case_fold_1to1(text: str) -> str:
    """Bijective 1:1 case key avoiding multi-char expansions like 'ß' -> 'ss'."""
    if text.isascii():
        return text.lower()
    out: list[str] = []
    for ch in text:
        lo = ch.lower()
        up = ch.upper()
        if len(lo) == 1 and len(up) == 1 and up.lower() == lo and lo.upper() == up:
            out.append(lo)
        else:
            out.append(ch)
    return "".join(out)


class _ParentScopedCaseIndex:
    """Lazy per-parent 1:1 case-fold index for Windows case-only rename detection.

    Strictly isolates rename candidates to the exact same ``parent_rel`` so
    independent Unicode parent directories (e.g. ``U+1C90/x.wav`` vs
    ``U+10D0/x.wav``) can never cross-match, while avoiding upfront Unicode
    folding across large libraries.
    """

    __slots__ = ("_by_parent", "_folded", "_cancelled")

    def __init__(self) -> None:
        self._by_parent: dict[str, str | dict[str, None]] = {}
        self._folded: dict[str, dict[str, str | list[str]]] = {}
        self._cancelled: bool = False

    @staticmethod
    def _fold_leaf(parent_rel: str, rel_path: str) -> str:
        prefix_len = len(parent_rel) + 1 if parent_rel else 0
        leaf = rel_path[prefix_len:] if prefix_len else rel_path
        return leaf.lower() if leaf.isascii() else _case_fold_1to1(leaf)

    @staticmethod
    def _folded_insert(
        fmap: dict[str, str | list[str]], key: str, rp: str
    ) -> None:
        cur = fmap.get(key)
        if cur is None:
            fmap[key] = rp
        elif isinstance(cur, list):
            if rp not in cur:
                cur.append(rp)
        elif cur != rp:
            fmap[key] = [cur, rp]

    @staticmethod
    def _folded_discard(
        fmap: dict[str, str | list[str]], key: str, rp: str
    ) -> None:
        cur = fmap.get(key)
        if cur is None:
            return
        if isinstance(cur, str):
            if cur == rp:
                fmap.pop(key, None)
            return
        try:
            cur.remove(rp)
        except ValueError:
            return
        if not cur:
            fmap.pop(key, None)
        elif len(cur) == 1:
            fmap[key] = cur[0]

    @classmethod
    def build(
        cls,
        rel_paths: Iterable[str],
        *,
        cancel_event: threading.Event | None = None,
    ) -> _ParentScopedCaseIndex:
        idx = cls()
        by_parent = idx._by_parent
        get = by_parent.get
        if cancel_event is None:
            for rp in rel_paths:
                parent, _, _ = rp.rpartition("/")
                bucket = get(parent)
                if bucket is None:
                    by_parent[parent] = rp
                elif type(bucket) is dict:
                    bucket[rp] = None
                elif bucket != rp:
                    by_parent[parent] = {bucket: None, rp: None}
        else:
            is_set = cancel_event.is_set
            count = 0
            for rp in rel_paths:
                if (count & 4095) == 0 and is_set():
                    idx._cancelled = True
                    break
                count += 1
                parent, _, _ = rp.rpartition("/")
                bucket = get(parent)
                if bucket is None:
                    by_parent[parent] = rp
                elif type(bucket) is dict:
                    bucket[rp] = None
                elif bucket != rp:
                    by_parent[parent] = {bucket: None, rp: None}
            if is_set():
                idx._cancelled = True
        return idx

    def add(self, rel_path: str) -> None:
        parent, _, _ = rel_path.rpartition("/")
        bucket = self._by_parent.get(parent)
        if bucket is None:
            self._by_parent[parent] = rel_path
        elif type(bucket) is dict:
            bucket[rel_path] = None
        elif bucket != rel_path:
            self._by_parent[parent] = {bucket: None, rel_path: None}
        fmap = self._folded.get(parent)
        if fmap is not None:
            self._folded_insert(fmap, self._fold_leaf(parent, rel_path), rel_path)

    def move_many(self, pairs: Iterable[tuple[str, str]]) -> None:
        """Batch-update renamed ``(old_rel, new_rel)`` paths in O(N) time."""
        removed_by_parent: dict[str, set[str]] = {}
        added_by_parent: dict[str, list[str]] = {}
        for old_rel, new_rel in pairs:
            if old_rel == new_rel:
                continue
            old_parent, _, _ = old_rel.rpartition("/")
            new_parent, _, _ = new_rel.rpartition("/")
            removed_by_parent.setdefault(old_parent, set()).add(old_rel)
            added_by_parent.setdefault(new_parent, []).append(new_rel)
        for old_parent, rem_set in removed_by_parent.items():
            bucket = self._by_parent.get(old_parent)
            if bucket is None:
                pass
            elif isinstance(bucket, dict):
                for old_rel in rem_set:
                    bucket.pop(old_rel, None)
                if not bucket:
                    self._by_parent.pop(old_parent, None)
                elif len(bucket) == 1:
                    self._by_parent[old_parent] = next(iter(bucket))
            elif bucket in rem_set:
                self._by_parent.pop(old_parent, None)
            fmap = self._folded.get(old_parent)
            if fmap is not None:
                for old_rel in rem_set:
                    self._folded_discard(
                        fmap, self._fold_leaf(old_parent, old_rel), old_rel
                    )
                if not fmap:
                    self._folded.pop(old_parent, None)
        for new_parent, add_list in added_by_parent.items():
            bucket = self._by_parent.get(new_parent)
            for rp in add_list:
                if bucket is None:
                    bucket = rp
                    self._by_parent[new_parent] = rp
                elif isinstance(bucket, dict):
                    bucket[rp] = None
                elif bucket != rp:
                    bucket = {bucket: None, rp: None}
                    self._by_parent[new_parent] = bucket
            fmap = self._folded.get(new_parent)
            if fmap is not None:
                for rp in add_list:
                    self._folded_insert(fmap, self._fold_leaf(new_parent, rp), rp)

    def evict_parent(self, parent_rel: str) -> None:
        self._folded.pop(parent_rel, None)

    def _get_folded_for_parent(self, parent_rel: str) -> dict[str, str | list[str]] | None:
        folded = self._folded.get(parent_rel)
        if folded is not None:
            return folded
        bucket = self._by_parent.get(parent_rel)
        if not bucket:
            return None
        prefix_len = len(parent_rel) + 1 if parent_rel else 0
        if isinstance(bucket, str):
            leaf = bucket[prefix_len:] if prefix_len else bucket
            key = leaf.lower() if leaf.isascii() else _case_fold_1to1(leaf)
            fmap: dict[str, str | list[str]] = {key: bucket}
            self._folded[parent_rel] = fmap
            return fmap
        fmap = {}
        fget = fmap.get
        for rp in bucket:
            leaf = rp[prefix_len:] if prefix_len else rp
            key = leaf.lower() if leaf.isascii() else _case_fold_1to1(leaf)
            cur = fget(key)
            if cur is None:
                fmap[key] = rp
            elif isinstance(cur, list):
                cur.append(rp)
            else:
                fmap[key] = [cur, rp]
        self._folded[parent_rel] = fmap
        return fmap

    def pick_unique_candidate(
        self,
        parent_rel: str,
        leaf_name: str,
        rel_path: str,
        live_table: dict[str, object],
        current_entry_rels: set[str],
        claimed_rels: set[str],
        *,
        expected_folder_id: int | None = None,
        check_file_folder_id: bool = False,
        parent_id_map: dict[str, int | None] | None = None,
    ) -> str | None:
        """Pick a unique 1:1 case-only rename source within the exact same parent directory."""
        fmap = self._get_folded_for_parent(parent_rel)
        if not fmap:
            return None
        key = leaf_name.lower() if leaf_name.isascii() else _case_fold_1to1(leaf_name)
        hit = fmap.get(key)
        if hit is None:
            return None
        if isinstance(hit, str):
            if hit == rel_path or hit in current_entry_rels or hit in claimed_rels:
                return None
            info = live_table.get(hit)
            if info is None:
                return None
            if check_file_folder_id and info[4] != expected_folder_id:  # type: ignore[index]
                return None
            if parent_id_map is not None and parent_id_map.get(hit) != expected_folder_id:
                return None
            return hit
        matched: list[str] = []
        for cand in hit:
            if cand == rel_path or cand in current_entry_rels or cand in claimed_rels:
                continue
            info = live_table.get(cand)
            if info is None:
                continue
            if check_file_folder_id and info[4] != expected_folder_id:  # type: ignore[index]
                continue
            if parent_id_map is not None and parent_id_map.get(cand) != expected_folder_id:
                continue
            matched.append(cand)
        if len(matched) == 1:
            return matched[0]
        return None


def _safe_is_dir(path: Path) -> bool:
    if not safe_path_exists(path):
        return False
    return _fs_safe_is_dir(path)


def _canonical_dir_identity(
    path: Path, *, case_insensitive: bool
) -> tuple[str | None, tuple[int, int] | None]:
    """Return ``(canonical_realpath_key, (st_dev, st_ino))`` following junctions/reparse points."""
    real_key: str | None = None
    inode_key: tuple[int, int] | None = None
    try:
        resolved = safe_realpath(path)
        norm = os.path.normpath(resolved)
        real_key = norm.casefold() if case_insensitive else norm
    except OSError:
        real_key = None
    try:
        st = safe_stat(path)
        if st.st_ino != 0:
            inode_key = (st.st_dev, st.st_ino)
    except OSError:
        inode_key = None
    return real_key, inode_key


def _collect_ancestor_dir_identities(
    root_path: Path,
    dir_rel: str,
    *,
    case_insensitive: bool,
) -> tuple[frozenset[str], frozenset[tuple[int, int]], bool, str]:
    """Walk ``root_path`` and every prefix of ``dir_rel`` to detect symlink/junction loops.

    Returns ``(anc_reals, anc_inodes, is_loop_or_symlink, loop_target_desc)`` where
    ``anc_reals`` / ``anc_inodes`` include ``root_path``, all intermediate parents,
    and ``target_dir`` itself when ``is_loop_or_symlink`` is ``False``.
    """
    reals: set[str] = set()
    inodes: set[tuple[int, int]] = set()
    r_real, r_inode = _canonical_dir_identity(root_path, case_insensitive=case_insensitive)
    if r_real is not None:
        reals.add(r_real)
    if r_inode is not None:
        inodes.add(r_inode)

    parts = [p for p in dir_rel.strip("/").split("/") if p]
    cur = root_path
    for part in parts:
        cur = cur / part
        try:
            if os.path.islink(to_fs_path(cur)):
                return frozenset(reals), frozenset(inodes), True, "symlink"
        except OSError:
            pass
        c_real, c_inode = _canonical_dir_identity(cur, case_insensitive=case_insensitive)
        if (c_real is not None and c_real in reals) or (
            c_inode is not None and c_inode in inodes
        ):
            return (
                frozenset(reals),
                frozenset(inodes),
                True,
                str(c_real or c_inode),
            )
        if c_real is not None:
            reals.add(c_real)
        if c_inode is not None:
            inodes.add(c_inode)
    return frozenset(reals), frozenset(inodes), False, ""


@dataclass(frozen=True, slots=True)
class _FailureProtectionIndex:
    """Pre-indexed O(depth) matcher for failure-protected file and folder paths."""

    case_insensitive: bool
    protect_all_files: bool
    protect_all_folders: bool
    exact_set: frozenset[str]
    prefix_set: frozenset[str]
    all_protected: frozenset[str]
    ancestor_set: frozenset[str]
    visited_exact_dirs: frozenset[str] = frozenset()

    @classmethod
    def build(
        cls,
        failed_prefixes: Iterable[str],
        failed_rel_paths: Iterable[str] = (),
        *,
        case_insensitive: bool = False,
        visited_exact_dirs: Iterable[str] = (),
    ) -> _FailureProtectionIndex:
        protect_all_files = False
        protect_all_folders = False
        prefix_items: set[str] = set()
        exact_items: set[str] = set()

        for raw in failed_prefixes:
            norm = raw.strip("/")
            if not norm:
                protect_all_files = True
                protect_all_folders = True
            else:
                prefix_items.add(_case_fold_1to1(norm) if case_insensitive else norm)

        for raw in failed_rel_paths:
            norm = raw.strip("/")
            if not norm:
                protect_all_folders = True
            else:
                exact_items.add(_case_fold_1to1(norm) if case_insensitive else norm)

        all_items = prefix_items | exact_items
        ancestors: set[str] = set()
        if not protect_all_folders:
            for item in all_items:
                idx = item.rfind("/")
                while idx > 0:
                    anc = item[:idx]
                    if anc in ancestors:
                        break
                    ancestors.add(anc)
                    idx = item.rfind("/", 0, idx)

        return cls(
            case_insensitive=case_insensitive,
            protect_all_files=protect_all_files,
            protect_all_folders=protect_all_folders,
            exact_set=frozenset(exact_items),
            prefix_set=frozenset(prefix_items),
            all_protected=frozenset(all_items),
            ancestor_set=frozenset(ancestors),
            visited_exact_dirs=frozenset(
                p.strip("/") for p in visited_exact_dirs if p.strip("/")
            ),
        )

    def is_file_protected(self, rel_path: str) -> bool:
        if self.protect_all_files:
            return True
        if not self.exact_set and not self.prefix_set:
            return False
        norm = rel_path.strip("/")
        if not norm:
            return False
        rp = _case_fold_1to1(norm) if self.case_insensitive else norm
        if rp in self.exact_set:
            return True
        if norm not in self.visited_exact_dirs and rp in self.prefix_set:
            return True
        if not self.prefix_set:
            return False
        idx = norm.rfind("/")
        while idx > 0:
            exact_anc = norm[:idx]
            if exact_anc not in self.visited_exact_dirs:
                anc_key = (
                    _case_fold_1to1(exact_anc) if self.case_insensitive else exact_anc
                )
                if anc_key in self.prefix_set:
                    return True
            idx = norm.rfind("/", 0, idx)
        return False

    def is_folder_protected(self, rel_path: str) -> bool:
        if self.protect_all_folders:
            return True
        if not self.all_protected:
            return False
        norm = rel_path.strip("/")
        if not norm:
            return False
        rp = _case_fold_1to1(norm) if self.case_insensitive else norm
        if rp in self.all_protected or rp in self.ancestor_set:
            return True
        idx = rp.rfind("/")
        while idx > 0:
            if rp[:idx] in self.all_protected:
                return True
            idx = rp.rfind("/", 0, idx)
        return False

_SUBTYPE_BITS: dict[str, int] = {
    "PCM_S8": 8,
    "PCM_U8": 8,
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
    "FLOAT": 32,
    "DOUBLE": 64,
    "ALAW": 8,
    "ULAW": 8,
}


SCAN_ERROR_CATEGORIES: dict[str, str] = {
    "corrupt_header": "格式/损坏",
    "unsupported_format": "暂不支持格式",
    "empty_file": "空文件",
    "permission_denied": "权限/占用",
    "path_too_long": "路径过长",
    "video_probe_failed": "视频解析失败",
    "dir_read_failed": "目录读取失败",
    "stat_failed": "属性读取失败",
    "dir_skipped": "跳过目录",
    "unknown": "其他异常",
}

_MAX_RAW_ERROR_CHARS = 1000
_ERROR_FLUSH_BATCH_SIZE = 200
_INSPECT_TLS = threading.local()


@dataclass(frozen=True, slots=True)
class ScanProgress:
    root_id: int
    scanned: int
    added: int
    updated: int
    skipped: int
    errors: int
    current_dir: str
    status: str  # scanning | paused | completed | cancelled | offline


@dataclass(frozen=True, slots=True)
class ScanReport:
    root_id: int
    scanned: int
    added: int
    updated: int
    skipped: int
    removed: int
    errors: int
    status: str
    skipped_dirs: int = 0
    skip_reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RetryErrorsReport:
    attempted: int
    recovered: int
    cleaned: int
    still_failed: int
    skipped_offline: int
    files_indexed: int = 0
    analyzed: bool = False


@dataclass(frozen=True, slots=True)
class _PendingScanError:
    root_id: int
    rel_path: str
    filename: str
    entry_type: str  # 'file' | 'dir'
    stage: str  # 'scandir' | 'entry' | 'stat' | 'inspect_audio' | 'inspect_video' | 'skip_dir'
    error_code: str
    error_message: str
    raw_error: str
    size_bytes: int
    mtime_ns: int
    seen_at: float


def _format_raw_error(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".strip()
    if len(text) > _MAX_RAW_ERROR_CHARS:
        return text[: _MAX_RAW_ERROR_CHARS - 1] + "…"
    return text


def _classify_scan_exception(
    exc: BaseException,
    *,
    stage: str,
    path: Path,
    size_bytes: int = 0,
) -> tuple[str, str, str]:
    """Map an exception raised during scanning into ``(error_code, zh_message, raw_error)``."""
    raw = _format_raw_error(exc)
    if size_bytes == 0 and stage in ("inspect_audio", "inspect_video"):
        return "empty_file", "文件大小为 0 字节，无有效音视频数据", raw

    winerr = getattr(exc, "winerror", None)
    err_no = getattr(exc, "errno", None)
    if isinstance(exc, PermissionError) or winerr in (5, 32, 33):
        return "permission_denied", "文件或目录无读取权限，或正被其他程序占用锁定", raw
    if winerr == 206 or err_no == errno.ENAMETOOLONG:
        return (
            "path_too_long",
            f"完整路径过长（{len(str(path))} 字符），系统拒绝访问",
            raw,
        )

    if stage in ("inspect_audio", "inspect_video") and not isinstance(exc, OSError):
        low_msg = str(exc).lower()
        if any(
            kw in low_msg
            for kw in (
                "system error",
                "permission denied",
                "access is denied",
                "sharing violation",
            )
        ):
            try:
                with safe_open(path, "rb"):
                    pass
            except OSError as probe_exc:
                p_winerr = getattr(probe_exc, "winerror", None)
                p_errno = getattr(probe_exc, "errno", None)
                if isinstance(probe_exc, PermissionError) or p_winerr in (5, 32, 33):
                    return (
                        "permission_denied",
                        "文件或目录无读取权限，或正被其他程序占用锁定",
                        f"{raw} [{_format_raw_error(probe_exc)}]",
                    )
                if p_winerr == 206 or p_errno == errno.ENAMETOOLONG:
                    return (
                        "path_too_long",
                        f"完整路径过长（{len(str(path))} 字符），系统拒绝访问",
                        raw,
                    )

    if stage == "scandir":
        return "dir_read_failed", f"无法打开或枚举目录：{exc}", raw
    if stage in ("entry", "stat"):
        return "stat_failed", f"无法读取文件或目录属性：{exc}", raw
    if stage == "inspect_video":
        return "video_probe_failed", f"视频容器或音轨解析失败：{exc}", raw
    if stage == "inspect_audio":
        low = str(exc).lower()
        known_audio_ext = path.suffix.lower() in AUDIO_EXTENSIONS
        if (
            isinstance(exc, DecodeError)
            or any(
                kw in low
                for kw in (
                    "has no fmt",
                    "has no data",
                    "shorter than",
                    "truncated",
                    "corrupt",
                    "not a riff",
                    "not wave",
                    "inconsistent with the format",
                    "zero channels",
                    "invalid sample rate",
                )
            )
            or (
                known_audio_ext
                and not isinstance(exc, UnsupportedFormatError)
                and any(
                    kw in low
                    for kw in (
                        "format not recognised",
                        "file contains data in an unknown format",
                    )
                )
            )
        ):
            return "corrupt_header", f"音频文件头损坏、截断或缺少数据块：{exc}", raw
        unsupported_kws = (
            ("unsupported", "not supported", "unknown subformat", "rifx")
            if known_audio_ext
            else (
                "unsupported",
                "not supported",
                "format not recognised",
                "unknown format",
                "unknown subformat",
                "rifx",
            )
        )
        if isinstance(exc, UnsupportedFormatError) or any(kw in low for kw in unsupported_kws):
            return "unsupported_format", f"音频编码或容器格式暂不支持：{exc}", raw
        return "corrupt_header", f"无法解析音频文件头或内容已损坏：{exc}", raw

    return "unknown", f"扫描处理异常：{exc}", raw


class LibraryScanner:
    """Walks a root directory and incrementally updates SQLite + FTS5."""

    def __init__(self, db_path: str | Path, *, include_videos: bool = True) -> None:
        self.db_path = Path(db_path)
        self._include_videos = bool(include_videos)
        self._pause_clear = threading.Event()
        self._pause_clear.set()  # set => running, clear => paused
        self._cancel = threading.Event()

    def pause(self) -> None:
        self._pause_clear.clear()

    def resume(self) -> None:
        self._pause_clear.set()

    def cancel(self) -> None:
        self._cancel.set()
        self._pause_clear.set()

    @property
    def is_paused(self) -> bool:
        return not self._pause_clear.is_set()

    def scan_root(
        self,
        root_id: int,
        *,
        on_progress: Callable[[ScanProgress], None] | None = None,
    ) -> ScanReport:
        self._cancel.clear()
        self._pause_clear.set()
        conn = open_connection(self.db_path)
        try:
            ensure_schema(conn)
            row = conn.execute("SELECT * FROM roots WHERE id = ?", (root_id,)).fetchone()
            if row is None:
                raise ValueError(f"Unknown root_id: {root_id}")
            root_path = Path(str(row["path"]))
            root_label = str(row["label"])

            if not _safe_is_dir(root_path):
                conn.execute(
                    "UPDATE roots SET is_online = 0, status = 'offline' WHERE id = ?",
                    (root_id,),
                )
                conn.commit()
                if on_progress:
                    on_progress(
                        ScanProgress(root_id, 0, 0, 0, 0, 0, str(root_path), "offline")
                    )
                return ScanReport(root_id, 0, 0, 0, 0, 0, 0, "offline")

            conn.execute(
                "UPDATE roots SET is_online = 1, status = 'scanning' WHERE id = ?",
                (root_id,),
            )
            conn.commit()
            repair_fts_stat1_if_poisoned(conn)
            fts_stat_est = fts_stat1_row_estimate(conn)

            case_insensitive = _is_case_insensitive_fs()
            existing = _load_existing_files(conn, root_id)
            existing_ci = (
                _ParentScopedCaseIndex.build(existing, cancel_event=self._cancel)
                if case_insensitive
                else None
            )
            folders_by_rel, folder_parent_by_rel = _load_existing_folders(conn, root_id)
            folders_ci = (
                _ParentScopedCaseIndex.build(folders_by_rel, cancel_event=self._cancel)
                if case_insensitive and not self._cancel.is_set()
                else None
            )
            seen_rel_paths: set[str] = set()
            failed_prefixes: set[str] = set()
            protected_prefixes: set[str] = set()
            failed_rel_paths: set[str] = set()
            skip_reasons: list[str] = []
            skipped_dirs = 0
            pending_rows: list[_ScannedFile] = []
            pending_case_renames: list[tuple[int, int | None, str, str]] = []
            pending_errors: list[_PendingScanError] = []
            current_error_rels: set[str] = set()
            scan_err_index = _RootScanErrorIndex.load(
                conn, root_id, case_insensitive=case_insensitive
            )
            existing_error_rels = set(scan_err_index.all_raw_rels())
            visited_exact_dirs: set[str] = set()
            resolved_ok_rels: set[str] = set()

            def record_scan_error(
                *,
                rel_path_val: str,
                filename_val: str,
                entry_type: str,
                stage: str,
                error_code: str,
                error_message: str,
                raw_error: str,
                size_bytes: int = 0,
                mtime_ns: int = 0,
            ) -> None:
                current_error_rels.add(rel_path_val)
                scan_err_index.add(rel_path_val, entry_type)
                pending_errors.append(
                    _PendingScanError(
                        root_id=root_id,
                        rel_path=rel_path_val,
                        filename=filename_val,
                        entry_type=entry_type,
                        stage=stage,
                        error_code=error_code,
                        error_message=error_message,
                        raw_error=raw_error,
                        size_bytes=int(size_bytes),
                        mtime_ns=int(mtime_ns),
                        seen_at=time.time(),
                    )
                )
                if len(pending_errors) >= _ERROR_FLUSH_BATCH_SIZE:
                    _flush_scan_errors(conn, pending_errors)
                    pending_errors.clear()

            scanned = added = updated = skipped = errors = 0
            written_flushed = 0
            last_fts_analyze_written = 0
            next_fts_analyze_at = _next_fts_analyze_target(0, fts_stat_est=fts_stat_est)
            root_went_offline = False
            last_progress_at = 0.0
            root_real, root_inode = _canonical_dir_identity(
                root_path, case_insensitive=case_insensitive
            )
            init_reals = frozenset({root_real}) if root_real is not None else frozenset()
            init_inodes = frozenset({root_inode}) if root_inode is not None else frozenset()
            queue: deque[
                tuple[Path, str, int | None, int, frozenset[str], frozenset[tuple[int, int]]]
            ] = deque([(root_path, "", None, 0, init_reals, init_inodes)])

            def emit_progress(cur_dir_str: str, *, force: bool = False) -> None:
                nonlocal last_progress_at
                if on_progress is None:
                    return
                now_mono = time.monotonic()
                if (
                    not force
                    and scanned != 1
                    and (now_mono - last_progress_at) < _PROGRESS_INTERVAL_SEC
                ):
                    return
                last_progress_at = now_mono
                on_progress(
                    ScanProgress(
                        root_id,
                        scanned,
                        added,
                        updated,
                        skipped,
                        errors,
                        cur_dir_str,
                        "scanning",
                    )
                )

            while queue:
                if self._cancel.is_set() or root_went_offline:
                    break
                self._wait_if_paused(
                    conn,
                    root_id,
                    on_progress,
                    scanned,
                    added,
                    updated,
                    skipped,
                    errors,
                    str(queue[0][0]),
                )
                if self._cancel.is_set():
                    break

                cur_dir, cur_rel, cur_folder_id, depth, anc_reals, anc_inodes = queue.popleft()
                try:
                    with safe_scandir(cur_dir) as it:
                        entries = list(it)
                except OSError as exc:
                    errors += 1
                    failed_prefixes.add(cur_rel)
                    if not safe_path_exists(root_path):
                        root_went_offline = True
                        break
                    code, msg, raw_err = _classify_scan_exception(
                        exc, stage="scandir", path=cur_dir
                    )
                    record_scan_error(
                        rel_path_val=cur_rel,
                        filename_val=cur_dir.name or root_label,
                        entry_type="dir",
                        stage="scandir",
                        error_code=code,
                        error_message=msg,
                        raw_error=raw_err,
                    )
                    continue

                allowed_exts = MEDIA_EXTENSIONS if self._include_videos else AUDIO_EXTENSIONS
                visited_exact_dirs.add(cur_rel.strip("/"))
                current_entry_rels = {
                    f"{cur_rel}/{entry.name}" if cur_rel else entry.name for entry in entries
                }
                subdirs: list[
                    tuple[os.DirEntry[str], str | None, tuple[int, int] | None]
                ] = []
                audio_entries: list[os.DirEntry[str]] = []
                live_dir_rels: set[str] = set()
                live_file_rels: set[str] = set()
                for entry in entries:
                    entry_rel = f"{cur_rel}/{entry.name}" if cur_rel else entry.name
                    try:
                        if entry.is_symlink():
                            continue
                        if _is_ignored_temp_name(entry.name):
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            live_dir_rels.add(entry_rel)
                            if depth + 1 > MAX_SCAN_DEPTH:
                                protected_prefixes.add(entry_rel)
                                skipped_dirs += 1
                                reason = f"超过最大扫描深度({MAX_SCAN_DEPTH}): {entry_rel}"
                                if len(skip_reasons) < _MAX_SKIP_REASONS:
                                    skip_reasons.append(reason)
                                _logger.warning("扫描跳过深层目录（保留既有索引）：%s", reason)
                                record_scan_error(
                                    rel_path_val=entry_rel,
                                    filename_val=entry.name,
                                    entry_type="dir",
                                    stage="skip_dir",
                                    error_code="dir_skipped",
                                    error_message=(
                                        f"超过最大扫描深度（{MAX_SCAN_DEPTH} 层），已跳过此目录"
                                    ),
                                    raw_error=f"depth={depth + 1} > MAX_SCAN_DEPTH={MAX_SCAN_DEPTH}",
                                )
                                continue
                            sub_real, sub_inode = _canonical_dir_identity(
                                Path(strip_extended_prefix(entry.path)),
                                case_insensitive=case_insensitive,
                            )
                            if (sub_real is not None and sub_real in anc_reals) or (
                                sub_inode is not None and sub_inode in anc_inodes
                            ):
                                protected_prefixes.add(entry_rel)
                                skipped_dirs += 1
                                reason = f"检测到目录环路: {entry_rel}"
                                if len(skip_reasons) < _MAX_SKIP_REASONS:
                                    skip_reasons.append(reason)
                                _logger.warning("扫描跳过环路目录（保留既有索引）：%s", reason)
                                record_scan_error(
                                    rel_path_val=entry_rel,
                                    filename_val=entry.name,
                                    entry_type="dir",
                                    stage="skip_dir",
                                    error_code="dir_skipped",
                                    error_message="检测到目录环路（符号链接/联接点循环引用），已跳过",
                                    raw_error=f"loop_target={sub_real or sub_inode}",
                                )
                                continue
                            subdirs.append((entry, sub_real, sub_inode))
                        elif entry.is_file(follow_symlinks=False):
                            live_file_rels.add(entry_rel)
                            ext = Path(entry.name).suffix.lower()
                            if ext in allowed_exts:
                                audio_entries.append(entry)
                    except OSError as exc:
                        live_dir_rels.add(entry_rel)
                        errors += 1
                        failed_rel_paths.add(entry_rel)
                        failed_prefixes.add(entry_rel)
                        if not safe_path_exists(root_path):
                            root_went_offline = True
                            break
                        code, msg, raw_err = _classify_scan_exception(
                            exc,
                            stage="entry",
                            path=Path(strip_extended_prefix(entry.path)),
                        )
                        record_scan_error(
                            rel_path_val=entry_rel,
                            filename_val=entry.name,
                            entry_type="file",
                            stage="entry",
                            error_code=code,
                            error_message=msg,
                            raw_error=raw_err,
                        )

                if root_went_offline:
                    break

                err_renames = scan_err_index.reconcile_parent_case_renames(
                    cur_rel,
                    current_entry_rels=current_entry_rels,
                    live_dir_rels=live_dir_rels,
                    live_file_rels=live_file_rels,
                )
                if err_renames:
                    if pending_errors:
                        _flush_scan_errors(conn, pending_errors)
                        pending_errors.clear()
                    with conn:
                        _apply_scan_error_renames_in_tx(conn, root_id, err_renames)
                    for old_rp, new_rp, _new_leaf in err_renames:
                        existing_error_rels.discard(old_rp)
                        existing_error_rels.add(new_rp)

                subdirs.sort(key=lambda item: natural_sort_key(item[0].name))
                audio_entries.sort(key=lambda e: natural_sort_key(e.name))
                missing_subs: list[tuple[os.DirEntry[str], str]] = []
                case_renamed_subs: list[tuple[os.DirEntry[str], str, str, int]] = []
                claimed_folder_rels: set[str] = set()
                for sub, _sub_real, _sub_inode in subdirs:
                    sub_rel = f"{cur_rel}/{sub.name}" if cur_rel else sub.name
                    if sub_rel in folders_by_rel:
                        claimed_folder_rels.add(sub_rel)
                        continue
                    if folders_ci is not None:
                        old_sub_rel = folders_ci.pick_unique_candidate(
                            cur_rel,
                            sub.name,
                            sub_rel,
                            folders_by_rel,
                            current_entry_rels,
                            claimed_folder_rels,
                            expected_folder_id=cur_folder_id,
                            parent_id_map=folder_parent_by_rel,
                        )
                        if old_sub_rel is not None:
                            claimed_folder_rels.add(old_sub_rel)
                            case_renamed_subs.append(
                                (sub, old_sub_rel, sub_rel, folders_by_rel[old_sub_rel])
                            )
                            continue
                    missing_subs.append((sub, sub_rel))

                if case_renamed_subs or missing_subs:
                    committed_renames: list[
                        tuple[str, str, int, int, dict[str, tuple[str, int]], dict[str, str]]
                    ] = []
                    committed_inserts: list[tuple[str, int]] = []
                    with conn:
                        for sub, old_sub_rel, sub_rel, fid in case_renamed_subs:
                            actual_fid, ren_folders, ren_files = _rename_folder_in_place(
                                conn, root_id, fid, cur_folder_id, old_sub_rel, sub_rel, sub.name
                            )
                            committed_renames.append(
                                (old_sub_rel, sub_rel, fid, actual_fid, ren_folders, ren_files)
                            )
                        for sub, sub_rel in missing_subs:
                            new_fid = _insert_folder(
                                conn, root_id, cur_folder_id, sub_rel, sub.name
                            )
                            committed_inserts.append((sub_rel, new_fid))

                    folder_moves: list[tuple[str, str]] = []
                    file_moves: list[tuple[str, str]] = []
                    for (
                        old_sub_rel,
                        sub_rel,
                        orig_fid,
                        actual_fid,
                        ren_folders,
                        ren_files,
                    ) in committed_renames:
                        if actual_fid == orig_fid:
                            folders_by_rel.pop(old_sub_rel, None)
                            folder_parent_by_rel.pop(old_sub_rel, None)
                            folder_moves.append((old_sub_rel, sub_rel))
                        elif folders_ci is not None:
                            folders_ci.add(sub_rel)
                        folders_by_rel[sub_rel] = actual_fid
                        folder_parent_by_rel[sub_rel] = cur_folder_id
                        for old_desc_rel, (new_desc_rel, desc_fid) in ren_folders.items():
                            folders_by_rel.pop(old_desc_rel, None)
                            desc_pid = folder_parent_by_rel.pop(old_desc_rel, None)
                            folders_by_rel[new_desc_rel] = desc_fid
                            folder_parent_by_rel[new_desc_rel] = desc_pid
                            folder_moves.append((old_desc_rel, new_desc_rel))
                        for old_file_rel, new_file_rel in ren_files.items():
                            info = existing.pop(old_file_rel, None)
                            if info is not None:
                                existing[new_file_rel] = info
                                file_moves.append((old_file_rel, new_file_rel))
                    if folders_ci is not None and folder_moves:
                        folders_ci.move_many(folder_moves)
                    if existing_ci is not None and file_moves:
                        existing_ci.move_many(file_moves)
                    for sub_rel, new_fid in committed_inserts:
                        folders_by_rel[sub_rel] = new_fid
                        folder_parent_by_rel[sub_rel] = cur_folder_id
                        if folders_ci is not None:
                            folders_ci.add(sub_rel)

                for sub, sub_real, sub_inode in subdirs:
                    sub_rel = f"{cur_rel}/{sub.name}" if cur_rel else sub.name
                    next_reals = anc_reals | ({sub_real} if sub_real is not None else set())
                    next_inodes = anc_inodes | ({sub_inode} if sub_inode is not None else set())
                    queue.append(
                        (
                            Path(strip_extended_prefix(sub.path)),
                            sub_rel,
                            folders_by_rel[sub_rel],
                            depth + 1,
                            next_reals,
                            next_inodes,
                        )
                    )

                for entry in audio_entries:
                    if self._cancel.is_set() or root_went_offline:
                        break
                    self._wait_if_paused(
                        conn,
                        root_id,
                        on_progress,
                        scanned,
                        added,
                        updated,
                        skipped,
                        errors,
                        str(cur_dir),
                    )
                    if self._cancel.is_set():
                        break

                    scanned += 1
                    rel_path = f"{cur_rel}/{entry.name}" if cur_rel else entry.name
                    seen_rel_paths.add(rel_path)

                    prev = existing.get(rel_path)
                    matched_existing_rel: str | None = rel_path if prev is not None else None
                    case_renamed = False
                    if prev is None and existing_ci is not None:
                        old_rel = existing_ci.pick_unique_candidate(
                            cur_rel,
                            entry.name,
                            rel_path,
                            existing,
                            current_entry_rels,
                            seen_rel_paths,
                            expected_folder_id=cur_folder_id,
                            check_file_folder_id=True,
                        )
                        if old_rel is not None:
                            prev = existing[old_rel]
                            matched_existing_rel = old_rel
                            case_renamed = True
                    if matched_existing_rel is not None:
                        seen_rel_paths.add(matched_existing_rel)

                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError as exc:
                        errors += 1
                        failed_rel_paths.add(rel_path)
                        if matched_existing_rel is not None:
                            failed_rel_paths.add(matched_existing_rel)
                        if not safe_path_exists(root_path):
                            root_went_offline = True
                            break
                        code, msg, raw_err = _classify_scan_exception(
                            exc,
                            stage="stat",
                            path=Path(strip_extended_prefix(entry.path)),
                        )
                        record_scan_error(
                            rel_path_val=rel_path,
                            filename_val=entry.name,
                            entry_type="file",
                            stage="stat",
                            error_code=code,
                            error_message=msg,
                            raw_error=raw_err,
                        )
                        continue

                    needs_video_reprobe = (
                        prev is not None
                        and Path(entry.name).suffix.lower() in VIDEO_EXTENSIONS
                        and prev[5] < VIDEO_PROBE_VERSION
                    )
                    if (
                        prev is not None
                        and prev[1] == st.st_size
                        and prev[2] == st.st_mtime_ns
                        and prev[3] == 1
                        and prev[4] == cur_folder_id
                        and not needs_video_reprobe
                    ):
                        if rel_path in existing_error_rels:
                            resolved_ok_rels.add(rel_path)
                        if case_renamed:
                            pending_case_renames.append(
                                (prev[0], cur_folder_id, rel_path, entry.name)
                            )
                            updated += 1
                        else:
                            skipped += 1
                    else:
                        clean_entry_path = Path(strip_extended_prefix(entry.path))
                        _INSPECT_TLS.last_error = None
                        record = _inspect_audio_file(
                            clean_entry_path,
                            root_id=root_id,
                            folder_id=cur_folder_id,
                            rel_path=rel_path,
                            root_label=root_label,
                            size_bytes=st.st_size,
                            mtime_ns=st.st_mtime_ns,
                            existing_id=None if prev is None else prev[0],
                            invalidate_waveform_cache=needs_video_reprobe,
                        )
                        err_detail = getattr(_INSPECT_TLS, "last_error", None)
                        _INSPECT_TLS.last_error = None
                        if record is None:
                            errors += 1
                            if matched_existing_rel is not None:
                                failed_rel_paths.add(matched_existing_rel)
                            if not safe_path_exists(root_path):
                                failed_rel_paths.add(rel_path)
                                root_went_offline = True
                                break
                            if err_detail is not None:
                                stage_name, code, msg, raw_err = err_detail
                            else:
                                stage_name, code, msg, raw_err = (
                                    "inspect_audio",
                                    "unknown",
                                    "无法解析该文件",
                                    "",
                                )
                            record_scan_error(
                                rel_path_val=rel_path,
                                filename_val=entry.name,
                                entry_type="file",
                                stage=stage_name,
                                error_code=code,
                                error_message=msg,
                                raw_error=raw_err,
                                size_bytes=st.st_size,
                                mtime_ns=st.st_mtime_ns,
                            )
                        else:
                            if rel_path in existing_error_rels:
                                resolved_ok_rels.add(rel_path)
                            if prev is None:
                                added += 1
                            else:
                                updated += 1
                            pending_rows.append(record)

                    if len(pending_case_renames) >= BATCH_SIZE:
                        _flush_case_renames(conn, root_id, pending_case_renames)
                        written_flushed += len(pending_case_renames)
                        pending_case_renames.clear()
                    if len(pending_rows) >= BATCH_SIZE:
                        _flush_batch(conn, pending_rows)
                        written_flushed += len(pending_rows)
                        pending_rows.clear()
                        if pending_errors:
                            _flush_scan_errors(conn, pending_errors)
                            pending_errors.clear()
                        if written_flushed >= next_fts_analyze_at:
                            if refresh_fts_stats(conn):
                                last_fts_analyze_written = written_flushed
                                fts_stat_est = fts_stat1_row_estimate(conn)
                            next_fts_analyze_at = _next_fts_analyze_target(
                                written_flushed, fts_stat_est=fts_stat_est
                            )
                        emit_progress(str(cur_dir))
                    elif scanned == 1 or (on_progress is not None and scanned % 500 == 0):
                        emit_progress(str(cur_dir), force=(scanned == 1))

                if folders_ci is not None:
                    folders_ci.evict_parent(cur_rel)
                if existing_ci is not None:
                    existing_ci.evict_parent(cur_rel)
                if on_progress and audio_entries and not root_went_offline:
                    emit_progress(str(cur_dir))

            if pending_case_renames:
                _flush_case_renames(conn, root_id, pending_case_renames)
                written_flushed += len(pending_case_renames)
                pending_case_renames.clear()
            if pending_rows:
                _flush_batch(conn, pending_rows)
                written_flushed += len(pending_rows)
                pending_rows.clear()
            if pending_errors:
                _flush_scan_errors(conn, pending_errors)
                pending_errors.clear()
            if written_flushed > last_fts_analyze_written and (
                (fts_stat_est < FTS_STAT1_POISON_THRESHOLD and written_flushed >= 500)
                or written_flushed >= max(5_000, len(existing) // 10)
            ):
                if refresh_fts_stats(conn):
                    last_fts_analyze_written = written_flushed
                    fts_stat_est = fts_stat1_row_estimate(conn)

            if root_went_offline:
                if resolved_ok_rels:
                    _delete_scan_errors_by_rels(conn, root_id, resolved_ok_rels)
                _recompute_counts(conn, root_id, prune_empty=False)
                conn.execute(
                    "UPDATE roots SET is_online = 0, status = 'offline' WHERE id = ?",
                    (root_id,),
                )
                conn.commit()
                if on_progress:
                    on_progress(
                        ScanProgress(
                            root_id,
                            scanned,
                            added,
                            updated,
                            skipped,
                            errors,
                            str(root_path),
                            "offline",
                        )
                    )
                return ScanReport(
                    root_id=root_id,
                    scanned=scanned,
                    added=added,
                    updated=updated,
                    skipped=skipped,
                    removed=0,
                    errors=errors,
                    status="offline",
                    skipped_dirs=skipped_dirs,
                    skip_reasons=tuple(skip_reasons),
                )

            protection = _FailureProtectionIndex.build(
                failed_prefixes | protected_prefixes,
                failed_rel_paths,
                case_insensitive=case_insensitive,
                visited_exact_dirs=visited_exact_dirs,
            )
            removed = 0
            if not self._cancel.is_set():
                missing_ids = [
                    info[0]
                    for rp, info in existing.items()
                    if rp not in seen_rel_paths and not protection.is_file_protected(rp)
                ]
                if missing_ids:
                    step = _safe_var_chunk_size(conn)
                    for i in range(0, len(missing_ids), step):
                        chunk = missing_ids[i : i + step]
                        placeholders = ",".join("?" for _ in chunk)
                        conn.execute(f"DELETE FROM files WHERE id IN ({placeholders})", chunk)
                    removed = len(missing_ids)
                stale_error_rels = [
                    rp
                    for rp in (existing_error_rels - current_error_rels)
                    if not protection.is_file_protected(rp)
                ]
                if stale_error_rels:
                    _delete_scan_errors_by_rels(conn, root_id, stale_error_rels)
            elif resolved_ok_rels:
                _delete_scan_errors_by_rels(conn, root_id, resolved_ok_rels)

            if on_progress is not None and not self._cancel.is_set():
                on_progress(
                    ScanProgress(
                        root_id,
                        scanned,
                        added,
                        updated,
                        skipped,
                        errors,
                        str(root_path),
                        "finalizing",
                    )
                )

            can_prune_empty = (
                not self._cancel.is_set()
                and errors == 0
                and not failed_prefixes
                and not failed_rel_paths
            )
            _recompute_counts(
                conn,
                root_id,
                prune_empty=can_prune_empty,
                protection=protection,
                case_insensitive=case_insensitive,
            )
            final_status = "cancelled" if self._cancel.is_set() else "idle"
            conn.execute(
                "UPDATE roots SET status = ?, last_scan_at = ? WHERE id = ?",
                (final_status, time.time(), root_id),
            )
            conn.commit()
            report_status = "cancelled" if self._cancel.is_set() else "completed"
            if on_progress:
                on_progress(
                    ScanProgress(
                        root_id,
                        scanned,
                        added,
                        updated,
                        skipped,
                        errors,
                        str(root_path),
                        report_status,
                    )
                )
            return ScanReport(
                root_id=root_id,
                scanned=scanned,
                added=added,
                updated=updated,
                skipped=skipped,
                removed=removed,
                errors=errors,
                status=report_status,
                skipped_dirs=skipped_dirs,
                skip_reasons=tuple(skip_reasons),
            )
        finally:
            conn.close()

    def _wait_if_paused(
        self,
        conn: sqlite3.Connection,
        root_id: int,
        on_progress: Callable[[ScanProgress], None] | None,
        scanned: int,
        added: int,
        updated: int,
        skipped: int,
        errors: int,
        current_dir: str,
    ) -> None:
        if self._pause_clear.is_set():
            return
        conn.execute("UPDATE roots SET status = 'paused' WHERE id = ?", (root_id,))
        conn.commit()
        if on_progress:
            on_progress(
                ScanProgress(root_id, scanned, added, updated, skipped, errors, current_dir, "paused")
            )
        self._pause_clear.wait()
        if not self._cancel.is_set():
            conn.execute("UPDATE roots SET status = 'scanning' WHERE id = ?", (root_id,))
            conn.commit()

    def retry_scan_errors(
        self,
        *,
        root_id: int | None = None,
        error_ids: list[int] | None = None,
        error_code: str | None = None,
        ignored_only: bool = False,
        include_ignored: bool = False,
        search: str = "",
        on_progress: Callable[[int, int, str], None] | None = None,
    ) -> RetryErrorsReport:
        """Targetedly retry previously recorded scan errors without rescanning the full library."""
        self._cancel.clear()
        self._pause_clear.set()
        conn = open_connection(self.db_path)
        try:
            ensure_schema(conn)
            if error_ids is not None:
                ids = list(dict.fromkeys(int(x) for x in error_ids))
                if not ids:
                    return RetryErrorsReport(0, 0, 0, 0, 0)
                conn.execute(
                    "CREATE TEMP TABLE IF NOT EXISTS _retry_target_ids("
                    "err_id INTEGER PRIMARY KEY)"
                )
                try:
                    conn.execute("DELETE FROM temp._retry_target_ids")
                    conn.executemany(
                        "INSERT OR IGNORE INTO temp._retry_target_ids(err_id) VALUES (?)",
                        [(i,) for i in ids],
                    )
                    rows = conn.execute(
                        "SELECT se.*, r.path AS root_path, r.label AS root_label "
                        "FROM scan_errors se "
                        "JOIN temp._retry_target_ids t ON t.err_id = se.id "
                        "JOIN roots r ON r.id = se.root_id "
                        "ORDER BY se.root_id ASC, se.id ASC"
                    ).fetchall()
                except BaseException:
                    try:
                        conn.execute("DROP TABLE IF EXISTS temp._retry_target_ids")
                    except sqlite3.Error:
                        pass
                    try:
                        conn.rollback()
                    except sqlite3.Error:
                        pass
                    raise
                conn.execute("DROP TABLE IF EXISTS temp._retry_target_ids")
                conn.commit()
            else:
                where: list[str] = []
                params: list[object] = []
                if root_id is not None:
                    where.append("se.root_id = ?")
                    params.append(int(root_id))
                if ignored_only:
                    where.append("se.ignored = 1")
                elif not include_ignored:
                    where.append("se.ignored = 0")
                if error_code:
                    where.append("se.error_code = ?")
                    params.append(str(error_code))
                q = (search or "").strip()
                if q:
                    esc = f"%{_escape_like(q)}%"
                    where.append(
                        "(se.filename LIKE ? ESCAPE '\\' OR se.rel_path LIKE ? ESCAPE '\\' "
                        "OR se.error_message LIKE ? ESCAPE '\\' "
                        "OR se.raw_error LIKE ? ESCAPE '\\')"
                    )
                    params.extend([esc, esc, esc, esc])
                clause = f" WHERE {' AND '.join(where)}" if where else ""
                rows = conn.execute(
                    "SELECT se.*, r.path AS root_path, r.label AS root_label "
                    "FROM scan_errors se JOIN roots r ON r.id = se.root_id"
                    f"{clause} ORDER BY se.root_id ASC, se.id ASC",
                    params,
                ).fetchall()
            if not rows:
                return RetryErrorsReport(0, 0, 0, 0, 0)

            total = len(rows)
            attempted = recovered = cleaned = still_failed = skipped_offline = 0
            files_indexed = 0
            affected_roots: set[int] = set()
            relocated_roots: set[int] = set()
            roots_online_cache: dict[int, bool] = {}
            root_expected_paths: dict[int, str] = {}
            allowed_exts = MEDIA_EXTENSIONS if self._include_videos else AUDIO_EXTENSIONS
            case_insensitive = _is_case_insensitive_fs()

            # Single active root caches (rows are ordered by root_id ASC).
            active_rid: int | None = None
            folders_by_rel: dict[str, int] = {}
            folder_parent_by_rel: dict[str, int | None] = {}
            folders_loaded = False
            folders_ci: _ParentScopedCaseIndex | None = None
            full_existing_files: (
                dict[str, tuple[int, int, int, int, int | None, int]] | None
            ) = None
            existing_ci: _ParentScopedCaseIndex | None = None
            folder_files_cache: dict[
                int | None, dict[str, tuple[int, int, int, int, int | None, int]]
            ] = {}
            folder_ci_cache: dict[int | None, _ParentScopedCaseIndex] = {}
            dir_listing_cache: dict[
                str, tuple[dict[str, os.DirEntry[str]], dict[str, list[str]], set[str]]
            ] = {}
            parent_loop_cache: dict[str, tuple[bool, str]] = {}
            had_dir_retry_on_root = False
            root_err_index: _RootScanErrorIndex | None = None
            claimed_rels_by_folder: dict[int | None, set[str]] = {}

            def _reset_root_caches(new_rid: int, exp_path: str) -> None:
                nonlocal active_rid, folders_by_rel, folder_parent_by_rel
                nonlocal folders_loaded, folders_ci, full_existing_files, existing_ci
                nonlocal had_dir_retry_on_root, root_err_index
                active_rid = new_rid
                root_expected_paths[new_rid] = exp_path
                folders_by_rel = {}
                folder_parent_by_rel = {}
                folders_loaded = False
                folders_ci = None
                full_existing_files = None
                existing_ci = None
                had_dir_retry_on_root = False
                root_err_index = None
                folder_files_cache.clear()
                folder_ci_cache.clear()
                dir_listing_cache.clear()
                parent_loop_cache.clear()
                claimed_rels_by_folder.clear()

            def _check_parent_loop(
                r_path: Path, parent_rel_str: str
            ) -> tuple[bool, str]:
                p_clean = parent_rel_str.strip("/")
                if not p_clean or p_clean == ".":
                    return False, ""
                cached_lp = parent_loop_cache.get(p_clean)
                if cached_lp is not None:
                    return cached_lp
                p_parts = [p for p in p_clean.split("/") if p]
                if len(p_parts) > MAX_SCAN_DEPTH:
                    res_lp = (
                        True,
                        f"depth={len(p_parts)} > MAX_SCAN_DEPTH={MAX_SCAN_DEPTH}",
                    )
                else:
                    _ar, _ai, is_lp, lp_target = _collect_ancestor_dir_identities(
                        r_path, p_clean, case_insensitive=case_insensitive
                    )
                    res_lp = (is_lp, lp_target)
                parent_loop_cache[p_clean] = res_lp
                return res_lp

            def _ensure_folders_loaded(rid_val: int) -> None:
                nonlocal folders_by_rel, folder_parent_by_rel, folders_loaded
                if not folders_loaded:
                    folders_by_rel, folder_parent_by_rel = _load_existing_folders(
                        conn, rid_val
                    )
                    folders_loaded = True

            def _delete_error_guarded(
                rid_val: int,
                exp_path: str,
                eid: int,
                *,
                orig_rel: str | None = None,
                extra_rel: str | None = None,
                extra_rels: Iterable[str] = (),
            ) -> bool:
                extra_list = list(dict.fromkeys(extra_rels))
                with _write_tx_if_root_matches(conn, rid_val, exp_path) as ok:
                    if not ok:
                        return False
                    conn.execute("DELETE FROM scan_errors WHERE id = ?", (eid,))
                    if extra_rel is not None:
                        conn.execute(
                            "DELETE FROM scan_errors WHERE root_id = ? AND rel_path = ?",
                            (rid_val, extra_rel),
                        )
                    if extra_list:
                        _delete_scan_errors_rels_in_tx(conn, rid_val, extra_list)
                if root_err_index is not None:
                    if orig_rel is not None:
                        root_err_index.pop_exact(orig_rel)
                    if extra_rel is not None:
                        root_err_index.pop_exact(extra_rel)
                    for er in extra_list:
                        root_err_index.pop_exact(er)
                return True

            def _update_error_guarded(
                rid_val: int,
                exp_path: str,
                eid: int,
                *,
                stage_val: str | None = None,
                code_val: str,
                msg_val: str,
                raw_val: str,
                size_val: int | None = None,
                mtime_val: int | None = None,
                new_rel_val: str | None = None,
                new_name_val: str | None = None,
                orig_rel: str | None = None,
                entry_type_val: str = "file",
            ) -> bool:
                sets = [
                    "error_code = ?",
                    "error_message = ?",
                    "raw_error = ?",
                    "retry_count = retry_count + 1",
                    "last_seen_at = ?",
                ]
                args: list[object] = [code_val, msg_val, raw_val, time.time()]
                if stage_val is not None:
                    sets.insert(0, "stage = ?")
                    args.insert(0, stage_val)
                if size_val is not None and mtime_val is not None:
                    sets.extend(["size_bytes = ?", "mtime_ns = ?"])
                    args.extend([int(size_val), int(mtime_val)])
                if new_rel_val is not None and new_name_val is not None:
                    sets.extend(["rel_path = ?", "filename = ?"])
                    args.extend([new_rel_val, new_name_val])
                args.append(eid)
                with _write_tx_if_root_matches(conn, rid_val, exp_path) as ok:
                    if not ok:
                        return False
                    if new_rel_val is not None:
                        conn.execute(
                            "DELETE FROM scan_errors "
                            "WHERE root_id = ? AND rel_path = ? AND id != ?",
                            (rid_val, new_rel_val, eid),
                        )
                    conn.execute(
                        f"UPDATE scan_errors SET {', '.join(sets)} WHERE id = ?", args
                    )
                if root_err_index is not None and new_rel_val is not None:
                    if orig_rel is not None and orig_rel != new_rel_val:
                        root_err_index.pop_exact(orig_rel)
                    root_err_index.add(new_rel_val, entry_type_val)
                return True

            def _touch_skipped_ancestor(
                rid_val: int, exp_path: str, eid: int
            ) -> bool:
                with _write_tx_if_root_matches(conn, rid_val, exp_path) as ok:
                    if not ok:
                        return False
                    conn.execute(
                        "UPDATE scan_errors "
                        "SET retry_count = retry_count + 1, last_seen_at = ? "
                        "WHERE id = ?",
                        (time.time(), eid),
                    )
                    return True

            for idx, r in enumerate(rows, start=1):
                if self._cancel.is_set():
                    break
                err_id = int(r["id"])
                rid = int(r["root_id"])
                expected_root_path = str(r["root_path"])
                root_path = Path(expected_root_path)
                root_label = str(r["root_label"])
                rel_path = str(r["rel_path"] or "")
                filename = str(r["filename"] or Path(rel_path).name or root_label)
                entry_type = str(r["entry_type"] or "file")
                if on_progress is not None:
                    on_progress(idx, total, filename)
                if self._cancel.is_set():
                    break

                if rid != active_rid:
                    _reset_root_caches(rid, expected_root_path)
                if rid in relocated_roots:
                    skipped_offline += 1
                    continue

                is_on = roots_online_cache.get(rid)
                if is_on is None:
                    is_on = _safe_is_dir(root_path)
                    roots_online_cache[rid] = is_on
                if not is_on:
                    skipped_offline += 1
                    continue

                if had_dir_retry_on_root:
                    still_row = conn.execute(
                        "SELECT 1 FROM scan_errors WHERE id = ?", (err_id,)
                    ).fetchone()
                    if still_row is None:
                        continue

                attempted += 1
                raw_parent = Path(rel_path).parent.as_posix()
                if entry_type != "dir" and raw_parent not in ("", "."):
                    is_anc_bad, _anc_reason = _check_parent_loop(root_path, raw_parent)
                    if is_anc_bad:
                        if not _touch_skipped_ancestor(rid, expected_root_path, err_id):
                            relocated_roots.add(rid)
                            attempted -= 1
                            continue
                        still_failed += 1
                        continue

                res_kind, actual_rel, actual_name, matched_entry, sib_rels, io_exc = (
                    _resolve_disk_target(
                        root_path,
                        rel_path,
                        dir_listing_cache,
                        case_insensitive=case_insensitive,
                    )
                )
                if res_kind == "missing":
                    if not _safe_is_dir(root_path):
                        roots_online_cache[rid] = False
                        skipped_offline += 1
                        attempted -= 1
                        continue
                    desc_rels: list[str] = []
                    if entry_type == "dir":
                        if root_err_index is None:
                            root_err_index = _RootScanErrorIndex.load(
                                conn, rid, case_insensitive=case_insensitive
                            )
                        desc_rels = root_err_index.pop_missing_dir_and_descendants(
                            rel_path, dir_listing_cache=dir_listing_cache
                        )
                    if not _delete_error_guarded(
                        rid,
                        expected_root_path,
                        err_id,
                        orig_rel=rel_path,
                        extra_rels=desc_rels,
                    ):
                        relocated_roots.add(rid)
                        attempted -= 1
                        continue
                    if entry_type == "dir":
                        had_dir_retry_on_root = True
                    cleaned += 1
                    continue

                if res_kind == "io_error":
                    if not _safe_is_dir(root_path):
                        roots_online_cache[rid] = False
                        skipped_offline += 1
                        attempted -= 1
                        continue
                    err_stage = "scandir" if entry_type == "dir" else "stat"
                    exc_obj = io_exc if io_exc is not None else OSError("I/O error")
                    fail_path = (
                        root_path / Path(actual_rel) if actual_rel else root_path
                    )
                    code, msg, raw_err = _classify_scan_exception(
                        exc_obj, stage=err_stage, path=fail_path
                    )
                    if not _update_error_guarded(
                        rid,
                        expected_root_path,
                        err_id,
                        stage_val=err_stage,
                        code_val=code,
                        msg_val=msg,
                        raw_val=raw_err,
                    ):
                        relocated_roots.add(rid)
                        attempted -= 1
                        continue
                    still_failed += 1
                    continue

                actual_target_path = (
                    Path(strip_extended_prefix(matched_entry.path))
                    if matched_entry is not None
                    else (root_path / Path(actual_rel) if actual_rel else root_path)
                )

                if _is_ignored_temp_name(actual_name):
                    desc_rels_tmp: list[str] = []
                    if entry_type == "dir":
                        if root_err_index is None:
                            root_err_index = _RootScanErrorIndex.load(
                                conn, rid, case_insensitive=case_insensitive
                            )
                        desc_rels_tmp = root_err_index.pop_missing_dir_and_descendants(
                            rel_path, dir_listing_cache=dir_listing_cache
                        )
                    if not _delete_error_guarded(
                        rid,
                        expected_root_path,
                        err_id,
                        orig_rel=rel_path,
                        extra_rels=desc_rels_tmp,
                    ):
                        relocated_roots.add(rid)
                        attempted -= 1
                        continue
                    if entry_type == "dir":
                        had_dir_retry_on_root = True
                    cleaned += 1
                    continue

                is_dir_target = entry_type == "dir"
                if is_dir_target and matched_entry is not None:
                    try:
                        is_sym_d = matched_entry.is_symlink()
                        is_dir_d = (
                            not is_sym_d
                            and matched_entry.is_dir(follow_symlinks=False)
                        )
                    except OSError as exc:
                        if not _safe_is_dir(root_path):
                            roots_online_cache[rid] = False
                            skipped_offline += 1
                            attempted -= 1
                            continue
                        code, msg, raw_err = _classify_scan_exception(
                            exc, stage="scandir", path=actual_target_path
                        )
                        if not _update_error_guarded(
                            rid,
                            expected_root_path,
                            err_id,
                            stage_val="scandir",
                            code_val=code,
                            msg_val=msg,
                            raw_val=raw_err,
                        ):
                            relocated_roots.add(rid)
                            attempted -= 1
                            continue
                        still_failed += 1
                        continue
                    if not is_dir_d:
                        if root_err_index is None:
                            root_err_index = _RootScanErrorIndex.load(
                                conn, rid, case_insensitive=case_insensitive
                            )
                        desc_rep = root_err_index.pop_descendants_only(rel_path)
                        if actual_rel != rel_path:
                            desc_rep.extend(
                                root_err_index.pop_descendants_only(actual_rel)
                            )
                        ext_d = (
                            Path(actual_name).suffix or Path(actual_rel).suffix
                        ).lower()
                        if is_sym_d or ext_d not in allowed_exts:
                            extra_d = actual_rel if actual_rel != rel_path else None
                            if not _delete_error_guarded(
                                rid,
                                expected_root_path,
                                err_id,
                                orig_rel=rel_path,
                                extra_rel=extra_d,
                                extra_rels=desc_rep,
                            ):
                                relocated_roots.add(rid)
                                attempted -= 1
                                continue
                            had_dir_retry_on_root = True
                            cleaned += 1
                            continue
                        if desc_rep:
                            with _write_tx_if_root_matches(
                                conn, rid, expected_root_path
                            ) as ok_dr:
                                if not ok_dr:
                                    relocated_roots.add(rid)
                                    attempted -= 1
                                    continue
                                _delete_scan_errors_rels_in_tx(conn, rid, desc_rep)
                            had_dir_retry_on_root = True
                        is_dir_target = False

                if is_dir_target:
                    depth_parts = [p for p in actual_rel.split("/") if p]
                    if len(depth_parts) > MAX_SCAN_DEPTH:
                        ok_u = _update_error_guarded(
                            rid,
                            expected_root_path,
                            err_id,
                            stage_val="skip_dir",
                            code_val="dir_skipped",
                            msg_val=(
                                f"超过最大扫描深度（{MAX_SCAN_DEPTH} 层），已跳过此目录"
                            ),
                            raw_val=(
                                f"depth={len(depth_parts)} > "
                                f"MAX_SCAN_DEPTH={MAX_SCAN_DEPTH}"
                            ),
                        )
                        if not ok_u:
                            relocated_roots.add(rid)
                            attempted -= 1
                            continue
                        still_failed += 1
                        continue
                    anc_reals, anc_inodes, is_loop, loop_target = (
                        _collect_ancestor_dir_identities(
                            root_path, actual_rel, case_insensitive=case_insensitive
                        )
                    )
                    if is_loop:
                        msg = (
                            "目录为符号链接，默认跳过不索引"
                            if loop_target == "symlink"
                            else "检测到目录环路（符号链接/联接点循环引用），已跳过"
                        )
                        ok_u = _update_error_guarded(
                            rid,
                            expected_root_path,
                            err_id,
                            stage_val="skip_dir",
                            code_val="dir_skipped",
                            msg_val=msg,
                            raw_val=f"loop_target={loop_target}",
                        )
                        if not ok_u:
                            relocated_roots.add(rid)
                            attempted -= 1
                            continue
                        still_failed += 1
                        continue

                    _ensure_folders_loaded(rid)
                    if full_existing_files is None:
                        full_existing_files = _load_existing_files(conn, rid)
                        if case_insensitive:
                            existing_ci = _ParentScopedCaseIndex.build(
                                full_existing_files, cancel_event=self._cancel
                            )
                            folders_ci = _ParentScopedCaseIndex.build(
                                folders_by_rel, cancel_event=self._cancel
                            )
                    elif case_insensitive and folders_ci is None:
                        folders_ci = _ParentScopedCaseIndex.build(
                            folders_by_rel, cancel_event=self._cancel
                        )
                    if (
                        self._cancel.is_set()
                        or (existing_ci is not None and existing_ci._cancelled)
                        or (folders_ci is not None and folders_ci._cancelled)
                    ):
                        full_existing_files = None
                        existing_ci = None
                        folders_ci = None
                        attempted -= 1
                        break
                    if root_err_index is None:
                        root_err_index = _RootScanErrorIndex.load(
                            conn, rid, case_insensitive=case_insensitive
                        )
                    ok_dir, sub_added, sub_cancelled, sub_err = _retry_directory_subtree(
                        conn,
                        root_id=rid,
                        root_path=root_path,
                        expected_root_path=expected_root_path,
                        root_label=root_label,
                        dir_path=actual_target_path,
                        dir_rel=actual_rel,
                        folders_by_rel=folders_by_rel,
                        folder_parent_by_rel=folder_parent_by_rel,
                        folders_ci=folders_ci,
                        existing_files=full_existing_files,
                        existing_ci=existing_ci,
                        dir_listing_cache=dir_listing_cache,
                        allowed_exts=allowed_exts,
                        case_insensitive=case_insensitive,
                        init_anc_reals=anc_reals,
                        init_anc_inodes=anc_inodes,
                        root_err_index=root_err_index,
                        cancel_event=self._cancel,
                    )
                    if sub_err is not None and sub_err[0] == "__relocated__":
                        relocated_roots.add(rid)
                        attempted -= 1
                        continue
                    if sub_added > 0:
                        files_indexed += sub_added
                        affected_roots.add(rid)
                    if sub_cancelled:
                        attempted -= 1
                        break
                    if ok_dir:
                        had_dir_retry_on_root = True
                        extra = actual_rel if actual_rel != rel_path else None
                        if not _delete_error_guarded(
                            rid,
                            expected_root_path,
                            err_id,
                            orig_rel=rel_path,
                            extra_rel=extra,
                        ):
                            relocated_roots.add(rid)
                            attempted -= 1
                            continue
                        recovered += 1
                    else:
                        if sub_added > 0:
                            had_dir_retry_on_root = True
                        code, msg, raw_err = sub_err or (
                            "dir_read_failed",
                            "目录仍无法读取",
                            "",
                        )
                        if not _update_error_guarded(
                            rid,
                            expected_root_path,
                            err_id,
                            code_val=code,
                            msg_val=msg,
                            raw_val=raw_err,
                        ):
                            relocated_roots.add(rid)
                            attempted -= 1
                            continue
                        still_failed += 1
                    continue

                # File entry retry: skip symlinks and extensions outside current scan scope
                act_parent = Path(actual_rel).parent.as_posix()
                if act_parent not in ("", ".") and act_parent != raw_parent:
                    is_anc_bad, _anc_reason = _check_parent_loop(root_path, act_parent)
                    if is_anc_bad:
                        if not _touch_skipped_ancestor(rid, expected_root_path, err_id):
                            relocated_roots.add(rid)
                            attempted -= 1
                            continue
                        still_failed += 1
                        continue
                ext = (Path(actual_name).suffix or Path(actual_rel).suffix).lower()
                is_sym = False
                if matched_entry is not None:
                    try:
                        is_sym = matched_entry.is_symlink()
                    except OSError:
                        is_sym = False
                if is_sym or ext not in allowed_exts:
                    if not _delete_error_guarded(
                        rid, expected_root_path, err_id, orig_rel=rel_path
                    ):
                        relocated_roots.add(rid)
                        attempted -= 1
                        continue
                    cleaned += 1
                    continue

                try:
                    if matched_entry is not None:
                        st = matched_entry.stat(follow_symlinks=False)
                    else:
                        st = safe_stat(actual_target_path, follow_symlinks=False)
                except OSError as exc:
                    if not _safe_is_dir(root_path):
                        roots_online_cache[rid] = False
                        skipped_offline += 1
                        attempted -= 1
                        continue
                    code, msg, raw_err = _classify_scan_exception(
                        exc, stage="stat", path=actual_target_path
                    )
                    if not _update_error_guarded(
                        rid,
                        expected_root_path,
                        err_id,
                        stage_val="stat",
                        code_val=code,
                        msg_val=msg,
                        raw_val=raw_err,
                    ):
                        relocated_roots.add(rid)
                        attempted -= 1
                        continue
                    still_failed += 1
                    continue

                parent_rel = Path(actual_rel).parent.as_posix()
                if parent_rel in ("", "."):
                    folder_id: int | None = None
                else:
                    _ensure_folders_loaded(rid)
                    with _write_tx_if_root_matches(
                        conn, rid, expected_root_path
                    ) as ok_f:
                        if not ok_f:
                            relocated_roots.add(rid)
                            attempted -= 1
                            continue
                        folder_id = _ensure_folder_chain_in_tx(
                            conn,
                            rid,
                            parent_rel,
                            folders_by_rel,
                            folder_parent_by_rel,
                            dir_listing_cache=dir_listing_cache,
                            existing_files=full_existing_files,
                            folders_ci=folders_ci,
                            existing_ci=existing_ci,
                            folder_files_cache=folder_files_cache,
                            folder_ci_cache=folder_ci_cache,
                            case_insensitive=case_insensitive,
                        )

                if full_existing_files is not None:
                    pool = full_existing_files
                else:
                    pool = folder_files_cache.get(folder_id)
                    if pool is None:
                        pool = _load_folder_files(conn, rid, folder_id)
                        folder_files_cache[folder_id] = pool

                claimed_rels = claimed_rels_by_folder.setdefault(folder_id, set())
                prev = pool.get(actual_rel)
                matched_old_rel: str | None = actual_rel if prev is not None else None
                case_renamed = False
                if prev is None and case_insensitive:
                    parent_prefix = "" if parent_rel in ("", ".") else parent_rel
                    if full_existing_files is not None and existing_ci is not None:
                        cand_rel = existing_ci.pick_unique_candidate(
                            parent_prefix,
                            actual_name,
                            actual_rel,
                            full_existing_files,
                            sib_rels,
                            claimed_rels,
                            expected_folder_id=folder_id,
                            check_file_folder_id=True,
                        )
                    else:
                        f_ci = folder_ci_cache.get(folder_id)
                        if f_ci is None:
                            built_ci = _ParentScopedCaseIndex.build(
                                pool, cancel_event=self._cancel
                            )
                            if self._cancel.is_set() or built_ci._cancelled:
                                attempted -= 1
                                break
                            folder_ci_cache[folder_id] = built_ci
                            f_ci = built_ci
                        cand_rel = f_ci.pick_unique_candidate(
                            parent_prefix,
                            actual_name,
                            actual_rel,
                            pool,
                            sib_rels,
                            claimed_rels,
                            expected_folder_id=folder_id,
                            check_file_folder_id=True,
                        )
                    if cand_rel is not None:
                        prev = pool[cand_rel]
                        matched_old_rel = cand_rel
                        case_renamed = True
                claimed_rels.add(actual_rel)
                if matched_old_rel is not None:
                    claimed_rels.add(matched_old_rel)

                needs_video_reprobe = (
                    prev is not None
                    and ext in VIDEO_EXTENSIONS
                    and prev[5] < VIDEO_PROBE_VERSION
                )
                if (
                    prev is not None
                    and prev[1] == st.st_size
                    and prev[2] == st.st_mtime_ns
                    and prev[3] == 1
                    and prev[4] == folder_id
                    and not needs_video_reprobe
                ):
                    if self._cancel.is_set():
                        attempted -= 1
                        break
                    extra = actual_rel if actual_rel != rel_path else None
                    with _write_tx_if_root_matches(
                        conn, rid, expected_root_path
                    ) as ok_c:
                        if not ok_c:
                            relocated_roots.add(rid)
                            attempted -= 1
                            continue
                        if case_renamed:
                            _flush_case_renames_in_tx(
                                conn,
                                rid,
                                [(prev[0], folder_id, actual_rel, actual_name)],
                            )
                        conn.execute(
                            "DELETE FROM scan_errors WHERE id = ?", (err_id,)
                        )
                        if extra is not None:
                            conn.execute(
                                "DELETE FROM scan_errors "
                                "WHERE root_id = ? AND rel_path = ?",
                                (rid, extra),
                            )
                    if root_err_index is not None:
                        root_err_index.pop_exact(rel_path)
                        if extra is not None:
                            root_err_index.pop_exact(extra)
                    if case_renamed and matched_old_rel is not None:
                        pool.pop(matched_old_rel, None)
                        pool[actual_rel] = prev
                        if existing_ci is not None and pool is full_existing_files:
                            existing_ci.move_many([(matched_old_rel, actual_rel)])
                        elif (f_ci_upd := folder_ci_cache.get(folder_id)) is not None:
                            f_ci_upd.move_many([(matched_old_rel, actual_rel)])
                        files_indexed += 1
                    recovered += 1
                    affected_roots.add(rid)
                    continue

                record, err_detail = _inspect_audio_file_detailed(
                    actual_target_path,
                    root_id=rid,
                    folder_id=folder_id,
                    rel_path=actual_rel,
                    root_label=root_label,
                    size_bytes=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                    existing_id=None if prev is None else prev[0],
                    invalidate_waveform_cache=needs_video_reprobe,
                )
                if self._cancel.is_set():
                    attempted -= 1
                    break
                if record is not None:
                    extra = actual_rel if actual_rel != rel_path else None
                    with _write_tx_if_root_matches(
                        conn, rid, expected_root_path
                    ) as ok_w:
                        if not ok_w:
                            relocated_roots.add(rid)
                            attempted -= 1
                            continue
                        _flush_batch_in_tx(conn, [record])
                        rec_id = record.existing_id
                        if rec_id is None:
                            id_row = conn.execute(
                                "SELECT id FROM files WHERE root_id = ? AND rel_path = ?",
                                (rid, actual_rel),
                            ).fetchone()
                            if id_row is not None:
                                rec_id = int(id_row["id"])
                        conn.execute(
                            "DELETE FROM scan_errors WHERE id = ?", (err_id,)
                        )
                        if extra is not None:
                            conn.execute(
                                "DELETE FROM scan_errors "
                                "WHERE root_id = ? AND rel_path = ?",
                                (rid, extra),
                            )
                    if root_err_index is not None:
                        root_err_index.pop_exact(rel_path)
                        if extra is not None:
                            root_err_index.pop_exact(extra)
                    if rec_id is not None:
                        if (
                            case_renamed
                            and matched_old_rel is not None
                            and matched_old_rel != actual_rel
                        ):
                            pool.pop(matched_old_rel, None)
                            if (
                                existing_ci is not None
                                and pool is full_existing_files
                            ):
                                existing_ci.move_many([(matched_old_rel, actual_rel)])
                            elif (
                                f_ci_upd := folder_ci_cache.get(folder_id)
                            ) is not None:
                                f_ci_upd.move_many([(matched_old_rel, actual_rel)])
                        elif record.existing_id is None:
                            if existing_ci is not None and pool is full_existing_files:
                                existing_ci.add(actual_rel)
                            elif (
                                f_ci_upd := folder_ci_cache.get(folder_id)
                            ) is not None:
                                f_ci_upd.add(actual_rel)
                        pool[actual_rel] = (
                            rec_id,
                            int(record.size_bytes),
                            int(record.mtime_ns),
                            1,
                            record.folder_id,
                            int(record.probe_version),
                        )
                    recovered += 1
                    files_indexed += 1
                    affected_roots.add(rid)
                else:
                    stage_name, code, msg, raw_err = err_detail or (
                        "inspect_audio",
                        "unknown",
                        "仍无法解析该文件",
                        "",
                    )
                    if not _update_error_guarded(
                        rid,
                        expected_root_path,
                        err_id,
                        stage_val=stage_name,
                        code_val=code,
                        msg_val=msg,
                        raw_val=raw_err,
                        size_val=int(st.st_size),
                        mtime_val=int(st.st_mtime_ns),
                        new_rel_val=(
                            actual_rel if actual_rel != rel_path else None
                        ),
                        new_name_val=(
                            actual_name if actual_rel != rel_path else None
                        ),
                        orig_rel=rel_path,
                        entry_type_val=entry_type,
                    ):
                        relocated_roots.add(rid)
                        attempted -= 1
                        continue
                    still_failed += 1

            for rid in affected_roots:
                if rid in relocated_roots:
                    continue
                exp_p = root_expected_paths.get(rid)
                if exp_p is None:
                    continue
                with _write_tx_if_root_matches(conn, rid, exp_p) as ok_rc:
                    if ok_rc:
                        _recompute_counts(conn, rid, prune_empty=False)
            ran_analyze = False
            if files_indexed > 0:
                if (
                    fts_stat1_row_estimate(conn) < FTS_STAT1_POISON_THRESHOLD
                    and files_indexed >= 500
                ) or files_indexed >= 5_000:
                    refresh_fts_stats(conn)
                if _probe_table_rows_at_least(conn, "files", MIN_FILES_FOR_ANALYZE):
                    est_row = conn.execute(
                        "SELECT COALESCE(SUM(file_count), 0) FROM roots"
                    ).fetchone()
                    total_est = int(est_row[0] or 0) if est_row is not None else 0
                    if (
                        not has_files_stat1(conn)
                        or is_sqlite_stat1_truncated(conn)
                        or files_indexed >= max(5_000, total_est // 10)
                    ):
                        try:
                            conn.execute("PRAGMA analysis_limit = 0")
                        except sqlite3.Error:
                            pass
                        conn.execute("ANALYZE")
                        conn.commit()
                        ran_analyze = True
            conn.commit()
            return RetryErrorsReport(
                attempted=attempted,
                recovered=recovered,
                cleaned=cleaned,
                still_failed=still_failed,
                skipped_offline=skipped_offline,
                files_indexed=files_indexed,
                analyzed=ran_analyze,
            )
        finally:
            conn.close()


@dataclass(frozen=True, slots=True)
class _ScannedFile:
    existing_id: int | None
    root_id: int
    folder_id: int | None
    rel_path: str
    filename: str
    ext: str
    size_bytes: int
    mtime_ns: int
    duration_sec: float
    sample_rate: int
    channels: int
    bit_depth: int
    package: str
    description: str
    embedded_text: str
    bext_json: str
    ixml_json: str
    indexed_at: float
    fields: list[tuple[str, str]]
    probe_version: int = 0
    invalidate_waveform_cache: bool = False


def _load_existing_files(
    conn: sqlite3.Connection, root_id: int
) -> dict[str, tuple[int, int, int, int, int | None, int]]:
    rows = conn.execute(
        "SELECT id, rel_path, size_bytes, mtime_ns, is_available, folder_id, probe_version "
        "FROM files WHERE root_id = ?",
        (root_id,),
    ).fetchall()
    return {
        str(r["rel_path"]): (
            int(r["id"]),
            int(r["size_bytes"]),
            int(r["mtime_ns"]),
            int(r["is_available"]),
            None if r["folder_id"] is None else int(r["folder_id"]),
            int(r["probe_version"] or 0),
        )
        for r in rows
    }


def _load_existing_folders(
    conn: sqlite3.Connection, root_id: int
) -> tuple[dict[str, int], dict[str, int | None]]:
    rows = conn.execute(
        "SELECT id, parent_id, rel_path FROM folders WHERE root_id = ?", (root_id,)
    ).fetchall()
    by_rel: dict[str, int] = {}
    parent_by_rel: dict[str, int | None] = {}
    for r in rows:
        rp = str(r["rel_path"])
        by_rel[rp] = int(r["id"])
        parent_by_rel[rp] = None if r["parent_id"] is None else int(r["parent_id"])
    return by_rel, parent_by_rel


class _RootScanErrorIndex:
    """Exact-path prefix tree of a root's scan errors loaded at most once per root."""

    __slots__ = (
        "case_insensitive",
        "exact_by_clean",
        "entry_types",
        "children_by_parent",
    )

    def __init__(self, *, case_insensitive: bool) -> None:
        self.case_insensitive = case_insensitive
        self.exact_by_clean: dict[str, set[str]] = {}
        self.entry_types: dict[str, str] = {}
        self.children_by_parent: dict[str, set[str]] = {}

    def add(self, rel_path: str, entry_type: str = "file") -> None:
        raw = str(rel_path or "")
        clean = raw.strip("/")
        self.exact_by_clean.setdefault(clean, set()).add(raw)
        if clean not in self.entry_types or entry_type == "dir":
            self.entry_types[clean] = entry_type
        cur = clean
        while cur:
            par, _, _ = cur.rpartition("/")
            kids = self.children_by_parent.setdefault(par, set())
            if cur in kids:
                break
            kids.add(cur)
            cur = par

    @classmethod
    def load(
        cls,
        conn: sqlite3.Connection,
        root_id: int,
        *,
        case_insensitive: bool,
    ) -> _RootScanErrorIndex:
        idx = cls(case_insensitive=case_insensitive)
        rows = conn.execute(
            "SELECT rel_path, entry_type FROM scan_errors WHERE root_id = ?",
            (int(root_id),),
        ).fetchall()
        for r in rows:
            idx.add(str(r["rel_path"] or ""), str(r["entry_type"] or "file"))
        return idx

    def all_raw_rels(self) -> list[str]:
        out: list[str] = []
        for raw_set in self.exact_by_clean.values():
            out.extend(raw_set)
        return out

    def _prune_empty_ancestors(self, clean_rel: str) -> None:
        cur = clean_rel.strip("/")
        while cur:
            if cur in self.exact_by_clean or cur in self.children_by_parent:
                break
            par, _, _ = cur.rpartition("/")
            kids = self.children_by_parent.get(par)
            if kids is not None:
                kids.discard(cur)
                if not kids:
                    self.children_by_parent.pop(par, None)
            self.entry_types.pop(cur, None)
            cur = par

    def has_exact(self, rel_path: str) -> bool:
        return rel_path.strip("/") in self.exact_by_clean

    def pop_exact(self, rel_path: str) -> list[str]:
        clean = rel_path.strip("/")
        exact = self.exact_by_clean.pop(clean, None)
        if not exact:
            return []
        if clean not in self.children_by_parent:
            self.entry_types.pop(clean, None)
            self._prune_empty_ancestors(clean)
        return sorted(exact)

    def pop_subtree(self, clean_key: str) -> list[str]:
        clean = clean_key.strip("/")
        collected: list[str] = []
        stack = [clean]
        while stack:
            cur = stack.pop()
            exact = self.exact_by_clean.pop(cur, None)
            if exact:
                collected.extend(exact)
            self.entry_types.pop(cur, None)
            kids = self.children_by_parent.pop(cur, None)
            if kids:
                stack.extend(kids)
        if clean:
            par, _, _ = clean.rpartition("/")
            parent_kids = self.children_by_parent.get(par)
            if parent_kids is not None:
                parent_kids.discard(clean)
                if not parent_kids:
                    self.children_by_parent.pop(par, None)
            self._prune_empty_ancestors(par)
        return collected

    def pop_descendants_only(self, rel_path: str) -> list[str]:
        clean = rel_path.strip("/")
        kids = self.children_by_parent.pop(clean, None)
        if not kids:
            return []
        collected: list[str] = []
        stack = list(kids)
        while stack:
            cur = stack.pop()
            exact = self.exact_by_clean.pop(cur, None)
            if exact:
                collected.extend(exact)
            self.entry_types.pop(cur, None)
            sub_kids = self.children_by_parent.pop(cur, None)
            if sub_kids:
                stack.extend(sub_kids)
        self._prune_empty_ancestors(clean)
        return collected

    def pop_missing_dir_and_descendants(
        self,
        rel_path: str,
        *,
        dir_listing_cache: dict[
            str, tuple[dict[str, os.DirEntry[str]], dict[str, list[str]], set[str]]
        ]
        | None = None,
    ) -> list[str]:
        clean = rel_path.strip("/")
        collected = self.pop_subtree(clean)
        if not self.case_insensitive or not clean or not dir_listing_cache:
            return collected
        parts = [p for p in clean.split("/") if p]
        anc_par = ""
        for idx_p, part in enumerate(parts):
            cached = dir_listing_cache.get(anc_par)
            if cached is not None:
                disk_sibs = cached[2]
                fold_part = _case_fold_1to1(part)
                disk_hits = [
                    ds
                    for ds in disk_sibs
                    if _case_fold_1to1(ds.rsplit("/", 1)[-1]) == fold_part
                ]
                if not disk_hits:
                    for cand in list(self.children_by_parent.get(anc_par, ())):
                        if cand in disk_sibs:
                            continue
                        leaf = cand.rsplit("/", 1)[-1]
                        if _case_fold_1to1(leaf) == fold_part:
                            collected.extend(self.pop_subtree(cand))
            anc_par = f"{anc_par}/{part}" if anc_par else part
            if idx_p == len(parts) - 1:
                break
        return collected

    def _migrate_node(
        self, old_clean: str, new_clean: str
    ) -> list[tuple[str, str, str]]:
        renames: list[tuple[str, str, str]] = []
        old_prefix = f"{old_clean}/"
        subtree_nodes: list[str] = []
        stack = [old_clean]
        while stack:
            cur = stack.pop()
            subtree_nodes.append(cur)
            kids = self.children_by_parent.pop(cur, None)
            if kids:
                stack.extend(kids)
        old_par, _, _ = old_clean.rpartition("/")
        old_par_kids = self.children_by_parent.get(old_par)
        if old_par_kids is not None:
            old_par_kids.discard(old_clean)
            if not old_par_kids:
                self.children_by_parent.pop(old_par, None)
        moved_entries: list[tuple[str, str, str]] = []
        for node in subtree_nodes:
            dest = (
                new_clean
                if node == old_clean
                else f"{new_clean}/{node[len(old_prefix):]}"
            )
            exact = self.exact_by_clean.pop(node, None)
            etype = self.entry_types.pop(node, "file")
            if exact:
                new_leaf = dest.rsplit("/", 1)[-1]
                for raw_old in sorted(exact):
                    renames.append((raw_old, dest, new_leaf))
                moved_entries.append((dest, etype, "exact"))
            else:
                moved_entries.append((dest, etype, "anc"))
        for dest, etype, kind in moved_entries:
            if kind == "exact":
                self.add(dest, etype)
            else:
                cur = dest
                while cur:
                    par, _, _ = cur.rpartition("/")
                    kids = self.children_by_parent.setdefault(par, set())
                    if cur in kids:
                        break
                    kids.add(cur)
                    cur = par
        return renames

    def reconcile_parent_case_renames(
        self,
        parent_rel: str,
        *,
        current_entry_rels: set[str],
        live_dir_rels: set[str],
        live_file_rels: set[str],
    ) -> list[tuple[str, str, str]]:
        if not self.case_insensitive:
            return []
        par_clean = parent_rel.strip("/")
        err_kids = self.children_by_parent.get(par_clean)
        if not err_kids:
            return []
        missing_kids = [c for c in err_kids if c not in current_entry_rels]
        if not missing_kids:
            return []
        err_by_fold: dict[str, list[str]] = {}
        for c in err_kids:
            leaf = c.rsplit("/", 1)[-1]
            err_by_fold.setdefault(_case_fold_1to1(leaf), []).append(c)
        disk_by_fold: dict[str, list[str]] = {}
        for d_rel in live_dir_rels | live_file_rels:
            leaf = d_rel.rsplit("/", 1)[-1]
            disk_by_fold.setdefault(_case_fold_1to1(leaf), []).append(d_rel)
        all_renames: list[tuple[str, str, str]] = []
        for old_c in sorted(missing_kids):
            fk = _case_fold_1to1(old_c.rsplit("/", 1)[-1])
            if len(err_by_fold.get(fk, ())) != 1:
                continue
            disk_cands = disk_by_fold.get(fk, ())
            if len(disk_cands) != 1:
                continue
            new_c = disk_cands[0]
            old_is_dir = (old_c in self.children_by_parent) or (
                self.entry_types.get(old_c) == "dir"
            )
            if (old_is_dir and new_c in live_dir_rels) or (
                (not old_is_dir) and new_c in live_file_rels
            ):
                all_renames.extend(self._migrate_node(old_c, new_c))
        return all_renames


def _apply_scan_error_renames_in_tx(
    conn: sqlite3.Connection,
    root_id: int,
    renames: Iterable[tuple[str, str, str]],
) -> None:
    for old_rp, new_rp, new_name in renames:
        if old_rp == new_rp:
            continue
        conn.execute(
            "DELETE FROM scan_errors WHERE root_id = ? AND rel_path = ?",
            (int(root_id), new_rp),
        )
        conn.execute(
            "UPDATE scan_errors SET rel_path = ?, filename = ? "
            "WHERE root_id = ? AND rel_path = ?",
            (new_rp, new_name, int(root_id), old_rp),
        )


def _delete_scan_errors_rels_in_tx(
    conn: sqlite3.Connection, root_id: int, rel_paths: Iterable[str]
) -> None:
    rels = list(dict.fromkeys(str(r) for r in rel_paths))
    if not rels:
        return
    step = _safe_var_chunk_size(conn)
    for i in range(0, len(rels), step):
        chunk = rels[i : i + step]
        ph = ",".join("?" for _ in chunk)
        conn.execute(
            f"DELETE FROM scan_errors WHERE root_id = ? AND rel_path IN ({ph})",
            [int(root_id), *chunk],
        )


def _load_existing_scan_error_rels(conn: sqlite3.Connection, root_id: int) -> set[str]:
    rows = conn.execute(
        "SELECT rel_path FROM scan_errors WHERE root_id = ?", (root_id,)
    ).fetchall()
    return {str(r["rel_path"]) for r in rows}


def _load_folder_files(
    conn: sqlite3.Connection, root_id: int, folder_id: int | None
) -> dict[str, tuple[int, int, int, int, int | None, int]]:
    rows = conn.execute(
        "SELECT id, rel_path, size_bytes, mtime_ns, is_available, folder_id, probe_version "
        "FROM files WHERE root_id = ? AND folder_id IS ?",
        (int(root_id), folder_id),
    ).fetchall()
    return {
        str(r["rel_path"]): (
            int(r["id"]),
            int(r["size_bytes"]),
            int(r["mtime_ns"]),
            int(r["is_available"]),
            None if r["folder_id"] is None else int(r["folder_id"]),
            int(r["probe_version"] or 0),
        )
        for r in rows
    }


def _resolve_disk_target(
    root_path: Path,
    rel_path: str,
    dir_listing_cache: dict[
        str, tuple[dict[str, os.DirEntry[str]], dict[str, list[str]], set[str]]
    ],
    *,
    case_insensitive: bool,
) -> tuple[str, str, str, os.DirEntry[str] | None, set[str], OSError | None]:
    """Resolve ``rel_path`` under ``root_path`` distinguishing missing vs I/O errors."""
    clean_rel = rel_path.strip("/")
    if not clean_rel:
        try:
            safe_stat(root_path, follow_symlinks=False)
            return "found", "", root_path.name, None, set(), None
        except OSError as exc:
            kind = "missing" if _is_missing_path_error(exc) else "io_error"
            return kind, "", root_path.name, None, set(), exc

    parts = [p for p in clean_rel.split("/") if p]
    cur_dir = root_path
    cur_rel = ""
    for idx_p, part in enumerate(parts):
        cached = dir_listing_cache.get(cur_rel)
        if cached is None:
            try:
                with safe_scandir(cur_dir) as it:
                    entries = list(it)
            except OSError as exc:
                kind = "missing" if _is_missing_path_error(exc) else "io_error"
                return kind, clean_rel, Path(clean_rel).name, None, set(), exc
            by_exact: dict[str, os.DirEntry[str]] = {}
            by_folded: dict[str, list[str]] = {}
            rels: set[str] = set()
            for e in entries:
                by_exact[e.name] = e
                by_folded.setdefault(_case_fold_1to1(e.name), []).append(e.name)
                rels.add(f"{cur_rel}/{e.name}" if cur_rel else e.name)
            cached = (by_exact, by_folded, rels)
            dir_listing_cache[cur_rel] = cached

        by_exact, by_folded, rels = cached
        matched_entry: os.DirEntry[str] | None = by_exact.get(part)
        if matched_entry is None and case_insensitive:
            cands = by_folded.get(_case_fold_1to1(part), [])
            if len(cands) == 1:
                matched_entry = by_exact[cands[0]]
        if matched_entry is None:
            return "missing", clean_rel, Path(clean_rel).name, None, rels, None

        next_rel = f"{cur_rel}/{matched_entry.name}" if cur_rel else matched_entry.name
        if idx_p < len(parts) - 1:
            try:
                if matched_entry.is_symlink() or not matched_entry.is_dir(
                    follow_symlinks=False
                ):
                    return "missing", clean_rel, Path(clean_rel).name, None, rels, None
            except OSError as exc:
                kind = "missing" if _is_missing_path_error(exc) else "io_error"
                return kind, clean_rel, Path(clean_rel).name, None, rels, exc
            cur_dir = Path(strip_extended_prefix(matched_entry.path))
            cur_rel = next_rel
        else:
            return "found", next_rel, matched_entry.name, matched_entry, rels, None

    return "missing", clean_rel, Path(clean_rel).name, None, set(), None


def _flush_scan_errors_in_tx(
    conn: sqlite3.Connection, errors_list: list[_PendingScanError]
) -> None:
    if not errors_list:
        return
    conn.executemany(
        """
        INSERT INTO scan_errors(
            root_id, rel_path, filename, entry_type, stage, error_code,
            error_message, raw_error, size_bytes, mtime_ns, retry_count,
            ignored, first_seen_at, last_seen_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?)
        ON CONFLICT(root_id, rel_path) DO UPDATE SET
            filename = excluded.filename,
            entry_type = excluded.entry_type,
            stage = excluded.stage,
            error_code = excluded.error_code,
            error_message = excluded.error_message,
            raw_error = excluded.raw_error,
            size_bytes = excluded.size_bytes,
            mtime_ns = excluded.mtime_ns,
            ignored = CASE
                WHEN scan_errors.ignored = 1
                 AND (scan_errors.size_bytes != excluded.size_bytes
                      OR scan_errors.mtime_ns != excluded.mtime_ns)
                THEN 0
                ELSE scan_errors.ignored
            END,
            last_seen_at = excluded.last_seen_at
        """,
        [
            (
                e.root_id,
                e.rel_path,
                e.filename,
                e.entry_type,
                e.stage,
                e.error_code,
                e.error_message,
                e.raw_error,
                e.size_bytes,
                e.mtime_ns,
                e.seen_at,
                e.seen_at,
            )
            for e in errors_list
        ],
    )


def _flush_scan_errors(conn: sqlite3.Connection, errors_list: list[_PendingScanError]) -> None:
    if not errors_list:
        return
    with conn:
        _flush_scan_errors_in_tx(conn, errors_list)


def _delete_scan_errors_by_rels(
    conn: sqlite3.Connection, root_id: int, rel_paths: Iterable[str]
) -> None:
    rels = list(dict.fromkeys(str(r) for r in rel_paths))
    if not rels:
        return
    with conn:
        _delete_scan_errors_rels_in_tx(conn, root_id, rels)


def _apply_folder_rename_to_caches(
    old_rel: str,
    new_rel: str,
    orig_fid: int,
    actual_fid: int,
    parent_id: int | None,
    ren_folders: dict[str, tuple[str, int]],
    ren_files: dict[str, str],
    *,
    folders_by_rel: dict[str, int],
    folder_parent_by_rel: dict[str, int | None],
    folders_ci: _ParentScopedCaseIndex | None = None,
    existing_files: dict[str, tuple[int, int, int, int, int | None, int]] | None = None,
    existing_ci: _ParentScopedCaseIndex | None = None,
    folder_files_cache: dict[
        int | None, dict[str, tuple[int, int, int, int, int | None, int]]
    ]
    | None = None,
    folder_ci_cache: dict[int | None, _ParentScopedCaseIndex] | None = None,
) -> None:
    folder_moves: list[tuple[str, str]] = []
    file_moves: list[tuple[str, str]] = []
    if actual_fid == orig_fid:
        folders_by_rel.pop(old_rel, None)
        folder_parent_by_rel.pop(old_rel, None)
        folder_moves.append((old_rel, new_rel))
    elif folders_ci is not None:
        folders_ci.add(new_rel)
    folders_by_rel[new_rel] = actual_fid
    folder_parent_by_rel[new_rel] = parent_id
    for old_desc_rel, (new_desc_rel, desc_fid) in ren_folders.items():
        folders_by_rel.pop(old_desc_rel, None)
        desc_pid = folder_parent_by_rel.pop(old_desc_rel, None)
        folders_by_rel[new_desc_rel] = desc_fid
        folder_parent_by_rel[new_desc_rel] = desc_pid
        folder_moves.append((old_desc_rel, new_desc_rel))
    moves_by_cached_fid: dict[int | None, list[tuple[str, str]]] = {}
    for old_file_rel, new_file_rel in ren_files.items():
        if existing_files is not None:
            info = existing_files.pop(old_file_rel, None)
            if info is not None:
                existing_files[new_file_rel] = info
                file_moves.append((old_file_rel, new_file_rel))
        if folder_files_cache:
            for fid_k, pool in folder_files_cache.items():
                p_info = pool.pop(old_file_rel, None)
                if p_info is not None:
                    pool[new_file_rel] = p_info
                    moves_by_cached_fid.setdefault(fid_k, []).append(
                        (old_file_rel, new_file_rel)
                    )
    if actual_fid != orig_fid:
        if folder_files_cache is not None:
            folder_files_cache.pop(orig_fid, None)
            folder_files_cache.pop(actual_fid, None)
        if folder_ci_cache is not None:
            folder_ci_cache.pop(orig_fid, None)
            folder_ci_cache.pop(actual_fid, None)
    elif folder_ci_cache is not None and moves_by_cached_fid:
        for fid_k, fid_moves in moves_by_cached_fid.items():
            f_ci = folder_ci_cache.get(fid_k)
            if f_ci is not None:
                f_ci.move_many(fid_moves)
    if folders_ci is not None and folder_moves:
        folders_ci.move_many(folder_moves)
    if existing_ci is not None and file_moves:
        existing_ci.move_many(file_moves)


def _ensure_folder_chain_in_tx(
    conn: sqlite3.Connection,
    root_id: int,
    folder_rel: str,
    folders_by_rel: dict[str, int],
    folder_parent_by_rel: dict[str, int | None],
    *,
    dir_listing_cache: dict[
        str, tuple[dict[str, os.DirEntry[str]], dict[str, list[str]], set[str]]
    ]
    | None = None,
    existing_files: dict[str, tuple[int, int, int, int, int | None, int]] | None = None,
    folders_ci: _ParentScopedCaseIndex | None = None,
    existing_ci: _ParentScopedCaseIndex | None = None,
    folder_files_cache: dict[
        int | None, dict[str, tuple[int, int, int, int, int | None, int]]
    ]
    | None = None,
    folder_ci_cache: dict[int | None, _ParentScopedCaseIndex] | None = None,
    case_insensitive: bool = False,
) -> int | None:
    clean = folder_rel.strip("/")
    if not clean:
        return None
    existing_fid = folders_by_rel.get(clean)
    if existing_fid is not None:
        return existing_fid
    parts = [p for p in clean.split("/") if p]
    parent_id: int | None = None
    parent_rel = ""
    acc = ""
    for part in parts:
        acc = f"{acc}/{part}" if acc else part
        fid = folders_by_rel.get(acc)
        if fid is None and case_insensitive:
            disk_rels = (
                dir_listing_cache[parent_rel][2]
                if dir_listing_cache is not None and parent_rel in dir_listing_cache
                else set()
            )
            target_fold = _case_fold_1to1(part)
            cands: list[str] = []
            for cand_rel, cand_pid in list(folder_parent_by_rel.items()):
                if cand_pid != parent_id or cand_rel == acc or cand_rel in disk_rels:
                    continue
                _, _, leaf = cand_rel.rpartition("/")
                if _case_fold_1to1(leaf) == target_fold and cand_rel in folders_by_rel:
                    cands.append(cand_rel)
            if len(cands) == 1:
                old_acc = cands[0]
                orig_fid = folders_by_rel[old_acc]
                actual_fid, ren_folders, ren_files = _rename_folder_in_place(
                    conn, root_id, orig_fid, parent_id, old_acc, acc, part
                )
                _apply_folder_rename_to_caches(
                    old_acc,
                    acc,
                    orig_fid,
                    actual_fid,
                    parent_id,
                    ren_folders,
                    ren_files,
                    folders_by_rel=folders_by_rel,
                    folder_parent_by_rel=folder_parent_by_rel,
                    folders_ci=folders_ci,
                    existing_files=existing_files,
                    existing_ci=existing_ci,
                    folder_files_cache=folder_files_cache,
                    folder_ci_cache=folder_ci_cache,
                )
                fid = actual_fid
        if fid is None:
            fid = _insert_folder(conn, root_id, parent_id, acc, part)
            folders_by_rel[acc] = fid
            folder_parent_by_rel[acc] = parent_id
            if folders_ci is not None:
                folders_ci.add(acc)
        parent_id = fid
        parent_rel = acc
    return parent_id


def _retry_directory_subtree(
    conn: sqlite3.Connection,
    *,
    root_id: int,
    root_path: Path,
    expected_root_path: str,
    root_label: str,
    dir_path: Path,
    dir_rel: str,
    folders_by_rel: dict[str, int],
    folder_parent_by_rel: dict[str, int | None],
    folders_ci: _ParentScopedCaseIndex | None,
    existing_files: dict[str, tuple[int, int, int, int, int | None, int]],
    existing_ci: _ParentScopedCaseIndex | None,
    dir_listing_cache: dict[
        str, tuple[dict[str, os.DirEntry[str]], dict[str, list[str]], set[str]]
    ],
    allowed_exts: frozenset[str],
    case_insensitive: bool,
    init_anc_reals: frozenset[str] | None = None,
    init_anc_inodes: frozenset[tuple[int, int]] | None = None,
    root_err_index: _RootScanErrorIndex | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[bool, int, bool, tuple[str, str, str] | None]:
    """Attempt to enumerate and index a previously failed directory subtree."""
    if cancel_event is not None and cancel_event.is_set():
        return False, 0, True, None
    try:
        with safe_scandir(dir_path) as it:
            initial_entries = list(it)
    except OSError as exc:
        return False, 0, False, _classify_scan_exception(exc, stage="scandir", path=dir_path)

    if init_anc_reals is None or init_anc_inodes is None:
        comp_reals, comp_inodes, is_loop, loop_target = _collect_ancestor_dir_identities(
            root_path, dir_rel, case_insensitive=case_insensitive
        )
        if is_loop:
            msg = (
                "目录为符号链接，默认跳过不索引"
                if loop_target == "symlink"
                else "检测到目录环路（符号链接/联接点循环引用），已跳过"
            )
            return False, 0, False, ("dir_skipped", msg, f"loop_target={loop_target}")
        init_reals = comp_reals
        init_inodes = comp_inodes
    else:
        init_reals = init_anc_reals
        init_inodes = init_anc_inodes
    base_depth = len([p for p in dir_rel.split("/") if p])
    if dir_rel:
        with _write_tx_if_root_matches(conn, root_id, expected_root_path) as ok_d:
            if not ok_d:
                return False, 0, True, ("__relocated__", "", "")
            dir_fid = _ensure_folder_chain_in_tx(
                conn,
                root_id,
                dir_rel,
                folders_by_rel,
                folder_parent_by_rel,
                dir_listing_cache=dir_listing_cache,
                existing_files=existing_files,
                folders_ci=folders_ci,
                existing_ci=existing_ci,
                case_insensitive=case_insensitive,
            )
    else:
        dir_fid = None

    queue: deque[
        tuple[
            Path,
            str,
            int | None,
            int,
            frozenset[str],
            frozenset[tuple[int, int]],
            list[os.DirEntry[str]] | None,
        ]
    ] = deque(
        [(dir_path, dir_rel, dir_fid, base_depth, init_reals, init_inodes, initial_entries)]
    )
    pending_rows: list[_ScannedFile] = []
    pending_row_old_rels: dict[str, str] = {}
    pending_case_renames: list[tuple[int, int | None, str, str]] = []
    pending_case_moves: list[tuple[str, str, tuple[int, int, int, int, int | None, int]]] = []
    pending_errors: list[_PendingScanError] = []
    pending_error_renames: list[tuple[str, str, str]] = []
    pending_cleared_error_rels: list[str] = []
    if root_err_index is None:
        root_err_index = _RootScanErrorIndex.load(
            conn, root_id, case_insensitive=case_insensitive
        )
    err_index = root_err_index
    resolved_nested_dir_rels: list[str] = []

    def _mark_error_cleared(rel_val: str) -> None:
        cleared = err_index.pop_exact(rel_val)
        if cleared:
            pending_cleared_error_rels.extend(cleared)

    claimed_file_rels: set[str] = set()
    added_count = 0
    cancelled = False

    def _flush_pending() -> bool:
        if (
            not pending_rows
            and not pending_case_renames
            and not pending_errors
            and not pending_error_renames
            and not pending_cleared_error_rels
        ):
            return True
        with _write_tx_if_root_matches(conn, root_id, expected_root_path) as ok_f:
            if not ok_f:
                return False
            if pending_error_renames:
                _apply_scan_error_renames_in_tx(conn, root_id, pending_error_renames)
            if pending_case_renames:
                _flush_case_renames_in_tx(conn, root_id, pending_case_renames)
            if pending_rows:
                _flush_batch_in_tx(conn, pending_rows)
                missing_rels: list[str] = []
                for item in pending_rows:
                    if item.existing_id is None:
                        missing_rels.append(item.rel_path)
                fetched_ids: dict[str, int] = {}
                if missing_rels:
                    step = _safe_var_chunk_size(conn)
                    for i in range(0, len(missing_rels), step):
                        chunk = missing_rels[i : i + step]
                        ph = ",".join("?" for _ in chunk)
                        fetched = conn.execute(
                            f"SELECT id, rel_path FROM files "
                            f"WHERE root_id = ? AND rel_path IN ({ph})",
                            [int(root_id), *chunk],
                        ).fetchall()
                        for fr in fetched:
                            fetched_ids[str(fr["rel_path"])] = int(fr["id"])
            else:
                fetched_ids = {}
            if pending_cleared_error_rels:
                rels_u = list(dict.fromkeys(pending_cleared_error_rels))
                step_e = _safe_var_chunk_size(conn)
                for i in range(0, len(rels_u), step_e):
                    chunk_e = rels_u[i : i + step_e]
                    ph_e = ",".join("?" for _ in chunk_e)
                    conn.execute(
                        f"DELETE FROM scan_errors WHERE root_id = ? "
                        f"AND rel_path IN ({ph_e})",
                        [int(root_id), *chunk_e],
                    )
            if pending_errors:
                _flush_scan_errors_in_tx(conn, pending_errors)

        if pending_case_moves:
            ci_moves: list[tuple[str, str]] = []
            for old_rp, new_rp, prev_info in pending_case_moves:
                existing_files.pop(old_rp, None)
                existing_files[new_rp] = prev_info
                ci_moves.append((old_rp, new_rp))
            if existing_ci is not None and ci_moves:
                existing_ci.move_many(ci_moves)
            pending_case_renames.clear()
            pending_case_moves.clear()
        if pending_rows:
            row_ci_moves: list[tuple[str, str]] = []
            for item in pending_rows:
                old_rp = pending_row_old_rels.pop(item.rel_path, None)
                if old_rp is not None and old_rp != item.rel_path:
                    existing_files.pop(old_rp, None)
                    row_ci_moves.append((old_rp, item.rel_path))
                rec_id = (
                    item.existing_id
                    if item.existing_id is not None
                    else fetched_ids.get(item.rel_path)
                )
                if rec_id is not None:
                    existing_files[item.rel_path] = (
                        rec_id,
                        int(item.size_bytes),
                        int(item.mtime_ns),
                        1,
                        item.folder_id,
                        int(item.probe_version),
                    )
                    if (
                        existing_ci is not None
                        and item.existing_id is None
                        and (old_rp is None or old_rp == item.rel_path)
                    ):
                        existing_ci.add(item.rel_path)
            if existing_ci is not None and row_ci_moves:
                existing_ci.move_many(row_ci_moves)
            pending_rows.clear()
        if pending_errors:
            for pe in pending_errors:
                err_index.add(pe.rel_path, pe.entry_type)
            pending_errors.clear()
        pending_error_renames.clear()
        pending_cleared_error_rels.clear()
        return True

    while queue:
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        cur_dir, cur_rel, cur_fid, depth, anc_reals, anc_inodes, pre_entries = queue.popleft()
        if pre_entries is not None:
            entries = pre_entries
        else:
            try:
                with safe_scandir(cur_dir) as it:
                    entries = list(it)
            except OSError as exc:
                code, msg, raw_err = _classify_scan_exception(exc, stage="scandir", path=cur_dir)
                pending_errors.append(
                    _PendingScanError(
                        root_id=root_id,
                        rel_path=cur_rel,
                        filename=cur_dir.name or root_label,
                        entry_type="dir",
                        stage="scandir",
                        error_code=code,
                        error_message=msg,
                        raw_error=raw_err,
                        size_bytes=0,
                        mtime_ns=0,
                        seen_at=time.time(),
                    )
                )
                if len(pending_errors) >= _ERROR_FLUSH_BATCH_SIZE and not _flush_pending():
                    return False, added_count, True, ("__relocated__", "", "")
                continue

        current_entry_rels = {
            f"{cur_rel}/{e.name}" if cur_rel else e.name for e in entries
        }
        subdirs_to_add: list[
            tuple[os.DirEntry[str], str, str | None, tuple[int, int] | None]
        ] = []
        file_entries: list[os.DirEntry[str]] = []
        live_dir_rels: set[str] = set()
        live_file_rels: set[str] = set()
        out_of_scope_file_rels: list[str] = []
        for entry in entries:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            entry_rel = f"{cur_rel}/{entry.name}" if cur_rel else entry.name
            try:
                if entry.is_symlink() or _is_ignored_temp_name(entry.name):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    live_dir_rels.add(entry_rel)
                    if depth + 1 > MAX_SCAN_DEPTH:
                        continue
                    sub_path = Path(strip_extended_prefix(entry.path))
                    sub_real, sub_inode = _canonical_dir_identity(
                        sub_path, case_insensitive=case_insensitive
                    )
                    if (sub_real is not None and sub_real in anc_reals) or (
                        sub_inode is not None and sub_inode in anc_inodes
                    ):
                        continue
                    subdirs_to_add.append((entry, entry_rel, sub_real, sub_inode))
                elif entry.is_file(follow_symlinks=False):
                    live_file_rels.add(entry_rel)
                    if Path(entry.name).suffix.lower() in allowed_exts:
                        file_entries.append(entry)
                    else:
                        out_of_scope_file_rels.append(entry_rel)
            except OSError as exc:
                live_dir_rels.add(entry_rel)
                code, msg, raw_err = _classify_scan_exception(
                    exc, stage="entry", path=Path(strip_extended_prefix(entry.path))
                )
                pending_errors.append(
                    _PendingScanError(
                        root_id=root_id,
                        rel_path=entry_rel,
                        filename=entry.name,
                        entry_type="file",
                        stage="entry",
                        error_code=code,
                        error_message=msg,
                        raw_error=raw_err,
                        size_bytes=0,
                        mtime_ns=0,
                        seen_at=time.time(),
                    )
                )
                if len(pending_errors) >= _ERROR_FLUSH_BATCH_SIZE and not _flush_pending():
                    return False, added_count, True, ("__relocated__", "", "")

        if cancelled:
            break

        err_renames = err_index.reconcile_parent_case_renames(
            cur_rel,
            current_entry_rels=current_entry_rels,
            live_dir_rels=live_dir_rels,
            live_file_rels=live_file_rels,
        )
        if err_renames:
            pending_error_renames.extend(err_renames)
        for f_rel in out_of_scope_file_rels:
            _mark_error_cleared(f_rel)

        if subdirs_to_add:
            claimed_folder_rels: set[str] = set()
            with _write_tx_if_root_matches(conn, root_id, expected_root_path) as ok_s:
                if not ok_s:
                    return False, added_count, True, ("__relocated__", "", "")
                for sub_e, sub_rel, _sr, _si in subdirs_to_add:
                    if sub_rel in folders_by_rel:
                        claimed_folder_rels.add(sub_rel)
                        continue
                    if folders_ci is not None:
                        old_sub_rel = folders_ci.pick_unique_candidate(
                            cur_rel,
                            sub_e.name,
                            sub_rel,
                            folders_by_rel,
                            current_entry_rels,
                            claimed_folder_rels,
                            expected_folder_id=cur_fid,
                            parent_id_map=folder_parent_by_rel,
                        )
                        if old_sub_rel is not None:
                            claimed_folder_rels.add(old_sub_rel)
                            orig_fid = folders_by_rel[old_sub_rel]
                            actual_fid, ren_folders, ren_files = _rename_folder_in_place(
                                conn,
                                root_id,
                                orig_fid,
                                cur_fid,
                                old_sub_rel,
                                sub_rel,
                                sub_e.name,
                            )
                            _apply_folder_rename_to_caches(
                                old_sub_rel,
                                sub_rel,
                                orig_fid,
                                actual_fid,
                                cur_fid,
                                ren_folders,
                                ren_files,
                                folders_by_rel=folders_by_rel,
                                folder_parent_by_rel=folder_parent_by_rel,
                                folders_ci=folders_ci,
                                existing_files=existing_files,
                                existing_ci=existing_ci,
                            )
                            continue
                    new_fid = _insert_folder(conn, root_id, cur_fid, sub_rel, sub_e.name)
                    folders_by_rel[sub_rel] = new_fid
                    folder_parent_by_rel[sub_rel] = cur_fid
                    if folders_ci is not None:
                        folders_ci.add(sub_rel)
            for sub_e, sub_rel, sub_real, sub_inode in subdirs_to_add:
                sub_path = Path(strip_extended_prefix(sub_e.path))
                queue.append(
                    (
                        sub_path,
                        sub_rel,
                        folders_by_rel[sub_rel],
                        depth + 1,
                        anc_reals | ({sub_real} if sub_real is not None else set()),
                        anc_inodes | ({sub_inode} if sub_inode is not None else set()),
                        None,
                    )
                )

        for entry in file_entries:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            entry_rel = f"{cur_rel}/{entry.name}" if cur_rel else entry.name
            ext_low = Path(entry.name).suffix.lower()
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError as exc:
                code, msg, raw_err = _classify_scan_exception(
                    exc, stage="entry", path=Path(strip_extended_prefix(entry.path))
                )
                pending_errors.append(
                    _PendingScanError(
                        root_id=root_id,
                        rel_path=entry_rel,
                        filename=entry.name,
                        entry_type="file",
                        stage="entry",
                        error_code=code,
                        error_message=msg,
                        raw_error=raw_err,
                        size_bytes=0,
                        mtime_ns=0,
                        seen_at=time.time(),
                    )
                )
            else:
                prev = existing_files.get(entry_rel)
                matched_old_rel: str | None = entry_rel if prev is not None else None
                case_renamed = False
                if prev is None and existing_ci is not None:
                    old_rel = existing_ci.pick_unique_candidate(
                        cur_rel,
                        entry.name,
                        entry_rel,
                        existing_files,
                        current_entry_rels,
                        claimed_file_rels,
                        expected_folder_id=cur_fid,
                        check_file_folder_id=True,
                    )
                    if old_rel is not None:
                        prev = existing_files[old_rel]
                        matched_old_rel = old_rel
                        case_renamed = True
                claimed_file_rels.add(entry_rel)
                if matched_old_rel is not None:
                    claimed_file_rels.add(matched_old_rel)
                needs_video_reprobe = (
                    prev is not None
                    and ext_low in VIDEO_EXTENSIONS
                    and prev[5] < VIDEO_PROBE_VERSION
                )
                if (
                    prev is not None
                    and prev[1] == st.st_size
                    and prev[2] == st.st_mtime_ns
                    and prev[3] == 1
                    and prev[4] == cur_fid
                    and not needs_video_reprobe
                ):
                    if case_renamed and matched_old_rel is not None:
                        pending_case_renames.append(
                            (prev[0], cur_fid, entry_rel, entry.name)
                        )
                        pending_case_moves.append((matched_old_rel, entry_rel, prev))
                        _mark_error_cleared(matched_old_rel)
                        added_count += 1
                    _mark_error_cleared(entry_rel)
                else:
                    clean_p = Path(strip_extended_prefix(entry.path))
                    rec, err_detail = _inspect_audio_file_detailed(
                        clean_p,
                        root_id=root_id,
                        folder_id=cur_fid,
                        rel_path=entry_rel,
                        root_label=root_label,
                        size_bytes=st.st_size,
                        mtime_ns=st.st_mtime_ns,
                        existing_id=None if prev is None else prev[0],
                        invalidate_waveform_cache=needs_video_reprobe,
                    )
                    if rec is not None:
                        pending_rows.append(rec)
                        _mark_error_cleared(entry_rel)
                        if matched_old_rel is not None and matched_old_rel != entry_rel:
                            pending_row_old_rels[entry_rel] = matched_old_rel
                            _mark_error_cleared(matched_old_rel)
                        added_count += 1
                    elif err_detail is not None:
                        st_name, code, msg, raw_err = err_detail
                        pending_errors.append(
                            _PendingScanError(
                                root_id=root_id,
                                rel_path=entry_rel,
                                filename=entry.name,
                                entry_type="file",
                                stage=st_name,
                                error_code=code,
                                error_message=msg,
                                raw_error=raw_err,
                                size_bytes=st.st_size,
                                mtime_ns=st.st_mtime_ns,
                                seen_at=time.time(),
                            )
                        )

            if (
                len(pending_rows) >= BATCH_SIZE
                or len(pending_case_renames) >= BATCH_SIZE
                or len(pending_errors) >= _ERROR_FLUSH_BATCH_SIZE
                or len(pending_cleared_error_rels) >= _ERROR_FLUSH_BATCH_SIZE
            ):
                if not _flush_pending():
                    return False, added_count, True, ("__relocated__", "", "")

        if not cancelled:
            if cur_rel != dir_rel and err_index.has_exact(cur_rel):
                resolved_nested_dir_rels.append(cur_rel)
            child_rels = list(err_index.children_by_parent.get(cur_rel.strip("/"), ()))
            for ck in child_rels:
                if ck in live_dir_rels:
                    continue
                if ck in live_file_rels:
                    if ck in err_index.children_by_parent:
                        stale_desc = err_index.pop_descendants_only(ck)
                        if stale_desc:
                            pending_cleared_error_rels.extend(stale_desc)
                else:
                    stale_rels = err_index.pop_subtree(ck)
                    if stale_rels:
                        pending_cleared_error_rels.extend(stale_rels)
            if (
                len(pending_cleared_error_rels) >= _ERROR_FLUSH_BATCH_SIZE
                or len(pending_error_renames) >= _ERROR_FLUSH_BATCH_SIZE
            ) and not _flush_pending():
                return False, added_count, True, ("__relocated__", "", "")
        else:
            break

    if not cancelled and resolved_nested_dir_rels:
        for nd_rel in resolved_nested_dir_rels:
            _mark_error_cleared(nd_rel)
    if not _flush_pending():
        return False, added_count, True, ("__relocated__", "", "")
    if cancelled:
        return False, added_count, True, None
    return True, added_count, False, None


def _insert_folder(
    conn: sqlite3.Connection,
    root_id: int,
    parent_id: int | None,
    rel_path: str,
    name: str,
) -> int:
    row = conn.execute(
        """
        INSERT INTO folders(root_id, parent_id, rel_path, name, file_count)
        VALUES (?, ?, ?, ?, 0)
        ON CONFLICT(root_id, rel_path) DO UPDATE SET
            parent_id = excluded.parent_id,
            name = excluded.name
        RETURNING id
        """,
        (root_id, parent_id, rel_path, name),
    ).fetchone()
    assert row is not None
    return int(row["id"])


def _rename_folder_in_place(
    conn: sqlite3.Connection,
    root_id: int,
    folder_id: int,
    parent_id: int | None,
    old_rel: str,
    new_rel: str,
    new_name: str,
) -> tuple[int, dict[str, tuple[str, int]], dict[str, str]]:
    """Atomically update a folder and its subtree casing inside the active transaction."""
    if old_rel == new_rel:
        return folder_id, {}, {}
    existing_target = conn.execute(
        "SELECT id FROM folders WHERE root_id = ? AND rel_path = ? AND id != ?",
        (root_id, new_rel, folder_id),
    ).fetchone()
    if existing_target is not None:
        return int(existing_target["id"]), {}, {}

    conn.execute(
        "UPDATE folders SET rel_path = ?, name = ?, parent_id = ? WHERE id = ?",
        (new_rel, new_name, parent_id, folder_id),
    )

    old_prefix = f"{old_rel}/"
    old_upper = f"{old_rel}0"
    new_prefix = f"{new_rel}/"
    new_upper = f"{new_rel}0"
    old_prefix_len = len(old_prefix)

    # 1. Cascade descendant folders (skipping any UNIQUE(root_id, rel_path) conflicts).
    desc_folders = conn.execute(
        "SELECT id, rel_path FROM folders "
        "WHERE root_id = ? AND rel_path >= ? AND rel_path < ? AND id != ?",
        (root_id, old_prefix, old_upper, folder_id),
    ).fetchall()
    existing_target_folders: dict[str, int] = {}
    if desc_folders:
        existing_target_folders = {
            str(r["rel_path"]): int(r["id"])
            for r in conn.execute(
                "SELECT id, rel_path FROM folders "
                "WHERE root_id = ? AND rel_path >= ? AND rel_path < ?",
                (root_id, new_prefix, new_upper),
            ).fetchall()
        }
    renamed_folders: dict[str, tuple[str, int]] = {}
    folder_updates: list[tuple[str, int]] = []
    for df in desc_folders:
        df_id = int(df["id"])
        df_old_rel = str(df["rel_path"])
        df_new_rel = f"{new_prefix}{df_old_rel[old_prefix_len:]}"
        conflict_id = existing_target_folders.get(df_new_rel)
        if conflict_id is not None and conflict_id != df_id:
            continue
        existing_target_folders[df_new_rel] = df_id
        folder_updates.append((df_new_rel, df_id))
        renamed_folders[df_old_rel] = (df_new_rel, df_id)
    if folder_updates:
        conn.executemany(
            "UPDATE folders SET rel_path = ? WHERE id = ?",
            folder_updates,
        )

    # 2. Cascade descendant files (rel_path + rel_path_nat, triggering files_au -> files_fts).
    desc_files = conn.execute(
        "SELECT id, rel_path, filename, filename_nat FROM files "
        "WHERE root_id = ? AND rel_path >= ? AND rel_path < ?",
        (root_id, old_prefix, old_upper),
    ).fetchall()
    existing_target_files: set[str] = set()
    if desc_files:
        existing_target_files = {
            str(r["rel_path"])
            for r in conn.execute(
                "SELECT rel_path FROM files "
                "WHERE root_id = ? AND rel_path >= ? AND rel_path < ?",
                (root_id, new_prefix, new_upper),
            ).fetchall()
        }
    renamed_files: dict[str, str] = {}
    file_updates: list[tuple[str, str, int]] = []
    for df in desc_files:
        file_id = int(df["id"])
        f_old_rel = str(df["rel_path"])
        f_new_rel = f"{new_prefix}{f_old_rel[old_prefix_len:]}"
        if f_new_rel in existing_target_files:
            continue
        existing_target_files.add(f_new_rel)
        fn_nat = str(df["filename_nat"] or "")
        if not fn_nat:
            fn_nat = natural_sort_key(str(df["filename"] or ""))
        rp_nat = natural_path_sort_key_with_leaf(f_new_rel, fn_nat)
        file_updates.append((f_new_rel, rp_nat, file_id))
        renamed_files[f_old_rel] = f_new_rel
    if file_updates:
        conn.executemany(
            "UPDATE files SET rel_path = ?, rel_path_nat = ? WHERE id = ?",
            file_updates,
        )

    # 3. Cascade collection_folders: exact folder + descendant prefix mounts with dedupe merge.
    old_name = Path(old_rel).name
    cf_rows = conn.execute(
        "SELECT id, collection_id, label FROM collection_folders "
        "WHERE root_id = ? AND (folder_id = ? OR folder_rel_path = ?)",
        (root_id, folder_id, old_rel),
    ).fetchall()
    for cfr in cf_rows:
        dup = conn.execute(
            "SELECT id FROM collection_folders "
            "WHERE collection_id = ? AND root_id = ? AND folder_rel_path = ? AND id != ?",
            (int(cfr["collection_id"]), root_id, new_rel, int(cfr["id"])),
        ).fetchone()
        if dup is not None:
            conn.execute("DELETE FROM collection_folders WHERE id = ?", (int(cfr["id"]),))
            conn.execute(
                "UPDATE collection_folders SET folder_id = ? "
                "WHERE id = ? AND folder_id IS NULL",
                (folder_id, int(dup["id"])),
            )
        else:
            lbl = new_name if str(cfr["label"]) == old_name else str(cfr["label"])
            conn.execute(
                "UPDATE collection_folders SET folder_rel_path = ?, folder_id = ?, label = ? "
                "WHERE id = ?",
                (new_rel, folder_id, lbl, int(cfr["id"])),
            )

    cf_desc_rows = conn.execute(
        "SELECT id, collection_id, folder_id, folder_rel_path FROM collection_folders "
        "WHERE root_id = ? AND folder_rel_path >= ? AND folder_rel_path < ?",
        (root_id, old_prefix, old_upper),
    ).fetchall()
    for cfd in cf_desc_rows:
        old_cf_rel = str(cfd["folder_rel_path"])
        new_cf_rel = f"{new_prefix}{old_cf_rel[old_prefix_len:]}"
        target_desc_fid = existing_target_folders.get(new_cf_rel)
        dup = conn.execute(
            "SELECT id FROM collection_folders "
            "WHERE collection_id = ? AND root_id = ? AND folder_rel_path = ? AND id != ?",
            (int(cfd["collection_id"]), root_id, new_cf_rel, int(cfd["id"])),
        ).fetchone()
        if dup is not None:
            conn.execute("DELETE FROM collection_folders WHERE id = ?", (int(cfd["id"]),))
            keep_fid = target_desc_fid if target_desc_fid is not None else cfd["folder_id"]
            if keep_fid is not None:
                conn.execute(
                    "UPDATE collection_folders SET folder_id = ? "
                    "WHERE id = ? AND folder_id IS NULL",
                    (int(keep_fid), int(dup["id"])),
                )
        elif target_desc_fid is not None:
            conn.execute(
                "UPDATE collection_folders SET folder_rel_path = ?, folder_id = ? WHERE id = ?",
                (new_cf_rel, target_desc_fid, int(cfd["id"])),
            )
        else:
            conn.execute(
                "UPDATE collection_folders SET folder_rel_path = ? WHERE id = ?",
                (new_cf_rel, int(cfd["id"])),
            )

    return folder_id, renamed_folders, renamed_files


def _flush_case_renames_in_tx(
    conn: sqlite3.Connection,
    root_id: int,
    renames: list[tuple[int, int | None, str, str]],
) -> None:
    """Update case-only file path renames in place without changing ``files.id``."""
    for fid, folder_id, rel_path, filename in renames:
        conflict = conn.execute(
            "SELECT id FROM files WHERE root_id = ? AND rel_path = ? AND id != ?",
            (root_id, rel_path, fid),
        ).fetchone()
        if conflict is not None:
            continue
        fn_nat = natural_sort_key(filename)
        rp_nat = natural_path_sort_key_with_leaf(rel_path, fn_nat)
        conn.execute(
            "UPDATE files SET folder_id = ?, rel_path = ?, filename = ?, "
            "filename_nat = ?, rel_path_nat = ?, is_available = 1 WHERE id = ?",
            (folder_id, rel_path, filename, fn_nat, rp_nat, fid),
        )


def _flush_case_renames(
    conn: sqlite3.Connection,
    root_id: int,
    renames: list[tuple[int, int | None, str, str]],
) -> None:
    """Update case-only file path renames in place without changing ``files.id``."""
    if not renames:
        return
    with conn:
        _flush_case_renames_in_tx(conn, root_id, renames)


def _inspect_audio_file_detailed(
    path: Path,
    *,
    root_id: int,
    folder_id: int | None,
    rel_path: str,
    root_label: str,
    size_bytes: int,
    mtime_ns: int,
    existing_id: int | None,
    invalidate_waveform_cache: bool = False,
) -> tuple[_ScannedFile | None, tuple[str, str, str, str] | None]:
    """Inspect one audio/video file, returning ``(record, None)`` or ``(None, (stage, code, msg, raw))``."""
    stage = "inspect_video" if is_video_path(path) else "inspect_audio"
    try:
        rec = _inspect_audio_file_impl(
            path,
            root_id=root_id,
            folder_id=folder_id,
            rel_path=rel_path,
            root_label=root_label,
            size_bytes=size_bytes,
            mtime_ns=mtime_ns,
            existing_id=existing_id,
            invalidate_waveform_cache=invalidate_waveform_cache,
        )
        return rec, None
    except Exception as exc:
        code, msg, raw_err = _classify_scan_exception(
            exc, stage=stage, path=path, size_bytes=size_bytes
        )
        return None, (stage, code, msg, raw_err)


def _inspect_audio_file(
    path: Path,
    *,
    root_id: int,
    folder_id: int | None,
    rel_path: str,
    root_label: str,
    size_bytes: int,
    mtime_ns: int,
    existing_id: int | None,
    invalidate_waveform_cache: bool = False,
) -> _ScannedFile | None:
    rec, err = _inspect_audio_file_detailed(
        path,
        root_id=root_id,
        folder_id=folder_id,
        rel_path=rel_path,
        root_label=root_label,
        size_bytes=size_bytes,
        mtime_ns=mtime_ns,
        existing_id=existing_id,
        invalidate_waveform_cache=invalidate_waveform_cache,
    )
    _INSPECT_TLS.last_error = err
    return rec


def _inspect_audio_file_impl(
    path: Path,
    *,
    root_id: int,
    folder_id: int | None,
    rel_path: str,
    root_label: str,
    size_bytes: int,
    mtime_ns: int,
    existing_id: int | None,
    invalidate_waveform_cache: bool = False,
) -> _ScannedFile:
    duration_sec = 0.0
    sample_rate = 0
    channels = 0
    bit_depth = 0
    description = ""
    embedded_text = ""
    bext_dict: dict[str, str] = {}
    ixml_dict: dict[str, str] = {}
    fields: list[tuple[str, str]] = []
    package = _derive_package(rel_path, root_label)

    if is_video_path(path):
        vinfo = probe_video(path)
        duration_sec = vinfo.duration_sec
        sample_rate = vinfo.audio_sample_rate if vinfo.has_audio else 0
        channels = vinfo.audio_channels if vinfo.has_audio else 0
        bit_depth = 0
        if vinfo.width > 0 and vinfo.height > 0:
            fields.append(("video_resolution", f"{vinfo.width}x{vinfo.height}"))
        if vinfo.fps > 0.0:
            fields.append(("video_fps", f"{vinfo.fps:.2f}"))
        if vinfo.video_codec:
            fields.append(("video_codec", vinfo.video_codec))
        fields.append(("audio_codec", vinfo.audio_codec if vinfo.has_audio else "无音轨"))
        for tag_k, tag_v in vinfo.tags.items():
            fields.append((f"video_tag_{tag_k.lower()}", tag_v))
        description = vinfo.comment or vinfo.title
        text_parts = [f[1] for f in fields if f[1]]
        embedded_text = " ".join(text_parts)
        return _ScannedFile(
            existing_id=existing_id,
            root_id=root_id,
            folder_id=folder_id,
            rel_path=rel_path,
            filename=path.name,
            ext=path.suffix.lower().lstrip("."),
            size_bytes=size_bytes,
            mtime_ns=mtime_ns,
            duration_sec=duration_sec,
            sample_rate=sample_rate,
            channels=channels,
            bit_depth=bit_depth,
            package=package,
            description=description,
            embedded_text=embedded_text,
            bext_json=json.dumps(bext_dict, ensure_ascii=False),
            ixml_json=json.dumps(ixml_dict, ensure_ascii=False),
            indexed_at=time.time(),
            fields=fields,
            probe_version=VIDEO_PROBE_VERSION,
            invalidate_waveform_cache=invalidate_waveform_cache,
        )

    try:
        import soundfile as sf

        info = sf.info(to_fs_path(path))
        sample_rate = int(info.samplerate or 0)
        channels = int(info.channels or 0)
        duration_sec = float(info.duration or 0.0)
        bit_depth = _SUBTYPE_BITS.get(str(info.subtype or ""), 0)
    except Exception as sf_exc:
        if path.suffix.lower() == ".wav":
            wav = read_wav_info(path)
            sample_rate = wav.sample_rate_hz
            channels = wav.channel_count
            duration_sec = wav.duration_seconds
            bit_depth = wav.bit_depth
        else:
            raise sf_exc

    if path.suffix.lower() == ".wav":
        try:
            meta: EmbeddedMetadata = read_embedded_metadata(path)
            description = meta.description or ""
            text_parts: list[str] = []
            by_field: dict[str, str] = {}
            seen_sources: set[str] = set()
            for item in meta.values:
                if item.source not in seen_sources:
                    seen_sources.add(item.source)
                    fields.append((item.source, item.value))
                text_parts.append(item.value)
                by_field.setdefault(item.field, item.value)
                if item.family == "bext":
                    bext_dict.setdefault(item.field, item.value)
                elif item.family == "ixml":
                    ixml_dict.setdefault(item.source, item.value)
            if not description:
                for fallback_field in (
                    "ixml_user_description",
                    "info_comment",
                    "info_title",
                ):
                    if by_field.get(fallback_field):
                        description = by_field[fallback_field]
                        break
            embedded_text = " ".join(text_parts)
            for key in ("ixml_user_library", "ixml_project", "bext_originator", "info_source"):
                if by_field.get(key):
                    package = by_field[key].strip()
                    break
        except Exception:
            pass
    else:
        tag_desc, tag_pkg, tag_fields = _read_non_wav_tags(path)
        if tag_fields:
            fields.extend(tag_fields)
            embedded_text = " ".join(v for _, v in tag_fields if v)
        if tag_desc:
            description = tag_desc
        if tag_pkg:
            package = tag_pkg

    return _ScannedFile(
        existing_id=existing_id,
        root_id=root_id,
        folder_id=folder_id,
        rel_path=rel_path,
        filename=path.name,
        ext=path.suffix.lower().lstrip("."),
        size_bytes=size_bytes,
        mtime_ns=mtime_ns,
        duration_sec=duration_sec,
        sample_rate=sample_rate,
        channels=channels,
        bit_depth=bit_depth,
        package=package,
        description=description,
        embedded_text=embedded_text,
        bext_json=json.dumps(bext_dict, ensure_ascii=False),
        ixml_json=json.dumps(ixml_dict, ensure_ascii=False),
        indexed_at=time.time(),
        fields=fields,
    )


def _read_non_wav_tags(path: Path) -> tuple[str, str, list[tuple[str, str]]]:
    """Best-effort read of ID3 / Vorbis comment tags via ``mutagen`` for non-WAV formats."""
    try:
        import mutagen
    except ImportError:
        return "", "", []

    if path.suffix.lower() == ".mp3":
        try:
            with safe_open(path, "rb") as fh:
                head3 = fh.read(3)
                if head3 != b"ID3":
                    fh.seek(0, os.SEEK_END)
                    sz = fh.tell()
                    if sz >= 128:
                        fh.seek(sz - 128)
                        if fh.read(3) == b"TAG":
                            from audiosearch.library.metadata_writer import _mp3_has_real_tags

                            if not _mp3_has_real_tags(path):
                                return "", "", []
        except OSError:
            return "", "", []

    try:
        audio = mutagen.File(to_fs_path(path), easy=False)
    except Exception:
        return "", "", []
    if audio is None or not getattr(audio, "tags", None):
        return "", "", []

    tags = audio.tags
    raw_map: dict[str, str] = {}

    if hasattr(tags, "values") and any(hasattr(v, "FrameID") for v in tags.values()):
        main_comment = ""
        main_comment_default_lang = False
        fallback_comment = ""
        for frame in tags.values():
            fid = str(getattr(frame, "FrameID", "") or "").upper()
            if fid == "TXXX":
                desc = str(getattr(frame, "desc", "") or "").strip().upper()
                texts = getattr(frame, "text", []) or []
                val = " ".join(str(x).strip() for x in texts if str(x).strip())
                if desc and val:
                    raw_map[desc] = val
            elif fid == "COMM":
                comm_desc = str(getattr(frame, "desc", "") or "").strip()
                if comm_desc.casefold().startswith("itun"):
                    continue
                texts = getattr(frame, "text", []) or []
                val = " ".join(str(x).strip() for x in texts if str(x).strip())
                if not val:
                    continue
                lang = str(getattr(frame, "lang", "") or "").strip("\x00 ").lower()
                is_default_lang = lang in ("eng", "xxx", "")
                if comm_desc == "":
                    if not main_comment or (is_default_lang and not main_comment_default_lang):
                        main_comment = val
                        main_comment_default_lang = is_default_lang
                elif not fallback_comment:
                    fallback_comment = val
            elif fid in ("TIT2", "TPE1", "TALB", "TCON"):
                texts = getattr(frame, "text", []) or []
                val = " ".join(str(x).strip() for x in texts if str(x).strip())
                key_name = {"TIT2": "TITLE", "TPE1": "ARTIST", "TALB": "ALBUM", "TCON": "GENRE"}[fid]
                if val and key_name not in raw_map:
                    raw_map[key_name] = val
        chosen_comment = main_comment or fallback_comment
        if chosen_comment and "COMMENT" not in raw_map:
            raw_map["COMMENT"] = chosen_comment
    elif hasattr(tags, "items"):
        for k, v in tags.items():
            key_up = str(k).strip().upper()
            if isinstance(v, (list, tuple)):
                val = " ".join(str(x).strip() for x in v if str(x).strip())
            else:
                val = str(v).strip()
            if key_up and val and key_up not in raw_map:
                raw_map[key_up] = val

    tag_order = (
        "DESCRIPTION",
        "COMMENT",
        "KEYWORDS",
        "CATID",
        "CATEGORY",
        "SUBCATEGORY",
        "FXNAME",
        "TITLE",
        "LIBRARY",
        "ALBUM",
        "DESIGNER",
        "ARTIST",
        "GENRE",
        "NOTES",
    )
    fields: list[tuple[str, str]] = []
    for k in tag_order:
        val = raw_map.get(k)
        if val:
            fields.append((f"embedded:tag:{k}", val))
    description = raw_map.get("DESCRIPTION") or raw_map.get("COMMENT") or raw_map.get("TITLE") or ""
    package = raw_map.get("LIBRARY") or raw_map.get("ALBUM") or ""
    return description, package, fields


def _derive_package(rel_path: str, root_label: str) -> str:
    parts = rel_path.split("/")
    return parts[0] if len(parts) > 1 else root_label


def _merge_dirty_embedded_text(dirty_map: dict[str, str], item: _ScannedFile) -> str:
    """Combine dirty user fields with newly scanned embedded tags for FTS5 indexing."""
    tokens: list[str] = []
    seen: set[str] = set()
    for dk in EDITABLE_FIELD_KEYS:
        if dk in dirty_map:
            cleaned = dirty_map[dk].strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                tokens.append(cleaned)
    for dk, dv in dirty_map.items():
        if dk not in FIELD_SPEC_MAP:
            cleaned = dv.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                tokens.append(cleaned)
    for _fname, fval in item.fields:
        cleaned = fval.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            tokens.append(cleaned)
    if not item.fields and item.embedded_text:
        cleaned = item.embedded_text.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            tokens.append(cleaned)
    return " ".join(tokens)


def _flush_batch(conn: sqlite3.Connection, rows: list[_ScannedFile]) -> None:
    if not rows:
        return
    with conn:
        _flush_batch_in_tx(conn, rows)


def _flush_batch_in_tx(conn: sqlite3.Connection, rows: list[_ScannedFile]) -> None:
    if not rows:
        return
    for item in rows:
        fn_nat = natural_sort_key(item.filename)
        rp_nat = natural_path_sort_key_with_leaf(item.rel_path, fn_nat)
        if item.existing_id is None:
            row = conn.execute(
                """
                INSERT INTO files(
                    root_id, folder_id, rel_path, filename, filename_nat, rel_path_nat,
                    ext, size_bytes, mtime_ns,
                    duration_sec, sample_rate, channels, bit_depth, package, description,
                    embedded_text, bext_json, ixml_json, is_available, indexed_at,
                    probe_version
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                ON CONFLICT(root_id, rel_path) DO UPDATE SET
                    folder_id = excluded.folder_id,
                    filename = excluded.filename,
                    filename_nat = excluded.filename_nat,
                    rel_path_nat = excluded.rel_path_nat,
                    ext = excluded.ext,
                    size_bytes = excluded.size_bytes,
                    mtime_ns = excluded.mtime_ns,
                    duration_sec = excluded.duration_sec,
                    sample_rate = excluded.sample_rate,
                    channels = excluded.channels,
                    bit_depth = excluded.bit_depth,
                    package = excluded.package,
                    description = excluded.description,
                    embedded_text = excluded.embedded_text,
                    bext_json = excluded.bext_json,
                    ixml_json = excluded.ixml_json,
                    is_available = 1,
                    indexed_at = excluded.indexed_at,
                    probe_version = excluded.probe_version
                RETURNING id
                """,
                (
                    item.root_id,
                    item.folder_id,
                    item.rel_path,
                    item.filename,
                    fn_nat,
                    rp_nat,
                    item.ext,
                    item.size_bytes,
                    item.mtime_ns,
                    item.duration_sec,
                    item.sample_rate,
                    item.channels,
                    item.bit_depth,
                    item.package,
                    item.description,
                    item.embedded_text,
                    item.bext_json,
                    item.ixml_json,
                    item.indexed_at,
                    item.probe_version,
                ),
            ).fetchone()
            assert row is not None
            file_id = int(row["id"])
        else:
            file_id = item.existing_id
            conflict = conn.execute(
                "SELECT id FROM files WHERE root_id = ? AND rel_path = ? AND id != ?",
                (item.root_id, item.rel_path, file_id),
            ).fetchone()
            if conflict is not None:
                continue
            dirty_rows = conn.execute(
                "SELECT field, value FROM metadata_fields WHERE file_id = ? AND dirty = 1",
                (file_id,),
            ).fetchall()
            dirty_map = {str(r["field"]): str(r["value"]) for r in dirty_rows}
            if "description" in dirty_map:
                keep_desc = dirty_map["description"].strip()
            else:
                keep_desc = item.description
            if not keep_desc and dirty_map.get("fx_name", "").strip():
                keep_desc = dirty_map["fx_name"].strip()
            if "library" in dirty_map:
                keep_pkg = dirty_map["library"].strip()
            else:
                keep_pkg = item.package
            if dirty_map:
                keep_emb = _merge_dirty_embedded_text(dirty_map, item)
            else:
                keep_emb = item.embedded_text
            conn.execute(
                """
                UPDATE files SET
                    folder_id = ?, rel_path = ?, filename = ?, filename_nat = ?,
                    rel_path_nat = ?, ext = ?, size_bytes = ?, mtime_ns = ?,
                    duration_sec = ?, sample_rate = ?, channels = ?, bit_depth = ?,
                    package = ?, description = ?, embedded_text = ?, bext_json = ?,
                    ixml_json = ?, is_available = 1, indexed_at = ?, probe_version = ?
                WHERE id = ?
                """,
                (
                    item.folder_id,
                    item.rel_path,
                    item.filename,
                    fn_nat,
                    rp_nat,
                    item.ext,
                    item.size_bytes,
                    item.mtime_ns,
                    item.duration_sec,
                    item.sample_rate,
                    item.channels,
                    item.bit_depth,
                    keep_pkg,
                    keep_desc,
                    keep_emb,
                    item.bext_json,
                    item.ixml_json,
                    item.indexed_at,
                    item.probe_version,
                    file_id,
                ),
            )
            if item.invalidate_waveform_cache:
                conn.execute("DELETE FROM waveform_cache WHERE file_id = ?", (file_id,))
                conn.execute("DELETE FROM waveform_thumbs WHERE file_id = ?", (file_id,))

        conn.execute(
            "DELETE FROM metadata_fields "
            "WHERE file_id = ? AND source = 'embedded' AND dirty = 0",
            (file_id,),
        )
        if item.fields:
            conn.executemany(
                """
                INSERT INTO metadata_fields(file_id, field, value, source, dirty, updated_at)
                VALUES (?, ?, ?, 'embedded', 0, ?)
                ON CONFLICT(file_id, field) DO UPDATE SET
                    value = CASE
                        WHEN metadata_fields.dirty = 0 THEN excluded.value
                        ELSE metadata_fields.value
                    END,
                    source = CASE
                        WHEN metadata_fields.dirty = 0 THEN 'embedded'
                        ELSE metadata_fields.source
                    END,
                    updated_at = excluded.updated_at
                """,
                [
                    (file_id, f_name, f_val, item.indexed_at)
                    for f_name, f_val in item.fields
                ],
            )


def _recompute_counts(
    conn: sqlite3.Connection,
    root_id: int,
    *,
    prune_empty: bool = True,
    protected_prefixes: set[str] | None = None,
    protection: _FailureProtectionIndex | None = None,
    case_insensitive: bool = False,
) -> None:
    total = conn.execute(
        "SELECT COUNT(*) AS c FROM files WHERE root_id = ?", (root_id,)
    ).fetchone()
    root_count = 0 if total is None else int(total["c"])
    conn.execute("UPDATE roots SET file_count = ? WHERE id = ?", (root_count, root_id))

    direct = dict(
        conn.execute(
            "SELECT folder_id, COUNT(*) FROM files "
            "WHERE root_id = ? AND folder_id IS NOT NULL GROUP BY folder_id",
            (root_id,),
        ).fetchall()
    )
    folder_rows = conn.execute(
        "SELECT id, parent_id, rel_path FROM folders WHERE root_id = ?", (root_id,)
    ).fetchall()
    children: dict[int, list[int]] = {}
    rel_by_id: dict[int, str] = {}
    for row in folder_rows:
        fid = int(row["id"])
        rel_by_id[fid] = str(row["rel_path"])
        pid = row["parent_id"]
        if pid is not None:
            children.setdefault(int(pid), []).append(fid)

    totals: dict[int, int] = {}

    def dfs(fid: int) -> int:
        if fid in totals:
            return totals[fid]
        val = int(direct.get(fid, 0))
        for cid in children.get(fid, ()):
            val += dfs(cid)
        totals[fid] = val
        return val

    for row in folder_rows:
        dfs(int(row["id"]))

    conn.executemany(
        "UPDATE folders SET file_count = ? WHERE id = ?",
        [(count, fid) for fid, count in totals.items()],
    )
    if not prune_empty:
        return
    # Prune folders with 0 files recursively only when online scan finished cleanly.
    if protection is None:
        prot = protected_prefixes or set()
        protection = _FailureProtectionIndex.build(prot, (), case_insensitive=case_insensitive)
    if protection.protect_all_folders:
        return

    empty_ids = [
        fid
        for fid, count in totals.items()
        if count == 0 and not protection.is_folder_protected(rel_by_id.get(fid, ""))
    ]
    if empty_ids:
        step = _safe_var_chunk_size(conn)
        for i in range(0, len(empty_ids), step):
            chunk = empty_ids[i : i + step]
            placeholders = ",".join("?" for _ in chunk)
            conn.execute(f"DELETE FROM folders WHERE id IN ({placeholders})", chunk)
