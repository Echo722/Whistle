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
from collections.abc import Callable, Iterable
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
    VIDEO_PROBE_VERSION,
    ensure_schema,
    fts_stat1_row_estimate,
    open_connection,
    refresh_fts_stats,
    repair_fts_stat1_if_poisoned,
)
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

    __slots__ = ("_by_parent", "_folded")

    def __init__(self) -> None:
        self._by_parent: dict[str, str | dict[str, None]] = {}
        self._folded: dict[str, dict[str, str | list[str]]] = {}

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
        self._folded.pop(parent, None)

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
            self._folded.pop(new_parent, None)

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

    @classmethod
    def build(
        cls,
        failed_prefixes: Iterable[str],
        failed_rel_paths: Iterable[str] = (),
        *,
        case_insensitive: bool = False,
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
        if rp in self.exact_set or rp in self.prefix_set:
            return True
        if not self.prefix_set:
            return False
        idx = rp.rfind("/")
        while idx > 0:
            if rp[:idx] in self.prefix_set:
                return True
            idx = rp.rfind("/", 0, idx)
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
            existing_error_rels = _load_existing_scan_error_rels(conn, root_id)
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
                current_entry_rels = {
                    f"{cur_rel}/{entry.name}" if cur_rel else entry.name for entry in entries
                }
                subdirs: list[
                    tuple[os.DirEntry[str], str | None, tuple[int, int] | None]
                ] = []
                audio_entries: list[os.DirEntry[str]] = []
                for entry in entries:
                    entry_rel = f"{cur_rel}/{entry.name}" if cur_rel else entry.name
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.name.startswith("._"):
                            continue
                        if entry.is_dir(follow_symlinks=False):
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
                            ext = Path(entry.name).suffix.lower()
                            if ext in allowed_exts:
                                audio_entries.append(entry)
                    except OSError as exc:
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
            )
            removed = 0
            if not self._cancel.is_set():
                missing_ids = [
                    info[0]
                    for rp, info in existing.items()
                    if rp not in seen_rel_paths and not protection.is_file_protected(rp)
                ]
                if missing_ids:
                    for i in range(0, len(missing_ids), 500):
                        chunk = missing_ids[i : i + 500]
                        placeholders = ",".join("?" for _ in chunk)
                        conn.execute(f"DELETE FROM files WHERE id IN ({placeholders})", chunk)
                    removed = len(missing_ids)
                stale_error_rels = existing_error_rels - current_error_rels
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
        include_ignored: bool = False,
        on_progress: Callable[[int, int, str], None] | None = None,
    ) -> RetryErrorsReport:
        """Targetedly retry previously recorded scan errors without rescanning the full library."""
        self._cancel.clear()
        self._pause_clear.set()
        conn = open_connection(self.db_path)
        try:
            ensure_schema(conn)
            where: list[str] = []
            params: list[object] = []
            if error_ids is not None:
                ids = list(dict.fromkeys(int(x) for x in error_ids))
                if not ids:
                    return RetryErrorsReport(0, 0, 0, 0, 0)
                ph = ",".join("?" for _ in ids)
                where.append(f"se.id IN ({ph})")
                params.extend(ids)
            else:
                if root_id is not None:
                    where.append("se.root_id = ?")
                    params.append(int(root_id))
                if not include_ignored:
                    where.append("se.ignored = 0")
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
            roots_online_cache: dict[int, bool] = {}
            folders_cache: dict[int, dict[str, int]] = {}
            existing_files_cache: dict[
                int, dict[str, tuple[int, int, int, int, int | None, int]]
            ] = {}
            allowed_exts = MEDIA_EXTENSIONS if self._include_videos else AUDIO_EXTENSIONS
            case_insensitive = _is_case_insensitive_fs()

            for idx, r in enumerate(rows, start=1):
                if self._cancel.is_set():
                    break
                err_id = int(r["id"])
                rid = int(r["root_id"])
                root_path = Path(str(r["root_path"]))
                root_label = str(r["root_label"])
                rel_path = str(r["rel_path"] or "")
                filename = str(r["filename"] or Path(rel_path).name or root_label)
                entry_type = str(r["entry_type"] or "file")
                if on_progress is not None:
                    on_progress(idx, total, filename)

                is_on = roots_online_cache.get(rid)
                if is_on is None:
                    is_on = _safe_is_dir(root_path)
                    roots_online_cache[rid] = is_on
                if not is_on:
                    skipped_offline += 1
                    continue

                attempted += 1
                target_path = root_path / Path(rel_path) if rel_path else root_path

                if not safe_path_exists(target_path):
                    if not _safe_is_dir(root_path):
                        roots_online_cache[rid] = False
                        skipped_offline += 1
                        attempted -= 1
                        continue
                    with conn:
                        conn.execute("DELETE FROM scan_errors WHERE id = ?", (err_id,))
                    cleaned += 1
                    continue

                if rid not in folders_cache:
                    folders_cache[rid] = _load_existing_folders(conn, rid)[0]
                folders_by_rel = folders_cache[rid]
                existing_files = existing_files_cache.setdefault(
                    rid, _load_existing_files(conn, rid)
                )

                if entry_type == "dir":
                    depth_parts = [p for p in rel_path.split("/") if p]
                    if len(depth_parts) > MAX_SCAN_DEPTH:
                        with conn:
                            conn.execute(
                                "UPDATE scan_errors SET stage = 'skip_dir', "
                                "error_code = 'dir_skipped', error_message = ?, raw_error = ?, "
                                "retry_count = retry_count + 1, last_seen_at = ? WHERE id = ?",
                                (
                                    f"超过最大扫描深度（{MAX_SCAN_DEPTH} 层），已跳过此目录",
                                    f"depth={len(depth_parts)} > MAX_SCAN_DEPTH={MAX_SCAN_DEPTH}",
                                    time.time(),
                                    err_id,
                                ),
                            )
                        still_failed += 1
                        continue
                    anc_reals, anc_inodes, is_loop, loop_target = (
                        _collect_ancestor_dir_identities(
                            root_path, rel_path, case_insensitive=case_insensitive
                        )
                    )
                    if is_loop:
                        msg = (
                            "目录为符号链接，默认跳过不索引"
                            if loop_target == "symlink"
                            else "检测到目录环路（符号链接/联接点循环引用），已跳过"
                        )
                        with conn:
                            conn.execute(
                                "UPDATE scan_errors SET stage = 'skip_dir', "
                                "error_code = 'dir_skipped', error_message = ?, raw_error = ?, "
                                "retry_count = retry_count + 1, last_seen_at = ? WHERE id = ?",
                                (msg, f"loop_target={loop_target}", time.time(), err_id),
                            )
                        still_failed += 1
                        continue
                    ok_dir, sub_added, sub_cancelled, sub_err = _retry_directory_subtree(
                        conn,
                        root_id=rid,
                        root_path=root_path,
                        root_label=root_label,
                        dir_path=target_path,
                        dir_rel=rel_path,
                        folders_by_rel=folders_by_rel,
                        existing_files=existing_files,
                        allowed_exts=allowed_exts,
                        case_insensitive=case_insensitive,
                        init_anc_reals=anc_reals,
                        init_anc_inodes=anc_inodes,
                        cancel_event=self._cancel,
                    )
                    if sub_added > 0:
                        files_indexed += sub_added
                        affected_roots.add(rid)
                    if sub_cancelled:
                        attempted -= 1
                        break
                    if ok_dir:
                        with conn:
                            conn.execute("DELETE FROM scan_errors WHERE id = ?", (err_id,))
                        recovered += 1
                    else:
                        code, msg, raw_err = sub_err or (
                            "dir_read_failed",
                            "目录仍无法读取",
                            "",
                        )
                        with conn:
                            conn.execute(
                                "UPDATE scan_errors SET error_code = ?, error_message = ?, "
                                "raw_error = ?, retry_count = retry_count + 1, last_seen_at = ? "
                                "WHERE id = ?",
                                (code, msg, raw_err, time.time(), err_id),
                            )
                        still_failed += 1
                    continue

                # File entry retry: drop entries whose extension is outside current scan scope
                ext = (Path(filename).suffix or Path(rel_path).suffix).lower()
                if ext not in allowed_exts:
                    with conn:
                        conn.execute("DELETE FROM scan_errors WHERE id = ?", (err_id,))
                    cleaned += 1
                    continue

                try:
                    st = safe_stat(target_path, follow_symlinks=False)
                except OSError as exc:
                    if not _safe_is_dir(root_path):
                        roots_online_cache[rid] = False
                        skipped_offline += 1
                        attempted -= 1
                        continue
                    code, msg, raw_err = _classify_scan_exception(
                        exc, stage="stat", path=target_path
                    )
                    with conn:
                        conn.execute(
                            "UPDATE scan_errors SET stage = 'stat', error_code = ?, "
                            "error_message = ?, raw_error = ?, retry_count = retry_count + 1, "
                            "last_seen_at = ? WHERE id = ?",
                            (code, msg, raw_err, time.time(), err_id),
                        )
                    still_failed += 1
                    continue

                parent_rel = Path(rel_path).parent.as_posix()
                if parent_rel in ("", "."):
                    folder_id = None
                else:
                    folder_id = _ensure_folder_chain(conn, rid, parent_rel, folders_by_rel)

                prev = existing_files.get(rel_path)
                record, err_detail = _inspect_audio_file_detailed(
                    target_path,
                    root_id=rid,
                    folder_id=folder_id,
                    rel_path=rel_path,
                    root_label=root_label,
                    size_bytes=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                    existing_id=None if prev is None else prev[0],
                )
                if record is not None:
                    _flush_batch(conn, [record])
                    rec_id = record.existing_id
                    if rec_id is None:
                        id_row = conn.execute(
                            "SELECT id FROM files WHERE root_id = ? AND rel_path = ?",
                            (rid, rel_path),
                        ).fetchone()
                        if id_row is not None:
                            rec_id = int(id_row["id"])
                    if rec_id is not None:
                        existing_files[rel_path] = (
                            rec_id,
                            int(record.size_bytes),
                            int(record.mtime_ns),
                            1,
                            record.folder_id,
                            int(record.probe_version),
                        )
                    with conn:
                        conn.execute("DELETE FROM scan_errors WHERE id = ?", (err_id,))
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
                    with conn:
                        conn.execute(
                            "UPDATE scan_errors SET stage = ?, error_code = ?, "
                            "error_message = ?, raw_error = ?, size_bytes = ?, mtime_ns = ?, "
                            "retry_count = retry_count + 1, last_seen_at = ? WHERE id = ?",
                            (
                                stage_name,
                                code,
                                msg,
                                raw_err,
                                int(st.st_size),
                                int(st.st_mtime_ns),
                                time.time(),
                                err_id,
                            ),
                        )
                    still_failed += 1

            for rid in affected_roots:
                _recompute_counts(conn, rid, prune_empty=False)
            if files_indexed >= 500:
                refresh_fts_stats(conn)
            conn.commit()
            return RetryErrorsReport(
                attempted=attempted,
                recovered=recovered,
                cleaned=cleaned,
                still_failed=still_failed,
                skipped_offline=skipped_offline,
                files_indexed=files_indexed,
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


def _load_existing_scan_error_rels(conn: sqlite3.Connection, root_id: int) -> set[str]:
    rows = conn.execute(
        "SELECT rel_path FROM scan_errors WHERE root_id = ?", (root_id,)
    ).fetchall()
    return {str(r["rel_path"]) for r in rows}


def _flush_scan_errors(conn: sqlite3.Connection, errors_list: list[_PendingScanError]) -> None:
    if not errors_list:
        return
    with conn:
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


def _delete_scan_errors_by_rels(
    conn: sqlite3.Connection, root_id: int, rel_paths: Iterable[str]
) -> None:
    rels = list(dict.fromkeys(str(r) for r in rel_paths))
    if not rels:
        return
    with conn:
        for i in range(0, len(rels), 500):
            chunk = rels[i : i + 500]
            ph = ",".join("?" for _ in chunk)
            conn.execute(
                f"DELETE FROM scan_errors WHERE root_id = ? AND rel_path IN ({ph})",
                [int(root_id), *chunk],
            )


def _ensure_folder_chain(
    conn: sqlite3.Connection,
    root_id: int,
    folder_rel: str,
    folders_by_rel: dict[str, int],
) -> int | None:
    clean = folder_rel.strip("/")
    if not clean:
        return None
    existing_fid = folders_by_rel.get(clean)
    if existing_fid is not None:
        return existing_fid
    parts = [p for p in clean.split("/") if p]
    parent_id: int | None = None
    acc = ""
    with conn:
        for part in parts:
            acc = f"{acc}/{part}" if acc else part
            fid = folders_by_rel.get(acc)
            if fid is None:
                fid = _insert_folder(conn, root_id, parent_id, acc, part)
                folders_by_rel[acc] = fid
            parent_id = fid
    return parent_id


def _retry_directory_subtree(
    conn: sqlite3.Connection,
    *,
    root_id: int,
    root_path: Path,
    root_label: str,
    dir_path: Path,
    dir_rel: str,
    folders_by_rel: dict[str, int],
    existing_files: dict[str, tuple[int, int, int, int, int | None, int]],
    allowed_exts: frozenset[str],
    case_insensitive: bool,
    init_anc_reals: frozenset[str] | None = None,
    init_anc_inodes: frozenset[tuple[int, int]] | None = None,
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
    dir_fid = _ensure_folder_chain(conn, root_id, dir_rel, folders_by_rel) if dir_rel else None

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
    ] = deque([(dir_path, dir_rel, dir_fid, base_depth, init_reals, init_inodes, initial_entries)])
    pending_rows: list[_ScannedFile] = []
    pending_errors: list[_PendingScanError] = []
    added_count = 0
    cancelled = False

    def _flush_and_refresh_existing(rows_batch: list[_ScannedFile]) -> None:
        _flush_batch(conn, rows_batch)
        missing_rels: list[str] = []
        for item in rows_batch:
            if item.existing_id is not None:
                existing_files[item.rel_path] = (
                    item.existing_id,
                    int(item.size_bytes),
                    int(item.mtime_ns),
                    1,
                    item.folder_id,
                    int(item.probe_version),
                )
            else:
                missing_rels.append(item.rel_path)
        for i in range(0, len(missing_rels), 500):
            chunk = missing_rels[i : i + 500]
            ph = ",".join("?" for _ in chunk)
            fetched = conn.execute(
                "SELECT id, rel_path, size_bytes, mtime_ns, is_available, folder_id, probe_version "
                f"FROM files WHERE root_id = ? AND rel_path IN ({ph})",
                [int(root_id), *chunk],
            ).fetchall()
            for fr in fetched:
                existing_files[str(fr["rel_path"])] = (
                    int(fr["id"]),
                    int(fr["size_bytes"]),
                    int(fr["mtime_ns"]),
                    int(fr["is_available"]),
                    None if fr["folder_id"] is None else int(fr["folder_id"]),
                    int(fr["probe_version"] or 0),
                )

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
                continue

        for entry in entries:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            entry_rel = f"{cur_rel}/{entry.name}" if cur_rel else entry.name
            try:
                if entry.is_symlink() or entry.name.startswith("._"):
                    continue
                if entry.is_dir(follow_symlinks=False):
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
                    sub_fid = _ensure_folder_chain(conn, root_id, entry_rel, folders_by_rel)
                    queue.append(
                        (
                            sub_path,
                            entry_rel,
                            sub_fid,
                            depth + 1,
                            anc_reals | ({sub_real} if sub_real is not None else set()),
                            anc_inodes | ({sub_inode} if sub_inode is not None else set()),
                            None,
                        )
                    )
                elif entry.is_file(follow_symlinks=False):
                    if Path(entry.name).suffix.lower() not in allowed_exts:
                        continue
                    st = entry.stat(follow_symlinks=False)
                    prev = existing_files.get(entry_rel)
                    if (
                        prev is not None
                        and prev[1] == st.st_size
                        and prev[2] == st.st_mtime_ns
                        and prev[3] == 1
                        and prev[4] == cur_fid
                    ):
                        continue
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
                    )
                    if rec is not None:
                        pending_rows.append(rec)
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

        if len(pending_rows) >= BATCH_SIZE:
            _flush_and_refresh_existing(pending_rows)
            pending_rows.clear()
        if len(pending_errors) >= _ERROR_FLUSH_BATCH_SIZE:
            _flush_scan_errors(conn, pending_errors)
            pending_errors.clear()
        if cancelled:
            break

    if pending_rows:
        _flush_and_refresh_existing(pending_rows)
    if pending_errors:
        _flush_scan_errors(conn, pending_errors)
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


def _flush_case_renames(
    conn: sqlite3.Connection,
    root_id: int,
    renames: list[tuple[int, int | None, str, str]],
) -> None:
    """Update case-only file path renames in place without changing ``files.id``."""
    if not renames:
        return
    with conn:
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
                "DELETE FROM metadata_fields WHERE file_id = ? AND source = 'embedded' AND dirty = 0",
                (file_id,),
            )
            if item.fields:
                conn.executemany(
                    """
                    INSERT INTO metadata_fields(file_id, field, value, source, dirty, updated_at)
                    VALUES (?, ?, ?, 'embedded', 0, ?)
                    ON CONFLICT(file_id, field) DO UPDATE SET
                        value = CASE WHEN metadata_fields.dirty = 0 THEN excluded.value ELSE metadata_fields.value END,
                        source = CASE WHEN metadata_fields.dirty = 0 THEN 'embedded' ELSE metadata_fields.source END,
                        updated_at = excluded.updated_at
                    """,
                    [(file_id, f_name, f_val, item.indexed_at) for f_name, f_val in item.fields],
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
        for i in range(0, len(empty_ids), 500):
            chunk = empty_ids[i : i + 500]
            placeholders = ",".join("?" for _ in chunk)
            conn.execute(f"DELETE FROM folders WHERE id IN ({placeholders})", chunk)
