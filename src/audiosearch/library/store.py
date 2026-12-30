"""Thread-safe SQLite store for local audio library browsing and querying."""

from __future__ import annotations

import array
import json
import os
import sqlite3
import stat
import threading
import time
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from audiosearch.fs_paths import safe_path_exists as _fs_safe_path_exists
from audiosearch.fs_paths import safe_realpath, safe_scandir
from audiosearch.library.metadata_fields import (
    EDITABLE_FIELD_KEYS,
    FIELD_SPEC_MAP,
    apply_field_transform,
    compute_file_summary_columns,
    extract_canonical_from_raw,
)
from audiosearch.library.natural_sort import (
    natural_path_sort_key_with_leaf,
    natural_sort_key,
)
from audiosearch.library.peaks import (
    PeakData,
    deserialize_peaks,
    peaks_to_thumbnail,
    peaks_to_thumbnail_spectral,
    serialize_peaks,
)
from audiosearch.library.schema import (
    MIN_FILES_FOR_ANALYZE,
    _probe_table_rows_at_least,
    backfill_natural_sort_columns,
    ensure_schema,
    has_files_stat1,
    is_natural_sort_indexed,
    is_sqlite_stat1_truncated,
    open_connection,
    repair_fts_stat1_if_poisoned,
)
from audiosearch.library.search_syntax import (
    _escape_like,
    build_where_clause,
    extract_absolute_path_query,
    extract_positive_like_patterns,
    normalize_abs_path,
)


def _join_balanced_or(clauses: list[str]) -> str:
    """Combine SQL boolean expressions with ``OR`` in a balanced binary tree (O(log N) depth)."""
    if not clauses:
        return "0 = 1"
    if len(clauses) == 1:
        return clauses[0]
    mid = len(clauses) // 2
    left = _join_balanced_or(clauses[:mid])
    right = _join_balanced_or(clauses[mid:])
    return f"({left} OR {right})"


def _strip_casefolded_prefix(norm_orig: str, prefix_cf: str) -> str:
    """Slice ``norm_orig`` past ``prefix_cf`` using segment count (safe for Unicode casefold)."""
    slash_count = prefix_cf.count("/")
    parts = norm_orig.split("/", slash_count)
    return parts[slash_count].strip("/") if len(parts) > slash_count else ""


def safe_path_exists(path: str | Path) -> bool:
    """Check filesystem existence safely without raising WinError / OSError on offline drives."""
    return _fs_safe_path_exists(path)


KEYWORD_RELEVANCE_SORT = "keyword_relevance"
KEYWORD_BM25_WEIGHTS: tuple[float, float, float, float, float] = (5.0, 1.0, 1.5, 2.0, 0.5)
KEYWORD_BM25_EXPR = "bm25(files_fts, 5.0, 1.0, 1.5, 2.0, 0.5)"

SORT_COLUMN_SQL: dict[str, str] = {
    "filename": "f.filename_nat",
    "favorite": "COALESCE(um.favorite, 0)",
    "description": "f.description COLLATE NOCASE",
    "duration_sec": "f.duration_sec",
    "sample_rate": "f.sample_rate",
    "channels": "f.channels",
    "bit_depth": "f.bit_depth",
    "ext": "f.ext COLLATE NOCASE",
    "size_bytes": "f.size_bytes",
    "package": "f.package COLLATE NOCASE",
    "rel_path": "f.rel_path_nat",
    "played_at": "COALESCE(rp.played_at, 0.0)",
}


def _build_like_relevance_expr(
    patterns: list[str], *, alias: str = "f"
) -> tuple[str, list[str]]:
    """Build a weighted SQL LIKE hit-score expression matching ``KEYWORD_BM25_WEIGHTS``."""
    parts: list[str] = []
    params: list[str] = []
    for pat in patterns:
        parts.append(
            f"(CASE WHEN {alias}.filename LIKE ? ESCAPE '\\' THEN 5.0 ELSE 0.0 END"
            f" + CASE WHEN {alias}.description LIKE ? ESCAPE '\\' THEN 2.0 ELSE 0.0 END"
            f" + CASE WHEN {alias}.package LIKE ? ESCAPE '\\' THEN 1.5 ELSE 0.0 END"
            f" + CASE WHEN {alias}.rel_path LIKE ? ESCAPE '\\' THEN 1.0 ELSE 0.0 END"
            f" + CASE WHEN {alias}.embedded_text LIKE ? ESCAPE '\\' THEN 0.5 ELSE 0.0 END)"
        )
        params.extend([pat] * 5)
    return " + ".join(parts), params


@dataclass(frozen=True, slots=True)
class QueryFilter:
    """R4 structured filters combinable across Keyword, AI Semantic, and Views."""

    ext: str | None = None
    min_duration: float | None = None
    max_duration: float | None = None
    favorites_only: bool = False
    online_only: bool = False
    recent_only: bool = False
    collection_id: int | None = None
    collection_direct_only: bool = False
    include_hidden: bool = False

    def is_default(self) -> bool:
        return (
            not self.ext
            and self.min_duration is None
            and self.max_duration is None
            and not self.favorites_only
            and not self.online_only
            and not self.recent_only
            and self.collection_id is None
            and not self.collection_direct_only
            and not self.include_hidden
        )

    def active_count(self) -> int:
        count = 0
        if self.ext:
            count += 1
        if self.min_duration is not None or self.max_duration is not None:
            count += 1
        if self.favorites_only:
            count += 1
        if self.online_only:
            count += 1
        return count


@dataclass(frozen=True, slots=True)
class CollectionRecord:
    id: int
    name: str
    sort_order: int
    folder_count: int
    file_count: int


@dataclass(frozen=True, slots=True)
class CollectionFolderRecord:
    id: int
    collection_id: int
    root_id: int
    folder_id: int | None
    folder_rel_path: str
    label: str
    root_path: str
    sort_order: int = 0


def _prune_overlapping_folder_mounts(
    mounts: list[tuple[int, int | None, str]],
) -> list[tuple[int, int | None, str]]:
    """Deduplicate mounts and drop child paths shadowed by an ancestor mount in the same root."""
    by_root: dict[int, dict[str, tuple[int | None, str]]] = {}
    for rid, fid, rp in mounts:
        clean_rp = str(rp or "").strip("/")
        key = clean_rp.casefold()
        root_bucket = by_root.setdefault(int(rid), {})
        if key not in root_bucket:
            root_bucket[key] = (fid, clean_rp)

    out: list[tuple[int, int | None, str]] = []
    for rid, bucket in by_root.items():
        kept: list[tuple[str, int | None, str]] = []
        for key, (fid, clean_rp) in sorted(bucket.items(), key=lambda kv: (len(kv[0]), kv[0])):
            if any(anc_key == "" or key.startswith(anc_key + "/") for anc_key, _, _ in kept):
                continue
            kept.append((key, fid, clean_rp))
            out.append((rid, fid, clean_rp))
    return out


@dataclass(frozen=True, slots=True)
class SearchHistoryRecord:
    id: int
    query: str
    mode: str
    result_count: int
    pinned: bool
    last_used_at: float


@dataclass(frozen=True, slots=True)
class RootRecord:
    id: int
    path: str
    label: str
    is_online: bool
    file_count: int
    last_scan_at: float | None
    status: str
    needs_availability_sync: bool = False


@dataclass(frozen=True, slots=True)
class FolderRecord:
    id: int
    root_id: int
    parent_id: int | None
    rel_path: str
    name: str
    file_count: int


@dataclass(frozen=True, slots=True)
class FileRecord:
    id: int
    root_id: int
    folder_id: int | None
    root_path: str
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
    is_available: bool
    thumb_blob: bytes | None = None
    spectral_thumb_blob: bytes | None = None
    favorite: bool = False
    note: str = ""
    is_hidden: bool = False
    is_dirty: bool = False

    @property
    def full_path(self) -> Path:
        return Path(self.root_path) / Path(self.rel_path)


@dataclass(frozen=True, slots=True)
class WriteBatchRecord:
    batch_id: str
    created_at: float
    file_count: int
    backup_dir: str
    status: str


@dataclass(frozen=True, slots=True)
class RenameBatchRecord:
    batch_id: str
    created_at: float
    file_count: int
    template: str
    manifest_path: str
    status: str


@dataclass(frozen=True, slots=True)
class ScanErrorRecord:
    id: int
    root_id: int
    root_path: str
    root_label: str
    rel_path: str
    filename: str
    entry_type: str
    stage: str
    error_code: str
    error_message: str
    raw_error: str
    size_bytes: int
    mtime_ns: int
    retry_count: int
    ignored: bool
    first_seen_at: float
    last_seen_at: float

    @property
    def full_path(self) -> Path:
        if not self.rel_path:
            return Path(self.root_path)
        return Path(self.root_path) / Path(self.rel_path)


class LibraryStore:
    """Thread-safe access layer over ``library.sqlite3``."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._conn_lock = threading.Lock()
        self._conns: list[tuple[int, sqlite3.Connection]] = []
        self._index_version = 0
        self._root_realpath_cache: dict[int, tuple[str, Path]] = {}
        try:
            conn = self._conn()
            ensure_schema(conn)
            self._nat_index_ready = is_natural_sort_indexed(conn)
        except BaseException:
            self.close()
            raise

    @property
    def is_natural_sort_ready(self) -> bool:
        with self._lock:
            return self._nat_index_ready

    def ensure_natural_sort_index(
        self,
        *,
        cancel_event: threading.Event | None = None,
        batch_size: int = 25_000,
    ) -> bool:
        """Complete v7 natural-sort column backfill & covering indexes if deferred on large DBs.

        Returns ``True`` if this call upgraded the DB from unindexed to indexed state.
        """
        if self.is_natural_sort_ready:
            return False
        conn = self._conn()
        if is_natural_sort_indexed(conn):
            with self._lock:
                self._nat_index_ready = True
            return False
        done = backfill_natural_sort_columns(
            conn, cancel_event=cancel_event, batch_size=batch_size
        )
        if done:
            with self._lock:
                self._nat_index_ready = True
            self.bump_index_version()
            return True
        return False

    @property
    def index_version(self) -> int:
        with self._lock:
            return self._index_version

    def bump_index_version(self) -> int:
        with self._lock:
            self._index_version += 1
            return self._index_version

    def _conn(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = open_connection(self.db_path)
            self._local.conn = conn
            tid = threading.get_ident()
            with self._conn_lock:
                self._conns.append((tid, conn))
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Run one or more store mutations in a single atomic SQLite transaction."""
        conn = self._conn()
        depth = int(getattr(self._local, "tx_depth", 0))
        sp_name = f"whistle_sp_{depth}" if depth > 0 else ""
        if depth == 0:
            if not conn.in_transaction:
                conn.execute("BEGIN")
        else:
            conn.execute(f"SAVEPOINT {sp_name}")
        self._local.tx_depth = depth + 1
        try:
            yield conn
            if depth == 0:
                if conn.in_transaction:
                    conn.commit()
            else:
                conn.execute(f"RELEASE SAVEPOINT {sp_name}")
        except BaseException:
            if depth == 0:
                if conn.in_transaction:
                    try:
                        conn.rollback()
                    except sqlite3.Error:
                        pass
            else:
                try:
                    conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                    conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                except sqlite3.Error:
                    pass
            raise
        finally:
            self._local.tx_depth = depth

    def interrupt_thread(self, thread_id: int | None) -> bool:
        """Safely interrupt tracked SQLite connection(s) owned by ``thread_id``."""
        if thread_id is None:
            return False
        target_tid = int(thread_id)
        interrupted = False
        with self._conn_lock:
            for tid, conn in self._conns:
                if tid == target_tid:
                    try:
                        conn.interrupt()
                        interrupted = True
                    except sqlite3.Error:
                        pass
        return interrupted

    def interrupt_all(
        self,
        *,
        skip_thread_ids: set[int] | None = None,
        only_current_thread: bool = False,
    ) -> None:
        """Interrupt in-flight SQLite operations across tracked connections."""
        cur_tid = threading.get_ident()
        skip = skip_thread_ids or set()
        with self._conn_lock:
            for tid, conn in self._conns:
                if (only_current_thread and tid != cur_tid) or (tid in skip):
                    continue
                try:
                    conn.interrupt()
                except sqlite3.Error:
                    pass

    def close_current_thread(self) -> None:
        """Close and untrack the calling thread's SQLite connection, if open."""
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            return
        self._local.conn = None
        self._local.tx_depth = 0
        cur_tid = threading.get_ident()
        with self._conn_lock:
            still_tracked = any(tid == cur_tid and c is conn for tid, c in self._conns)
            if still_tracked:
                self._conns = [
                    (tid, c) for tid, c in self._conns if not (tid == cur_tid and c is conn)
                ]
                try:
                    conn.close()
                except sqlite3.Error:
                    pass

    def run_analyze_if_needed(
        self,
        *,
        force: bool = False,
        changed_rows: int | None = None,
        min_rows: int = MIN_FILES_FOR_ANALYZE,
    ) -> bool:
        """Maintain healthy ``sqlite_stat1`` without empty-DB poisoning or ``analysis_limit`` truncation.

        - Repairs any poisoned small ``files_fts_data`` stat entry immediately.
        - Skips full ``ANALYZE`` when ``files`` has fewer than ``min_rows`` rows so a
          freshly initialized empty/tiny library never locks ``files_fts_data = 2`` into
          ``sqlite_stat1``.
        - Automatically re-runs full unthrottled ``ANALYZE`` when legacy
          ``PRAGMA analysis_limit = 1000`` truncation is detected or when
          ``changed_rows`` represents a major delta (``>= max(5_000, total_est // 10)``).
        """
        conn = self._conn()
        repaired_fts = repair_fts_stat1_if_poisoned(conn)
        has_enough_files = _probe_table_rows_at_least(conn, "files", max(1, int(min_rows)))
        major_delta = False
        if changed_rows is not None and int(changed_rows) > 0:
            est_row = conn.execute("SELECT COALESCE(SUM(file_count), 0) FROM roots").fetchone()
            total_est = int(est_row[0] or 0) if est_row is not None else 0
            major_delta = int(changed_rows) >= max(5_000, total_est // 10)
        ran_full = False
        if has_enough_files:
            has_files_stats = has_files_stat1(conn)
            need_full = force or major_delta or not has_files_stats
            if not need_full:
                try:
                    conn.execute("PRAGMA optimize")
                except sqlite3.Error:
                    pass
            if need_full or is_sqlite_stat1_truncated(conn):
                try:
                    conn.execute("PRAGMA analysis_limit = 0")
                except sqlite3.Error:
                    pass
                conn.execute("ANALYZE")
                ran_full = True
        conn.commit()
        return ran_full or repaired_fts

    def close(
        self,
        *,
        skip_thread_ids: set[int] | None = None,
        only_current_thread: bool = False,
    ) -> None:
        cur_tid = threading.get_ident()
        skip = skip_thread_ids or set()
        with self._conn_lock:
            to_close: list[tuple[int, sqlite3.Connection]] = []
            kept: list[tuple[int, sqlite3.Connection]] = []
            for tid, conn in self._conns:
                if (only_current_thread and tid != cur_tid) or (tid in skip):
                    kept.append((tid, conn))
                else:
                    to_close.append((tid, conn))
            self._conns = kept
            closed_current = any(tid == cur_tid for tid, _ in to_close)
            for _tid, conn in to_close:
                try:
                    conn.interrupt()
                except sqlite3.Error:
                    pass
            for _tid, conn in to_close:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
        if closed_current:
            self._local.conn = None
            self._local.tx_depth = 0

    # -- roots -------------------------------------------------------------
    def add_root(self, path: str | Path, label: str | None = None) -> RootRecord:
        resolved = str(Path(path).resolve())
        display = label or Path(resolved).name or resolved
        online = 1 if safe_path_exists(resolved) else 0
        conn = self._conn()
        existing = conn.execute("SELECT id FROM roots WHERE path = ?", (resolved,)).fetchone()
        if existing is None:
            max_row = conn.execute("SELECT COALESCE(MAX(sort_order), 0) FROM roots").fetchone()
            max_ord = 0 if max_row is None else int(max_row[0])
            next_ord = (max_ord + 1) if max_ord > 0 else 0
            conn.execute(
                """
                INSERT INTO roots(path, label, is_online, status, sort_order)
                VALUES (?, ?, ?, ?, ?)
                """,
                (resolved, display, online, "idle" if online else "offline", next_ord),
            )
        else:
            conn.execute(
                """
                UPDATE roots SET label = ?, is_online = ? WHERE id = ?
                """,
                (display, online, int(existing["id"])),
            )
        conn.commit()
        with self._lock:
            self._root_realpath_cache.clear()
        self.bump_index_version()
        row = conn.execute("SELECT * FROM roots WHERE path = ?", (resolved,)).fetchone()
        assert row is not None
        return _row_to_root(row)

    def remove_root(self, root_id: int) -> None:
        conn = self._conn()
        conn.execute("DELETE FROM roots WHERE id = ?", (root_id,))
        conn.commit()
        with self._lock:
            self._root_realpath_cache.pop(int(root_id), None)
        self.bump_index_version()

    def list_roots(self) -> list[RootRecord]:
        rows = self._conn().execute("SELECT * FROM roots").fetchall()
        items = [(int(r["sort_order"] or 0), _row_to_root(r)) for r in rows]
        items.sort(
            key=lambda pair: (
                0 if pair[0] > 0 else 1,
                pair[0],
                natural_sort_key(pair[1].label),
                pair[1].id,
            )
        )
        return [rec for _, rec in items]

    def reorder_roots(self, ordered_root_ids: list[int]) -> None:
        current_ids = [r.id for r in self.list_roots()]
        valid = set(current_ids)
        merged: list[int] = []
        seen: set[int] = set()
        for rid in ordered_root_ids:
            rid_int = int(rid)
            if rid_int in valid and rid_int not in seen:
                seen.add(rid_int)
                merged.append(rid_int)
        for rid_int in current_ids:
            if rid_int not in seen:
                seen.add(rid_int)
                merged.append(rid_int)
        if not merged:
            return
        conn = self._conn()
        with conn:
            conn.executemany(
                "UPDATE roots SET sort_order = ? WHERE id = ?",
                [(pos, rid_int) for pos, rid_int in enumerate(merged, start=1)],
            )

    def get_root(self, root_id: int) -> RootRecord | None:
        row = self._conn().execute("SELECT * FROM roots WHERE id = ?", (root_id,)).fetchone()
        return None if row is None else _row_to_root(row)

    def refresh_roots_online(
        self, *, cancel_event: threading.Event | None = None
    ) -> list[RootRecord]:
        roots = self.list_roots()
        updates: list[tuple[int, bool]] = []
        for root in roots:
            if cancel_event is not None and cancel_event.is_set():
                return roots
            online_now = safe_path_exists(root.path)
            if online_now != root.is_online:
                updates.append((root.id, online_now))
        if cancel_event is not None and cancel_event.is_set():
            return roots
        if not updates:
            return roots
        conn = self._conn()
        with conn:
            for root_id, online_now in updates:
                if online_now:
                    conn.execute(
                        "UPDATE roots SET is_online = 1, status = 'idle', "
                        "needs_availability_sync = 1 WHERE id = ?",
                        (root_id,),
                    )
                else:
                    conn.execute(
                        "UPDATE roots SET is_online = 0, status = 'offline' WHERE id = ?",
                        (root_id,),
                    )
        with self._lock:
            self._root_realpath_cache.clear()
        self.bump_index_version()
        return self.list_roots()

    def mark_root_availability_sync(self, root_id: int, pending: bool) -> None:
        conn = self._conn()
        with conn:
            conn.execute(
                "UPDATE roots SET needs_availability_sync = ? WHERE id = ?",
                (1 if pending else 0, int(root_id)),
            )

    def relocate_root(
        self, root_id: int, new_path: str | Path, *, label: str | None = None
    ) -> RootRecord:
        """Bind an existing root to a new path while preserving all file IDs and user metadata."""
        target = Path(new_path).resolve()
        if not target.exists() or not target.is_dir():
            raise FileNotFoundError(f"Root path does not exist or is not a directory: {target}")
        resolved = str(target)
        conn = self._conn()
        existing = conn.execute("SELECT id FROM roots WHERE path = ?", (resolved,)).fetchone()
        if existing is not None and int(existing["id"]) != int(root_id):
            raise ValueError(f"Path is already registered to another root: {resolved}")
        current = self.get_root(root_id)
        if current is None:
            raise ValueError(f"Root id {root_id} not found")
        new_label = label if label is not None else current.label
        with conn:
            conn.execute(
                "UPDATE roots SET path = ?, label = ?, is_online = 1, status = 'idle', "
                "needs_availability_sync = 0 WHERE id = ?",
                (resolved, new_label, root_id),
            )
            conn.execute(
                "UPDATE files SET is_available = 1 WHERE root_id = ? AND is_available != 1",
                (root_id,),
            )
        with self._lock:
            self._root_realpath_cache.pop(int(root_id), None)
        self.bump_index_version()
        updated = self.get_root(root_id)
        assert updated is not None
        return updated

    def mark_file_available(self, file_id: int, available: bool) -> bool:
        val = 1 if available else 0
        conn = self._conn()
        with conn:
            cur = conn.execute(
                "UPDATE files SET is_available = ? WHERE id = ? AND is_available != ?",
                (val, int(file_id), val),
            )
        if cur.rowcount > 0:
            self.bump_index_version()
            return True
        return False

    def refresh_folder_online(
        self,
        root_id: int,
        folder_rel_path: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        if cancel_event is not None and cancel_event.is_set():
            return False
        rp = folder_rel_path.strip("/")
        root = self.get_root(root_id)
        if root is None:
            return False
        root_online_now = safe_path_exists(root.path)
        if cancel_event is not None and cancel_event.is_set():
            return False
        if not root_online_now or not rp:
            before = root.is_online
            self.refresh_roots_online(cancel_event=cancel_event)
            if cancel_event is not None and cancel_event.is_set():
                return False
            after_root = self.get_root(root_id)
            if after_root is None or not after_root.is_online:
                return bool(after_root is not None and before != after_root.is_online)
            conn = self._conn()
            synced = self._sync_root_files_availability(
                conn, after_root, folder_prefix="", cancel_event=cancel_event
            )
            return bool(synced or before != after_root.is_online)

        root_changed = False
        conn = self._conn()
        if root_online_now and not root.is_online:
            with conn:
                conn.execute(
                    "UPDATE roots SET is_online = 1, status = 'idle', "
                    "needs_availability_sync = 1 WHERE id = ?",
                    (root.id,),
                )
            self.bump_index_version()
            root_changed = True
            refreshed = self.get_root(root_id)
            if refreshed is None:
                return True
            root = refreshed

        synced = self._sync_root_files_availability(
            conn, root, folder_prefix=rp, cancel_event=cancel_event
        )
        return bool(synced or root_changed)

    def refresh_root_folders_online(
        self,
        root_id: int | None = None,
        *,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        if cancel_event is not None and cancel_event.is_set():
            return False
        before_roots = {r.id: r.is_online for r in self.list_roots()}
        after_list = self.refresh_roots_online(cancel_event=cancel_event)
        if cancel_event is not None and cancel_event.is_set():
            return False
        after_roots = {r.id: r.is_online for r in after_list}
        changed = before_roots != after_roots

        targets = [self.get_root(root_id)] if root_id is not None else after_list
        conn = self._conn()
        for root in targets:
            if cancel_event is not None and cancel_event.is_set():
                return changed
            if root is None or not root.is_online:
                continue
            if self._sync_root_files_availability(
                conn, root, folder_prefix="", cancel_event=cancel_event
            ):
                changed = True
        return changed

    @staticmethod
    def _listdir_names(dir_path: Path) -> set[str] | None:
        try:
            with safe_scandir(dir_path) as it:
                return {entry.name.casefold() for entry in it}
        except OSError:
            return None

    def _sync_root_files_availability(
        self,
        conn: sqlite3.Connection,
        root: RootRecord,
        *,
        folder_prefix: str = "",
        cancel_event: threading.Event | None = None,
        write_batch_size: int = 500,
    ) -> bool:
        if cancel_event is not None and cancel_event.is_set():
            return False
        root_p = Path(root.path)
        if folder_prefix:
            prefix = f"{folder_prefix}/"
            upper = f"{folder_prefix}0"
            folder_rows = conn.execute(
                "SELECT id, rel_path FROM folders "
                "WHERE root_id = ? AND (rel_path = ? OR (rel_path >= ? AND rel_path < ?)) "
                "ORDER BY LENGTH(rel_path) ASC",
                (root.id, folder_prefix, prefix, upper),
            ).fetchall()
        else:
            folder_rows = conn.execute(
                "SELECT id, rel_path FROM folders WHERE root_id = ? ORDER BY LENGTH(rel_path) ASC",
                (root.id,),
            ).fetchall()

        dir_entries: dict[int | None, set[str] | None] = {}
        if not folder_prefix:
            if cancel_event is not None and cancel_event.is_set():
                return False
            root_entries = self._listdir_names(root_p)
            if root_entries is None or not safe_path_exists(root_p):
                # Root became unreadable/unplugged mid-sync -> abort without mass-marking files offline.
                with conn:
                    conn.execute(
                        "UPDATE roots SET needs_availability_sync = 1 WHERE id = ?",
                        (root.id,),
                    )
                return False
            dir_entries[None] = root_entries

        missing_prefixes: list[str] = []
        for idx_f, row in enumerate(folder_rows):
            if cancel_event is not None and cancel_event.is_set():
                return False
            fid = int(row["id"])
            rp = str(row["rel_path"]).strip("/")
            if any(rp.startswith(mp + "/") for mp in missing_prefixes):
                dir_entries[fid] = None
            else:
                names = self._listdir_names(root_p / Path(rp))
                if names is None:
                    if (idx_f % 64 == 0 or not missing_prefixes) and not safe_path_exists(root_p):
                        with conn:
                            conn.execute(
                                "UPDATE roots SET needs_availability_sync = 1 WHERE id = ?",
                                (root.id,),
                            )
                        return False
                    missing_prefixes.append(rp)
                dir_entries[fid] = names

        if cancel_event is not None and cancel_event.is_set():
            return False
        if not safe_path_exists(root_p):
            with conn:
                conn.execute(
                    "UPDATE roots SET needs_availability_sync = 1 WHERE id = ?",
                    (root.id,),
                )
            return False
        if folder_prefix:
            prefix = f"{folder_prefix}/"
            upper = f"{folder_prefix}0"
            file_cursor = conn.execute(
                "SELECT id, folder_id, filename, is_available FROM files "
                "WHERE root_id = ? AND rel_path >= ? AND rel_path < ?",
                (root.id, prefix, upper),
            )
        else:
            file_cursor = conn.execute(
                "SELECT id, folder_id, filename, is_available FROM files WHERE root_id = ?",
                (root.id,),
            )

        to_off: list[int] = []
        to_on: list[int] = []
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    return False
                batch = file_cursor.fetchmany(10_000)
                if not batch:
                    break
                for fr in batch:
                    fid = None if fr["folder_id"] is None else int(fr["folder_id"])
                    entries = dir_entries.get(fid)
                    exists_now = entries is not None and str(fr["filename"]).casefold() in entries
                    cur_av = bool(fr["is_available"])
                    if exists_now and not cur_av:
                        to_on.append(int(fr["id"]))
                    elif not exists_now and cur_av:
                        to_off.append(int(fr["id"]))
        finally:
            file_cursor.close()

        if to_off and not safe_path_exists(root_p):
            with conn:
                conn.execute(
                    "UPDATE roots SET needs_availability_sync = 1 WHERE id = ?",
                    (root.id,),
                )
            return False

        step = max(1, int(write_batch_size))
        wrote_any = False
        for val, file_ids in ((0, to_off), (1, to_on)):
            for i in range(0, len(file_ids), step):
                if cancel_event is not None and cancel_event.is_set():
                    if wrote_any:
                        self.bump_index_version()
                    return wrote_any
                if val == 0 and not safe_path_exists(root_p):
                    with conn:
                        conn.execute(
                            "UPDATE roots SET needs_availability_sync = 1 WHERE id = ?",
                            (root.id,),
                        )
                    if wrote_any:
                        self.bump_index_version()
                    return wrote_any
                chunk = file_ids[i : i + step]
                ph = ",".join("?" for _ in chunk)
                with conn:
                    conn.execute(
                        f"UPDATE files SET is_available = ? WHERE id IN ({ph})",
                        [val, *chunk],
                    )
                wrote_any = True

        if not folder_prefix and (cancel_event is None or not cancel_event.is_set()):
            if safe_path_exists(root_p):
                with conn:
                    conn.execute(
                        "UPDATE roots SET needs_availability_sync = 0 WHERE id = ? "
                        "AND needs_availability_sync != 0",
                        (root.id,),
                    )
        if wrote_any:
            self.bump_index_version()
        return wrote_any

    def relocate_folder(
        self, root_id: int, folder_id: int, new_path: str | Path
    ) -> tuple[int, int | None, str, str]:
        """Rebind a subfolder to a moved/renamed path, preserving file IDs, favorites, notes & collections."""
        target = Path(new_path).resolve()
        if not target.exists() or not target.is_dir():
            raise FileNotFoundError(f"Directory does not exist: {target}")
        root = self.get_root(root_id)
        if root is None:
            raise ValueError(f"Root id {root_id} not found")
        folder = self.get_folder(folder_id)
        if folder is None or folder.root_id != root_id:
            raise ValueError(f"Folder id {folder_id} not found under root {root_id}")

        root_resolved = Path(root.path).resolve()
        if target == root_resolved:
            raise ValueError("不能将子目录重定位到根目录自身，请直接对根目录操作")

        old_rel = folder.rel_path.strip("/")
        old_prefix = f"{old_rel}/"
        old_upper = f"{old_rel}0"
        old_name = Path(old_rel).name
        conn = self._conn()

        try:
            new_rel_path = target.relative_to(root_resolved)
            under_same_root = True
        except ValueError:
            new_rel_path = None
            under_same_root = False

        if under_same_root and new_rel_path is not None:
            new_rel = new_rel_path.as_posix().strip("/")
            if new_rel == old_rel:
                self.refresh_root_folders_online(root_id)
                return (int(root_id), int(folder_id), old_rel, str(target))
            is_self_descendant = (
                new_rel.casefold().startswith(old_prefix.casefold())
                if os.name == "nt"
                else new_rel.startswith(old_prefix)
            )
            if is_self_descendant:
                raise ValueError("不能将目录重定位到其自身子目录下")

            existing_folders = conn.execute(
                "SELECT id, rel_path FROM folders WHERE root_id = ? AND id != ?",
                (int(root_id), int(folder_id)),
            ).fetchall()
            new_rel_cmp = new_rel.casefold() if os.name == "nt" else new_rel
            for ef in existing_folders:
                ef_rel = str(ef["rel_path"]).strip("/")
                ef_cmp = ef_rel.casefold() if os.name == "nt" else ef_rel
                if ef_cmp == new_rel_cmp:
                    raise ValueError(f"目标路径下已存在索引目录：{new_rel}")

            descendants = conn.execute(
                "SELECT id, rel_path FROM folders "
                "WHERE root_id = ? AND rel_path >= ? AND rel_path < ? AND id != ?",
                (int(root_id), old_prefix, old_upper, int(folder_id)),
            ).fetchall()
            moving_folder_ids = {int(folder_id)} | {int(d["id"]) for d in descendants}
            existing_other_folders = {
                (
                    str(ef["rel_path"]).strip("/").casefold()
                    if os.name == "nt"
                    else str(ef["rel_path"]).strip("/")
                )
                for ef in existing_folders
                if int(ef["id"]) not in moving_folder_ids
            }
            for desc in descendants:
                child_rel = f"{new_rel}/{str(desc['rel_path'])[len(old_prefix):]}"
                child_cmp = child_rel.casefold() if os.name == "nt" else child_rel
                if child_cmp in existing_other_folders:
                    raise ValueError(f"目标路径下已存在索引目录：{child_rel}")

            new_prefix = f"{new_rel}/"
            new_upper = f"{new_rel}0"
            file_conflict = conn.execute(
                "SELECT rel_path FROM files "
                "WHERE root_id = ? AND rel_path >= ? AND rel_path < ? "
                "AND NOT (rel_path >= ? AND rel_path < ?) LIMIT 1",
                (int(root_id), new_prefix, new_upper, old_prefix, old_upper),
            ).fetchone()
            if file_conflict is not None:
                raise ValueError(f"目标路径下已存在索引文件：{file_conflict['rel_path']}")

            cut = len(old_prefix) + 1
            new_name = Path(new_rel).name
            with conn:
                # Ensure intermediate ancestor folders exist under root_id.
                parts = [p for p in new_rel.split("/")[:-1] if p]
                parent_id: int | None = None
                acc: list[str] = []
                for part in parts:
                    acc.append(part)
                    anc_rel = "/".join(acc)
                    anc_row = conn.execute(
                        "SELECT id FROM folders WHERE root_id = ? AND rel_path = ?",
                        (int(root_id), anc_rel),
                    ).fetchone()
                    if anc_row is not None:
                        parent_id = int(anc_row["id"])
                    else:
                        cur = conn.execute(
                            "INSERT INTO folders(root_id, parent_id, rel_path, name, file_count) "
                            "VALUES (?, ?, ?, ?, 0)",
                            (int(root_id), parent_id, anc_rel, part),
                        )
                        parent_id = int(cur.lastrowid)

                conn.execute(
                    "UPDATE folders SET rel_path = ?, name = ?, parent_id = ? WHERE id = ?",
                    (new_rel, new_name, parent_id, int(folder_id)),
                )
                for desc in descendants:
                    child_rel = f"{new_rel}/{str(desc['rel_path'])[len(old_prefix):]}"
                    conn.execute(
                        "UPDATE folders SET rel_path = ? WHERE id = ?",
                        (child_rel, int(desc["id"])),
                    )
                conn.execute(
                    "UPDATE files SET rel_path = ? || SUBSTR(rel_path, ?), "
                    "rel_path_nat = nat_path_key(? || SUBSTR(rel_path, ?)), is_available = 1 "
                    "WHERE root_id = ? AND rel_path >= ? AND rel_path < ?",
                    (f"{new_rel}/", cut, f"{new_rel}/", cut, int(root_id), old_prefix, old_upper),
                )
                cf_exact = conn.execute(
                    "SELECT id, collection_id, label FROM collection_folders "
                    "WHERE root_id = ? AND (folder_id = ? OR folder_rel_path = ?)",
                    (int(root_id), int(folder_id), old_rel),
                ).fetchall()
                for cfe in cf_exact:
                    exists_dest = conn.execute(
                        "SELECT id FROM collection_folders "
                        "WHERE collection_id = ? AND root_id = ? AND folder_rel_path = ? "
                        "AND id != ?",
                        (int(cfe["collection_id"]), int(root_id), new_rel, int(cfe["id"])),
                    ).fetchone()
                    if exists_dest is not None:
                        conn.execute(
                            "DELETE FROM collection_folders WHERE id = ?", (int(cfe["id"]),)
                        )
                        conn.execute(
                            "UPDATE collection_folders SET folder_id = ? "
                            "WHERE id = ? AND folder_id IS NULL",
                            (int(folder_id), int(exists_dest["id"])),
                        )
                    else:
                        new_lbl = new_name if str(cfe["label"]) == old_name else str(cfe["label"])
                        conn.execute(
                            "UPDATE collection_folders "
                            "SET folder_rel_path = ?, folder_id = ?, label = ? WHERE id = ?",
                            (new_rel, int(folder_id), new_lbl, int(cfe["id"])),
                        )
                cf_desc = conn.execute(
                    "SELECT id, collection_id, folder_rel_path FROM collection_folders "
                    "WHERE root_id = ? AND folder_rel_path >= ? AND folder_rel_path < ?",
                    (int(root_id), old_prefix, old_upper),
                ).fetchall()
                for cfd in cf_desc:
                    new_sub = f"{new_rel}/{str(cfd['folder_rel_path'])[len(old_prefix):]}"
                    exists_dest = conn.execute(
                        "SELECT id FROM collection_folders "
                        "WHERE collection_id = ? AND root_id = ? AND folder_rel_path = ? "
                        "AND id != ?",
                        (int(cfd["collection_id"]), int(root_id), new_sub, int(cfd["id"])),
                    ).fetchone()
                    if exists_dest is not None:
                        conn.execute(
                            "DELETE FROM collection_folders WHERE id = ?", (int(cfd["id"]),)
                        )
                    else:
                        conn.execute(
                            "UPDATE collection_folders SET folder_rel_path = ? WHERE id = ?",
                            (new_sub, int(cfd["id"])),
                        )
                self._recompute_root_counts(conn, int(root_id))
            self.refresh_root_folders_online(root_id)
            self.bump_index_version()
            return (int(root_id), int(folder_id), new_rel, str(target))

        # Scenario B: moved outside original root -> pre-check conflicts & migrate atomically.
        resolved_target = str(target)
        existing_dest = conn.execute(
            "SELECT * FROM roots WHERE path = ?", (resolved_target,)
        ).fetchone()
        if existing_dest is None and os.name == "nt":
            tgt_cf = resolved_target.casefold()
            for r_row in conn.execute("SELECT * FROM roots").fetchall():
                if str(r_row["path"]).casefold() == tgt_cf:
                    existing_dest = r_row
                    break
        if existing_dest is not None and int(existing_dest["id"]) == int(root_id):
            raise ValueError("目标根目录与当前根目录相同")

        cut = len(old_prefix) + 1
        descendants = conn.execute(
            "SELECT id, parent_id, rel_path FROM folders "
            "WHERE root_id = ? AND rel_path >= ? AND rel_path < ? AND id != ?",
            (int(root_id), old_prefix, old_upper, int(folder_id)),
        ).fetchall()

        if existing_dest is not None:
            dest_check_id = int(existing_dest["id"])
            dest_folders = {
                (
                    str(r["rel_path"]).strip("/").casefold()
                    if os.name == "nt"
                    else str(r["rel_path"]).strip("/")
                )
                for r in conn.execute(
                    "SELECT rel_path FROM folders WHERE root_id = ?", (dest_check_id,)
                ).fetchall()
            }
            for desc in descendants:
                new_sub = str(desc["rel_path"])[len(old_prefix):]
                cmp_sub = new_sub.casefold() if os.name == "nt" else new_sub
                if cmp_sub in dest_folders:
                    raise ValueError(f"目标根目录下已存在同名索引目录：{new_sub}")

            src_files = conn.execute(
                "SELECT DISTINCT rel_path FROM files "
                "WHERE root_id = ? AND (folder_id = ? OR (rel_path >= ? AND rel_path < ?))",
                (int(root_id), int(folder_id), old_prefix, old_upper),
            ).fetchall()
            dest_files = {
                (str(r["rel_path"]).casefold() if os.name == "nt" else str(r["rel_path"]))
                for r in conn.execute(
                    "SELECT rel_path FROM files WHERE root_id = ?", (dest_check_id,)
                ).fetchall()
            }
            for sf in src_files:
                new_file_rel = str(sf["rel_path"])[len(old_prefix):]
                cmp_file = new_file_rel.casefold() if os.name == "nt" else new_file_rel
                if cmp_file in dest_files:
                    raise ValueError(f"目标根目录下已存在同名索引文件：{new_file_rel}")

        with conn:
            if existing_dest is None:
                dest_label = target.name or resolved_target
                max_row = conn.execute("SELECT COALESCE(MAX(sort_order), 0) FROM roots").fetchone()
                max_ord = 0 if max_row is None else int(max_row[0])
                next_ord = (max_ord + 1) if max_ord > 0 else 0
                cur = conn.execute(
                    "INSERT INTO roots(path, label, is_online, status, sort_order) "
                    "VALUES (?, ?, 1, 'idle', ?)",
                    (resolved_target, dest_label, next_ord),
                )
                dest_root_id = int(cur.lastrowid)
            else:
                dest_root_id = int(existing_dest["id"])
                dest_label = str(existing_dest["label"])
                conn.execute(
                    "UPDATE roots SET is_online = 1, status = 'idle' WHERE id = ?",
                    (dest_root_id,),
                )

            # Update collection_folders BEFORE deleting folder_id so ON DELETE CASCADE won't drop mounts.
            cf_exact = conn.execute(
                "SELECT id, collection_id, label FROM collection_folders "
                "WHERE root_id = ? AND (folder_id = ? OR folder_rel_path = ?)",
                (int(root_id), int(folder_id), old_rel),
            ).fetchall()
            for cfe in cf_exact:
                exists_dest = conn.execute(
                    "SELECT id FROM collection_folders "
                    "WHERE collection_id = ? AND root_id = ? AND folder_rel_path = ''",
                    (int(cfe["collection_id"]), dest_root_id),
                ).fetchone()
                if exists_dest is not None:
                    conn.execute("DELETE FROM collection_folders WHERE id = ?", (int(cfe["id"]),))
                else:
                    new_lbl = dest_label if str(cfe["label"]) == old_name else str(cfe["label"])
                    conn.execute(
                        "UPDATE collection_folders SET root_id = ?, folder_id = NULL, "
                        "folder_rel_path = '', label = ? WHERE id = ?",
                        (dest_root_id, new_lbl, int(cfe["id"])),
                    )

            cf_desc = conn.execute(
                "SELECT id, collection_id, folder_rel_path FROM collection_folders "
                "WHERE root_id = ? AND folder_rel_path >= ? AND folder_rel_path < ?",
                (int(root_id), old_prefix, old_upper),
            ).fetchall()
            for cfd in cf_desc:
                new_sub = str(cfd["folder_rel_path"])[len(old_prefix):]
                exists_dest = conn.execute(
                    "SELECT id FROM collection_folders "
                    "WHERE collection_id = ? AND root_id = ? AND folder_rel_path = ?",
                    (int(cfd["collection_id"]), dest_root_id, new_sub),
                ).fetchone()
                if exists_dest is not None:
                    conn.execute("DELETE FROM collection_folders WHERE id = ?", (int(cfd["id"]),))
                else:
                    conn.execute(
                        "UPDATE collection_folders SET root_id = ?, folder_rel_path = ? "
                        "WHERE id = ?",
                        (dest_root_id, new_sub, int(cfd["id"])),
                    )

            for desc in descendants:
                new_sub = str(desc["rel_path"])[len(old_prefix):]
                new_pid = None if desc["parent_id"] == folder_id else desc["parent_id"]
                conn.execute(
                    "UPDATE folders SET root_id = ?, rel_path = ?, parent_id = ? WHERE id = ?",
                    (dest_root_id, new_sub, new_pid, int(desc["id"])),
                )

            conn.execute(
                "UPDATE files SET root_id = ?, folder_id = NULL, "
                "rel_path = SUBSTR(rel_path, ?), rel_path_nat = nat_path_key(SUBSTR(rel_path, ?)), "
                "is_available = 1 "
                "WHERE root_id = ? AND folder_id = ?",
                (dest_root_id, cut, cut, int(root_id), int(folder_id)),
            )
            conn.execute(
                "UPDATE files SET root_id = ?, rel_path = SUBSTR(rel_path, ?), "
                "rel_path_nat = nat_path_key(SUBSTR(rel_path, ?)), is_available = 1 "
                "WHERE root_id = ? AND rel_path >= ? AND rel_path < ?",
                (dest_root_id, cut, cut, int(root_id), old_prefix, old_upper),
            )
            conn.execute("DELETE FROM folders WHERE id = ?", (int(folder_id),))
            self._recompute_root_counts(conn, int(root_id))
            self._recompute_root_counts(conn, dest_root_id)

        self.refresh_root_folders_online(dest_root_id)
        self.bump_index_version()
        return (dest_root_id, None, "", str(target))

    @staticmethod
    def _recompute_root_counts(conn: sqlite3.Connection, root_id: int) -> None:
        folder_rows = conn.execute(
            "SELECT id, parent_id FROM folders WHERE root_id = ?", (root_id,)
        ).fetchall()
        direct_rows = conn.execute(
            "SELECT folder_id, COUNT(*) AS c FROM files WHERE root_id = ? AND folder_id IS NOT NULL GROUP BY folder_id",
            (root_id,),
        ).fetchall()
        direct = {int(r["folder_id"]): int(r["c"]) for r in direct_rows}
        children: dict[int, list[int]] = {}
        all_ids: list[int] = []
        for r in folder_rows:
            fid = int(r["id"])
            all_ids.append(fid)
            pid = r["parent_id"]
            if pid is not None:
                children.setdefault(int(pid), []).append(fid)

        memo: dict[int, int] = {}

        def _sum(fid: int) -> int:
            if fid in memo:
                return memo[fid]
            total = direct.get(fid, 0) + sum(_sum(cid) for cid in children.get(fid, ()))
            memo[fid] = total
            return total

        updates = [(_sum(fid), fid) for fid in all_ids]
        if updates:
            conn.executemany("UPDATE folders SET file_count = ? WHERE id = ?", updates)
        total_root = conn.execute(
            "SELECT COUNT(*) AS c FROM files WHERE root_id = ?", (root_id,)
        ).fetchone()
        conn.execute(
            "UPDATE roots SET file_count = ? WHERE id = ?",
            (0 if total_root is None else int(total_root["c"]), root_id),
        )

    # -- folders -----------------------------------------------------------
    def list_folders(self, root_id: int, parent_id: int | None = None) -> list[FolderRecord]:
        conn = self._conn()
        if parent_id is None:
            rows = conn.execute(
                "SELECT * FROM folders WHERE root_id = ? AND parent_id IS NULL",
                (root_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM folders WHERE root_id = ? AND parent_id = ?",
                (root_id, parent_id),
            ).fetchall()
        folders = [_row_to_folder(r) for r in rows]
        folders.sort(key=lambda f: (natural_sort_key(f.name), f.id))
        return folders

    def has_child_folders(self, folder_id: int) -> bool:
        row = (
            self._conn()
            .execute("SELECT 1 FROM folders WHERE parent_id = ? LIMIT 1", (folder_id,))
            .fetchone()
        )
        return row is not None

    def folder_ids_with_children(self, folder_ids: list[int]) -> set[int]:
        ids = list(dict.fromkeys(int(fid) for fid in folder_ids))
        if not ids:
            return set()
        conn = self._conn()
        out: set[int] = set()
        for i in range(0, len(ids), 500):
            chunk = ids[i : i + 500]
            ph = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT DISTINCT parent_id FROM folders WHERE parent_id IN ({ph})",
                chunk,
            ).fetchall()
            for r in rows:
                if r["parent_id"] is not None:
                    out.add(int(r["parent_id"]))
        return out

    def root_ids_with_folders(self) -> set[int]:
        rows = self._conn().execute("SELECT DISTINCT root_id FROM folders").fetchall()
        return {int(r["root_id"]) for r in rows}

    def list_all_folder_paths(self, root_id: int) -> dict[str, tuple[int, str]]:
        """Return mapping ``normalized_rel_path -> (folder_id, exact_rel_path)`` for one root."""
        rows = (
            self._conn()
            .execute("SELECT id, rel_path FROM folders WHERE root_id = ?", (int(root_id),))
            .fetchall()
        )
        out: dict[str, tuple[int, str]] = {}
        for r in rows:
            rel = str(r["rel_path"] or "").strip("/")
            if rel:
                out[rel.casefold()] = (int(r["id"]), rel)
        return out

    def get_folder(self, folder_id: int) -> FolderRecord | None:
        row = self._conn().execute("SELECT * FROM folders WHERE id = ?", (folder_id,)).fetchone()
        return None if row is None else _row_to_folder(row)

    # -- queries -----------------------------------------------------------
    def total_file_count(self) -> int:
        conn = self._conn()
        row = conn.execute(
            "SELECT COALESCE(SUM(file_count), 0) AS c, "
            "SUM(CASE WHEN status NOT IN ('idle', 'offline') THEN 1 ELSE 0 END) AS busy "
            "FROM roots"
        ).fetchone()
        if row is not None and int(row["busy"] or 0) == 0 and int(row["c"]) > 0:
            return int(row["c"])
        row = conn.execute("SELECT COUNT(*) AS c FROM files").fetchone()
        return 0 if row is None else int(row["c"])

    def all_file_ids(self) -> set[int]:
        """Return every ``files.id`` currently in the library (online and offline)."""
        rows = self._conn().execute("SELECT id FROM files").fetchall()
        return {int(r[0]) for r in rows}

    def file_ids_for_root(self, root_id: int) -> list[int]:
        """Return all ``files.id`` rows belonging to ``root_id``."""
        rows = (
            self._conn()
            .execute("SELECT id FROM files WHERE root_id = ?", (int(root_id),))
            .fetchall()
        )
        return [int(r[0]) for r in rows]

    def has_hidden_files(self) -> bool:
        return self._conn().execute("SELECT 1 FROM hidden_files LIMIT 1").fetchone() is not None

    def _is_sole_root(self, root_id: int) -> bool:
        rows = self._conn().execute("SELECT id FROM roots LIMIT 2").fetchall()
        return len(rows) == 1 and int(rows[0]["id"]) == int(root_id)

    def _append_collection_filter(
        self,
        where_parts: list[str],
        typed_params: list[Any],
        cid: int,
        *,
        direct_only: bool = False,
    ) -> None:
        if direct_only:
            where_parts.append("f.id IN (SELECT file_id FROM collection_files WHERE collection_id = ?)")
            typed_params.append(cid)
            return
        conn = self._conn()
        has_direct = (
            conn.execute(
                "SELECT 1 FROM collection_files WHERE collection_id = ? LIMIT 1",
                (cid,),
            ).fetchone()
            is not None
        )
        cf_rows = conn.execute(
            "SELECT root_id, folder_id, folder_rel_path FROM collection_folders WHERE collection_id = ?",
            (cid,),
        ).fetchall()
        pruned_mounts = _prune_overlapping_folder_mounts(
            [
                (
                    int(cf["root_id"]),
                    None if cf["folder_id"] is None else int(cf["folder_id"]),
                    str(cf["folder_rel_path"] or ""),
                )
                for cf in cf_rows
            ]
        )
        if not has_direct and not pruned_mounts:
            where_parts.append("0 = 1")
        elif len(pruned_mounts) <= 200:
            union_parts: list[str] = []
            if has_direct:
                union_parts.append("SELECT file_id FROM collection_files WHERE collection_id = ?")
                typed_params.append(cid)
            for rid, _fid, rp in pruned_mounts:
                if rp:
                    union_parts.append(
                        "SELECT id FROM files WHERE root_id = ? AND rel_path >= ? AND rel_path < ?"
                    )
                    typed_params.extend([rid, f"{rp}/", f"{rp}0"])
                else:
                    union_parts.append("SELECT id FROM files WHERE root_id = ?")
                    typed_params.append(rid)
            where_parts.append(f"f.id IN ({' UNION '.join(union_parts)})")
        else:
            coll_clauses: list[str] = []
            if has_direct:
                coll_clauses.append(
                    "EXISTS (SELECT 1 FROM collection_files cf "
                    "WHERE cf.collection_id = ? AND cf.file_id = f.id)"
                )
                typed_params.append(cid)
            for rid, _fid, rp in pruned_mounts:
                if rp:
                    coll_clauses.append(
                        "(f.root_id = ? AND f.rel_path >= ? AND f.rel_path < ?)"
                    )
                    typed_params.extend([rid, f"{rp}/", f"{rp}0"])
                else:
                    coll_clauses.append("f.root_id = ?")
                    typed_params.append(rid)
            where_parts.append(_join_balanced_or(coll_clauses))

    def _resolve_absolute_path_query(
        self, query: str
    ) -> tuple[bool, list[str], list[Any]] | None:
        raw_abs = extract_absolute_path_query(query)
        if raw_abs is None:
            return None
        norm_cf, norm_orig, trailing_sep = normalize_abs_path(raw_abs)
        roots = self.list_roots()
        root_entries: list[tuple[RootRecord, str, str]] = []
        for r in roots:
            r_cf, r_orig, _ = normalize_abs_path(r.path)
            if r_cf:
                root_entries.append((r, r_cf, r_orig))
        root_entries.sort(key=lambda item: len(item[1]), reverse=True)

        conn = self._conn()
        for root, root_cf, _root_orig in root_entries:
            if norm_cf == root_cf:
                return False, ["f.root_id = ?"], [root.id]
            prefix_cf = root_cf if root_cf.endswith("/") else f"{root_cf}/"
            if norm_cf.startswith(prefix_cf):
                rel_orig = _strip_casefolded_prefix(norm_orig, prefix_cf)
                if not rel_orig:
                    return False, ["f.root_id = ?"], [root.id]
                rel_cf = rel_orig.casefold()

                if not trailing_sep:
                    row = conn.execute(
                        "SELECT id FROM files WHERE root_id = ? AND rel_path = ? LIMIT 1",
                        (root.id, rel_orig),
                    ).fetchone()
                    hit_id = None if row is None else int(row["id"])
                    if hit_id is None:
                        if len(rel_orig) >= 3:
                            fts_term = '"' + rel_orig.replace('"', '""') + '"'
                            cand_rows = conn.execute(
                                "SELECT f.id, f.rel_path FROM files f "
                                "JOIN files_fts ON files_fts.rowid = f.id "
                                "WHERE f.root_id = ? AND files_fts MATCH ?",
                                (root.id, fts_term),
                            ).fetchall()
                            for cand in cand_rows:
                                if str(cand["rel_path"]).casefold() == rel_cf:
                                    hit_id = int(cand["id"])
                                    break
                        else:
                            cand = conn.execute(
                                "SELECT id FROM files WHERE root_id = ? AND rel_path = ? COLLATE NOCASE LIMIT 1",
                                (root.id, rel_orig),
                            ).fetchone()
                            if cand is not None:
                                hit_id = int(cand["id"])
                    if hit_id is not None:
                        return False, ["f.id = ?"], [hit_id]

                f_row = conn.execute(
                    "SELECT rel_path FROM folders WHERE root_id = ? AND rel_path = ? LIMIT 1",
                    (root.id, rel_orig),
                ).fetchone()
                if f_row is None:
                    f_row = conn.execute(
                        "SELECT rel_path FROM folders WHERE root_id = ? AND rel_path = ? COLLATE NOCASE LIMIT 1",
                        (root.id, rel_orig),
                    ).fetchone()
                if f_row is not None:
                    exact_rel = str(f_row["rel_path"]).strip("/")
                    return (
                        False,
                        ["f.root_id = ?", "f.rel_path >= ?", "f.rel_path < ?"],
                        [root.id, f"{exact_rel}/", f"{exact_rel}0"],
                    )

                like_pat = f"{_escape_like(rel_orig)}%"
                if len(rel_orig) >= 3:
                    fts_term = '"' + rel_orig.replace('"', '""') + '"'
                    return (
                        True,
                        [
                            "files_fts MATCH ?",
                            "f.root_id = ?",
                            "f.rel_path LIKE ? ESCAPE '\\'",
                        ],
                        [fts_term, root.id, like_pat],
                    )
                return (
                    False,
                    ["f.root_id = ?", "f.rel_path LIKE ? ESCAPE '\\'"],
                    [root.id, like_pat],
                )

        prefix_root_ids: list[int] = []
        for root, root_cf, _ in root_entries:
            if root_cf == norm_cf:
                prefix_root_ids.append(root.id)
            elif norm_cf.endswith("/") and root_cf.startswith(norm_cf):
                prefix_root_ids.append(root.id)
            elif not trailing_sep and root_cf.startswith(norm_cf):
                prefix_root_ids.append(root.id)
            elif trailing_sep and root_cf.startswith(f"{norm_cf}/"):
                prefix_root_ids.append(root.id)
        if prefix_root_ids:
            ph = ",".join("?" for _ in prefix_root_ids)
            return False, [f"f.root_id IN ({ph})"], prefix_root_ids
        return False, ["0 = 1"], []

    def _build_id_query_with_meta(
        self,
        *,
        query: str,
        root_id: int | None,
        folder_id: int | None,
        folder_rel_path: str | None,
        include_subfolders: bool,
        sort_column: str,
        filters: QueryFilter | None = None,
    ) -> tuple[str, list[Any], bool, bool]:
        abs_plan = self._resolve_absolute_path_query(query)
        if abs_plan is not None:
            join_fts, where_parts, params = abs_plan[0], list(abs_plan[1]), list(abs_plan[2])
        else:
            join_fts, where_parts, params = build_where_clause(query, alias="f")
        from_sql = "FROM files f"
        online_only_requested = bool(filters is not None and filters.online_only)
        need_roots_join = False
        online_only_impossible = False
        if online_only_requested:
            root_rows = self._conn().execute("SELECT id, is_online FROM roots").fetchall()
            if not root_rows:
                online_only_impossible = True
            else:
                online_count = sum(1 for r in root_rows if int(r["is_online"]) != 0)
                if online_count == 0:
                    online_only_impossible = True
                elif online_count < len(root_rows):
                    # Without FTS, lock ``files`` as outer driving table via CROSS JOIN so SQLite
                    # never flips into ``SCAN r -> idx_files_root_folder -> TEMP B-TREE``.
                    # With FTS, use normal JOIN so SQLite can drive from ``files_fts``.
                    if join_fts:
                        from_sql += " JOIN roots r ON r.id = f.root_id"
                    else:
                        from_sql += " CROSS JOIN roots r ON r.id = f.root_id"
                    need_roots_join = True

        need_um_join = filters is not None and filters.favorites_only
        need_um_left = not need_um_join and sort_column == "favorite"
        if need_um_join:
            from_sql += " JOIN user_meta um ON um.file_id = f.id"
        elif need_um_left:
            from_sql += " LEFT JOIN user_meta um ON um.file_id = f.id"

        include_hidden = filters is not None and filters.include_hidden
        check_hidden = not include_hidden and self.has_hidden_files()
        if check_hidden:
            from_sql += " LEFT JOIN hidden_files hf ON hf.file_id = f.id"

        if join_fts:
            from_sql += " JOIN files_fts ON files_fts.rowid = f.id"

        if filters is not None and filters.recent_only:
            from_sql += " JOIN recent_plays rp ON rp.file_id = f.id"
        elif sort_column == "played_at":
            from_sql += " LEFT JOIN recent_plays rp ON rp.file_id = f.id"

        typed_params: list[Any] = list(params)
        if check_hidden:
            where_parts.append("hf.file_id IS NULL")

        if filters is not None:
            if filters.favorites_only:
                where_parts.append("um.favorite = 1")
            if filters.online_only:
                if online_only_impossible:
                    where_parts.append("0 = 1")
                elif need_roots_join:
                    where_parts.append("f.is_available = 1 AND r.is_online = 1")
                else:
                    where_parts.append("f.is_available = 1")
            if filters.ext:
                ext_norm = filters.ext.strip().lower().lstrip(".")
                if ext_norm == "__audio__":
                    where_parts.append(
                        "f.ext COLLATE NOCASE NOT IN ('mp4', 'mov', 'mkv', 'webm', 'avi', 'm4v')"
                    )
                elif ext_norm == "__video__":
                    where_parts.append(
                        "f.ext COLLATE NOCASE IN ('mp4', 'mov', 'mkv', 'webm', 'avi', 'm4v')"
                    )
                elif ext_norm == "aif":
                    where_parts.append("f.ext COLLATE NOCASE IN ('aif', 'aiff')")
                elif ext_norm:
                    where_parts.append("f.ext COLLATE NOCASE = ?")
                    typed_params.append(ext_norm)
            if filters.min_duration is not None:
                where_parts.append("f.duration_sec >= ?")
                typed_params.append(float(filters.min_duration))
            if filters.max_duration is not None:
                where_parts.append("f.duration_sec <= ?")
                typed_params.append(float(filters.max_duration))
            if filters.collection_id is not None:
                self._append_collection_filter(
                    where_parts,
                    typed_params,
                    int(filters.collection_id),
                    direct_only=bool(filters.collection_direct_only),
                )

        if abs_plan is None and root_id is not None:
            omit_sole_root = (
                folder_id is None
                and not folder_rel_path
                and include_subfolders
                and self._is_sole_root(root_id)
            )
            if not omit_sole_root:
                where_parts.append("f.root_id = ?")
                typed_params.append(root_id)
            if folder_rel_path:
                if include_subfolders:
                    prefix = f"{folder_rel_path}/"
                    upper = f"{folder_rel_path}0"
                    where_parts.append("f.rel_path >= ? AND f.rel_path < ?")
                    typed_params.extend([prefix, upper])
                elif folder_id is not None:
                    where_parts.append("f.folder_id = ?")
                    typed_params.append(folder_id)
            elif folder_id is not None:
                where_parts.append("f.folder_id = ?")
                typed_params.append(folder_id)
            elif not include_subfolders:
                where_parts.append("f.folder_id IS NULL")

        where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
        return from_sql + where_sql, typed_params, join_fts, abs_plan is not None

    def _build_id_query_parts(
        self,
        *,
        query: str,
        root_id: int | None,
        folder_id: int | None,
        folder_rel_path: str | None,
        include_subfolders: bool,
        sort_column: str,
        filters: QueryFilter | None = None,
    ) -> tuple[str, list[Any]]:
        body, params, _join_fts, _is_abs = self._build_id_query_with_meta(
            query=query,
            root_id=root_id,
            folder_id=folder_id,
            folder_rel_path=folder_rel_path,
            include_subfolders=include_subfolders,
            sort_column=sort_column,
            filters=filters,
        )
        return body, params

    def _build_query_parts(
        self,
        *,
        query: str,
        root_id: int | None,
        folder_id: int | None,
        folder_rel_path: str | None,
        include_subfolders: bool,
        filters: QueryFilter | None = None,
    ) -> tuple[str, list[Any]]:
        return self._build_id_query_parts(
            query=query,
            root_id=root_id,
            folder_id=folder_id,
            folder_rel_path=folder_rel_path,
            include_subfolders=include_subfolders,
            sort_column="filename",
            filters=filters,
        )

    def query_count(
        self,
        *,
        query: str = "",
        root_id: int | None = None,
        folder_id: int | None = None,
        folder_rel_path: str | None = None,
        include_subfolders: bool = True,
        filters: QueryFilter | None = None,
    ) -> int:
        # Fast path: unfiltered recursive count when no hidden files exist and root is settled.
        if (
            include_subfolders
            and not query.strip()
            and (filters is None or filters.is_default())
            and self.hidden_file_count() == 0
        ):
            if folder_id is not None:
                folder = self.get_folder(folder_id)
                if folder is not None and folder.file_count > 0:
                    root = self.get_root(folder.root_id)
                    if root is not None and root.status in ("idle", "offline"):
                        return folder.file_count
            elif not folder_rel_path:
                if root_id is None:
                    return self.total_file_count()
                root = self.get_root(root_id)
                if root is not None and root.status in ("idle", "offline") and root.file_count > 0:
                    return root.file_count
        body, params = self._build_query_parts(
            query=query,
            root_id=root_id,
            folder_id=folder_id,
            folder_rel_path=folder_rel_path,
            include_subfolders=include_subfolders,
            filters=filters,
        )
        row = self._conn().execute(f"SELECT COUNT(*) AS c {body}", params).fetchone()
        return 0 if row is None else int(row["c"])

    def _resolve_sort_expr(
        self,
        sort_column: str,
        *,
        query: str = "",
        root_id: int | None = None,
        folder_id: int | None = None,
        folder_rel_path: str | None = None,
        filters: QueryFilter | None = None,
    ) -> str:
        col = sort_column if sort_column in SORT_COLUMN_SQL else "filename"
        if self.is_natural_sort_ready or col not in ("filename", "rel_path"):
            return SORT_COLUMN_SQL[col]
        is_unfiltered_global = (
            not query.strip()
            and root_id is None
            and folder_id is None
            and not folder_rel_path
            and (filters is None or filters.is_default())
        )
        if is_unfiltered_global:
            return "f.filename COLLATE NOCASE" if col == "filename" else "f.rel_path COLLATE NOCASE"
        return "nat_key(f.filename)" if col == "filename" else "nat_path_key(f.rel_path)"

    def _build_order_by(
        self,
        sort_column: str,
        *,
        sort_asc: bool,
        query: str = "",
        root_id: int | None = None,
        folder_id: int | None = None,
        folder_rel_path: str | None = None,
        filters: QueryFilter | None = None,
        has_fts_join: bool = False,
        is_abs_path: bool = False,
    ) -> tuple[str, list[Any]]:
        direction = "ASC" if sort_asc else "DESC"
        if sort_column == KEYWORD_RELEVANCE_SORT:
            tie_expr = self._resolve_sort_expr(
                "rel_path",
                query=query,
                root_id=root_id,
                folder_id=folder_id,
                folder_rel_path=folder_rel_path,
                filters=filters,
            )
            if not is_abs_path and has_fts_join:
                extra_pats = extract_positive_like_patterns(
                    query, non_fts_only=True, limit=8
                )
                if extra_pats:
                    like_sql, like_params = _build_like_relevance_expr(
                        extra_pats, alias="f"
                    )
                    return (
                        f"({KEYWORD_BM25_EXPR} - ({like_sql})) {direction}, "
                        f"{tie_expr} {direction}, f.id {direction}",
                        like_params,
                    )
                return (
                    f"{KEYWORD_BM25_EXPR} {direction}, "
                    f"{tie_expr} {direction}, f.id {direction}",
                    [],
                )
            if not is_abs_path:
                like_pats = extract_positive_like_patterns(
                    query, non_fts_only=False, limit=8
                )
                if like_pats:
                    like_sql, like_params = _build_like_relevance_expr(
                        like_pats, alias="f"
                    )
                    return (
                        f"-({like_sql}) {direction}, "
                        f"{tie_expr} {direction}, f.id {direction}",
                        like_params,
                    )
            return f"{tie_expr} {direction}, f.id {direction}", []

        sort_expr = self._resolve_sort_expr(
            sort_column,
            query=query,
            root_id=root_id,
            folder_id=folder_id,
            folder_rel_path=folder_rel_path,
            filters=filters,
        )
        return f"{sort_expr} {direction}, f.id {direction}", []

    def query_page(
        self,
        *,
        offset: int,
        limit: int,
        query: str = "",
        root_id: int | None = None,
        folder_id: int | None = None,
        folder_rel_path: str | None = None,
        include_subfolders: bool = True,
        sort_column: str = "filename",
        sort_asc: bool = True,
        filters: QueryFilter | None = None,
        total_count: int | None = None,
    ) -> list[FileRecord]:
        if limit <= 0 or offset < 0:
            return []
        id_body, params, has_fts_join, is_abs_path = self._build_id_query_with_meta(
            query=query,
            root_id=root_id,
            folder_id=folder_id,
            folder_rel_path=folder_rel_path,
            include_subfolders=include_subfolders,
            sort_column=sort_column,
            filters=filters,
        )

        eff_asc = bool(sort_asc)
        eff_limit = int(limit)
        eff_offset = int(offset)
        reversed_scan = False
        if total_count is not None and total_count > 0 and offset > total_count // 2:
            actual_end = min(int(total_count), int(offset) + int(limit))
            actual_limit = actual_end - int(offset)
            if actual_limit <= 0:
                return []
            eff_asc = not bool(sort_asc)
            eff_limit = actual_limit
            eff_offset = int(total_count) - actual_end
            reversed_scan = True

        order_sql, order_params = self._build_order_by(
            sort_column,
            sort_asc=eff_asc,
            query=query,
            root_id=root_id,
            folder_id=folder_id,
            folder_rel_path=folder_rel_path,
            filters=filters,
            has_fts_join=has_fts_join,
            is_abs_path=is_abs_path,
        )
        id_sql = f"SELECT f.id {id_body} ORDER BY {order_sql} LIMIT ? OFFSET ?"
        conn = self._conn()
        id_rows = conn.execute(
            id_sql, [*params, *order_params, eff_limit, eff_offset]
        ).fetchall()
        page_ids = [int(r["id"]) for r in id_rows]

        if reversed_scan:
            if not page_ids and offset < int(total_count):
                fwd_order_sql, fwd_order_params = self._build_order_by(
                    sort_column,
                    sort_asc=bool(sort_asc),
                    query=query,
                    root_id=root_id,
                    folder_id=folder_id,
                    folder_rel_path=folder_rel_path,
                    filters=filters,
                    has_fts_join=has_fts_join,
                    is_abs_path=is_abs_path,
                )
                fwd_sql = f"SELECT f.id {id_body} ORDER BY {fwd_order_sql} LIMIT ? OFFSET ?"
                id_rows = conn.execute(
                    fwd_sql, [*params, *fwd_order_params, int(limit), int(offset)]
                ).fetchall()
                page_ids = [int(r["id"]) for r in id_rows]
            else:
                page_ids.reverse()

        if not page_ids:
            return []
        return self.query_page_by_ids(page_ids)

    def query_page_by_ids(self, page_ids: list[int]) -> list[FileRecord]:
        """Hydrate ``FileRecord`` rows in the caller-supplied ID order."""
        if not page_ids:
            return []
        by_id = self.get_files_by_ids(page_ids)
        return [by_id[fid] for fid in page_ids if fid in by_id]

    def query_sorted_id_array(
        self,
        *,
        query: str = "",
        root_id: int | None = None,
        folder_id: int | None = None,
        folder_rel_path: str | None = None,
        include_subfolders: bool = True,
        sort_column: str = "filename",
        sort_asc: bool = True,
        filters: QueryFilter | None = None,
        cancel_event: threading.Event | None = None,
        batch_size: int = 50_000,
    ) -> array.array | None:
        """Stream ordered ``files.id`` values into a compact int64 ``array('q')``."""
        id_body, params, has_fts_join, is_abs_path = self._build_id_query_with_meta(
            query=query,
            root_id=root_id,
            folder_id=folder_id,
            folder_rel_path=folder_rel_path,
            include_subfolders=include_subfolders,
            sort_column=sort_column,
            filters=filters,
        )
        order_sql, order_params = self._build_order_by(
            sort_column,
            sort_asc=bool(sort_asc),
            query=query,
            root_id=root_id,
            folder_id=folder_id,
            folder_rel_path=folder_rel_path,
            filters=filters,
            has_fts_join=has_fts_join,
            is_abs_path=is_abs_path,
        )
        sql = f"SELECT f.id {id_body} ORDER BY {order_sql}"
        cur = self._conn().execute(sql, [*params, *order_params])
        ids = array.array("q")
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    return None
                batch = cur.fetchmany(batch_size)
                if not batch:
                    break
                ids.extend(r[0] for r in batch)
        finally:
            cur.close()
        if cancel_event is not None and cancel_event.is_set():
            return None
        return ids

    def query_file_position(
        self,
        file_id: int,
        *,
        query: str = "",
        root_id: int | None = None,
        folder_id: int | None = None,
        folder_rel_path: str | None = None,
        include_subfolders: bool = True,
        sort_column: str = "filename",
        sort_asc: bool = True,
        filters: QueryFilter | None = None,
        batch_size: int = 10_000,
    ) -> int | None:
        """Return 0-based position of ``file_id`` under the exact ``query_page`` sort order."""
        target_id = int(file_id)
        id_body, params, has_fts_join, is_abs_path = self._build_id_query_with_meta(
            query=query,
            root_id=root_id,
            folder_id=folder_id,
            folder_rel_path=folder_rel_path,
            include_subfolders=include_subfolders,
            sort_column=sort_column,
            filters=filters,
        )
        order_sql, order_params = self._build_order_by(
            sort_column,
            sort_asc=bool(sort_asc),
            query=query,
            root_id=root_id,
            folder_id=folder_id,
            folder_rel_path=folder_rel_path,
            filters=filters,
            has_fts_join=has_fts_join,
            is_abs_path=is_abs_path,
        )
        sql = f"SELECT f.id {id_body} ORDER BY {order_sql}"
        cur = self._conn().execute(sql, [*params, *order_params])
        offset = 0
        try:
            while True:
                batch = cur.fetchmany(batch_size)
                if not batch:
                    break
                for idx, row in enumerate(batch):
                    if int(row[0]) == target_id:
                        return offset + idx
                offset += len(batch)
        finally:
            cur.close()
        return None

    def _match_longest_root_path(
        self,
        target_path: Path,
        candidates: list[tuple[int, Path]],
    ) -> tuple[int | None, Path | None]:
        target_str = os.path.normcase(str(target_path))
        matched_root_id: int | None = None
        matched_root_path: Path | None = None
        matched_prefix_len = -1
        sep = "\\" if os.name == "nt" else "/"
        for root_id, r_norm in candidates:
            r_str = os.path.normcase(str(r_norm)).rstrip("\\/")
            if not r_str:
                continue
            is_under = target_str.startswith(r_str + sep)
            if not is_under and os.name == "nt":
                is_under = target_str.startswith(r_str + "/")
            if is_under and len(r_str) > matched_prefix_len:
                matched_prefix_len = len(r_str)
                matched_root_id = root_id
                matched_root_path = r_norm
        return matched_root_id, matched_root_path

    def find_file_by_path(self, path: str | Path) -> FileRecord | None:
        """Resolve a filesystem path to an indexed ``FileRecord`` via two-pass longest-root match."""
        roots = self.list_roots()
        if not roots:
            return None

        # Pass 1 (zero filesystem I/O): match purely via lexical normpath/abspath.
        target_path = Path(os.path.normpath(os.path.abspath(os.fspath(path))))
        lexical_roots = [
            (root.id, Path(os.path.normpath(os.path.abspath(root.path))))
            for root in roots
        ]
        matched_root_id, matched_root_path = self._match_longest_root_path(
            target_path, lexical_roots
        )

        # Pass 2 (symlink/junction fallback): only touch realpath on online roots.
        if matched_root_id is None:
            try:
                target_path = Path(safe_realpath(target_path))
            except OSError:
                return None
            online_roots: list[tuple[int, Path]] = []
            for root in roots:
                if not root.is_online:
                    continue
                with self._lock:
                    cached = self._root_realpath_cache.get(root.id)
                if cached is not None and cached[0] == root.path:
                    r_norm = cached[1]
                else:
                    try:
                        r_norm = Path(safe_realpath(root.path))
                    except OSError:
                        continue
                    with self._lock:
                        self._root_realpath_cache[root.id] = (root.path, r_norm)
                online_roots.append((root.id, r_norm))
            matched_root_id, matched_root_path = self._match_longest_root_path(
                target_path, online_roots
            )

        if matched_root_id is None or matched_root_path is None:
            return None

        try:
            rel_posix = target_path.relative_to(matched_root_path).as_posix()
        except ValueError:
            t_parts = target_path.parts
            r_parts = matched_root_path.parts
            if len(t_parts) <= len(r_parts):
                return None
            if any(
                os.path.normcase(a) != os.path.normcase(b)
                for a, b in zip(t_parts[: len(r_parts)], r_parts, strict=True)
            ):
                return None
            rel_posix = "/".join(t_parts[len(r_parts) :])

        if not rel_posix:
            return None

        conn = self._conn()
        base_sql = (
            "SELECT f.*, r.path AS root_path, r.is_online AS root_online, "
            "COALESCE(um.favorite, 0) AS is_favorite, "
            "COALESCE(um.note, '') AS user_note, "
            "CASE WHEN hf.file_id IS NOT NULL THEN 1 ELSE 0 END AS is_hidden, "
            "EXISTS(SELECT 1 FROM metadata_fields mf WHERE mf.file_id = f.id AND mf.dirty = 1) AS is_dirty "
            "FROM files f JOIN roots r ON r.id = f.root_id "
            "LEFT JOIN user_meta um ON um.file_id = f.id "
            "LEFT JOIN hidden_files hf ON hf.file_id = f.id "
        )
        row = conn.execute(
            base_sql + "WHERE f.root_id = ? AND f.rel_path = ?",
            (matched_root_id, rel_posix),
        ).fetchone()
        if row is None and os.name == "nt":
            row = conn.execute(
                base_sql + "WHERE f.root_id = ? AND f.rel_path = ? COLLATE NOCASE",
                (matched_root_id, rel_posix),
            ).fetchone()
        return None if row is None else _row_to_file(row)

    def get_file(self, file_id: int) -> FileRecord | None:
        row = (
            self._conn()
            .execute(
                "SELECT f.*, r.path AS root_path, r.is_online AS root_online, "
                "COALESCE(um.favorite, 0) AS is_favorite, "
                "COALESCE(um.note, '') AS user_note, "
                "CASE WHEN hf.file_id IS NOT NULL THEN 1 ELSE 0 END AS is_hidden, "
                "EXISTS(SELECT 1 FROM metadata_fields mf WHERE mf.file_id = f.id AND mf.dirty = 1) AS is_dirty "
                "FROM files f JOIN roots r ON r.id = f.root_id "
                "LEFT JOIN user_meta um ON um.file_id = f.id "
                "LEFT JOIN hidden_files hf ON hf.file_id = f.id WHERE f.id = ?",
                (file_id,),
            )
            .fetchone()
        )
        return None if row is None else _row_to_file(row)

    def get_files_by_ids(self, file_ids: list[int]) -> dict[int, FileRecord]:
        if not file_ids:
            return {}
        unique_ids = list(dict.fromkeys(int(fid) for fid in file_ids))
        conn = self._conn()
        raw_rows: list[sqlite3.Row] = []
        for i in range(0, len(unique_ids), 500):
            chunk = unique_ids[i : i + 500]
            placeholders = ",".join("?" for _ in chunk)
            fetched = conn.execute(
                "SELECT f.*, r.path AS root_path, r.is_online AS root_online, "
                "COALESCE(um.favorite, 0) AS is_favorite, "
                "COALESCE(um.note, '') AS user_note, "
                "CASE WHEN hf.file_id IS NOT NULL THEN 1 ELSE 0 END AS is_hidden, "
                "EXISTS(SELECT 1 FROM metadata_fields mf WHERE mf.file_id = f.id AND mf.dirty = 1) AS is_dirty "
                "FROM files f JOIN roots r ON r.id = f.root_id "
                "LEFT JOIN user_meta um ON um.file_id = f.id "
                f"LEFT JOIN hidden_files hf ON hf.file_id = f.id WHERE f.id IN ({placeholders})",
                chunk,
            ).fetchall()
            raw_rows.extend(fetched)
        if not raw_rows:
            return {}
        entries = self.get_cached_thumbnail_entries(
            [(int(r["id"]), int(r["mtime_ns"])) for r in raw_rows]
        )
        out: dict[int, FileRecord] = {}
        for r in raw_rows:
            fid = int(r["id"])
            thumb_blob, spec_blob = entries.get(fid, (None, None))
            out[fid] = _row_to_file(r, thumb_blob=thumb_blob, spectral_thumb_blob=spec_blob)
        return out

    def query_scoped_file_ids(
        self,
        *,
        root_id: int | None = None,
        folder_id: int | None = None,
        folder_rel_path: str | None = None,
        include_subfolders: bool = True,
        filters: QueryFilter | None = None,
    ) -> set[int]:
        body, params = self._build_query_parts(
            query="",
            root_id=root_id,
            folder_id=folder_id,
            folder_rel_path=folder_rel_path,
            include_subfolders=include_subfolders,
            filters=filters,
        )
        rows = self._conn().execute(f"SELECT f.id {body}", params).fetchall()
        return {int(r["id"]) for r in rows}

    def same_folder_or_package_file_ids(self, seed: FileRecord) -> set[int]:
        """Return file IDs sharing ``seed``'s folder or non-empty package name."""
        conn = self._conn()
        params: list[Any] = [int(seed.root_id)]
        if seed.folder_id is None:
            folder_cond = "(root_id = ? AND folder_id IS NULL)"
        else:
            folder_cond = "(root_id = ? AND folder_id = ?)"
            params.append(int(seed.folder_id))
        seed_pkg = (seed.package or "").strip()
        if seed_pkg:
            sql = (
                f"SELECT id FROM files WHERE {folder_cond} "
                "OR package = ? COLLATE NOCASE"
            )
            params.append(seed_pkg)
            rows = conn.execute(sql, params).fetchall()
            out = {int(r["id"]) for r in rows}
            if any(not ch.isascii() and ch.upper() != ch.lower() for ch in seed_pkg):
                target_cf = seed_pkg.casefold()
                pkg_rows = conn.execute(
                    "SELECT id, package FROM files WHERE package != ''"
                ).fetchall()
                for r in pkg_rows:
                    if str(r["package"]).strip().casefold() == target_cf:
                        out.add(int(r["id"]))
            return out
        rows = conn.execute(f"SELECT id FROM files WHERE {folder_cond}", params).fetchall()
        return {int(r["id"]) for r in rows}

    def iter_files_for_indexing(
        self,
        *,
        root_id: int | None = None,
        folder_rel_path: str = "",
        online_only: bool = True,
        batch_size: int = 500,
    ):
        conn = self._conn()
        last_id = 0
        while True:
            started_read_tx = not conn.in_transaction
            if started_read_tx:
                conn.execute("BEGIN DEFERRED")
            try:
                root_rows = conn.execute(
                    "SELECT id, path, is_online, file_count FROM roots"
                ).fetchall()
                root_info: dict[int, tuple[str, bool, int]] = {
                    int(r["id"]): (
                        str(r["path"]),
                        bool(r["is_online"]),
                        int(r["file_count"] or 0),
                    )
                    for r in root_rows
                }
                if not root_info:
                    return
                if root_id is not None:
                    rinfo = root_info.get(int(root_id))
                    if rinfo is None or not rinfo[0] or (online_only and not rinfo[1]):
                        return
                    small_single_root = 0 < rinfo[2] <= 5_000
                    online_root_ids: list[int] | None = None
                elif online_only:
                    online_ids = [
                        rid
                        for rid, (rpath, is_on, _) in root_info.items()
                        if rpath and is_on
                    ]
                    if not online_ids:
                        return
                    online_root_ids = (
                        online_ids if len(online_ids) < len(root_info) else None
                    )
                    small_single_root = False
                else:
                    online_root_ids = None
                    small_single_root = False

                where = ["f.id > ?"]
                params: list[Any] = [last_id]
                if online_only:
                    where.append("f.is_available = 1")
                if root_id is not None:
                    if folder_rel_path:
                        where.append("f.root_id = ?")
                        params.append(int(root_id))
                        where.append("f.rel_path >= ? AND f.rel_path < ?")
                        params.extend([f"{folder_rel_path}/", f"{folder_rel_path}0"])
                    elif small_single_root:
                        where.append("f.root_id = ?")
                        params.append(int(root_id))
                    else:
                        # Unary ``+`` disables ``idx_files_root_folder`` on large roots so SQLite
                        # streams linearly along ``INTEGER PRIMARY KEY (f.id > ?)``.
                        where.append("+f.root_id = ?")
                        params.append(int(root_id))
                elif online_root_ids is not None:
                    ph = ",".join("?" for _ in online_root_ids)
                    where.append(f"+f.root_id IN ({ph})")
                    params.extend(online_root_ids)

                sql = (
                    f"SELECT f.* FROM files f WHERE {' AND '.join(where)} "
                    "ORDER BY f.id ASC LIMIT ?"
                )
                rows = conn.execute(sql, [*params, int(batch_size)]).fetchall()
            finally:
                if started_read_tx and conn.in_transaction:
                    conn.commit()
            if not rows:
                break
            last_id = int(rows[-1]["id"])
            batch: list[FileRecord] = []
            for r in rows:
                rid = int(r["root_id"])
                rinfo_row = root_info.get(rid)
                if rinfo_row is None or not rinfo_row[0]:
                    continue
                rpath, ronline, _rcnt = rinfo_row
                if online_only and not ronline:
                    continue
                batch.append(_row_to_file(r, root_path=rpath, root_online=ronline))
            if not batch:
                continue
            yield batch

    def get_metadata_fields(self, file_id: int) -> list[tuple[str, str, str]]:
        rows = (
            self._conn()
            .execute(
                "SELECT field, value, source FROM metadata_fields WHERE file_id = ? ORDER BY field",
                (file_id,),
            )
            .fetchall()
        )
        return [(str(r["field"]), str(r["value"]), str(r["source"])) for r in rows]

    def get_metadata_field_rows(self, file_id: int) -> list[tuple[str, str, str, int]]:
        rows = (
            self._conn()
            .execute(
                "SELECT field, value, source, dirty FROM metadata_fields WHERE file_id = ? ORDER BY field",
                (int(file_id),),
            )
            .fetchall()
        )
        return [(str(r["field"]), str(r["value"]), str(r["source"]), int(r["dirty"])) for r in rows]

    def get_metadata_field_rows_batch(
        self, file_ids: list[int]
    ) -> dict[int, list[tuple[str, str, str, int]]]:
        """Fetch ``metadata_fields`` rows for many ``file_ids`` in chunked batch queries."""
        unique_ids = list(dict.fromkeys(int(fid) for fid in file_ids))
        out: dict[int, list[tuple[str, str, str, int]]] = {fid: [] for fid in unique_ids}
        if not unique_ids:
            return out
        conn = self._conn()
        for i in range(0, len(unique_ids), 500):
            chunk = unique_ids[i : i + 500]
            ph = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT file_id, field, value, source, dirty FROM metadata_fields "
                f"WHERE file_id IN ({ph}) ORDER BY file_id, field",
                chunk,
            ).fetchall()
            for r in rows:
                out[int(r["file_id"])].append(
                    (str(r["field"]), str(r["value"]), str(r["source"]), int(r["dirty"]))
                )
        return out

    def get_canonical_metadata(self, file_id: int) -> dict[str, tuple[str, str, bool]]:
        rec = self.get_file(int(file_id))
        if rec is None:
            return {k: ("", "embedded", False) for k in EDITABLE_FIELD_KEYS}
        return extract_canonical_from_raw(rec, self.get_metadata_field_rows(int(file_id)))

    @staticmethod
    def _needs_legacy_bext_upgrade(raw_rows: list[tuple[str, str, str, int]]) -> bool:
        raw_names = {r[0] for r in raw_rows}
        return "embedded:bext" in raw_names and "embedded:bext:Description" not in raw_names

    @staticmethod
    def _apply_embedded_snapshot_conn(
        conn: sqlite3.Connection,
        file_id: int,
        snap: tuple[str, str, list[tuple[str, str]]],
        now: float,
    ) -> None:
        bext_json, ixml_json, emb_fields = snap
        conn.execute(
            "DELETE FROM metadata_fields "
            "WHERE file_id = ? AND source = 'embedded' AND dirty = 0",
            (file_id,),
        )
        if emb_fields:
            conn.executemany(
                """
                INSERT INTO metadata_fields(
                    file_id, field, value, source, dirty, updated_at
                )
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
                [(file_id, fname, fval, now) for fname, fval in emb_fields],
            )
        conn.execute(
            "UPDATE files SET bext_json = ?, ixml_json = ? WHERE id = ?",
            (bext_json, ixml_json, file_id),
        )

    def _refresh_file_summary_conn(
        self,
        conn: sqlite3.Connection,
        file_id: int,
        *,
        deleted_dirty_fields: set[str] | None = None,
        allow_legacy_bext_desc_fallback: bool = False,
        legacy_desc_was_fx_name: bool = False,
    ) -> None:
        row = conn.execute(
            "SELECT f.*, r.path AS root_path, r.label AS root_label, r.is_online AS root_online "
            "FROM files f JOIN roots r ON r.id = f.root_id WHERE f.id = ?",
            (int(file_id),),
        ).fetchone()
        if row is None:
            return
        raw_rows = conn.execute(
            "SELECT field, value, source, dirty FROM metadata_fields WHERE file_id = ?",
            (int(file_id),),
        ).fetchall()
        raw_list = [
            (str(r["field"]), str(r["value"]), str(r["source"]), int(r["dirty"])) for r in raw_rows
        ]
        rec = _row_to_file(row)
        canonical = extract_canonical_from_raw(rec, raw_list, allow_record_fallback=False)
        if allow_legacy_bext_desc_fallback and not canonical["description"][0] and rec.description:
            raw_names = {r[0] for r in raw_list}
            touched_dirty = {r[0] for r in raw_list if r[3]} | (deleted_dirty_fields or set())
            if (
                "embedded:bext" in raw_names
                and "embedded:bext:Description" not in raw_names
                and "description" not in touched_dirty
                and not legacy_desc_was_fx_name
            ):
                canonical["description"] = (rec.description, "embedded", False)
        rel_parts = str(row["rel_path"]).split("/")
        fallback_pkg = rel_parts[0] if len(rel_parts) > 1 else str(row["root_label"])
        desc, pkg, emb_text = compute_file_summary_columns(
            canonical, raw_list, fallback_package=fallback_pkg
        )
        conn.execute(
            "UPDATE files SET description = ?, package = ?, embedded_text = ? WHERE id = ?",
            (desc, pkg, emb_text, int(file_id)),
        )

    def update_file_metadata(
        self,
        file_id: int,
        updates: dict[str, str],
        *,
        source: str = "user",
    ) -> FileRecord | None:
        """Persist editable metadata edits into the local library DB with ``dirty = 1``."""
        fid = int(file_id)
        rec = self.get_file(fid)
        if rec is None:
            return None
        clean_updates: dict[str, str] = {}
        for k, v in updates.items():
            if k not in FIELD_SPEC_MAP:
                continue
            clean_updates[k] = str(v).strip()
        if not clean_updates:
            return rec

        raw_rows = self.get_metadata_field_rows(fid)
        legacy_snap = (
            self._read_disk_embedded_snapshot(rec)
            if self._needs_legacy_bext_upgrade(raw_rows)
            else None
        )
        now = time.time()
        with self.transaction() as conn:
            if legacy_snap is not None:
                self._apply_embedded_snapshot_conn(conn, fid, legacy_snap, now)
                raw_rows = [
                    (str(r["field"]), str(r["value"]), str(r["source"]), int(r["dirty"]))
                    for r in conn.execute(
                        "SELECT field, value, source, dirty FROM metadata_fields "
                        "WHERE file_id = ?",
                        (fid,),
                    ).fetchall()
                ]
            before = extract_canonical_from_raw(rec, raw_rows)
            old_fx_name = before.get("fx_name", ("", "embedded", False))[0].strip()
            old_desc_was_fx_name = bool(
                rec.description and old_fx_name and rec.description.strip() == old_fx_name
            )
            for field_key, new_val in clean_updates.items():
                cur_val = before.get(field_key, ("", "embedded", False))[0]
                is_already_dirty = before.get(field_key, ("", "embedded", False))[2]
                if new_val == cur_val and not is_already_dirty:
                    continue
                conn.execute(
                    """
                    INSERT INTO metadata_fields(file_id, field, value, source, dirty, updated_at)
                    VALUES (?, ?, ?, ?, 1, ?)
                    ON CONFLICT(file_id, field) DO UPDATE SET
                        value = excluded.value,
                        source = excluded.source,
                        dirty = 1,
                        updated_at = excluded.updated_at
                    """,
                    (fid, field_key, new_val, source, now),
                )
            self._refresh_file_summary_conn(
                conn,
                fid,
                allow_legacy_bext_desc_fallback=(legacy_snap is None),
                legacy_desc_was_fx_name=old_desc_was_fx_name,
            )
        self.bump_index_version()
        return self.get_file(fid)

    def batch_update_metadata(
        self,
        file_ids: list[int],
        field: str,
        op: str,
        value: str = "",
        *,
        find: str = "",
        replace_with: str = "",
        case_sensitive: bool = False,
        source: str = "user",
    ) -> int:
        if field not in FIELD_SPEC_MAP:
            raise ValueError(f"不支持编辑的字段：{field!r}")
        unique_ids = list(dict.fromkeys(int(fid) for fid in file_ids))
        if not unique_ids:
            return 0
        # Validate transform syntax once upfront before touching DB.
        apply_field_transform(
            "",
            op,
            value,
            find=find,
            replace_with=replace_with,
            case_sensitive=case_sensitive,
        )

        now = time.time()
        changed = 0
        conn = self._conn()
        recs = self.get_files_by_ids(unique_ids)
        legacy_snaps: dict[int, tuple[str, str, list[tuple[str, str]]]] = {}
        for i in range(0, len(unique_ids), 500):
            chunk = unique_ids[i : i + 500]
            placeholders = ",".join("?" for _ in chunk)
            legacy_rows = conn.execute(
                f"SELECT file_id FROM metadata_fields "
                f"WHERE file_id IN ({placeholders}) AND field = 'embedded:bext' "
                f"AND file_id NOT IN ("
                f"  SELECT file_id FROM metadata_fields "
                f"  WHERE file_id IN ({placeholders}) "
                f"  AND field = 'embedded:bext:Description'"
                f")",
                [*chunk, *chunk],
            ).fetchall()
            for lr in legacy_rows:
                lfid = int(lr["file_id"])
                lrec = recs.get(lfid)
                if lrec is not None:
                    snap = self._read_disk_embedded_snapshot(lrec)
                    if snap is not None:
                        legacy_snaps[lfid] = snap

        with conn:
            for fid in unique_ids:
                rec = recs.get(fid)
                if rec is None:
                    continue
                snap = legacy_snaps.get(fid)
                if snap is not None:
                    self._apply_embedded_snapshot_conn(conn, fid, snap, now)
                raw_rows = conn.execute(
                    "SELECT field, value, source, dirty FROM metadata_fields WHERE file_id = ?",
                    (fid,),
                ).fetchall()
                raw_list = [
                    (str(r["field"]), str(r["value"]), str(r["source"]), int(r["dirty"]))
                    for r in raw_rows
                ]
                canonical = extract_canonical_from_raw(rec, raw_list)
                old_fx_name = canonical.get("fx_name", ("", "embedded", False))[0].strip()
                old_desc_was_fx_name = bool(
                    rec.description and old_fx_name and rec.description.strip() == old_fx_name
                )
                cur_val, _cur_src, cur_dirty = canonical.get(field, ("", "embedded", False))
                new_val = apply_field_transform(
                    cur_val,
                    op,
                    value,
                    find=find,
                    replace_with=replace_with,
                    case_sensitive=case_sensitive,
                ).strip()
                if new_val == cur_val and not cur_dirty:
                    if snap is not None:
                        self._refresh_file_summary_conn(
                            conn, fid, allow_legacy_bext_desc_fallback=False
                        )
                    continue
                conn.execute(
                    """
                    INSERT INTO metadata_fields(file_id, field, value, source, dirty, updated_at)
                    VALUES (?, ?, ?, ?, 1, ?)
                    ON CONFLICT(file_id, field) DO UPDATE SET
                        value = excluded.value,
                        source = excluded.source,
                        dirty = 1,
                        updated_at = excluded.updated_at
                    """,
                    (fid, field, new_val, source, now),
                )
                self._refresh_file_summary_conn(
                    conn,
                    fid,
                    allow_legacy_bext_desc_fallback=(snap is None),
                    legacy_desc_was_fx_name=old_desc_was_fx_name,
                )
                changed += 1
        if changed:
            self.bump_index_version()
        return changed

    def dirty_file_ids(self) -> list[int]:
        rows = (
            self._conn()
            .execute("SELECT DISTINCT file_id FROM metadata_fields WHERE dirty = 1 ORDER BY file_id ASC")
            .fetchall()
        )
        return [int(r["file_id"]) for r in rows]

    def dirty_file_count(self, file_ids: list[int] | None = None) -> int:
        conn = self._conn()
        if file_ids is None:
            row = conn.execute(
                "SELECT COUNT(DISTINCT file_id) AS c FROM metadata_fields WHERE dirty = 1"
            ).fetchone()
            return 0 if row is None else int(row["c"])
        unique_ids = list(dict.fromkeys(int(fid) for fid in file_ids))
        if not unique_ids:
            return 0
        total = 0
        for i in range(0, len(unique_ids), 500):
            chunk = unique_ids[i : i + 500]
            placeholders = ",".join("?" for _ in chunk)
            row = conn.execute(
                f"SELECT COUNT(DISTINCT file_id) AS c FROM metadata_fields "
                f"WHERE dirty = 1 AND file_id IN ({placeholders})",
                chunk,
            ).fetchone()
            total += 0 if row is None else int(row["c"])
        return total

    def filter_non_video_file_ids(self, file_ids: list[int]) -> list[int]:
        """Return ``file_ids`` preserving order, excluding unsupported video files."""
        unique_ids = list(dict.fromkeys(int(fid) for fid in file_ids))
        if not unique_ids:
            return []
        conn = self._conn()
        allowed: set[int] = set()
        for i in range(0, len(unique_ids), 500):
            chunk = unique_ids[i : i + 500]
            placeholders = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT id FROM files WHERE id IN ({placeholders}) "
                "AND ext COLLATE NOCASE NOT IN ('mp4', 'mov', 'mkv', 'webm', 'avi', 'm4v')",
                chunk,
            ).fetchall()
            allowed.update(int(r["id"]) for r in rows)
        return [fid for fid in unique_ids if fid in allowed]

    def resolve_file_ids_by_paths(self, paths: list[str | Path]) -> list[int]:
        """Resolve local filesystem paths to indexed ``files.id`` values via root+rel_path index."""
        if not paths:
            return []
        roots = self.list_roots()
        if not roots:
            return []
        norm_roots: list[tuple[str, str, int]] = []
        for root in roots:
            try:
                rp = str(Path(root.path).resolve())
            except (OSError, ValueError):
                rp = str(root.path)
            rp_clean = rp.rstrip("\\/")
            norm_key = rp_clean.casefold() if os.name == "nt" else rp_clean
            norm_roots.append((norm_key, rp_clean, root.id))
        norm_roots.sort(key=lambda item: len(item[0]), reverse=True)

        conn = self._conn()
        matched: list[int] = []
        seen: set[int] = set()
        for raw in paths:
            try:
                resolved = str(Path(raw).resolve())
            except (OSError, ValueError):
                continue
            cmp_path = resolved.casefold() if os.name == "nt" else resolved
            for root_cmp, root_orig, rid in norm_roots:
                if not cmp_path.startswith(root_cmp):
                    continue
                if len(cmp_path) > len(root_cmp) and cmp_path[len(root_cmp)] not in ("\\", "/"):
                    continue
                tail = resolved[len(root_orig) :].lstrip("\\/").replace("\\", "/")
                if not tail:
                    continue
                row = conn.execute(
                    "SELECT id FROM files WHERE root_id = ? AND rel_path = ?",
                    (rid, tail),
                ).fetchone()
                if row is None and os.name == "nt":
                    row = conn.execute(
                        "SELECT id FROM files WHERE root_id = ? AND rel_path = ? COLLATE NOCASE",
                        (rid, tail),
                    ).fetchone()
                if row is not None:
                    fid = int(row["id"])
                    if fid not in seen:
                        seen.add(fid)
                        matched.append(fid)
                break
        return matched

    def offline_folder_ids(
        self, root_id: int, folders: list[tuple[int, str, int]]
    ) -> set[int]:
        """Return folder IDs whose indexed files are all marked offline in DB (zero disk I/O)."""
        if not folders:
            return set()
        conn = self._conn()
        offline: set[int] = set()
        rid = int(root_id)
        for fid, rel_path, file_count in folders:
            if int(file_count) <= 0:
                continue
            clean_rel = str(rel_path or "").strip("/")
            if not clean_rel:
                continue
            row = conn.execute(
                "SELECT 1 FROM files WHERE root_id = ? AND rel_path >= ? AND rel_path < ? "
                "AND is_available = 1 LIMIT 1",
                (rid, f"{clean_rel}/", f"{clean_rel}0"),
            ).fetchone()
            if row is None:
                offline.add(int(fid))
        return offline

    @staticmethod
    def _read_disk_embedded_snapshot(
        rec: FileRecord,
    ) -> tuple[str, str, list[tuple[str, str]]] | None:
        """Read fresh embedded metadata from an online audio file for dirty discard resync."""
        if not rec.is_available:
            return None
        path = rec.full_path
        try:
            st = path.stat()
            if not stat.S_ISREG(st.st_mode):
                return None
        except OSError:
            return None

        from audiosearch.audioio.video import is_video_path

        if is_video_path(path):
            return None

        ext_low = rec.ext.lower().lstrip(".")
        if ext_low == "wav":
            from audiosearch.catalog.embedded import EmbeddedStatus, read_embedded_metadata

            meta = read_embedded_metadata(path)
            if meta.status not in (EmbeddedStatus.OK, EmbeddedStatus.NO_METADATA) and not (
                meta.status is EmbeddedStatus.PARTIAL and meta.values
            ):
                return None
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

        from audiosearch.library.scanner import _read_non_wav_tags

        _desc, _pkg, emb_fields = _read_non_wav_tags(path)
        return "{}", "{}", emb_fields

    def discard_dirty_metadata(self, file_ids: list[int] | None = None) -> int:
        conn = self._conn()
        if file_ids is None:
            affected = [
                int(r["file_id"])
                for r in conn.execute(
                    "SELECT DISTINCT file_id FROM metadata_fields WHERE dirty = 1"
                ).fetchall()
            ]
        else:
            requested = list(dict.fromkeys(int(fid) for fid in file_ids))
            if not requested:
                return 0
            affected_set: list[int] = []
            for i in range(0, len(requested), 500):
                chunk = requested[i : i + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT DISTINCT file_id FROM metadata_fields "
                    f"WHERE dirty = 1 AND file_id IN ({placeholders})",
                    chunk,
                ).fetchall()
                affected_set.extend(int(r["file_id"]) for r in rows)
            affected = list(dict.fromkeys(affected_set))
        if not affected:
            return 0

        # Read disk truth for online files before acquiring the SQLite write lock.
        recs = self.get_files_by_ids(affected)
        disk_snapshots: dict[int, tuple[str, str, list[tuple[str, str]]]] = {}
        for fid in affected:
            rec = recs.get(fid)
            if rec is None:
                continue
            snap = self._read_disk_embedded_snapshot(rec)
            if snap is not None:
                disk_snapshots[fid] = snap

        now = time.time()
        with conn:
            deleted_dirty_by_fid: dict[int, set[str]] = {}
            legacy_desc_was_fx_by_fid: dict[int, bool] = {}
            for fid in affected:
                if fid in disk_snapshots:
                    continue
                rec = recs.get(fid)
                if rec is None or not rec.description:
                    continue
                before_rows = [
                    (str(r["field"]), str(r["value"]), str(r["source"]), int(r["dirty"]))
                    for r in conn.execute(
                        "SELECT field, value, source, dirty FROM metadata_fields "
                        "WHERE file_id = ?",
                        (fid,),
                    ).fetchall()
                ]
                before_canon = extract_canonical_from_raw(rec, before_rows)
                old_fx = before_canon.get("fx_name", ("", "embedded", False))[0].strip()
                if old_fx and rec.description.strip() == old_fx:
                    legacy_desc_was_fx_by_fid[fid] = True
            for i in range(0, len(affected), 500):
                chunk = affected[i : i + 500]
                placeholders = ",".join("?" for _ in chunk)
                for r in conn.execute(
                    f"SELECT file_id, field FROM metadata_fields "
                    f"WHERE dirty = 1 AND file_id IN ({placeholders})",
                    chunk,
                ).fetchall():
                    deleted_dirty_by_fid.setdefault(int(r["file_id"]), set()).add(str(r["field"]))
                conn.execute(
                    f"DELETE FROM metadata_fields WHERE dirty = 1 AND file_id IN ({placeholders})",
                    chunk,
                )
            for fid in affected:
                snap = disk_snapshots.get(fid)
                if snap is not None:
                    self._apply_embedded_snapshot_conn(conn, fid, snap, now)
                self._refresh_file_summary_conn(
                    conn,
                    fid,
                    deleted_dirty_fields=deleted_dirty_by_fid.get(fid, set()),
                    allow_legacy_bext_desc_fallback=(snap is None),
                    legacy_desc_was_fx_name=legacy_desc_was_fx_by_fid.get(fid, False),
                )
        self.bump_index_version()
        return len(affected)

    def create_write_batch(
        self,
        batch_id: str,
        *,
        file_count: int,
        backup_dir: str,
        status: str = "pending",
    ) -> WriteBatchRecord:
        now = time.time()
        conn = self._conn()
        with conn:
            conn.execute(
                "INSERT INTO write_batches(batch_id, created_at, file_count, backup_dir, status) "
                "VALUES (?, ?, ?, ?, ?)",
                (batch_id, now, int(file_count), str(backup_dir), status),
            )
        return WriteBatchRecord(batch_id, now, int(file_count), str(backup_dir), status)

    def update_write_batch_status(
        self, batch_id: str, status: str, *, file_count: int | None = None
    ) -> None:
        conn = self._conn()
        with conn:
            if file_count is not None:
                conn.execute(
                    "UPDATE write_batches SET status = ?, file_count = ? WHERE batch_id = ?",
                    (status, int(file_count), batch_id),
                )
            else:
                conn.execute(
                    "UPDATE write_batches SET status = ? WHERE batch_id = ?",
                    (status, batch_id),
                )

    def list_write_batches(self, limit: int = 30) -> list[WriteBatchRecord]:
        rows = (
            self._conn()
            .execute(
                "SELECT batch_id, created_at, file_count, backup_dir, status "
                "FROM write_batches ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            )
            .fetchall()
        )
        return [
            WriteBatchRecord(
                batch_id=str(r["batch_id"]),
                created_at=float(r["created_at"]),
                file_count=int(r["file_count"]),
                backup_dir=str(r["backup_dir"]),
                status=str(r["status"]),
            )
            for r in rows
        ]

    def get_write_batch(self, batch_id: str) -> WriteBatchRecord | None:
        row = (
            self._conn()
            .execute(
                "SELECT batch_id, created_at, file_count, backup_dir, status "
                "FROM write_batches WHERE batch_id = ?",
                (batch_id,),
            )
            .fetchone()
        )
        if row is None:
            return None
        return WriteBatchRecord(
            batch_id=str(row["batch_id"]),
            created_at=float(row["created_at"]),
            file_count=int(row["file_count"]),
            backup_dir=str(row["backup_dir"]),
            status=str(row["status"]),
        )

    def create_rename_batch(
        self,
        batch_id: str,
        *,
        file_count: int,
        template: str,
        manifest_path: str,
        status: str = "pending",
    ) -> RenameBatchRecord:
        now = time.time()
        conn = self._conn()
        with conn:
            conn.execute(
                "INSERT INTO rename_batches(batch_id, created_at, file_count, template, manifest_path, status) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (batch_id, now, int(file_count), template, str(manifest_path), status),
            )
        return RenameBatchRecord(batch_id, now, int(file_count), template, str(manifest_path), status)

    def update_rename_batch_status(
        self, batch_id: str, status: str, *, file_count: int | None = None
    ) -> None:
        with self.transaction() as conn:
            if file_count is not None:
                conn.execute(
                    "UPDATE rename_batches SET status = ?, file_count = ? WHERE batch_id = ?",
                    (status, int(file_count), batch_id),
                )
            else:
                conn.execute(
                    "UPDATE rename_batches SET status = ? WHERE batch_id = ?",
                    (status, batch_id),
                )

    def list_rename_batches(self, limit: int = 30) -> list[RenameBatchRecord]:
        rows = (
            self._conn()
            .execute(
                "SELECT batch_id, created_at, file_count, template, manifest_path, status "
                "FROM rename_batches ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            )
            .fetchall()
        )
        return [
            RenameBatchRecord(
                batch_id=str(r["batch_id"]),
                created_at=float(r["created_at"]),
                file_count=int(r["file_count"]),
                template=str(r["template"]),
                manifest_path=str(r["manifest_path"]),
                status=str(r["status"]),
            )
            for r in rows
        ]

    def get_rename_batch(self, batch_id: str) -> RenameBatchRecord | None:
        row = (
            self._conn()
            .execute(
                "SELECT batch_id, created_at, file_count, template, manifest_path, status "
                "FROM rename_batches WHERE batch_id = ?",
                (batch_id,),
            )
            .fetchone()
        )
        if row is None:
            return None
        return RenameBatchRecord(
            batch_id=str(row["batch_id"]),
            created_at=float(row["created_at"]),
            file_count=int(row["file_count"]),
            template=str(row["template"]),
            manifest_path=str(row["manifest_path"]),
            status=str(row["status"]),
        )

    def list_rel_paths_in_folder(
        self, root_id: int, parent_rel_dir: str
    ) -> list[tuple[int, str]]:
        """List ``(file_id, rel_path)`` records directly inside ``(root_id, parent_rel_dir)``."""
        parent_norm = parent_rel_dir.strip("/")
        conn = self._conn()
        if not parent_norm:
            rows = conn.execute(
                "SELECT id, rel_path FROM files WHERE root_id = ? AND instr(rel_path, '/') = 0",
                (int(root_id),),
            ).fetchall()
            return [(int(r["id"]), str(r["rel_path"])) for r in rows]
        prefix = f"{parent_norm}/"
        upper = f"{parent_norm}0"
        expected_slashes = parent_norm.count("/") + 1
        rows = conn.execute(
            "SELECT id, rel_path FROM files WHERE root_id = ? AND rel_path >= ? AND rel_path < ?",
            (int(root_id), prefix, upper),
        ).fetchall()
        return [
            (int(r["id"]), str(r["rel_path"]))
            for r in rows
            if str(r["rel_path"]).count("/") == expected_slashes
        ]

    def apply_file_renames_db(self, renames: list[tuple[int, str, str]]) -> None:
        """Update ``rel_path`` and ``filename`` via two-phase SQL so cyclic swaps never collide."""
        if not renames:
            return
        now = time.time()
        with self.transaction() as conn:
            for fid, _new_rel, _new_name in renames:
                conn.execute(
                    "UPDATE files SET rel_path = ? WHERE id = ?",
                    (f"__tmp_ren_{int(fid)}_{int(now * 1e6)}", int(fid)),
                )
            for fid, new_rel, new_name in renames:
                fk = natural_sort_key(new_name)
                rk = natural_path_sort_key_with_leaf(new_rel, fk)
                conn.execute(
                    "UPDATE files SET rel_path = ?, filename = ?, filename_nat = ?, "
                    "rel_path_nat = ?, indexed_at = ? WHERE id = ?",
                    (new_rel, new_name, fk, rk, now, int(fid)),
                )
        self.bump_index_version()

    def sync_file_after_metadata_write(
        self,
        file_id: int,
        *,
        size_bytes: int,
        mtime_ns: int,
        bext_json: str,
        ixml_json: str,
        embedded_fields: list[tuple[str, str]],
        canonical_values: dict[str, str],
        fallback_package: str = "",
        keep_dirty: bool = False,
        clear_dirty_fields: Iterable[str] | None = None,
        clear_dirty_values: Mapping[str, str] | None = None,
        preserve_existing_dirty: bool = False,
        conflicts_out: list[str] | None = None,
    ) -> None:
        """Refresh file stats, cached waveform mtime, and embedded rows after disk write/undo."""
        fid = int(file_id)
        now = time.time()
        with self.transaction() as conn:
            del_conds: list[str] = ["source = 'embedded'"]
            del_params: list[Any] = [fid]
            checked_values: dict[str, str] = {}
            if not preserve_existing_dirty:
                if clear_dirty_values is not None:
                    for ck, written_val in clear_dirty_values.items():
                        ck_str = str(ck)
                        if ck_str in FIELD_SPEC_MAP:
                            val_str = str(written_val)
                            checked_values[ck_str] = val_str
                            del_conds.append("(dirty = 1 AND field = ? AND value = ?)")
                            del_params.extend((ck_str, val_str))
                elif clear_dirty_fields is None:
                    del_conds.append("dirty = 1")
                else:
                    fields_to_clear = [
                        str(f) for f in clear_dirty_fields if str(f) in FIELD_SPEC_MAP
                    ]
                    if fields_to_clear:
                        ph_clr = ",".join("?" for _ in fields_to_clear)
                        del_conds.append(f"(dirty = 1 AND field IN ({ph_clr}))")
                        del_params.extend(fields_to_clear)
            if not keep_dirty or preserve_existing_dirty:
                ph_edit = ",".join("?" for _ in EDITABLE_FIELD_KEYS)
                del_conds.append(f"(dirty = 0 AND field IN ({ph_edit}))")
                del_params.extend(EDITABLE_FIELD_KEYS)
            # Execute DELETE before any SELECT so SQLite acquires the RESERVED write lock
            # immediately (honoring busy_timeout instead of failing on SHARED->RESERVED upgrade).
            conn.execute(
                f"DELETE FROM metadata_fields WHERE file_id = ? AND ({' OR '.join(del_conds)})",
                del_params,
            )

            row = conn.execute(
                "SELECT f.*, r.path AS root_path, r.label AS root_label, "
                "r.is_online AS root_online "
                "FROM files f JOIN roots r ON r.id = f.root_id WHERE f.id = ?",
                (fid,),
            ).fetchone()
            if row is None:
                return

            if checked_values and conflicts_out is not None:
                ph_chk = ",".join("?" for _ in checked_values)
                for r in conn.execute(
                    f"SELECT field, value FROM metadata_fields "
                    f"WHERE file_id = ? AND dirty = 1 AND field IN ({ph_chk})",
                    [fid, *checked_values.keys()],
                ).fetchall():
                    f_name = str(r["field"])
                    if str(r["value"]) != checked_values[f_name]:
                        conflicts_out.append(f_name)

            existing_dirty: dict[str, str] = {}
            if preserve_existing_dirty:
                existing_dirty = {
                    str(r["field"]): str(r["value"])
                    for r in conn.execute(
                        "SELECT field, value FROM metadata_fields "
                        "WHERE file_id = ? AND dirty = 1",
                        (fid,),
                    ).fetchall()
                }

            if embedded_fields:
                dedup_emb: dict[str, str] = {}
                for fname, fval in embedded_fields:
                    dedup_emb[fname] = fval
                emb_items = list(dedup_emb.items())
                for i in range(0, len(emb_items), 100):
                    chunk = emb_items[i : i + 100]
                    vals_sql = ",".join("(?, ?, ?, 'embedded', 0, ?)" for _ in chunk)
                    flat: list[Any] = []
                    for fname, fval in chunk:
                        flat.extend((fid, fname, fval, now))
                    conn.execute(
                        f"""
                        INSERT INTO metadata_fields(
                            file_id, field, value, source, dirty, updated_at
                        )
                        VALUES {vals_sql}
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
                        flat,
                    )

            if keep_dirty and canonical_values:
                dirty_batch: list[tuple[str, str]] = []
                for ck, cv in canonical_values.items():
                    if ck not in FIELD_SPEC_MAP:
                        continue
                    if preserve_existing_dirty and ck in existing_dirty:
                        if existing_dirty[ck] != cv and conflicts_out is not None:
                            conflicts_out.append(ck)
                        continue
                    dirty_batch.append((ck, cv))
                if dirty_batch:
                    vals_sql = ",".join("(?, ?, ?, 'user', 1, ?)" for _ in dirty_batch)
                    flat_d: list[Any] = []
                    for ck, cv in dirty_batch:
                        flat_d.extend((fid, ck, cv, now))
                    conn.execute(
                        f"""
                        INSERT INTO metadata_fields(
                            file_id, field, value, source, dirty, updated_at
                        )
                        VALUES {vals_sql}
                        ON CONFLICT(file_id, field) DO UPDATE SET
                            value = excluded.value,
                            source = excluded.source,
                            dirty = excluded.dirty,
                            updated_at = excluded.updated_at
                        """,
                        flat_d,
                    )

            raw_rows = conn.execute(
                "SELECT field, value, source, dirty FROM metadata_fields WHERE file_id = ?",
                (fid,),
            ).fetchall()
            raw_list = [
                (str(r["field"]), str(r["value"]), str(r["source"]), int(r["dirty"]))
                for r in raw_rows
            ]
            rec = _row_to_file(row)
            canonical = extract_canonical_from_raw(
                rec, raw_list, allow_record_fallback=False
            )
            rel_parts = str(row["rel_path"]).split("/")
            pkg_fb = rel_parts[0] if len(rel_parts) > 1 else str(row["root_label"])
            desc, pkg, emb_text = compute_file_summary_columns(
                canonical, raw_list, fallback_package=pkg_fb
            )
            if fallback_package and not str(pkg or "").strip():
                pkg = fallback_package
            conn.execute(
                "UPDATE files SET size_bytes = ?, mtime_ns = ?, bext_json = ?, ixml_json = ?, "
                "indexed_at = ?, description = ?, package = ?, embedded_text = ? WHERE id = ?",
                (
                    int(size_bytes),
                    int(mtime_ns),
                    bext_json,
                    ixml_json,
                    now,
                    desc,
                    pkg,
                    emb_text,
                    fid,
                ),
            )
            conn.execute(
                "UPDATE waveform_cache SET mtime_ns = ? WHERE file_id = ?",
                (int(mtime_ns), fid),
            )
            conn.execute(
                "UPDATE waveform_thumbs SET mtime_ns = ? WHERE file_id = ?",
                (int(mtime_ns), fid),
            )
        self.bump_index_version()

    # -- waveform cache ----------------------------------------------------
    def get_cached_peaks(self, file_id: int, mtime_ns: int, points: int) -> PeakData | None:
        row = (
            self._conn()
            .execute(
                "SELECT peaks_blob FROM waveform_cache "
                "WHERE file_id = ? AND mtime_ns = ? AND points = ?",
                (file_id, mtime_ns, points),
            )
            .fetchone()
        )
        if row is None:
            return None
        try:
            return deserialize_peaks(bytes(row["peaks_blob"]))
        except Exception:
            return None

    def save_cached_peaks(
        self,
        file_id: int,
        mtime_ns: int,
        peak_data: PeakData,
        *,
        requested_points: int | None = None,
    ) -> None:
        # Only persist full-file overview peaks into waveform_cache.
        if peak_data.start_seconds > 1e-4:
            return
        if peak_data.duration_seconds > 0 and abs(peak_data.end_seconds - peak_data.duration_seconds) > 0.05:
            return
        blob = serialize_peaks(peak_data)
        thumb_blob = peaks_to_thumbnail(peak_data)
        spectral_thumb = peaks_to_thumbnail_spectral(peak_data) or None
        points_key = requested_points if requested_points is not None else peak_data.points
        conn = self._conn()
        with conn:
            conn.execute(
                """
                INSERT INTO waveform_cache(file_id, mtime_ns, peaks_blob, points)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(file_id) DO UPDATE SET
                    mtime_ns = excluded.mtime_ns,
                    peaks_blob = excluded.peaks_blob,
                    points = excluded.points
                """,
                (file_id, mtime_ns, blob, points_key),
            )
            if thumb_blob:
                conn.execute(
                    """
                    INSERT INTO waveform_thumbs(file_id, mtime_ns, thumb_blob, spectral_blob)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(file_id) DO UPDATE SET
                        mtime_ns = excluded.mtime_ns,
                        thumb_blob = excluded.thumb_blob,
                        spectral_blob = CASE
                            WHEN waveform_thumbs.mtime_ns = excluded.mtime_ns
                            THEN COALESCE(excluded.spectral_blob, waveform_thumbs.spectral_blob)
                            ELSE excluded.spectral_blob
                        END
                    """,
                    (file_id, mtime_ns, thumb_blob, spectral_thumb),
                )

    def get_cached_thumbnail_entries(
        self, items: list[tuple[int, int]]
    ) -> dict[int, tuple[bytes, bytes | None]]:
        if not items:
            return {}
        expected_mtime = {int(fid): int(mtime) for fid, mtime in items}
        ids = list(expected_mtime.keys())
        conn = self._conn()
        out: dict[int, tuple[bytes, bytes | None]] = {}
        for i in range(0, len(ids), 500):
            chunk = ids[i : i + 500]
            placeholders = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT file_id, mtime_ns, thumb_blob, spectral_blob "
                f"FROM waveform_thumbs WHERE file_id IN ({placeholders})",
                chunk,
            ).fetchall()
            for r in rows:
                fid = int(r["file_id"])
                if int(r["mtime_ns"]) == expected_mtime.get(fid):
                    spec = None if r["spectral_blob"] is None else bytes(r["spectral_blob"])
                    out[fid] = (bytes(r["thumb_blob"]), spec)
        return out

    def get_cached_thumbnails(self, items: list[tuple[int, int]]) -> dict[int, bytes]:
        return {
            fid: entry[0] for fid, entry in self.get_cached_thumbnail_entries(items).items()
        }

    def get_cached_thumbnail_entry_with_status(
        self,
        file_id: int,
        mtime_ns: int,
        *,
        persist: bool = True,
    ) -> tuple[tuple[bytes, bytes | None] | None, bool]:
        conn = self._conn()
        row = conn.execute(
            "SELECT thumb_blob, spectral_blob FROM waveform_thumbs WHERE file_id = ? AND mtime_ns = ?",
            (file_id, mtime_ns),
        ).fetchone()
        if row is not None:
            thumb_bytes = bytes(row["thumb_blob"])
            if row["spectral_blob"] is not None:
                return (thumb_bytes, bytes(row["spectral_blob"])), False
            cache_row = conn.execute(
                "SELECT peaks_blob FROM waveform_cache WHERE file_id = ? AND mtime_ns = ?",
                (file_id, mtime_ns),
            ).fetchone()
            if cache_row is not None:
                try:
                    data = deserialize_peaks(bytes(cache_row["peaks_blob"]))
                    spec_thumb = peaks_to_thumbnail_spectral(data) or None
                except Exception:
                    spec_thumb = None
                if spec_thumb is not None:
                    if persist:
                        self.save_cached_thumbnail_entries(
                            [(file_id, mtime_ns, thumb_bytes, spec_thumb)]
                        )
                        return (thumb_bytes, spec_thumb), False
                    return (thumb_bytes, spec_thumb), True
            return (thumb_bytes, None), False
        cache_row = conn.execute(
            "SELECT peaks_blob FROM waveform_cache WHERE file_id = ? AND mtime_ns = ?",
            (file_id, mtime_ns),
        ).fetchone()
        if cache_row is None:
            return None, False
        try:
            data = deserialize_peaks(bytes(cache_row["peaks_blob"]))
            thumb = peaks_to_thumbnail(data)
            spec_thumb = peaks_to_thumbnail_spectral(data) or None
        except Exception:
            return None, False
        if thumb:
            if persist:
                self.save_cached_thumbnail_entries([(file_id, mtime_ns, thumb, spec_thumb)])
                return (thumb, spec_thumb), False
            return (thumb, spec_thumb), True
        return None, False

    def get_cached_thumbnail_entry(
        self, file_id: int, mtime_ns: int, *, persist: bool = True
    ) -> tuple[bytes, bytes | None] | None:
        entry, _ = self.get_cached_thumbnail_entry_with_status(
            file_id, mtime_ns, persist=persist
        )
        return entry

    def get_cached_thumbnail(self, file_id: int, mtime_ns: int) -> bytes | None:
        entry = self.get_cached_thumbnail_entry(file_id, mtime_ns)
        return None if entry is None else entry[0]

    def save_cached_thumbnail_entries(
        self, items: list[tuple[int, int, bytes, bytes | None]]
    ) -> None:
        if not items:
            return
        conn = self._conn()
        with conn:
            conn.executemany(
                """
                INSERT INTO waveform_thumbs(file_id, mtime_ns, thumb_blob, spectral_blob)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(file_id) DO UPDATE SET
                    mtime_ns = excluded.mtime_ns,
                    thumb_blob = excluded.thumb_blob,
                    spectral_blob = CASE
                        WHEN waveform_thumbs.mtime_ns = excluded.mtime_ns
                        THEN COALESCE(waveform_thumbs.spectral_blob, excluded.spectral_blob)
                        ELSE excluded.spectral_blob
                    END
                """,
                [
                    (
                        int(fid),
                        int(mtime),
                        bytes(blob),
                        None if spec is None else bytes(spec),
                    )
                    for fid, mtime, blob, spec in items
                ],
            )

    def save_cached_thumbnails(self, items: list[tuple[int, int, bytes]]) -> None:
        self.save_cached_thumbnail_entries(
            [(fid, mtime, blob, None) for fid, mtime, blob in items]
        )

    # -- R4: favorites & notes ---------------------------------------------
    def set_favorites(self, file_ids: list[int], favorite: bool) -> int:
        ids = list(dict.fromkeys(int(fid) for fid in file_ids))
        if not ids:
            return 0
        now = time.time()
        fav_int = 1 if favorite else 0
        with self.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO user_meta(file_id, favorite, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(file_id) DO UPDATE SET
                    favorite = excluded.favorite,
                    updated_at = excluded.updated_at
                """,
                [(fid, fav_int, now) for fid in ids],
            )
        self.bump_index_version()
        return len(ids)

    def toggle_favorite(self, file_id: int) -> bool:
        row = (
            self._conn()
            .execute("SELECT favorite FROM user_meta WHERE file_id = ?", (int(file_id),))
            .fetchone()
        )
        next_val = not (bool(row["favorite"]) if row is not None else False)
        self.set_favorites([file_id], next_val)
        return next_val

    def set_note(self, file_id: int, note: str) -> None:
        now = time.time()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO user_meta(file_id, note, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(file_id) DO UPDATE SET
                    note = excluded.note,
                    updated_at = excluded.updated_at
                """,
                (int(file_id), note, now),
            )

    def favorite_count(self) -> int:
        if not self.has_hidden_files():
            sql = (
                "SELECT COUNT(*) AS c FROM user_meta um "
                "CROSS JOIN files f ON f.id = um.file_id "
                "WHERE um.favorite = 1"
            )
        else:
            sql = (
                "SELECT COUNT(*) AS c FROM user_meta um "
                "CROSS JOIN files f ON f.id = um.file_id "
                "LEFT JOIN hidden_files hf ON hf.file_id = f.id "
                "WHERE um.favorite = 1 AND hf.file_id IS NULL"
            )
        row = self._conn().execute(sql).fetchone()
        return 0 if row is None else int(row["c"])

    # -- R4: recent plays --------------------------------------------------
    def record_recent_play(self, file_id: int, *, max_entries: int = 200) -> None:
        now = time.time()
        conn = self._conn()
        with conn:
            conn.execute(
                """
                INSERT INTO recent_plays(file_id, played_at)
                VALUES (?, ?)
                ON CONFLICT(file_id) DO UPDATE SET played_at = excluded.played_at
                """,
                (int(file_id), now),
            )
            conn.execute(
                """
                DELETE FROM recent_plays WHERE file_id NOT IN (
                    SELECT file_id FROM recent_plays ORDER BY played_at DESC LIMIT ?
                )
                """,
                (int(max_entries),),
            )

    def recent_play_count(self) -> int:
        if not self.has_hidden_files():
            sql = "SELECT COUNT(*) AS c FROM recent_plays rp CROSS JOIN files f ON f.id = rp.file_id"
        else:
            sql = (
                "SELECT COUNT(*) AS c FROM recent_plays rp "
                "CROSS JOIN files f ON f.id = rp.file_id "
                "LEFT JOIN hidden_files hf ON hf.file_id = f.id "
                "WHERE hf.file_id IS NULL"
            )
        row = self._conn().execute(sql).fetchone()
        return 0 if row is None else int(row["c"])

    def clear_recent_plays(self) -> None:
        conn = self._conn()
        with conn:
            conn.execute("DELETE FROM recent_plays")

    # -- R4: unified collections (folders + files) -------------------------
    def list_collections(self) -> list[CollectionRecord]:
        conn = self._conn()
        rows = conn.execute("SELECT * FROM collections").fetchall()
        out: list[CollectionRecord] = []
        for r in rows:
            cid = int(r["id"])
            fc_row = conn.execute(
                "SELECT COUNT(*) AS c FROM collection_folders WHERE collection_id = ?", (cid,)
            ).fetchone()
            item_count = self.collection_item_count(cid)
            out.append(
                CollectionRecord(
                    id=cid,
                    name=str(r["name"]),
                    sort_order=int(r["sort_order"]),
                    folder_count=0 if fc_row is None else int(fc_row["c"]),
                    file_count=item_count,
                )
            )
        out.sort(key=lambda c: (c.sort_order, natural_sort_key(c.name), c.id))
        return out

    def create_collection(self, name: str) -> CollectionRecord:
        clean = name.strip()
        if not clean:
            raise ValueError("Collection name cannot be empty")
        conn = self._conn()
        row = conn.execute("SELECT id FROM collections WHERE name = ?", (clean,)).fetchone()
        if row is not None:
            raise ValueError(f"Collection already exists: {clean}")
        max_order = conn.execute("SELECT COALESCE(MAX(sort_order), 0) FROM collections").fetchone()
        next_order = (0 if max_order is None else int(max_order[0])) + 1
        with conn:
            cur = conn.execute(
                "INSERT INTO collections(name, sort_order, created_at) VALUES (?, ?, ?)",
                (clean, next_order, time.time()),
            )
            cid = int(cur.lastrowid)
        return CollectionRecord(id=cid, name=clean, sort_order=next_order, folder_count=0, file_count=0)

    def get_or_create_collection(self, name: str) -> tuple[CollectionRecord, bool]:
        clean = name.strip()
        if not clean:
            raise ValueError("Collection name cannot be empty")
        row = self._conn().execute("SELECT * FROM collections WHERE name = ?", (clean,)).fetchone()
        if row is not None:
            cid = int(row["id"])
            fc_row = (
                self._conn()
                .execute("SELECT COUNT(*) AS c FROM collection_folders WHERE collection_id = ?", (cid,))
                .fetchone()
            )
            return (
                CollectionRecord(
                    id=cid,
                    name=str(row["name"]),
                    sort_order=int(row["sort_order"]),
                    folder_count=0 if fc_row is None else int(fc_row["c"]),
                    file_count=self.collection_item_count(cid),
                ),
                False,
            )
        return self.create_collection(clean), True

    def rename_collection(self, collection_id: int, name: str) -> None:
        clean = name.strip()
        if not clean:
            raise ValueError("Collection name cannot be empty")
        conn = self._conn()
        dup = conn.execute(
            "SELECT id FROM collections WHERE name = ? AND id != ?",
            (clean, int(collection_id)),
        ).fetchone()
        if dup is not None:
            raise ValueError(f"Collection already exists: {clean}")
        try:
            with conn:
                conn.execute(
                    "UPDATE collections SET name = ? WHERE id = ?",
                    (clean, int(collection_id)),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Collection already exists: {clean}") from exc

    def reorder_collections(self, ordered_collection_ids: list[int]) -> None:
        current_ids = [c.id for c in self.list_collections()]
        valid = set(current_ids)
        merged: list[int] = []
        seen: set[int] = set()
        for cid in ordered_collection_ids:
            cid_int = int(cid)
            if cid_int in valid and cid_int not in seen:
                seen.add(cid_int)
                merged.append(cid_int)
        for cid_int in current_ids:
            if cid_int not in seen:
                seen.add(cid_int)
                merged.append(cid_int)
        if not merged:
            return
        conn = self._conn()
        with conn:
            conn.executemany(
                "UPDATE collections SET sort_order = ? WHERE id = ?",
                [(pos, cid_int) for pos, cid_int in enumerate(merged, start=1)],
            )

    def delete_collection(self, collection_id: int) -> None:
        conn = self._conn()
        with conn:
            conn.execute("DELETE FROM collections WHERE id = ?", (int(collection_id),))

    def list_collection_folders(self, collection_id: int) -> list[CollectionFolderRecord]:
        rows = (
            self._conn()
            .execute(
                "SELECT cf.*, r.path AS root_path FROM collection_folders cf "
                "JOIN roots r ON r.id = cf.root_id WHERE cf.collection_id = ?",
                (int(collection_id),),
            )
            .fetchall()
        )
        items = [
            CollectionFolderRecord(
                id=int(r["id"]),
                collection_id=int(r["collection_id"]),
                root_id=int(r["root_id"]),
                folder_id=None if r["folder_id"] is None else int(r["folder_id"]),
                folder_rel_path=str(r["folder_rel_path"] or ""),
                label=str(r["label"] or ""),
                root_path=str(r["root_path"]),
                sort_order=int(r["sort_order"] or 0),
            )
            for r in rows
        ]
        items.sort(
            key=lambda cf: (
                0 if cf.sort_order > 0 else 1,
                cf.sort_order,
                natural_sort_key(cf.label),
                cf.id,
            )
        )
        return items

    def list_all_collection_folders(self) -> dict[int, list[CollectionFolderRecord]]:
        rows = (
            self._conn()
            .execute(
                "SELECT cf.*, r.path AS root_path FROM collection_folders cf "
                "JOIN roots r ON r.id = cf.root_id"
            )
            .fetchall()
        )
        out: dict[int, list[CollectionFolderRecord]] = {}
        for r in rows:
            rec = CollectionFolderRecord(
                id=int(r["id"]),
                collection_id=int(r["collection_id"]),
                root_id=int(r["root_id"]),
                folder_id=None if r["folder_id"] is None else int(r["folder_id"]),
                folder_rel_path=str(r["folder_rel_path"] or ""),
                label=str(r["label"] or ""),
                root_path=str(r["root_path"]),
                sort_order=int(r["sort_order"] or 0),
            )
            out.setdefault(rec.collection_id, []).append(rec)
        for bucket in out.values():
            bucket.sort(
                key=lambda cf: (
                    0 if cf.sort_order > 0 else 1,
                    cf.sort_order,
                    natural_sort_key(cf.label),
                    cf.id,
                )
            )
        return out

    def add_folder_to_collection(
        self,
        collection_id: int,
        root_id: int,
        folder_id: int | None,
        folder_rel_path: str,
        label: str = "",
        *,
        sort_order: int | None = None,
    ) -> None:
        clean_rel = folder_rel_path.strip("/")
        display_label = label.strip()
        if not display_label:
            if clean_rel:
                display_label = Path(clean_rel).name
            else:
                root = self.get_root(root_id)
                display_label = root.label if root is not None else f"Root {root_id}"
        conn = self._conn()
        with conn:
            if sort_order is None:
                conn.execute(
                    """
                    INSERT INTO collection_folders(collection_id, root_id, folder_id, folder_rel_path, label, sort_order, added_at)
                    VALUES (?, ?, ?, ?, ?, 0, ?)
                    ON CONFLICT(collection_id, root_id, folder_rel_path) DO UPDATE SET
                        label = excluded.label,
                        folder_id = excluded.folder_id
                    """,
                    (int(collection_id), int(root_id), folder_id, clean_rel, display_label, time.time()),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO collection_folders(collection_id, root_id, folder_id, folder_rel_path, label, sort_order, added_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(collection_id, root_id, folder_rel_path) DO UPDATE SET
                        label = excluded.label,
                        folder_id = excluded.folder_id,
                        sort_order = excluded.sort_order
                    """,
                    (
                        int(collection_id),
                        int(root_id),
                        folder_id,
                        clean_rel,
                        display_label,
                        int(sort_order),
                        time.time(),
                    ),
                )
        self.bump_index_version()

    def remove_folder_from_collection(self, entry_id: int) -> None:
        conn = self._conn()
        with conn:
            conn.execute("DELETE FROM collection_folders WHERE id = ?", (int(entry_id),))
        self.bump_index_version()

    def move_or_reorder_collection_folder(
        self, entry_id: int, target_collection_id: int, target_index: int
    ) -> bool:
        """Reorder a folder within a collection or move it cleanly into another collection."""
        conn = self._conn()
        src = conn.execute(
            "SELECT id, collection_id, root_id, folder_rel_path FROM collection_folders WHERE id = ?",
            (int(entry_id),),
        ).fetchone()
        if src is None:
            return False
        tgt_exists = conn.execute(
            "SELECT id FROM collections WHERE id = ?", (int(target_collection_id),)
        ).fetchone()
        if tgt_exists is None:
            return False

        src_id = int(src["id"])
        src_coll_id = int(src["collection_id"])
        tgt_coll_id = int(target_collection_id)
        root_id = int(src["root_id"])
        rel_path = str(src["folder_rel_path"] or "")

        target_ids = [cf.id for cf in self.list_collection_folders(tgt_coll_id)]
        if src_coll_id == tgt_coll_id:
            target_ids = [x for x in target_ids if x != src_id]
            idx = max(0, min(int(target_index), len(target_ids)))
            target_ids.insert(idx, src_id)
            with conn:
                conn.executemany(
                    "UPDATE collection_folders SET sort_order = ? WHERE id = ?",
                    [(pos, cf_id) for pos, cf_id in enumerate(target_ids, start=1)],
                )
            return True

        dup_row = conn.execute(
            "SELECT id FROM collection_folders "
            "WHERE collection_id = ? AND root_id = ? AND folder_rel_path = ?",
            (tgt_coll_id, root_id, rel_path),
        ).fetchone()
        src_remaining = [
            cf.id for cf in self.list_collection_folders(src_coll_id) if cf.id != src_id
        ]
        with conn:
            if dup_row is not None:
                keep_id = int(dup_row["id"])
                conn.execute("DELETE FROM collection_folders WHERE id = ?", (src_id,))
                target_ids = [x for x in target_ids if x != keep_id]
                idx = max(0, min(int(target_index), len(target_ids)))
                target_ids.insert(idx, keep_id)
            else:
                conn.execute(
                    "UPDATE collection_folders SET collection_id = ? WHERE id = ?",
                    (tgt_coll_id, src_id),
                )
                idx = max(0, min(int(target_index), len(target_ids)))
                target_ids.insert(idx, src_id)
            conn.executemany(
                "UPDATE collection_folders SET sort_order = ? WHERE id = ?",
                [(pos, cf_id) for pos, cf_id in enumerate(target_ids, start=1)],
            )
            if src_remaining:
                conn.executemany(
                    "UPDATE collection_folders SET sort_order = ? WHERE id = ?",
                    [(pos, cf_id) for pos, cf_id in enumerate(src_remaining, start=1)],
                )
        self.bump_index_version()
        return True

    def add_files_to_collection(self, collection_id: int, file_ids: list[int]) -> int:
        ids = list(dict.fromkeys(int(fid) for fid in file_ids))
        if not ids:
            return 0
        now = time.time()
        conn = self._conn()
        with conn:
            conn.executemany(
                "INSERT OR IGNORE INTO collection_files(collection_id, file_id, added_at) VALUES (?, ?, ?)",
                [(int(collection_id), fid, now) for fid in ids],
            )
        self.bump_index_version()
        return len(ids)

    def remove_files_from_collection(self, collection_id: int, file_ids: list[int]) -> int:
        ids = list(dict.fromkeys(int(fid) for fid in file_ids))
        if not ids:
            return 0
        conn = self._conn()
        with conn:
            for i in range(0, len(ids), 500):
                chunk = ids[i : i + 500]
                placeholders = ",".join("?" for _ in chunk)
                conn.execute(
                    f"DELETE FROM collection_files WHERE collection_id = ? AND file_id IN ({placeholders})",
                    [int(collection_id), *chunk],
                )
        self.bump_index_version()
        return len(ids)

    def collection_item_count(self, collection_id: int) -> int:
        cid = int(collection_id)
        conn = self._conn()
        if self.hidden_file_count() == 0:
            has_direct = (
                conn.execute(
                    "SELECT 1 FROM collection_files WHERE collection_id = ? LIMIT 1",
                    (cid,),
                ).fetchone()
                is not None
            )
            if not has_direct:
                cf_rows = conn.execute(
                    "SELECT root_id, folder_id, folder_rel_path FROM collection_folders WHERE collection_id = ?",
                    (cid,),
                ).fetchall()
                if not cf_rows:
                    return 0
                pruned = _prune_overlapping_folder_mounts(
                    [
                        (
                            int(cf["root_id"]),
                            None if cf["folder_id"] is None else int(cf["folder_id"]),
                            str(cf["folder_rel_path"] or ""),
                        )
                        for cf in cf_rows
                    ]
                )
                fast_total = 0
                can_fast = True
                for rid, fid, rp in pruned:
                    root = self.get_root(rid)
                    if root is None or root.status not in ("idle", "offline"):
                        can_fast = False
                        break
                    if not rp:
                        if root.file_count <= 0:
                            can_fast = False
                            break
                        fast_total += int(root.file_count)
                    elif fid is not None:
                        folder = self.get_folder(fid)
                        if folder is None or folder.file_count <= 0:
                            can_fast = False
                            break
                        fast_total += int(folder.file_count)
                    else:
                        can_fast = False
                        break
                if can_fast:
                    return fast_total
        return self.query_count(filters=QueryFilter(collection_id=cid))

    # -- R4: search history ------------------------------------------------
    def record_search_history(
        self,
        query: str,
        mode: str = "keyword",
        result_count: int = 0,
        *,
        max_unpinned: int = 100,
    ) -> None:
        clean = query.strip()
        if not clean:
            return
        norm_mode = "ai" if mode == "ai" else "keyword"
        now = time.time()
        conn = self._conn()
        with conn:
            conn.execute(
                """
                INSERT INTO search_history(query, mode, result_count, pinned, last_used_at)
                VALUES (?, ?, ?, 0, ?)
                ON CONFLICT(query, mode) DO UPDATE SET
                    result_count = excluded.result_count,
                    last_used_at = excluded.last_used_at
                """,
                (clean, norm_mode, int(result_count), now),
            )
            conn.execute(
                """
                DELETE FROM search_history WHERE pinned = 0 AND id NOT IN (
                    SELECT id FROM search_history WHERE pinned = 0 ORDER BY last_used_at DESC LIMIT ?
                )
                """,
                (int(max_unpinned),),
            )

    def list_search_history(self, limit: int = 40) -> list[SearchHistoryRecord]:
        rows = (
            self._conn()
            .execute(
                "SELECT * FROM search_history ORDER BY pinned DESC, last_used_at DESC LIMIT ?",
                (int(limit),),
            )
            .fetchall()
        )
        return [
            SearchHistoryRecord(
                id=int(r["id"]),
                query=str(r["query"]),
                mode=str(r["mode"]),
                result_count=int(r["result_count"]),
                pinned=bool(r["pinned"]),
                last_used_at=float(r["last_used_at"]),
            )
            for r in rows
        ]

    def set_search_history_pinned(self, entry_id: int, pinned: bool) -> None:
        conn = self._conn()
        with conn:
            conn.execute(
                "UPDATE search_history SET pinned = ? WHERE id = ?",
                (1 if pinned else 0, int(entry_id)),
            )

    def delete_search_history(self, entry_id: int) -> None:
        conn = self._conn()
        with conn:
            conn.execute("DELETE FROM search_history WHERE id = ?", (int(entry_id),))

    def clear_search_history(self, *, keep_pinned: bool = True) -> None:
        conn = self._conn()
        with conn:
            if keep_pinned:
                conn.execute("DELETE FROM search_history WHERE pinned = 0")
            else:
                conn.execute("DELETE FROM search_history")

    # -- R4: hidden files & duplicate group queries ------------------------
    def hide_files(self, file_ids: list[int], reason: str = "duplicate") -> int:
        ids = list(dict.fromkeys(int(fid) for fid in file_ids))
        if not ids:
            return 0
        now = time.time()
        conn = self._conn()
        with conn:
            conn.executemany(
                """
                INSERT INTO hidden_files(file_id, reason, hidden_at)
                VALUES (?, ?, ?)
                ON CONFLICT(file_id) DO UPDATE SET
                    reason = excluded.reason,
                    hidden_at = excluded.hidden_at
                """,
                [(fid, reason, now) for fid in ids],
            )
        self.bump_index_version()
        return len(ids)

    def unhide_files(self, file_ids: list[int] | None = None) -> int:
        conn = self._conn()
        with conn:
            if file_ids is None:
                cur = conn.execute("DELETE FROM hidden_files")
                removed = int(cur.rowcount)
            else:
                ids = list(dict.fromkeys(int(fid) for fid in file_ids))
                if not ids:
                    return 0
                removed = 0
                for i in range(0, len(ids), 500):
                    chunk = ids[i : i + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    cur = conn.execute(
                        f"DELETE FROM hidden_files WHERE file_id IN ({placeholders})",
                        chunk,
                    )
                    removed += int(cur.rowcount)
        if removed:
            self.bump_index_version()
        return removed

    def hidden_file_count(self) -> int:
        row = self._conn().execute("SELECT COUNT(*) AS c FROM hidden_files").fetchone()
        return 0 if row is None else int(row["c"])

    def duplicate_summary(self, mode: str | None = None) -> tuple[int, int, int, int]:
        """Return ``(groups, total_files, redundant_files, reclaimable_bytes)``."""
        conn = self._conn()
        mode_clause = "dg.mode = ? AND " if mode else ""
        params: list[Any] = [mode] if mode else []
        rows = conn.execute(
            f"""
            WITH visible AS (
                SELECT dg.id AS group_id,
                       f.size_bytes,
                       ROW_NUMBER() OVER (
                           PARTITION BY dg.id
                           ORDER BY dm.is_primary DESC, dm.file_id ASC
                       ) AS rn
                FROM duplicate_groups dg
                JOIN duplicate_members dm ON dm.group_id = dg.id
                JOIN files f ON f.id = dm.file_id
                LEFT JOIN hidden_files hf ON hf.file_id = f.id
                WHERE {mode_clause}hf.file_id IS NULL
            )
            SELECT group_id,
                   COUNT(*) AS visible_count,
                   SUM(CASE WHEN rn > 1 THEN 1 ELSE 0 END) AS redundant_count,
                   COALESCE(SUM(CASE WHEN rn > 1 THEN size_bytes ELSE 0 END), 0) AS reclaim_bytes
            FROM visible
            GROUP BY group_id
            HAVING visible_count >= 2
            """,
            params,
        ).fetchall()
        groups = len(rows)
        total_files = sum(int(r["visible_count"]) for r in rows)
        redundant_files = sum(int(r["redundant_count"]) for r in rows)
        reclaimable_bytes = sum(int(r["reclaim_bytes"]) for r in rows)
        return groups, total_files, redundant_files, reclaimable_bytes

    def list_duplicate_rows(
        self,
        mode: str = "name_duration",
        *,
        include_hidden: bool = False,
        limit: int = 2000,
    ) -> list[Any]:
        from audiosearch.library.duplicates import DuplicateRowRecord

        if int(limit) <= 0:
            return []

        conn = self._conn()
        hidden_clause = "" if include_hidden else "AND hf.file_id IS NULL"
        group_rows = conn.execute(
            f"""
            SELECT dg.id AS group_id,
                   COUNT(dm.file_id) AS eff_group_size,
                   COALESCE(SUM(f.size_bytes), 0) AS eff_total_bytes
            FROM duplicate_groups dg
            JOIN duplicate_members dm ON dm.group_id = dg.id
            JOIN files f ON f.id = dm.file_id
            LEFT JOIN hidden_files hf ON hf.file_id = f.id
            WHERE dg.mode = ? {hidden_clause}
            GROUP BY dg.id
            HAVING COUNT(dm.file_id) >= 2
            ORDER BY eff_group_size DESC, eff_total_bytes DESC, dg.id ASC
            """,
            (mode,),
        ).fetchall()
        if not group_rows:
            return []

        selected_groups: list[tuple[int, int, int]] = []
        acc_rows = 0
        max_rows = int(limit)
        for g in group_rows:
            gid = int(g["group_id"])
            gsize = int(g["eff_group_size"])
            gbytes = int(g["eff_total_bytes"])
            if selected_groups and acc_rows + gsize > max_rows:
                break
            selected_groups.append((gid, gsize, gbytes))
            acc_rows += gsize

        selected_gids = [gid for gid, _, _ in selected_groups]
        raw_rows: list[sqlite3.Row] = []
        for i in range(0, len(selected_gids), 500):
            chunk = selected_gids[i : i + 500]
            ph = ",".join("?" for _ in chunk)
            fetched = conn.execute(
                f"""
                SELECT dm.group_id AS group_id,
                       dm.is_primary, f.*, r.path AS root_path, r.is_online AS root_online,
                       COALESCE(um.favorite, 0) AS is_favorite,
                       COALESCE(um.note, '') AS user_note,
                       CASE WHEN hf.file_id IS NOT NULL THEN 1 ELSE 0 END AS is_hidden,
                       EXISTS(
                           SELECT 1 FROM metadata_fields mf
                           WHERE mf.file_id = f.id AND mf.dirty = 1
                       ) AS is_dirty
                FROM duplicate_members dm
                JOIN files f ON f.id = dm.file_id
                JOIN roots r ON r.id = f.root_id
                LEFT JOIN user_meta um ON um.file_id = f.id
                LEFT JOIN hidden_files hf ON hf.file_id = f.id
                WHERE dm.group_id IN ({ph}) {hidden_clause}
                ORDER BY dm.is_primary DESC, f.id ASC
                """,
                chunk,
            ).fetchall()
            raw_rows.extend(fetched)
        if not raw_rows:
            return []

        by_group: dict[int, list[sqlite3.Row]] = {}
        for r in raw_rows:
            by_group.setdefault(int(r["group_id"]), []).append(r)

        entries = self.get_cached_thumbnail_entries(
            [(int(r["id"]), int(r["mtime_ns"])) for r in raw_rows]
        )
        out: list[DuplicateRowRecord] = []
        for group_idx, (gid, gsize, gbytes) in enumerate(selected_groups, start=1):
            members = by_group.get(gid, [])
            if len(members) < 2:
                continue
            members.sort(key=lambda r: (-int(r["is_primary"]), int(r["id"])))
            has_primary = any(bool(r["is_primary"]) for r in members)
            for m_idx, r in enumerate(members):
                fid = int(r["id"])
                thumb_blob, spec_blob = entries.get(fid, (None, None))
                rec = _row_to_file(r, thumb_blob=thumb_blob, spectral_thumb_blob=spec_blob)
                eff_primary = (
                    bool(r["is_primary"])
                    if (include_hidden or has_primary)
                    else (m_idx == 0)
                )
                out.append(
                    DuplicateRowRecord(
                        group_id=gid,
                        group_index=group_idx,
                        group_size=gsize,
                        total_bytes=gbytes,
                        is_primary=eff_primary,
                        file=rec,
                    )
                )
        return out

    def set_duplicate_primary(self, group_id: int, file_id: int) -> bool:
        gid = int(group_id)
        fid = int(file_id)
        conn = self._conn()
        with conn:
            valid = conn.execute(
                """
                SELECT 1
                FROM duplicate_members dm
                LEFT JOIN hidden_files hf ON hf.file_id = dm.file_id
                WHERE dm.group_id = ? AND dm.file_id = ? AND hf.file_id IS NULL
                """,
                (gid, fid),
            ).fetchone()
            if valid is None:
                return False
            conn.execute(
                "UPDATE duplicate_members SET is_primary = 0 WHERE group_id = ?",
                (gid,),
            )
            conn.execute(
                "UPDATE duplicate_members SET is_primary = 1 WHERE group_id = ? AND file_id = ?",
                (gid, fid),
            )
        return True

    def hide_all_non_primary_duplicates(self, mode: str) -> int:
        rows = (
            self._conn()
            .execute(
                """
                WITH visible AS (
                    SELECT dg.id AS group_id,
                           dm.file_id,
                           COUNT(*) OVER (PARTITION BY dg.id) AS visible_count,
                           ROW_NUMBER() OVER (
                               PARTITION BY dg.id
                               ORDER BY dm.is_primary DESC, dm.file_id ASC
                           ) AS rn
                    FROM duplicate_members dm
                    JOIN duplicate_groups dg ON dg.id = dm.group_id
                    JOIN files f ON f.id = dm.file_id
                    LEFT JOIN hidden_files hf ON hf.file_id = dm.file_id
                    WHERE dg.mode = ? AND hf.file_id IS NULL
                )
                SELECT DISTINCT file_id
                FROM visible
                WHERE visible_count >= 2 AND rn > 1
                """,
                (mode,),
            )
            .fetchall()
        )
        return self.hide_files([int(r["file_id"]) for r in rows], reason=f"duplicate:{mode}")

    # -- scan errors -------------------------------------------------------
    def scan_error_count(
        self,
        *,
        root_id: int | None = None,
        include_ignored: bool = False,
    ) -> int:
        where: list[str] = []
        params: list[Any] = []
        if root_id is not None:
            where.append("root_id = ?")
            params.append(int(root_id))
        if not include_ignored:
            where.append("ignored = 0")
        clause = f" WHERE {' AND '.join(where)}" if where else ""
        row = self._conn().execute(f"SELECT COUNT(*) FROM scan_errors{clause}", params).fetchone()
        return 0 if row is None else int(row[0])

    def scan_error_counts_by_root(self, *, include_ignored: bool = False) -> dict[int, int]:
        where = "" if include_ignored else " WHERE ignored = 0"
        rows = (
            self._conn()
            .execute(f"SELECT root_id, COUNT(*) AS c FROM scan_errors{where} GROUP BY root_id")
            .fetchall()
        )
        return {int(r["root_id"]): int(r["c"]) for r in rows}

    def scan_error_category_counts(
        self, *, root_id: int | None = None
    ) -> tuple[dict[str, int], int]:
        """Return ``(active_counts_by_error_code, ignored_count)``."""
        where_parts: list[str] = []
        params: list[Any] = []
        if root_id is not None:
            where_parts.append("root_id = ?")
            params.append(int(root_id))
        clause = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
        rows = (
            self._conn()
            .execute(
                f"SELECT error_code, ignored, COUNT(*) AS c FROM scan_errors{clause} "
                "GROUP BY error_code, ignored",
                params,
            )
            .fetchall()
        )
        active_by_code: dict[str, int] = {}
        ignored_total = 0
        for r in rows:
            cnt = int(r["c"])
            if int(r["ignored"]):
                ignored_total += cnt
            else:
                code = str(r["error_code"] or "unknown")
                active_by_code[code] = active_by_code.get(code, 0) + cnt
        return active_by_code, ignored_total

    def list_scan_errors(
        self,
        *,
        root_id: int | None = None,
        error_code: str | None = None,
        ignored_only: bool = False,
        include_ignored: bool = False,
        search: str = "",
        limit: int | None = None,
    ) -> list[ScanErrorRecord]:
        where: list[str] = []
        params: list[Any] = []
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
                "OR se.error_message LIKE ? ESCAPE '\\' OR se.raw_error LIKE ? ESCAPE '\\')"
            )
            params.extend([esc, esc, esc, esc])
        clause = f" WHERE {' AND '.join(where)}" if where else ""
        limit_sql = ""
        if limit is not None and int(limit) > 0:
            limit_sql = " LIMIT ?"
            params.append(int(limit))
        rows = (
            self._conn()
            .execute(
                "SELECT se.*, r.path AS root_path, r.label AS root_label "
                "FROM scan_errors se JOIN roots r ON r.id = se.root_id"
                f"{clause} ORDER BY se.last_seen_at DESC, se.id DESC{limit_sql}",
                params,
            )
            .fetchall()
        )
        return [_row_to_scan_error(r) for r in rows]

    def set_scan_errors_ignored(self, error_ids: list[int], ignored: bool) -> int:
        ids = list(dict.fromkeys(int(x) for x in error_ids))
        if not ids:
            return 0
        flag = 1 if ignored else 0
        updated = 0
        with self.transaction() as conn:
            for i in range(0, len(ids), 500):
                chunk = ids[i : i + 500]
                ph = ",".join("?" for _ in chunk)
                cur = conn.execute(
                    f"UPDATE scan_errors SET ignored = ? WHERE id IN ({ph})",
                    [flag, *chunk],
                )
                updated += int(cur.rowcount or 0)
        return updated

    def delete_scan_errors(self, error_ids: list[int]) -> int:
        ids = list(dict.fromkeys(int(x) for x in error_ids))
        if not ids:
            return 0
        deleted = 0
        with self.transaction() as conn:
            for i in range(0, len(ids), 500):
                chunk = ids[i : i + 500]
                ph = ",".join("?" for _ in chunk)
                cur = conn.execute(f"DELETE FROM scan_errors WHERE id IN ({ph})", chunk)
                deleted += int(cur.rowcount or 0)
        return deleted

    def clear_scan_errors(
        self, *, root_id: int | None = None, ignored_only: bool = False
    ) -> int:
        where: list[str] = []
        params: list[Any] = []
        if root_id is not None:
            where.append("root_id = ?")
            params.append(int(root_id))
        if ignored_only:
            where.append("ignored = 1")
        clause = f" WHERE {' AND '.join(where)}" if where else ""
        with self.transaction() as conn:
            cur = conn.execute(f"DELETE FROM scan_errors{clause}", params)
            return int(cur.rowcount or 0)


def _row_to_scan_error(row: sqlite3.Row) -> ScanErrorRecord:
    return ScanErrorRecord(
        id=int(row["id"]),
        root_id=int(row["root_id"]),
        root_path=str(row["root_path"]),
        root_label=str(row["root_label"]),
        rel_path=str(row["rel_path"]),
        filename=str(row["filename"]),
        entry_type=str(row["entry_type"]),
        stage=str(row["stage"]),
        error_code=str(row["error_code"]),
        error_message=str(row["error_message"]),
        raw_error=str(row["raw_error"]),
        size_bytes=int(row["size_bytes"]),
        mtime_ns=int(row["mtime_ns"]),
        retry_count=int(row["retry_count"]),
        ignored=bool(row["ignored"]),
        first_seen_at=float(row["first_seen_at"]),
        last_seen_at=float(row["last_seen_at"]),
    )


def _row_to_root(row: sqlite3.Row) -> RootRecord:
    keys = row.keys()
    return RootRecord(
        id=int(row["id"]),
        path=str(row["path"]),
        label=str(row["label"]),
        is_online=bool(row["is_online"]),
        file_count=int(row["file_count"]),
        last_scan_at=None if row["last_scan_at"] is None else float(row["last_scan_at"]),
        status=str(row["status"]),
        needs_availability_sync=(
            bool(row["needs_availability_sync"]) if "needs_availability_sync" in keys else False
        ),
    )


def _row_to_folder(row: sqlite3.Row) -> FolderRecord:
    return FolderRecord(
        id=int(row["id"]),
        root_id=int(row["root_id"]),
        parent_id=None if row["parent_id"] is None else int(row["parent_id"]),
        rel_path=str(row["rel_path"]),
        name=str(row["name"]),
        file_count=int(row["file_count"]),
    )


def _row_to_file(
    row: sqlite3.Row,
    *,
    thumb_blob: bytes | None = None,
    spectral_thumb_blob: bytes | None = None,
    root_path: str | None = None,
    root_online: bool | None = None,
) -> FileRecord:
    eff_root_online = bool(row["root_online"]) if root_online is None else bool(root_online)
    eff_root_path = str(row["root_path"]) if root_path is None else str(root_path)
    available = bool(row["is_available"]) and eff_root_online
    keys = row.keys()
    return FileRecord(
        id=int(row["id"]),
        root_id=int(row["root_id"]),
        folder_id=None if row["folder_id"] is None else int(row["folder_id"]),
        root_path=eff_root_path,
        rel_path=str(row["rel_path"]),
        filename=str(row["filename"]),
        ext=str(row["ext"]),
        size_bytes=int(row["size_bytes"]),
        mtime_ns=int(row["mtime_ns"]),
        duration_sec=float(row["duration_sec"]),
        sample_rate=int(row["sample_rate"]),
        channels=int(row["channels"]),
        bit_depth=int(row["bit_depth"]),
        package=str(row["package"]),
        description=str(row["description"]),
        embedded_text=str(row["embedded_text"]),
        bext_json=str(row["bext_json"]),
        ixml_json=str(row["ixml_json"]),
        is_available=available,
        thumb_blob=thumb_blob,
        spectral_thumb_blob=spectral_thumb_blob,
        favorite=bool(row["is_favorite"]) if "is_favorite" in keys else False,
        note=str(row["user_note"]) if "user_note" in keys else "",
        is_hidden=bool(row["is_hidden"]) if "is_hidden" in keys else False,
        is_dirty=bool(row["is_dirty"]) if "is_dirty" in keys else False,
    )
