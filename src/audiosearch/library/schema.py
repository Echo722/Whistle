"""SQLite + FTS5 schema and connection setup for the standalone audio browser."""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path
from urllib.parse import quote

from audiosearch.library.natural_sort import (
    natural_path_sort_key,
    natural_path_sort_key_with_leaf,
    natural_sort_key,
)

NAT_SORT_SCHEMA_VERSION = 7
SCHEMA_USER_VERSION = 8
VIDEO_PROBE_VERSION = 2
VIDEO_CACHE_MIGRATION_KEY = "video_cache_migrated_v2"
_VIDEO_EXT_NAMES: tuple[str, ...] = ("mp4", "mov", "mkv", "webm", "avi", "m4v")
SYNC_NAT_BACKFILL_MAX_ROWS = 50_000
MIN_FILES_FOR_ANALYZE = 500
FTS_STAT1_POISON_THRESHOLD = 50

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS roots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE,
    label TEXT NOT NULL,
    is_online INTEGER NOT NULL DEFAULT 1,
    file_count INTEGER NOT NULL DEFAULT 0,
    last_scan_at REAL,
    scan_cursor TEXT,
    status TEXT NOT NULL DEFAULT 'idle',
    sort_order INTEGER NOT NULL DEFAULT 0,
    needs_availability_sync INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS folders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    root_id INTEGER NOT NULL REFERENCES roots(id) ON DELETE CASCADE,
    parent_id INTEGER REFERENCES folders(id) ON DELETE CASCADE,
    rel_path TEXT NOT NULL,
    name TEXT NOT NULL,
    file_count INTEGER NOT NULL DEFAULT 0,
    UNIQUE(root_id, rel_path)
);

CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    root_id INTEGER NOT NULL REFERENCES roots(id) ON DELETE CASCADE,
    folder_id INTEGER REFERENCES folders(id) ON DELETE SET NULL,
    rel_path TEXT NOT NULL,
    filename TEXT NOT NULL,
    filename_nat TEXT NOT NULL DEFAULT '',
    rel_path_nat TEXT NOT NULL DEFAULT '',
    ext TEXT NOT NULL,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    mtime_ns INTEGER NOT NULL DEFAULT 0,
    duration_sec REAL NOT NULL DEFAULT 0.0,
    sample_rate INTEGER NOT NULL DEFAULT 0,
    channels INTEGER NOT NULL DEFAULT 0,
    bit_depth INTEGER NOT NULL DEFAULT 0,
    package TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    embedded_text TEXT NOT NULL DEFAULT '',
    bext_json TEXT NOT NULL DEFAULT '{}',
    ixml_json TEXT NOT NULL DEFAULT '{}',
    is_available INTEGER NOT NULL DEFAULT 1,
    indexed_at REAL NOT NULL DEFAULT 0.0,
    probe_version INTEGER NOT NULL DEFAULT 0,
    UNIQUE(root_id, rel_path)
);

CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
    filename,
    rel_path,
    package,
    description,
    embedded_text,
    content='files',
    content_rowid='id',
    tokenize='trigram'
);

CREATE TRIGGER IF NOT EXISTS files_ai AFTER INSERT ON files BEGIN
    INSERT INTO files_fts(rowid, filename, rel_path, package, description, embedded_text)
    VALUES (new.id, new.filename, new.rel_path, new.package, new.description, new.embedded_text);
END;

CREATE TRIGGER IF NOT EXISTS files_ad AFTER DELETE ON files BEGIN
    INSERT INTO files_fts(files_fts, rowid, filename, rel_path, package, description, embedded_text)
    VALUES ('delete', old.id, old.filename, old.rel_path, old.package, old.description, old.embedded_text);
END;

CREATE TRIGGER IF NOT EXISTS files_au AFTER UPDATE OF filename, rel_path, package, description, embedded_text ON files BEGIN
    INSERT INTO files_fts(files_fts, rowid, filename, rel_path, package, description, embedded_text)
    VALUES ('delete', old.id, old.filename, old.rel_path, old.package, old.description, old.embedded_text);
    INSERT INTO files_fts(rowid, filename, rel_path, package, description, embedded_text)
    VALUES (new.id, new.filename, new.rel_path, new.package, new.description, new.embedded_text);
END;

CREATE TABLE IF NOT EXISTS waveform_cache (
    file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    mtime_ns INTEGER NOT NULL,
    peaks_blob BLOB NOT NULL,
    points INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS waveform_thumbs (
    file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    mtime_ns INTEGER NOT NULL,
    thumb_blob BLOB NOT NULL,
    spectral_blob BLOB
);

CREATE TABLE IF NOT EXISTS user_meta (
    file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    favorite INTEGER NOT NULL DEFAULT 0,
    rating INTEGER NOT NULL DEFAULT 0,
    tags_json TEXT NOT NULL DEFAULT '[]',
    note TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS metadata_fields (
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    field TEXT NOT NULL,
    value TEXT NOT NULL,
    source TEXT NOT NULL,
    dirty INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY(file_id, field)
);

CREATE TABLE IF NOT EXISTS write_batches (
    batch_id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    file_count INTEGER NOT NULL,
    backup_dir TEXT NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rename_batches (
    batch_id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    file_count INTEGER NOT NULL,
    template TEXT NOT NULL,
    manifest_path TEXT NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS collections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    sort_order INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS collection_folders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    root_id INTEGER NOT NULL REFERENCES roots(id) ON DELETE CASCADE,
    folder_id INTEGER REFERENCES folders(id) ON DELETE CASCADE,
    folder_rel_path TEXT NOT NULL DEFAULT '',
    label TEXT NOT NULL DEFAULT '',
    sort_order INTEGER NOT NULL DEFAULT 0,
    added_at REAL NOT NULL,
    UNIQUE(collection_id, root_id, folder_rel_path)
);

CREATE TABLE IF NOT EXISTS collection_files (
    collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    added_at REAL NOT NULL,
    PRIMARY KEY(collection_id, file_id)
);

CREATE TABLE IF NOT EXISTS recent_plays (
    file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    played_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS search_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'keyword',
    result_count INTEGER NOT NULL DEFAULT 0,
    pinned INTEGER NOT NULL DEFAULT 0,
    last_used_at REAL NOT NULL,
    UNIQUE(query, mode)
);

CREATE TABLE IF NOT EXISTS hidden_files (
    file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    reason TEXT NOT NULL DEFAULT 'duplicate',
    hidden_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS duplicate_groups (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL,
    group_key TEXT NOT NULL,
    file_count INTEGER NOT NULL,
    total_bytes INTEGER NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS duplicate_members (
    group_id INTEGER NOT NULL REFERENCES duplicate_groups(id) ON DELETE CASCADE,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    is_primary INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(group_id, file_id)
);

CREATE TABLE IF NOT EXISTS schema_migrations (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scan_errors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    root_id INTEGER NOT NULL REFERENCES roots(id) ON DELETE CASCADE,
    rel_path TEXT NOT NULL,
    filename TEXT NOT NULL DEFAULT '',
    entry_type TEXT NOT NULL DEFAULT 'file',
    stage TEXT NOT NULL DEFAULT '',
    error_code TEXT NOT NULL DEFAULT 'unknown',
    error_message TEXT NOT NULL DEFAULT '',
    raw_error TEXT NOT NULL DEFAULT '',
    size_bytes INTEGER NOT NULL DEFAULT 0,
    mtime_ns INTEGER NOT NULL DEFAULT 0,
    retry_count INTEGER NOT NULL DEFAULT 0,
    ignored INTEGER NOT NULL DEFAULT 0,
    first_seen_at REAL NOT NULL DEFAULT 0.0,
    last_seen_at REAL NOT NULL DEFAULT 0.0,
    UNIQUE(root_id, rel_path)
);

CREATE INDEX IF NOT EXISTS idx_folders_root_parent ON folders(root_id, parent_id);
CREATE INDEX IF NOT EXISTS idx_folders_parent ON folders(parent_id);
CREATE INDEX IF NOT EXISTS idx_files_root_folder ON files(root_id, folder_id);
CREATE INDEX IF NOT EXISTS idx_files_folder ON files(folder_id);
CREATE INDEX IF NOT EXISTS idx_files_description ON files(description COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_files_duration ON files(duration_sec);
CREATE INDEX IF NOT EXISTS idx_files_sample_rate ON files(sample_rate);
CREATE INDEX IF NOT EXISTS idx_files_channels ON files(channels);
CREATE INDEX IF NOT EXISTS idx_files_bit_depth ON files(bit_depth);
CREATE INDEX IF NOT EXISTS idx_files_ext ON files(ext COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_files_size ON files(size_bytes);
CREATE INDEX IF NOT EXISTS idx_files_package ON files(package COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_user_meta_fav ON user_meta(favorite);
CREATE INDEX IF NOT EXISTS idx_recent_plays_time ON recent_plays(played_at DESC);
CREATE INDEX IF NOT EXISTS idx_coll_files_file ON collection_files(file_id);
CREATE INDEX IF NOT EXISTS idx_coll_folders_coll ON collection_folders(collection_id);
CREATE INDEX IF NOT EXISTS idx_coll_folders_root ON collection_folders(root_id);
CREATE INDEX IF NOT EXISTS idx_coll_folders_folder ON collection_folders(folder_id);
CREATE INDEX IF NOT EXISTS idx_dup_groups_mode ON duplicate_groups(mode);
CREATE INDEX IF NOT EXISTS idx_dup_members_file ON duplicate_members(file_id);
CREATE INDEX IF NOT EXISTS idx_metadata_fields_dirty ON metadata_fields(file_id) WHERE dirty = 1;
CREATE INDEX IF NOT EXISTS idx_scan_errors_root_ignored ON scan_errors(root_id, ignored);
CREATE INDEX IF NOT EXISTS idx_scan_errors_code ON scan_errors(error_code);
"""


_FILES_FTS_DDL = """
CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
    filename,
    rel_path,
    package,
    description,
    embedded_text,
    content='files',
    content_rowid='id',
    tokenize='trigram'
)
"""

_FILES_AI_TRIGGER_DDL = """
CREATE TRIGGER IF NOT EXISTS files_ai AFTER INSERT ON files BEGIN
    INSERT INTO files_fts(rowid, filename, rel_path, package, description, embedded_text)
    VALUES (new.id, new.filename, new.rel_path, new.package, new.description, new.embedded_text);
END
"""

_FILES_AD_TRIGGER_DDL = """
CREATE TRIGGER IF NOT EXISTS files_ad AFTER DELETE ON files BEGIN
    INSERT INTO files_fts(files_fts, rowid, filename, rel_path, package, description, embedded_text)
    VALUES (
        'delete', old.id, old.filename, old.rel_path,
        old.package, old.description, old.embedded_text
    );
END
"""

_FILES_AU_TRIGGER_DDL = """
CREATE TRIGGER IF NOT EXISTS files_au
AFTER UPDATE OF filename, rel_path, package, description, embedded_text ON files BEGIN
    INSERT INTO files_fts(files_fts, rowid, filename, rel_path, package, description, embedded_text)
    VALUES (
        'delete', old.id, old.filename, old.rel_path,
        old.package, old.description, old.embedded_text
    );
    INSERT INTO files_fts(rowid, filename, rel_path, package, description, embedded_text)
    VALUES (new.id, new.filename, new.rel_path, new.package, new.description, new.embedded_text);
END
"""


def _sqlite_readonly_uri(path: Path) -> str:
    """Build a percent-encoded SQLite read-only ``file:`` URI (local, UNC, and POSIX)."""
    raw = str(path)
    if raw.startswith(("\\\\?\\UNC\\", "//?/UNC/")):
        unc_body = raw[8:].replace("\\", "/").lstrip("/")
        return f"file:////{quote(unc_body, safe='/')}?mode=ro"
    if raw.startswith(("\\\\?\\", "//?/")):
        raw = raw[4:]
    if raw.startswith(("\\\\", "//")):
        unc_body = raw.replace("\\", "/").lstrip("/")
        return f"file:////{quote(unc_body, safe='/')}?mode=ro"
    if len(raw) >= 2 and raw[1] == ":":
        abs_raw = os.path.abspath(raw) if os.name == "nt" else raw
        posix = abs_raw.replace("\\", "/")
        encoded = posix[:2] + quote(posix[2:], safe="/")
        return f"file:///{encoded}?mode=ro"
    abs_path = os.path.abspath(raw)
    posix = abs_path.replace("\\", "/")
    if posix.startswith("//"):
        return f"file:////{quote(posix.lstrip('/'), safe='/')}?mode=ro"
    if posix.startswith("/"):
        return f"file://{quote(posix, safe='/')}?mode=ro"
    if len(posix) >= 2 and posix[1] == ":":
        encoded = posix[:2] + quote(posix[2:], safe="/")
        return f"file:///{encoded}?mode=ro"
    return f"file:{quote(posix, safe='/')}?mode=ro"


def _rebuild_files_fts_atomic(conn: sqlite3.Connection) -> None:
    """Atomically recreate trigram ``files_fts``, triggers, and rebuild the FTS index."""
    nested = conn.in_transaction
    if nested:
        conn.execute("SAVEPOINT fts_trigram_migrate")
    else:
        conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute("DROP TRIGGER IF EXISTS files_ai")
        conn.execute("DROP TRIGGER IF EXISTS files_ad")
        conn.execute("DROP TRIGGER IF EXISTS files_au")
        conn.execute("DROP TABLE IF EXISTS files_fts")
        conn.execute(_FILES_FTS_DDL)
        conn.execute(_FILES_AI_TRIGGER_DDL)
        conn.execute(_FILES_AD_TRIGGER_DDL)
        conn.execute(_FILES_AU_TRIGGER_DDL)
        conn.execute("INSERT INTO files_fts(files_fts) VALUES ('rebuild')")
        if nested:
            conn.execute("RELEASE SAVEPOINT fts_trigram_migrate")
        else:
            conn.commit()
    except BaseException:
        if nested:
            try:
                conn.execute("ROLLBACK TO SAVEPOINT fts_trigram_migrate")
                conn.execute("RELEASE SAVEPOINT fts_trigram_migrate")
            except sqlite3.Error:
                pass
        else:
            conn.rollback()
        raise


def _migrate_video_cache_atomic(
    conn: sqlite3.Connection, *, has_probe_col: bool = False
) -> None:
    """Atomically add ``probe_version``, purge video waveform caches, and mark done."""
    del has_probe_col  # Always re-check schema & migration flag under BEGIN IMMEDIATE.
    if conn.in_transaction:
        conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        mig_row = conn.execute(
            "SELECT value FROM schema_migrations WHERE key = ?",
            (VIDEO_CACHE_MIGRATION_KEY,),
        ).fetchone()
        video_cache_migrated = mig_row is not None and str(mig_row[0]) == "1"
        live_cols = {
            str(r[1]) for r in conn.execute("PRAGMA table_info(files)").fetchall()
        }
        has_col = "probe_version" in live_cols
        if has_col and video_cache_migrated:
            conn.rollback()
            return
        if not has_col:
            conn.execute(
                "ALTER TABLE files ADD COLUMN probe_version INTEGER NOT NULL DEFAULT 0"
            )
        placeholders = ",".join("?" for _ in _VIDEO_EXT_NAMES)
        video_ids = [
            int(r[0])
            for r in conn.execute(
                f"SELECT id FROM files WHERE ext COLLATE NOCASE IN ({placeholders})",
                _VIDEO_EXT_NAMES,
            ).fetchall()
        ]
        for i in range(0, len(video_ids), 500):
            chunk = video_ids[i : i + 500]
            c_ph = ",".join("?" for _ in chunk)
            conn.execute(
                f"DELETE FROM waveform_cache WHERE file_id IN ({c_ph})",
                chunk,
            )
            conn.execute(
                f"DELETE FROM waveform_thumbs WHERE file_id IN ({c_ph})",
                chunk,
            )
        conn.execute(
            "INSERT INTO schema_migrations(key, value) VALUES (?, '1') "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (VIDEO_CACHE_MIGRATION_KEY,),
        )
        conn.commit()
    except BaseException:
        if conn.in_transaction:
            conn.rollback()
        raise


def open_connection(db_path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    """Open a configured SQLite connection with WAL and memory pragmas."""
    path = Path(db_path)
    if read_only:
        uri = _sqlite_readonly_uri(path)
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), check_same_thread=False)
    try:
        conn.row_factory = sqlite3.Row
        conn.create_function("nat_key", 1, natural_sort_key, deterministic=True)
        conn.create_function("nat_path_key", 1, natural_path_sort_key, deterministic=True)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA cache_size = -65536")
        conn.execute("PRAGMA temp_store = MEMORY")
        try:
            conn.execute("PRAGMA mmap_size = 268435456")
        except sqlite3.Error:
            pass
        if not read_only:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            try:
                conn.execute("PRAGMA journal_size_limit = 67108864")
            except sqlite3.Error:
                pass
    except BaseException:
        conn.close()
        raise
    return conn


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Create tables, trigram FTS5 virtual table, triggers, and indexes if missing."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'files_fts'"
    ).fetchone()
    files_exists = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'files'"
        ).fetchone()
        is not None
    )
    rebuild_trigram = (
        row is not None and "trigram" not in str(row["sql"] or "").lower()
    ) or (row is None and files_exists)
    if rebuild_trigram:
        _rebuild_files_fts_atomic(conn)
    conn.executescript(SCHEMA_SQL)
    user_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if user_version < 2:
        conn.execute("DELETE FROM waveform_thumbs")
        conn.execute("PRAGMA user_version = 2")
    cols = {
        str(r["name"])
        for r in conn.execute("PRAGMA table_info(waveform_thumbs)").fetchall()
    }
    if "spectral_blob" not in cols:
        conn.execute("ALTER TABLE waveform_thumbs ADD COLUMN spectral_blob BLOB")
    cf_cols = {
        str(r["name"])
        for r in conn.execute("PRAGMA table_info(collection_folders)").fetchall()
    }
    if "sort_order" not in cf_cols:
        conn.execute(
            "ALTER TABLE collection_folders ADD COLUMN sort_order INTEGER NOT NULL DEFAULT 0"
        )
    root_cols = {
        str(r["name"])
        for r in conn.execute("PRAGMA table_info(roots)").fetchall()
    }
    if "sort_order" not in root_cols:
        conn.execute(
            "ALTER TABLE roots ADD COLUMN sort_order INTEGER NOT NULL DEFAULT 0"
        )
    if "needs_availability_sync" not in root_cols:
        conn.execute(
            "ALTER TABLE roots ADD COLUMN needs_availability_sync INTEGER NOT NULL DEFAULT 0"
        )
    if user_version < 3:
        conn.execute("PRAGMA user_version = 3")
    if user_version < 4:
        conn.execute("PRAGMA user_version = 4")
    if user_version < 5:
        conn.execute(
            "UPDATE waveform_thumbs SET spectral_blob = NULL WHERE spectral_blob IS NOT NULL"
        )
        conn.execute("PRAGMA user_version = 5")
    if user_version < 6:
        conn.executescript(
            """
            DROP TRIGGER IF EXISTS files_au;
            CREATE TRIGGER IF NOT EXISTS files_au AFTER UPDATE OF filename, rel_path, package, description, embedded_text ON files BEGIN
                INSERT INTO files_fts(files_fts, rowid, filename, rel_path, package, description, embedded_text)
                VALUES ('delete', old.id, old.filename, old.rel_path, old.package, old.description, old.embedded_text);
                INSERT INTO files_fts(rowid, filename, rel_path, package, description, embedded_text)
                VALUES (new.id, new.filename, new.rel_path, new.package, new.description, new.embedded_text);
            END;
            DROP INDEX IF EXISTS idx_files_root_relpath;
            """
        )
        conn.execute("PRAGMA user_version = 6")
        user_version = 6
    else:
        trig_row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = 'files_au'"
        ).fetchone()
        if trig_row is not None and "update of" not in str(trig_row["sql"] or "").lower():
            conn.executescript(
                """
                DROP TRIGGER IF EXISTS files_au;
                CREATE TRIGGER IF NOT EXISTS files_au AFTER UPDATE OF filename, rel_path, package, description, embedded_text ON files BEGIN
                    INSERT INTO files_fts(files_fts, rowid, filename, rel_path, package, description, embedded_text)
                    VALUES ('delete', old.id, old.filename, old.rel_path, old.package, old.description, old.embedded_text);
                    INSERT INTO files_fts(rowid, filename, rel_path, package, description, embedded_text)
                    VALUES (new.id, new.filename, new.rel_path, new.package, new.description, new.embedded_text);
                END;
                """
            )

    file_cols = {
        str(r["name"]) for r in conn.execute("PRAGMA table_info(files)").fetchall()
    }
    if "filename_nat" not in file_cols:
        conn.execute("ALTER TABLE files ADD COLUMN filename_nat TEXT NOT NULL DEFAULT ''")
    if "rel_path_nat" not in file_cols:
        conn.execute("ALTER TABLE files ADD COLUMN rel_path_nat TEXT NOT NULL DEFAULT ''")
    has_probe_col = "probe_version" in file_cols
    mig_row = conn.execute(
        "SELECT value FROM schema_migrations WHERE key = ?",
        (VIDEO_CACHE_MIGRATION_KEY,),
    ).fetchone()
    video_cache_migrated = mig_row is not None and str(mig_row[0]) == "1"
    if not has_probe_col or not video_cache_migrated:
        _migrate_video_cache_atomic(conn, has_probe_col=has_probe_col)

    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS files_nat_ai AFTER INSERT ON files
        WHEN new.filename_nat = '' AND new.filename != '' BEGIN
            UPDATE files
            SET filename_nat = nat_key(new.filename),
                rel_path_nat = nat_path_key(new.rel_path)
            WHERE id = new.id;
        END
        """
    )

    if user_version < NAT_SORT_SCHEMA_VERSION:
        est_row = conn.execute(
            "SELECT COALESCE(SUM(file_count), 0) FROM roots"
        ).fetchone()
        est_count = int(est_row[0]) if est_row is not None else 0
        if est_count == 0:
            probe = conn.execute(
                f"SELECT COUNT(*) FROM (SELECT 1 FROM files LIMIT {SYNC_NAT_BACKFILL_MAX_ROWS + 1})"
            ).fetchone()
            est_count = int(probe[0]) if probe is not None else 0
        if est_count <= SYNC_NAT_BACKFILL_MAX_ROWS:
            backfill_natural_sort_columns(conn)
    else:
        conn.executescript(
            """
            CREATE INDEX IF NOT EXISTS idx_files_filename_nat ON files(filename_nat);
            CREATE INDEX IF NOT EXISTS idx_files_relpath_nat ON files(rel_path_nat);
            """
        )
        missing = conn.execute(
            "SELECT 1 FROM files WHERE (filename_nat = '' AND filename != '') "
            "OR (rel_path_nat = '' AND rel_path != '') LIMIT 1"
        ).fetchone()
        if missing is not None:
            backfill_natural_sort_columns(conn)
        elif user_version < SCHEMA_USER_VERSION:
            conn.execute(f"PRAGMA user_version = {SCHEMA_USER_VERSION}")

    conn.commit()


def is_natural_sort_indexed(conn: sqlite3.Connection) -> bool:
    """Return True when v7 natural sort columns are fully populated and indexed."""
    ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if ver < NAT_SORT_SCHEMA_VERSION:
        return False
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'index' "
        "AND name IN ('idx_files_filename_nat', 'idx_files_relpath_nat')"
    ).fetchall()
    return len(rows) == 2


def backfill_natural_sort_columns(
    conn: sqlite3.Connection,
    *,
    cancel_event: threading.Event | None = None,
    batch_size: int = 25_000,
) -> bool:
    """Populate ``filename_nat`` / ``rel_path_nat`` in short WAL batches and build v7 indexes.

    Returns ``True`` when the database reaches ``SCHEMA_USER_VERSION`` (v7) with covering
    natural-sort indexes ready, or ``False`` if interrupted via ``cancel_event``.
    """
    last_id = 0
    while True:
        if cancel_event is not None and cancel_event.is_set():
            return False
        batch = conn.execute(
            "SELECT id, filename, rel_path FROM files "
            "WHERE id > ? AND ((filename_nat = '' AND filename != '') "
            "OR (rel_path_nat = '' AND rel_path != '')) "
            "ORDER BY id ASC LIMIT ?",
            (last_id, int(batch_size)),
        ).fetchall()
        if not batch:
            break
        updates: list[tuple[str, str, int]] = []
        for row in batch:
            fid = int(row["id"])
            fn = str(row["filename"] or "")
            rp = str(row["rel_path"] or "")
            fk = natural_sort_key(fn)
            rk = natural_path_sort_key_with_leaf(rp, fk)
            updates.append((fk, rk, fid))
        if cancel_event is not None and cancel_event.is_set():
            return False
        with conn:
            conn.executemany(
                "UPDATE files SET filename_nat = ?, rel_path_nat = ? WHERE id = ?",
                updates,
            )
        last_id = int(batch[-1]["id"])

    if cancel_event is not None and cancel_event.is_set():
        return False

    conn.execute("CREATE INDEX IF NOT EXISTS idx_files_filename_nat ON files(filename_nat)")
    if cancel_event is not None and cancel_event.is_set():
        return False
    conn.execute("CREATE INDEX IF NOT EXISTS idx_files_relpath_nat ON files(rel_path_nat)")
    conn.execute("DROP INDEX IF EXISTS idx_files_filename")
    conn.execute("DROP INDEX IF EXISTS idx_files_relpath_nocase")
    conn.execute(f"PRAGMA user_version = {SCHEMA_USER_VERSION}")
    conn.commit()
    return True


def _has_sqlite_stat1(conn: sqlite3.Connection) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'sqlite_stat1'"
        ).fetchone()
        is not None
    )


def has_files_stat1(conn: sqlite3.Connection) -> bool:
    """Return True when ``sqlite_stat1`` exists and already holds statistics for ``files``."""
    if not _has_sqlite_stat1(conn):
        return False
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_stat1 WHERE tbl = 'files' LIMIT 1"
        ).fetchone()
        is not None
    )


def _probe_table_rows_at_least(
    conn: sqlite3.Connection, table_name: str, threshold: int
) -> bool:
    """Fast O(threshold) check whether ``table_name`` has at least ``threshold`` rows."""
    if threshold <= 0:
        return True
    row = conn.execute(
        f"SELECT COUNT(*) FROM (SELECT 1 FROM {table_name} LIMIT {int(threshold)})"
    ).fetchone()
    return row is not None and int(row[0]) >= int(threshold)


def _parse_stat1_ints(stat_text: object) -> list[int]:
    parts: list[int] = []
    for tok in str(stat_text or "").split():
        try:
            parts.append(int(tok))
        except ValueError:
            break
    return parts


def refresh_fts_stats(conn: sqlite3.Connection) -> bool:
    """Refresh FTS5 shadow-table statistics without ``analysis_limit`` truncation.

    Skips tiny/empty FTS tables (< 10 rows) so ``sqlite_stat1`` is never poisoned
    with ``files_fts_data = 2`` (which forces SQLite to degrade FTS5 internal range
    deletes from ``INTEGER PRIMARY KEY`` search to full-table ``SCAN``).
    """
    if not _probe_table_rows_at_least(conn, "files_fts_data", 10):
        return False
    try:
        conn.execute("PRAGMA analysis_limit = 0")
    except sqlite3.Error:
        pass
    conn.execute("ANALYZE files_fts_data")
    conn.execute("ANALYZE files_fts_docsize")
    conn.commit()
    return True


def fts_stat1_row_estimate(conn: sqlite3.Connection) -> int:
    """Return the leading row-count estimate for ``files_fts_data`` (0 if absent)."""
    if not _has_sqlite_stat1(conn):
        return 0
    row = conn.execute(
        "SELECT stat FROM sqlite_stat1 WHERE tbl = 'files_fts_data' "
        "ORDER BY idx IS NOT NULL LIMIT 1"
    ).fetchone()
    if row is None:
        return 0
    nums = _parse_stat1_ints(row[0])
    return int(nums[0]) if nums else 0


def repair_fts_stat1_if_poisoned(conn: sqlite3.Connection) -> bool:
    """Detect and repair a poisoned small ``files_fts_data`` entry in ``sqlite_stat1``.

    Returns ``True`` if a poisoned entry was refreshed or cleared.
    """
    if not _has_sqlite_stat1(conn):
        return False
    row = conn.execute(
        "SELECT stat FROM sqlite_stat1 WHERE tbl = 'files_fts_data' "
        "ORDER BY idx IS NOT NULL LIMIT 1"
    ).fetchone()
    if row is None:
        return False
    nums = _parse_stat1_ints(row[0])
    if not nums or nums[0] >= FTS_STAT1_POISON_THRESHOLD:
        return False
    cur_est = max(0, int(nums[0]))
    if not _probe_table_rows_at_least(conn, "files_fts_data", 10):
        # Update + ANALYZE sqlite_master reloads the current connection's cached
        # row estimate immediately before deleting the poisoned stat1 entry.
        conn.execute(
            "UPDATE sqlite_stat1 SET stat = '10000' WHERE tbl = 'files_fts_data'"
        )
        conn.execute("ANALYZE sqlite_master")
        conn.execute("DELETE FROM sqlite_stat1 WHERE tbl = 'files_fts_data'")
        conn.commit()
        return True
    if cur_est < 10 or _probe_table_rows_at_least(conn, "files_fts_data", cur_est * 2):
        return refresh_fts_stats(conn)
    return False


def is_sqlite_stat1_truncated(conn: sqlite3.Connection) -> bool:
    """Return True if ``sqlite_stat1`` shows low-cardinality truncation (e.g. 1001 or 2001 cap)."""
    if not _has_sqlite_stat1(conn):
        return False
    root_row = conn.execute(
        "SELECT COUNT(*), "
        "COALESCE(SUM(CASE WHEN file_count > 0 THEN 1 ELSE 0 END), 0), "
        "COALESCE(SUM(file_count), 0) "
        "FROM roots"
    ).fetchone()
    all_roots = max(1, int(root_row[0] or 0) if root_row is not None else 1)
    pop_roots = int(root_row[1] or 0) if root_row is not None else 0
    sum_files = int(root_row[2] or 0) if root_row is not None else 0

    rf_row = conn.execute(
        "SELECT stat FROM sqlite_stat1 WHERE tbl = 'files' AND idx = 'idx_files_root_folder'"
    ).fetchone()
    if rf_row is not None:
        nums = _parse_stat1_ints(rf_row[0])
        if len(nums) >= 2:
            total_est, per_root_est = nums[0], nums[1]
            eff_total = max(total_est, sum_files)
            if (
                pop_roots > 0
                and sum_files > 0
                and abs(sum_files - total_est) <= max(100, int(total_est * 0.2))
            ):
                eff_roots = max(1, pop_roots)
            else:
                eff_roots = all_roots
            expected_avg = eff_total / eff_roots
            # Untruncated ANALYZE guarantees per_root_est >= total_est / K >= total_est / roots.
            # Any >15% shortfall (e.g. '3000 2001', '75000 2001', or legacy '1140000 1001')
            # indicates truncation or staleness.
            if eff_total >= MIN_FILES_FOR_ANALYZE and per_root_est < expected_avg * 0.85:
                return True

    ch_row = conn.execute(
        "SELECT stat FROM sqlite_stat1 WHERE tbl = 'files' AND idx = 'idx_files_channels'"
    ).fetchone()
    if ch_row is not None:
        nums = _parse_stat1_ints(ch_row[0])
        if len(nums) >= 2:
            total_est, per_ch_est = nums[0], nums[1]
            if total_est >= 45_000 and per_ch_est <= 2_500 and (total_est / 16.0) >= 2_800:
                return True

    return False
