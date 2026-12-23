"""Scalable incremental float16 vector store for the standalone desktop browser."""

from __future__ import annotations

import errno
import json
import os
import sqlite3
import stat
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from audiosearch.inference.clap2_encoder import DEFAULT_CLAP2_MODEL, SMALL_CLAP2_MODEL
from audiosearch.inference.qwen3_encoder import DEFAULT_QWEN3_MODEL, DEFAULT_QWEN3_MRL_DIM
from audiosearch.library.schema import _sqlite_readonly_uri

_CHUNK_ROWS = 65_536
_LOCK_TIMEOUT_SEC = 60.0
_CUDA_TORCH_CACHE: tuple[bool, Any | None] | None = None
CURRENT_VIDEO_AUDIO_DECODE_VERSION = 2


@dataclass
class _PathLockState:
    rlock: threading.RLock
    depth: int = 0
    fh: Any = None


_PROCESS_FILE_LOCKS_GUARD = threading.Lock()
_PROCESS_FILE_LOCKS: dict[str, _PathLockState] = {}


def _process_lock_state(lock_path: Path) -> _PathLockState:
    try:
        key = os.path.normcase(str(lock_path.resolve()))
    except OSError:
        key = os.path.normcase(str(lock_path))
    with _PROCESS_FILE_LOCKS_GUARD:
        state = _PROCESS_FILE_LOCKS.get(key)
        if state is None:
            state = _PathLockState(rlock=threading.RLock())
            _PROCESS_FILE_LOCKS[key] = state
        return state


def _is_lock_busy_error(exc: OSError) -> bool:
    if isinstance(exc, BlockingIOError):
        return True
    err_no = getattr(exc, "errno", None)
    if err_no in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
        return True
    win_err = getattr(exc, "winerror", None)
    return win_err in (32, 33)


@contextmanager
def _interprocess_file_lock(
    lock_path: Path, *, timeout_sec: float = _LOCK_TIMEOUT_SEC
) -> Iterator[None]:
    """Reentrant cross-thread + cross-process lock on byte 0 of ``lock_path``."""
    state = _process_lock_state(lock_path)
    state.rlock.acquire()
    try:
        if state.depth == 0:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            fh = lock_path.open("a+b")
            try:
                fh.seek(0, os.SEEK_END)
                if fh.tell() == 0:
                    fh.write(b"\x00")
                    fh.flush()
                deadline = time.monotonic() + max(0.05, float(timeout_sec))
                delay = 0.005
                while True:
                    try:
                        if os.name == "nt":
                            import msvcrt

                            fh.seek(0)
                            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                        else:
                            import fcntl

                            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except OSError as exc:
                        if not _is_lock_busy_error(exc):
                            raise
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Timed out after {timeout_sec:.1f}s acquiring lock {lock_path}"
                            ) from exc
                        time.sleep(delay)
                        delay = min(0.1, delay * 1.5)
            except BaseException:
                try:
                    fh.close()
                except OSError:
                    pass
                raise
            state.fh = fh
        state.depth += 1
        try:
            yield
        finally:
            state.depth -= 1
            if state.depth == 0 and state.fh is not None:
                fh = state.fh
                state.fh = None
                try:
                    if os.name == "nt":
                        import msvcrt

                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    fh.close()
                except OSError:
                    pass
    finally:
        state.rlock.release()


@contextmanager
def _immediate_tx(conn: sqlite3.Connection) -> Iterator[None]:
    """Run an explicit SQLite ``BEGIN IMMEDIATE`` transaction."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        try:
            conn.rollback()
        except sqlite3.Error:
            pass
        raise
    else:
        conn.commit()


def _try_cuda_torch() -> Any | None:
    """Return the imported torch module when CUDA is actually usable, else None."""
    global _CUDA_TORCH_CACHE
    if _CUDA_TORCH_CACHE is None:
        try:
            from audiosearch.inference.runtime import probe_cuda, require_torch

            ok, _reason = probe_cuda()
            mod = require_torch() if ok else None
        except Exception:
            mod = None
        _CUDA_TORCH_CACHE = (True, mod)
    return _CUDA_TORCH_CACHE[1]


@dataclass(frozen=True, slots=True)
class AiModelProfile:
    name: str
    text_model_id: str
    text_dim: int
    audio_model_id: str
    audio_dim: int
    label: str


MODEL_PROFILES: dict[str, AiModelProfile] = {
    "large": AiModelProfile(
        name="large",
        text_model_id=DEFAULT_QWEN3_MODEL,
        text_dim=DEFAULT_QWEN3_MRL_DIM,
        audio_model_id=DEFAULT_CLAP2_MODEL,
        audio_dim=960,
        label="Qwen3-0.6B + CLAP2-Large (BF16)",
    ),
    "small": AiModelProfile(
        name="small",
        text_model_id=DEFAULT_QWEN3_MODEL,
        text_dim=DEFAULT_QWEN3_MRL_DIM,
        audio_model_id=SMALL_CLAP2_MODEL,
        audio_dim=512,
        label="Qwen3-0.6B + CLAP2-Small (BF16)",
    ),
}


def resolve_profile(name: str | None) -> AiModelProfile:
    key = (name or "large").strip().lower()
    return MODEL_PROFILES.get(key, MODEL_PROFILES["large"])


def vector_dir_for_db(db_path: str | Path, profile: str = "large") -> Path:
    prof = resolve_profile(profile)
    return Path(db_path).parent / "vectors" / prof.name


@dataclass(frozen=True, slots=True)
class IndexCoverage:
    profile: str
    total_files: int
    text_files: int
    audio_files: int
    audio_windows: int

    @property
    def overall_percent(self) -> float:
        if self.total_files <= 0:
            return 0.0
        capped_text = min(max(0, self.text_files), self.total_files)
        capped_audio = min(max(0, self.audio_files), self.total_files)
        avg = (capped_text + capped_audio) / (2.0 * self.total_files)
        return min(100.0, max(0.0, avg * 100.0))


@dataclass(frozen=True, slots=True)
class AudioWindowMatch:
    file_id: int
    score: float
    start_sec: float
    end_sec: float


_INDEX_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS index_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS text_rows (
    row_idx INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    input_hash TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS audio_rows (
    row_idx INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    decode_version INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_text_rows_file_active ON text_rows(file_id, active);
CREATE INDEX IF NOT EXISTS idx_text_rows_active_row ON text_rows(active, row_idx);
CREATE INDEX IF NOT EXISTS idx_text_rows_active_file ON text_rows(active, file_id);
CREATE INDEX IF NOT EXISTS idx_audio_rows_file_active ON audio_rows(file_id, active);
CREATE INDEX IF NOT EXISTS idx_audio_rows_active_row ON audio_rows(active, row_idx);
CREATE INDEX IF NOT EXISTS idx_audio_rows_active_file ON audio_rows(active, file_id);
"""


def _l2_normalize_f32(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector contains non-finite values (NaN or Inf)")
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if not np.isfinite(norm):
            raise ValueError("Vector norm is non-finite")
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)):
        raise ValueError("Vector norm is non-finite")
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32)


def _allowed_mask(allowed_file_ids: set[int] | None, file_ids: np.ndarray) -> np.ndarray | None:
    if allowed_file_ids is None:
        return None
    if not allowed_file_ids:
        return np.zeros(file_ids.shape, dtype=bool)
    max_fid = int(file_ids.max()) if len(file_ids) > 0 else 0
    filtered = [fid for fid in allowed_file_ids if 0 <= fid <= max_fid]
    if not filtered:
        return np.zeros(file_ids.shape, dtype=bool)
    lut = np.zeros(max_fid + 1, dtype=bool)
    lut[np.asarray(filtered, dtype=np.int64)] = True
    return lut[file_ids]


class LibraryVectorIndex:
    """Thread-safe incremental float16 binary + SQLite vector store."""

    def __init__(
        self,
        directory: str | Path,
        *,
        profile: str = "large",
        read_only: bool = False,
        busy_timeout_ms: int | None = None,
    ) -> None:
        self.profile = resolve_profile(profile)
        self.directory = Path(directory)
        self._read_only = bool(read_only)
        self._busy_timeout_ms = (
            5000 if busy_timeout_ms is None else max(0, int(busy_timeout_ms))
        )
        self._sqlite_timeout_sec = max(0.05, self._busy_timeout_ms / 1000.0)
        self._file_lock_timeout_sec = (
            _LOCK_TIMEOUT_SEC
            if busy_timeout_ms is None
            else max(0.05, self._busy_timeout_ms / 1000.0)
        )
        if not self._read_only and not self.directory.exists():
            self.directory.mkdir(parents=True, exist_ok=True)
        self.db_path = self.directory / "index.sqlite3"
        self.lock_path = self.directory / "index.lock"
        self.text_vec_path = self.directory / "text.f16"
        self.audio_vec_path = self.directory / "audio.f16"
        if not self._read_only and self._is_db_readonly():
            self._read_only = True

        self._lock = threading.RLock()
        self._cov_lock = threading.Lock()
        self._conns_lock = threading.Lock()
        self._local = threading.local()
        self._conns: list[tuple[int, sqlite3.Connection]] = []
        self._active_conn_ids: set[int] = set()
        self._conn_uids: dict[int, int] = {}
        self._immutable_conn_snaps: dict[int, tuple[Any, ...]] = {}
        self._is_immutable = False
        self._next_conn_uid = 0

        self._text_cache_sig: tuple[int, int, int] | None = None
        self._text_meta_rev: tuple[int, int, int] | None = None
        self._text_file_ids = np.zeros(0, dtype=np.int64)
        self._text_active = np.zeros(0, dtype=bool)
        self.text_meta_cache_path = self.directory / "text_meta.npz"

        self._audio_cache_sig: tuple[int, int, int] | None = None
        self._audio_meta_rev: tuple[int, int, int] | None = None
        self._audio_file_ids = np.zeros(0, dtype=np.int64)
        self._audio_active = np.zeros(0, dtype=bool)
        self._audio_starts = np.zeros(0, dtype=np.float32)
        self._audio_ends = np.zeros(0, dtype=np.float32)
        self.audio_meta_cache_path = self.directory / "audio_meta.npz"

        self._coverage_cache: tuple[tuple[int, int, int], int, int, int] | None = None

        try:
            self._init_storage()
        except BaseException:
            self.close()
            raise

    @property
    def read_only(self) -> bool:
        return self._read_only

    def _is_db_readonly(self) -> bool:
        if self._read_only:
            return True
        if not self.db_path.is_file():
            return False
        try:
            with self.db_path.open("r+b"):
                pass
            return False
        except PermissionError:
            return True
        except OSError:
            return False

    @staticmethod
    def _is_readonly_error(exc: BaseException) -> bool:
        if isinstance(exc, PermissionError):
            return True
        return isinstance(exc, sqlite3.OperationalError) and "readonly" in str(exc).lower()

    def _require_writable(self) -> None:
        if self._read_only:
            raise PermissionError(f"Vector index {self.directory} is opened read-only")

    def _write_file_lock(self, timeout_sec: float | None = None):
        eff_timeout = (
            self._file_lock_timeout_sec if timeout_sec is None else float(timeout_sec)
        )
        return _interprocess_file_lock(self.lock_path, timeout_sec=eff_timeout)

    @staticmethod
    def _is_sqlite_lock_or_busy(exc: sqlite3.OperationalError) -> bool:
        code = getattr(exc, "sqlite_errorcode", None)
        if code is not None and (code & 0xFF) in (
            getattr(sqlite3, "SQLITE_BUSY", 5),
            getattr(sqlite3, "SQLITE_LOCKED", 6),
        ):
            return True
        msg = str(exc).lower()
        return "locked" in msg or "busy" in msg

    @staticmethod
    def _is_static_readonly_open_error(exc: sqlite3.OperationalError) -> bool:
        if LibraryVectorIndex._is_sqlite_lock_or_busy(exc):
            return False
        code = getattr(exc, "sqlite_errorcode", None)
        if code is not None:
            if code in (
                getattr(sqlite3, "SQLITE_READONLY_RECOVERY", 264),
                getattr(sqlite3, "SQLITE_READONLY_ROLLBACK", 776),
            ):
                return False
            if code in (
                getattr(sqlite3, "SQLITE_IOERR_SHMOPEN", 4618),
                getattr(sqlite3, "SQLITE_IOERR_SHMMAP", 5386),
            ):
                return True
            if (code & 0xFF) in (
                getattr(sqlite3, "SQLITE_PERM", 3),
                getattr(sqlite3, "SQLITE_READONLY", 8),
                getattr(sqlite3, "SQLITE_CANTOPEN", 14),
            ):
                return True
        msg = str(exc).lower()
        return any(
            token in msg
            for token in (
                "readonly",
                "read-only",
                "unable to open",
                "permission denied",
                "access is denied",
            )
        )

    def _has_pending_journal_sidecar(self) -> bool:
        for suffix in ("-wal", "-journal"):
            sidecar = Path(f"{self.db_path}{suffix}")
            try:
                if sidecar.stat().st_size > 0:
                    return True
            except FileNotFoundError:
                continue
            except OSError:
                return True
        return False

    @staticmethod
    def _stat_path_sig(path: Path) -> tuple[bool, int, int] | None:
        try:
            st = path.stat()
            return (stat.S_ISDIR(st.st_mode), int(st.st_size), int(st.st_mtime_ns))
        except FileNotFoundError:
            return None
        except OSError:
            return (False, -1, -1)

    def _immutable_disk_snapshot(
        self,
    ) -> tuple[
        tuple[bool, int, int] | None,
        tuple[bool, int, int] | None,
        tuple[bool, int, int] | None,
        tuple[bool, int, int] | None,
    ]:
        return (
            self._stat_path_sig(self.db_path),
            self._stat_path_sig(Path(f"{self.db_path}-wal")),
            self._stat_path_sig(Path(f"{self.db_path}-journal")),
            self._stat_path_sig(Path(f"{self.db_path}-shm")),
        )

    def _connect_readonly_uri(self, conn_uri: str) -> sqlite3.Connection:
        conn = sqlite3.connect(
            conn_uri,
            uri=True,
            timeout=self._sqlite_timeout_sec,
            check_same_thread=False,
        )
        try:
            conn.row_factory = sqlite3.Row
            conn.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms}")
            conn.execute("PRAGMA cache_size = -65536")
            conn.execute("PRAGMA temp_store = MEMORY")
            try:
                conn.execute("PRAGMA mmap_size = 268435456")
            except sqlite3.Error:
                pass
            conn.execute("PRAGMA user_version").fetchone()
            return conn
        except BaseException:
            conn.close()
            raise

    def _open_readonly_conn(self) -> tuple[sqlite3.Connection, tuple[Any, ...] | None]:
        uri = _sqlite_readonly_uri(self.db_path)
        try:
            return self._connect_readonly_uri(uri), None
        except sqlite3.OperationalError as exc:
            if (
                not self.db_path.is_file()
                or not self._is_static_readonly_open_error(exc)
                or self._has_pending_journal_sidecar()
            ):
                raise
        snap = self._immutable_disk_snapshot()
        return self._connect_readonly_uri(f"{uri}&immutable=1"), snap

    def _register_thread_conn(
        self,
        conn: sqlite3.Connection,
        *,
        immutable_snap: tuple[Any, ...] | None = None,
    ) -> None:
        self._local.conn = conn
        tid = threading.get_ident()
        with self._conns_lock:
            self._next_conn_uid += 1
            self._conns.append((tid, conn))
            self._active_conn_ids.add(id(conn))
            self._conn_uids[id(conn)] = self._next_conn_uid
            if immutable_snap is not None:
                self._immutable_conn_snaps[id(conn)] = immutable_snap
            self._is_immutable = bool(self._immutable_conn_snaps)

    def _unregister_and_close_conn(self, conn: sqlite3.Connection) -> None:
        cur_tid = threading.get_ident()
        with self._conns_lock:
            self._conns = [
                (tid, c) for tid, c in self._conns if not (tid == cur_tid and c is conn)
            ]
            self._active_conn_ids.discard(id(conn))
            self._conn_uids.pop(id(conn), None)
            self._immutable_conn_snaps.pop(id(conn), None)
            self._is_immutable = bool(self._immutable_conn_snaps)
        if getattr(self._local, "conn", None) is conn:
            self._local.conn = None
        try:
            conn.close()
        except sqlite3.Error:
            pass

    def _refresh_immutable_conn(
        self, conn: sqlite3.Connection, saved_snap: tuple[Any, ...]
    ) -> sqlite3.Connection:
        cur_snap = self._immutable_disk_snapshot()
        disk_changed = cur_snap != saved_snap
        has_pending = self._has_pending_journal_sidecar()
        uri = _sqlite_readonly_uri(self.db_path)
        try:
            new_conn = self._connect_readonly_uri(uri)
        except sqlite3.OperationalError as exc:
            if not disk_changed and not has_pending and self._is_static_readonly_open_error(exc):
                return conn
            self._unregister_and_close_conn(conn)
            self._invalidate_mem_caches(text=True, audio=True)
            if (
                not self.db_path.is_file()
                or not self._is_static_readonly_open_error(exc)
                or self._has_pending_journal_sidecar()
            ):
                raise
            fresh_snap = self._immutable_disk_snapshot()
            new_conn = self._connect_readonly_uri(f"{uri}&immutable=1")
            self._register_thread_conn(new_conn, immutable_snap=fresh_snap)
            return new_conn
        self._unregister_and_close_conn(conn)
        self._invalidate_mem_caches(text=True, audio=True)
        self._register_thread_conn(new_conn, immutable_snap=None)
        return new_conn

    def _conn(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            saved_snap: tuple[Any, ...] | None = None
            is_active = False
            with self._conns_lock:
                is_active = id(conn) in self._active_conn_ids
                if is_active:
                    saved_snap = self._immutable_conn_snaps.get(id(conn))
            if is_active:
                if saved_snap is None:
                    return conn
                return self._refresh_immutable_conn(conn, saved_snap)
            self._local.conn = None
            conn = None
        immutable_snap: tuple[Any, ...] | None = None
        if self._read_only:
            conn, immutable_snap = self._open_readonly_conn()
        else:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=self._sqlite_timeout_sec,
                check_same_thread=False,
            )
            try:
                conn.row_factory = sqlite3.Row
                conn.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms}")
                conn.execute("PRAGMA cache_size = -65536")
                conn.execute("PRAGMA temp_store = MEMORY")
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = NORMAL")
                try:
                    conn.execute("PRAGMA mmap_size = 268435456")
                    conn.execute("PRAGMA journal_size_limit = 67108864")
                except sqlite3.Error:
                    pass
            except BaseException:
                conn.close()
                raise
        self._register_thread_conn(conn, immutable_snap=immutable_snap)
        return conn

    def _validate_existing_meta(self, conn: sqlite3.Connection) -> dict[str, str]:
        existing = {
            str(r["key"]): str(r["value"])
            for r in conn.execute("SELECT key, value FROM index_meta").fetchall()
        }
        expected = {
            "profile": self.profile.name,
            "text_dim": str(self.profile.text_dim),
            "audio_dim": str(self.profile.audio_dim),
            "text_model_id": self.profile.text_model_id,
            "audio_model_id": self.profile.audio_model_id,
        }
        for key in ("profile", "text_dim", "audio_dim", "text_model_id", "audio_model_id"):
            if key in existing and existing[key] != expected[key]:
                raise ValueError(
                    f"Incompatible vector index in {self.directory}: "
                    f"index_meta[{key!r}]={existing[key]!r}, expected {expected[key]!r}"
                )
        return expected

    def _init_storage(self) -> None:
        if self._read_only:
            self._validate_existing_meta(self._conn())
            return
        try:
            with self._write_file_lock():
                conn = self._conn()
                conn.executescript(_INDEX_SCHEMA_SQL)
                audio_cols = {
                    str(r["name"])
                    for r in conn.execute("PRAGMA table_info(audio_rows)").fetchall()
                }
                expected = self._validate_existing_meta(conn)
                with _immediate_tx(conn):
                    if "decode_version" not in audio_cols:
                        conn.execute(
                            "ALTER TABLE audio_rows "
                            "ADD COLUMN decode_version INTEGER NOT NULL DEFAULT 0"
                        )
                    for key, val in expected.items():
                        conn.execute(
                            "INSERT OR IGNORE INTO index_meta(key, value) VALUES (?, ?)",
                            (key, val),
                        )
                    conn.execute(
                        "INSERT OR IGNORE INTO index_meta(key, value) VALUES ('mutation_rev', '0')"
                    )
                    conn.execute(
                        "INSERT INTO index_meta(key, value) "
                        "VALUES ('video_audio_decode_version', ?) "
                        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                        (str(CURRENT_VIDEO_AUDIO_DECODE_VERSION),),
                    )
                if not self.text_vec_path.exists():
                    self.text_vec_path.touch()
                if not self.audio_vec_path.exists():
                    self.audio_vec_path.touch()
        except (PermissionError, sqlite3.OperationalError) as exc:
            if not (self.db_path.is_file() and self._is_readonly_error(exc)):
                raise
            self._read_only = True
            self.close()
            self._validate_existing_meta(self._conn())

    def interrupt_all(self) -> None:
        """Interrupt any in-flight SQLite operations across tracked connections."""
        with self._conns_lock:
            conns = [conn for _, conn in self._conns]
        for conn in conns:
            try:
                conn.interrupt()
            except sqlite3.Error:
                pass

    def close_current_thread(self) -> None:
        """Close and untrack the calling thread's SQLite connection, if open."""
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            return
        self._unregister_and_close_conn(conn)

    def close(self, *, skip_thread_ids: set[int] | None = None) -> None:
        skip = skip_thread_ids or set()
        cur_tid = threading.get_ident()
        to_close: list[sqlite3.Connection] = []
        kept: list[tuple[int, sqlite3.Connection]] = []
        with self._conns_lock:
            for tid, conn in self._conns:
                if tid in skip:
                    kept.append((tid, conn))
                else:
                    to_close.append(conn)
                    self._active_conn_ids.discard(id(conn))
                    self._conn_uids.pop(id(conn), None)
                    self._immutable_conn_snaps.pop(id(conn), None)
            self._conns = kept
            self._is_immutable = bool(self._immutable_conn_snaps)
        if cur_tid not in skip:
            self._local.conn = None
        for conn in to_close:
            try:
                conn.interrupt()
            except sqlite3.Error:
                pass
        for conn in to_close:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    @staticmethod
    def _read_mutation_rev(conn: sqlite3.Connection) -> int:
        row = conn.execute(
            "SELECT value FROM index_meta WHERE key = 'mutation_rev'"
        ).fetchone()
        if row is None:
            return 0
        try:
            return int(row[0])
        except (TypeError, ValueError):
            return 0

    def _read_cache_token(self, conn: sqlite3.Connection) -> tuple[int, int, int]:
        """Combine ``mutation_rev``, connection identity, and ``PRAGMA data_version``.

        ``mutation_rev`` guarantees WAL cross-thread coherency for current writers,
        while ``(conn_uid, data_version)`` catches external legacy writers that do
        not update ``index_meta.mutation_rev``.
        """
        rev = self._read_mutation_rev(conn)
        dv_row = conn.execute("PRAGMA data_version").fetchone()
        data_version = int(dv_row[0]) if dv_row is not None else 0
        with self._conns_lock:
            conn_uid = self._conn_uids.get(id(conn), 0)
        return (rev, conn_uid, data_version)

    @staticmethod
    def _bump_mutation_rev(conn: sqlite3.Connection) -> None:
        conn.execute(
            "INSERT INTO index_meta(key, value) VALUES ('mutation_rev', '1') "
            "ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)"
        )

    def _invalidate_mem_caches(self, *, text: bool = False, audio: bool = False) -> None:
        if text or audio:
            with self._lock:
                if text:
                    self._text_cache_sig = None
                    self._text_meta_rev = None
                if audio:
                    self._audio_cache_sig = None
                    self._audio_meta_rev = None
        with self._cov_lock:
            self._coverage_cache = None

    # -- status & incremental maps ----------------------------------------
    @staticmethod
    def _clear_persisted_coverage(conn: sqlite3.Connection) -> None:
        conn.execute("DELETE FROM index_meta WHERE key = 'coverage_cache'")

    @staticmethod
    def _max_row_sig(conn: sqlite3.Connection) -> tuple[int, int]:
        t_row = conn.execute("SELECT COALESCE(MAX(row_idx), -1) FROM text_rows").fetchone()
        a_row = conn.execute("SELECT COALESCE(MAX(row_idx), -1) FROM audio_rows").fetchone()
        return (
            -1 if t_row is None else int(t_row[0]),
            -1 if a_row is None else int(a_row[0]),
        )

    def _read_persisted_coverage(
        self, conn: sqlite3.Connection, *, expected_rev: int
    ) -> tuple[int, int, int] | None:
        row = conn.execute(
            "SELECT value FROM index_meta WHERE key = 'coverage_cache'"
        ).fetchone()
        if row is None:
            return None
        try:
            payload = json.loads(str(row[0]))
            if not isinstance(payload, dict):
                return None
            if int(payload.get("mutation_rev", -1)) != int(expected_rev):
                return None
            t_max, a_max = self._max_row_sig(conn)
            if (
                int(payload.get("text_max_row", -2)) != t_max
                or int(payload.get("audio_max_row", -2)) != a_max
            ):
                return None
            return (
                int(payload["text_files"]),
                int(payload["audio_files"]),
                int(payload["audio_windows"]),
            )
        except (ValueError, TypeError, KeyError, json.JSONDecodeError):
            return None

    def _write_persisted_coverage(
        self,
        conn: sqlite3.Connection,
        *,
        text_files: int,
        audio_files: int,
        audio_windows: int,
        row_sig: tuple[int, int],
        expected_token: tuple[int, int, int],
    ) -> bool:
        mutation_rev = expected_token[0]
        payload = json.dumps(
            {
                "text_files": int(text_files),
                "audio_files": int(audio_files),
                "audio_windows": int(audio_windows),
                "text_max_row": int(row_sig[0]),
                "audio_max_row": int(row_sig[1]),
                "mutation_rev": int(mutation_rev),
            },
            separators=(",", ":"),
        )
        try:
            with _immediate_tx(conn):
                cur_token = self._read_cache_token(conn)
                if cur_token != expected_token:
                    return False
                conn.execute(
                    "INSERT INTO index_meta(key, value) VALUES ('coverage_cache', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (payload,),
                )
            return True
        except sqlite3.Error:
            return False

    def coverage(self, total_files: int) -> IndexCoverage:
        conn = self._conn()
        token_before = self._read_cache_token(conn)
        with self._cov_lock:
            cached = self._coverage_cache
        if cached is not None and cached[0] == token_before:
            _, text_files, audio_files, audio_windows = cached
        else:
            persisted = self._read_persisted_coverage(conn, expected_rev=token_before[0])
            if persisted is not None:
                text_files, audio_files, audio_windows = persisted
                token_after = self._read_cache_token(conn)
                if token_after == token_before:
                    with self._cov_lock:
                        self._coverage_cache = (
                            token_after,
                            text_files,
                            audio_files,
                            audio_windows,
                        )
            else:
                token_start = self._read_cache_token(conn)
                row_sig_before = self._max_row_sig(conn)
                text_files = int(
                    conn.execute(
                        "SELECT COUNT(DISTINCT file_id) FROM text_rows WHERE active = 1"
                    ).fetchone()[0]
                )
                audio_row = conn.execute(
                    "SELECT COUNT(DISTINCT file_id), COUNT(*) FROM audio_rows WHERE active = 1"
                ).fetchone()
                audio_files = int(audio_row[0])
                audio_windows = int(audio_row[1])
                row_sig_after = self._max_row_sig(conn)
                token_end = self._read_cache_token(conn)
                if token_start == token_end and row_sig_before == row_sig_after:
                    wrote = (
                        True
                        if self._read_only
                        else self._write_persisted_coverage(
                            conn,
                            text_files=text_files,
                            audio_files=audio_files,
                            audio_windows=audio_windows,
                            row_sig=row_sig_after,
                            expected_token=token_end,
                        )
                    )
                    if wrote and self._read_cache_token(conn) == token_end:
                        with self._cov_lock:
                            self._coverage_cache = (
                                token_end,
                                text_files,
                                audio_files,
                                audio_windows,
                            )
        return IndexCoverage(
            profile=self.profile.name,
            total_files=max(0, int(total_files)),
            text_files=text_files,
            audio_files=audio_files,
            audio_windows=audio_windows,
        )

    def indexed_text_map(self) -> dict[int, tuple[int, str]]:
        rows = (
            self._conn()
            .execute("SELECT file_id, mtime_ns, input_hash FROM text_rows WHERE active = 1")
            .fetchall()
        )
        return {
            int(r["file_id"]): (int(r["mtime_ns"]), str(r["input_hash"]))
            for r in rows
        }

    def indexed_audio_map(self) -> dict[int, int]:
        rows = (
            self._conn()
            .execute("SELECT DISTINCT file_id, mtime_ns FROM audio_rows WHERE active = 1")
            .fetchall()
        )
        return {int(r["file_id"]): int(r["mtime_ns"]) for r in rows}

    @staticmethod
    def _has_audio_decode_version(conn: sqlite3.Connection) -> bool:
        return any(
            str(r["name"]) == "decode_version"
            for r in conn.execute("PRAGMA table_info(audio_rows)").fetchall()
        )

    def indexed_audio_coverage_map(self) -> dict[int, tuple[int, float, int]]:
        """Return ``{file_id: (mtime_ns, max_end_sec, min_decode_version)}`` for active rows."""
        conn = self._conn()
        if self._has_audio_decode_version(conn):
            sql = (
                "SELECT file_id, MAX(mtime_ns) AS mtime_ns, "
                "MAX(end_sec) AS max_end_sec, MIN(decode_version) AS decode_version "
                "FROM audio_rows WHERE active = 1 GROUP BY file_id"
            )
        else:
            sql = (
                "SELECT file_id, MAX(mtime_ns) AS mtime_ns, "
                "MAX(end_sec) AS max_end_sec, 0 AS decode_version "
                "FROM audio_rows WHERE active = 1 GROUP BY file_id"
            )
        rows = conn.execute(sql).fetchall()
        return {
            int(r["file_id"]): (
                int(r["mtime_ns"]),
                float(r["max_end_sec"]),
                int(r["decode_version"]),
            )
            for r in rows
        }

    def deactivate_file_ids(self, file_ids: Iterable[int]) -> tuple[int, int]:
        """Mark active text & audio rows for ``file_ids`` inactive without rewriting binaries."""
        self._require_writable()
        ids = sorted({int(fid) for fid in file_ids})
        if not ids:
            return 0, 0
        text_deactivated = 0
        audio_deactivated = 0
        with self._lock, self._write_file_lock():
            conn = self._conn()
            with _immediate_tx(conn):
                for i in range(0, len(ids), 500):
                    chunk = ids[i : i + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    cur_t = conn.execute(
                        f"UPDATE text_rows SET active = 0 WHERE active = 1 AND file_id IN ({placeholders})",
                        chunk,
                    )
                    text_deactivated += max(0, int(cur_t.rowcount or 0))
                    cur_a = conn.execute(
                        f"UPDATE audio_rows SET active = 0 WHERE active = 1 AND file_id IN ({placeholders})",
                        chunk,
                    )
                    audio_deactivated += max(0, int(cur_a.rowcount or 0))
                if text_deactivated > 0 or audio_deactivated > 0:
                    self._bump_mutation_rev(conn)
                    self._clear_persisted_coverage(conn)
            if text_deactivated > 0 or audio_deactivated > 0:
                self._invalidate_mem_caches(
                    text=text_deactivated > 0,
                    audio=audio_deactivated > 0,
                )
        return text_deactivated, audio_deactivated

    def prune_missing_file_ids(self, valid_file_ids: Iterable[int]) -> tuple[int, int]:
        """Deactivate rows whose ``file_id`` is absent from ``valid_file_ids``."""
        self._require_writable()
        valid_set = (
            valid_file_ids
            if isinstance(valid_file_ids, set)
            else {int(fid) for fid in valid_file_ids}
        )
        with self._lock, self._write_file_lock():
            conn = self._conn()
            orphan_text = [
                int(r[0])
                for r in conn.execute("SELECT DISTINCT file_id FROM text_rows WHERE active = 1")
                if int(r[0]) not in valid_set
            ]
            orphan_audio = [
                int(r[0])
                for r in conn.execute("SELECT DISTINCT file_id FROM audio_rows WHERE active = 1")
                if int(r[0]) not in valid_set
            ]
            if not orphan_text and not orphan_audio:
                return 0, 0
            text_deactivated = 0
            audio_deactivated = 0
            with _immediate_tx(conn):
                for i in range(0, len(orphan_text), 500):
                    chunk = orphan_text[i : i + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    cur_t = conn.execute(
                        f"UPDATE text_rows SET active = 0 WHERE active = 1 AND file_id IN ({placeholders})",
                        chunk,
                    )
                    text_deactivated += max(0, int(cur_t.rowcount or 0))
                for i in range(0, len(orphan_audio), 500):
                    chunk = orphan_audio[i : i + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    cur_a = conn.execute(
                        f"UPDATE audio_rows SET active = 0 WHERE active = 1 AND file_id IN ({placeholders})",
                        chunk,
                    )
                    audio_deactivated += max(0, int(cur_a.rowcount or 0))
                if text_deactivated > 0 or audio_deactivated > 0:
                    self._bump_mutation_rev(conn)
                    self._clear_persisted_coverage(conn)
            if text_deactivated > 0 or audio_deactivated > 0:
                self._invalidate_mem_caches(
                    text=text_deactivated > 0,
                    audio=audio_deactivated > 0,
                )
            return text_deactivated, audio_deactivated

    # -- incremental append -----------------------------------------------
    def _reconcile_binary_tail(self, bin_path: Path, expected_rows: int, dim: int) -> int:
        expected_bytes = expected_rows * dim * 2
        actual_bytes = bin_path.stat().st_size if bin_path.exists() else 0
        if actual_bytes > expected_bytes:
            with bin_path.open("r+b") as fh:
                fh.truncate(expected_bytes)
                fh.flush()
                os.fsync(fh.fileno())
        elif actual_bytes < expected_bytes:
            raise OSError(
                f"Vector binary {bin_path} is truncated ({actual_bytes} < {expected_bytes})"
            )
        return expected_rows

    def append_text_batch(
        self,
        items: list[tuple[int, int, str]],
        vectors: np.ndarray,
    ) -> int:
        """Append normalized float16 text vectors for ``(file_id, mtime_ns, input_hash)``."""
        self._require_writable()
        if not items:
            return 0
        arr = _l2_normalize_f32(vectors)
        if arr.ndim != 2 or arr.shape[0] != len(items) or arr.shape[1] != self.profile.text_dim:
            raise ValueError(
                f"Expected ({len(items)}, {self.profile.text_dim}) text vectors, got {arr.shape}"
            )
        if len(items) > 1:
            last_pos: dict[int, int] = {}
            for pos, (fid, _, _) in enumerate(items):
                last_pos[int(fid)] = pos
            if len(last_pos) < len(items):
                keep_idx = sorted(last_pos.values())
                items = [items[i] for i in keep_idx]
                arr = arr[keep_idx]
        raw_bytes = np.ascontiguousarray(arr, dtype=np.float16).tobytes()

        with self._lock, self._write_file_lock():
            conn = self._conn()
            row = conn.execute("SELECT COALESCE(MAX(row_idx) + 1, 0) FROM text_rows").fetchone()
            start_idx = self._reconcile_binary_tail(
                self.text_vec_path, int(row[0]), self.profile.text_dim
            )
            with self.text_vec_path.open("ab") as fh:
                fh.write(raw_bytes)
                fh.flush()
                os.fsync(fh.fileno())

            file_ids = list({int(fid) for fid, _, _ in items})
            with _immediate_tx(conn):
                for i in range(0, len(file_ids), 500):
                    chunk = file_ids[i : i + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    conn.execute(
                        f"UPDATE text_rows SET active = 0 WHERE active = 1 AND file_id IN ({placeholders})",
                        chunk,
                    )
                conn.executemany(
                    "INSERT INTO text_rows(row_idx, file_id, mtime_ns, input_hash, active) "
                    "VALUES (?, ?, ?, ?, 1)",
                    [
                        (start_idx + offset, int(fid), int(mtime), str(h))
                        for offset, (fid, mtime, h) in enumerate(items)
                    ],
                )
                self._bump_mutation_rev(conn)
                self._clear_persisted_coverage(conn)
            self._invalidate_mem_caches(text=True)
            return len(items)

    def append_audio_batch(
        self,
        file_metas: list[tuple[int, int]],
        row_spans: list[tuple[int, int, float, float]],
        vectors: np.ndarray,
        *,
        decode_versions: dict[int, int] | None = None,
    ) -> int:
        """Append float16 audio window vectors for ``(file_id, mtime_ns, start, end)``."""
        self._require_writable()
        if not row_spans:
            return 0
        arr = _l2_normalize_f32(vectors)
        if arr.ndim != 2 or arr.shape[0] != len(row_spans) or arr.shape[1] != self.profile.audio_dim:
            raise ValueError(
                f"Expected ({len(row_spans)}, {self.profile.audio_dim}) audio vectors, got {arr.shape}"
            )
        if len(row_spans) > 1:
            last_mtime_for_fid: dict[int, int] = {}
            for fid, mtime, _s0, _s1 in row_spans:
                last_mtime_for_fid[int(fid)] = int(mtime)
            span_last: dict[tuple[int, float, float], int] = {}
            for pos, (fid, mtime, s0, s1) in enumerate(row_spans):
                fid_i = int(fid)
                if int(mtime) != last_mtime_for_fid[fid_i]:
                    continue
                span_last[(fid_i, float(s0), float(s1))] = pos
            selected_positions = sorted(span_last.values())
            if len(selected_positions) < len(row_spans):
                row_spans = [row_spans[i] for i in selected_positions]
                arr = arr[selected_positions]
        raw_bytes = np.ascontiguousarray(arr, dtype=np.float16).tobytes()

        with self._lock, self._write_file_lock():
            conn = self._conn()
            row = conn.execute("SELECT COALESCE(MAX(row_idx) + 1, 0) FROM audio_rows").fetchone()
            start_idx = self._reconcile_binary_tail(
                self.audio_vec_path, int(row[0]), self.profile.audio_dim
            )
            with self.audio_vec_path.open("ab") as fh:
                fh.write(raw_bytes)
                fh.flush()
                os.fsync(fh.fileno())

            file_ids = list({int(fid) for fid, _ in file_metas} | {int(s[0]) for s in row_spans})
            with _immediate_tx(conn):
                for i in range(0, len(file_ids), 500):
                    chunk = file_ids[i : i + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    conn.execute(
                        f"UPDATE audio_rows SET active = 0 WHERE active = 1 AND file_id IN ({placeholders})",
                        chunk,
                    )
                dv_map = decode_versions or {}
                conn.executemany(
                    "INSERT INTO audio_rows("
                    "row_idx, file_id, mtime_ns, start_sec, end_sec, active, decode_version"
                    ") VALUES (?, ?, ?, ?, ?, 1, ?)",
                    [
                        (
                            start_idx + offset,
                            int(fid),
                            int(mtime),
                            float(s0),
                            float(s1),
                            int(dv_map.get(int(fid), 0)),
                        )
                        for offset, (fid, mtime, s0, s1) in enumerate(row_spans)
                    ],
                )
                self._bump_mutation_rev(conn)
                self._clear_persisted_coverage(conn)
            self._invalidate_mem_caches(audio=True)
            return len(row_spans)

    # -- fast chunked search ----------------------------------------------
    @staticmethod
    def _save_meta_npz(cache_path: Path, **arrays: np.ndarray) -> None:
        tmp = cache_path.parent / (
            f".{cache_path.stem}.{os.getpid()}.{threading.get_ident()}"
            f".{uuid.uuid4().hex[:8]}.tmp.npz"
        )
        try:
            np.savez(tmp, **arrays)
            for attempt in range(6):
                try:
                    os.replace(tmp, cache_path)
                    return
                except PermissionError:
                    if os.name != "nt" or attempt == 5:
                        raise
                    time.sleep(0.01 * (attempt + 1))
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    @staticmethod
    def _load_meta_npz(
        cache_path: Path, expected_sig: tuple[int, int, int], keys: tuple[str, ...]
    ) -> dict[str, np.ndarray] | None:
        if not cache_path.is_file():
            return None
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                sig_arr = data["sig"]
                if tuple(int(x) for x in sig_arr.tolist()) != expected_sig:
                    return None
                return {k: np.array(data[k], copy=True) for k in keys}
        except Exception:
            return None

    def _query_row_sig(self, conn: sqlite3.Connection, table: str) -> tuple[int, int, int]:
        cnt = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        if cnt == 0:
            return (0, -1, 0)
        max_idx = int(conn.execute(f"SELECT COALESCE(MAX(row_idx), -1) FROM {table}").fetchone()[0])
        inactive = int(
            conn.execute(f"SELECT COUNT(*) FROM {table} WHERE active = 0").fetchone()[0]
        )
        return (cnt, max_idx, inactive)

    def _ensure_text_meta(self) -> tuple[np.ndarray, np.ndarray]:
        conn = self._conn()
        token = self._read_cache_token(conn)
        if token == self._text_meta_rev and self._text_cache_sig is not None:
            return self._text_file_ids, self._text_active

        sig = self._query_row_sig(conn, "text_rows")
        if sig == self._text_cache_sig:
            token_after = self._read_cache_token(conn)
            self._text_meta_rev = token if token == token_after else None
            return self._text_file_ids, self._text_active

        loaded = self._load_meta_npz(self.text_meta_cache_path, sig, ("fids", "active"))
        if loaded is not None:
            self._text_file_ids = loaded["fids"]
            self._text_active = loaded["active"]
            self._text_cache_sig = sig
            token_after = self._read_cache_token(conn)
            self._text_meta_rev = token if token == token_after else None
            return self._text_file_ids, self._text_active

        n = sig[1] + 1 if sig[0] > 0 else 0
        fids = np.zeros(n, dtype=np.int64)
        active = np.zeros(n, dtype=bool)
        if n > 0:
            cur = conn.execute("SELECT row_idx, file_id, active FROM text_rows ORDER BY row_idx ASC")
            try:
                while True:
                    batch = cur.fetchmany(100_000)
                    if not batch:
                        break
                    for r in batch:
                        idx = int(r[0])
                        if 0 <= idx < n:
                            fids[idx] = int(r[1])
                            active[idx] = bool(r[2])
            finally:
                cur.close()
        token_after = self._read_cache_token(conn)
        self._text_file_ids = fids
        self._text_active = active
        self._text_cache_sig = sig
        self._text_meta_rev = token if token == token_after else None
        if not self._read_only and n > 0 and token == token_after:
            self._save_meta_npz(
                self.text_meta_cache_path,
                sig=np.asarray(sig, dtype=np.int64),
                fids=fids,
                active=active,
            )
        return fids, active

    def _ensure_audio_meta(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        conn = self._conn()
        token = self._read_cache_token(conn)
        if token == self._audio_meta_rev and self._audio_cache_sig is not None:
            return self._audio_file_ids, self._audio_active, self._audio_starts, self._audio_ends

        sig = self._query_row_sig(conn, "audio_rows")
        if sig == self._audio_cache_sig:
            token_after = self._read_cache_token(conn)
            self._audio_meta_rev = token if token == token_after else None
            return self._audio_file_ids, self._audio_active, self._audio_starts, self._audio_ends

        loaded = self._load_meta_npz(
            self.audio_meta_cache_path, sig, ("fids", "active", "starts", "ends")
        )
        if loaded is not None:
            self._audio_file_ids = loaded["fids"]
            self._audio_active = loaded["active"]
            self._audio_starts = loaded["starts"]
            self._audio_ends = loaded["ends"]
            self._audio_cache_sig = sig
            token_after = self._read_cache_token(conn)
            self._audio_meta_rev = token if token == token_after else None
            return self._audio_file_ids, self._audio_active, self._audio_starts, self._audio_ends

        n = sig[1] + 1 if sig[0] > 0 else 0
        fids = np.zeros(n, dtype=np.int64)
        active = np.zeros(n, dtype=bool)
        starts = np.zeros(n, dtype=np.float32)
        ends = np.zeros(n, dtype=np.float32)
        if n > 0:
            cur = conn.execute(
                "SELECT row_idx, file_id, start_sec, end_sec, active FROM audio_rows ORDER BY row_idx ASC"
            )
            try:
                while True:
                    batch = cur.fetchmany(100_000)
                    if not batch:
                        break
                    for r in batch:
                        idx = int(r[0])
                        if 0 <= idx < n:
                            fids[idx] = int(r[1])
                            starts[idx] = float(r[2])
                            ends[idx] = float(r[3])
                            active[idx] = bool(r[4])
            finally:
                cur.close()
        token_after = self._read_cache_token(conn)
        self._audio_file_ids = fids
        self._audio_active = active
        self._audio_starts = starts
        self._audio_ends = ends
        self._audio_cache_sig = sig
        self._audio_meta_rev = token if token == token_after else None
        if not self._read_only and n > 0 and token == token_after:
            self._save_meta_npz(
                self.audio_meta_cache_path,
                sig=np.asarray(sig, dtype=np.int64),
                fids=fids,
                active=active,
                starts=starts,
                ends=ends,
            )
        return fids, active, starts, ends

    @staticmethod
    def _read_and_score_chunk(
        fh: Any,
        count: int,
        dim: int,
        q_f32: np.ndarray,
        host_buf: np.ndarray,
        torch_mod: Any | None,
        q_gpu: Any | None,
    ) -> np.ndarray:
        n_vals = count * dim
        n_bytes = n_vals * 2
        mv = memoryview(host_buf).cast("B")[:n_bytes]
        read_bytes = fh.readinto(mv)
        if read_bytes != n_bytes:
            actual_rows = (read_bytes or 0) // (dim * 2)
            chunk = host_buf[: actual_rows * dim].reshape(actual_rows, dim)
            return chunk.astype(np.float32) @ q_f32
        chunk = host_buf[:n_vals].reshape(count, dim)
        if torch_mod is not None and q_gpu is not None and count >= 4096:
            try:
                with torch_mod.inference_mode():
                    t_gpu = torch_mod.from_numpy(chunk).to(device="cuda", dtype=torch_mod.float16)
                    return torch_mod.mv(t_gpu, q_gpu).float().cpu().numpy()
            except Exception:
                pass
        return chunk.astype(np.float32) @ q_f32

    @staticmethod
    def _kth_threshold(scores_iter: Iterable[float], top_k: int) -> float:
        arr = np.fromiter(scores_iter, dtype=np.float32)
        if arr.size < top_k:
            return -1e9
        return float(np.partition(arr, arr.size - top_k)[arr.size - top_k])

    def search_text(
        self,
        query_vec: np.ndarray,
        *,
        top_k: int = 400,
        min_score: float = 0.28,
        allowed_file_ids: set[int] | None = None,
        stats_out: dict[str, int] | None = None,
    ) -> list[tuple[int, float]]:
        q = _l2_normalize_f32(np.asarray(query_vec, dtype=np.float32).reshape(-1))
        if q.shape[0] != self.profile.text_dim:
            raise ValueError(f"Expected {self.profile.text_dim}-d query vector, got {q.shape[0]}")

        top_k = max(1, int(top_k))
        with self._lock:
            fids, active = self._ensure_text_meta()
            n_rows = min(
                len(fids),
                (self.text_vec_path.stat().st_size // (self.profile.text_dim * 2))
                if self.text_vec_path.exists()
                else 0,
            )
            if n_rows <= 0:
                if stats_out is not None:
                    stats_out["matched_rows"] = 0
                return []

            allowed_arr = _allowed_mask(allowed_file_ids, fids[:n_rows])
            best_scores: dict[int, float] = {}
            dim = self.profile.text_dim
            base_min = float(min_score)
            eff_min = base_min
            matched_rows = 0

            torch_mod = _try_cuda_torch() if n_rows >= 8192 else None
            q_gpu = None
            if torch_mod is not None:
                try:
                    q_gpu = torch_mod.from_numpy(q).to(device="cuda", dtype=torch_mod.float16)
                except Exception:
                    torch_mod = None
                    q_gpu = None

            buf_rows = min(_CHUNK_ROWS, n_rows)
            host_buf = np.empty(buf_rows * dim, dtype=np.float16)
            prune_cap = max(top_k * 4, 2000)

            with self.text_vec_path.open("rb") as fh:
                for start in range(0, n_rows, _CHUNK_ROWS):
                    count = min(_CHUNK_ROWS, n_rows - start)
                    scores = self._read_and_score_chunk(
                        fh, count, dim, q, host_buf, torch_mod, q_gpu
                    )
                    if scores.shape[0] <= 0:
                        break
                    c_len = scores.shape[0]
                    valid = active[start : start + c_len]
                    if allowed_arr is not None:
                        valid = valid & allowed_arr[start : start + c_len]
                    if stats_out is not None:
                        matched_rows += int(np.count_nonzero(valid & (scores >= base_min)))

                    pos = np.flatnonzero(valid & (scores >= eff_min))
                    if pos.size == 0:
                        continue
                    if pos.size > 1:
                        pos = pos[np.argsort(-scores[pos], kind="mergesort")]
                    for p in pos:
                        sc = float(scores[p])
                        if sc < eff_min:
                            break
                        fid = int(fids[start + int(p)])
                        prev = best_scores.get(fid)
                        if prev is None or sc > prev:
                            best_scores[fid] = sc
                    if len(best_scores) >= top_k:
                        kth = self._kth_threshold(best_scores.values(), top_k)
                        if kth > eff_min:
                            eff_min = kth
                        if len(best_scores) > prune_cap:
                            trimmed = sorted(
                                best_scores.items(), key=lambda kv: (-kv[1], kv[0])
                            )[:top_k]
                            best_scores = dict(trimmed)

            if stats_out is not None:
                stats_out["matched_rows"] = matched_rows
            ordered = sorted(best_scores.items(), key=lambda kv: (-kv[1], kv[0]))
            return ordered[:top_k]

    def search_audio(
        self,
        query_vec: np.ndarray,
        *,
        top_k: int = 400,
        min_score: float = 0.16,
        allowed_file_ids: set[int] | None = None,
        exclude_file_ids: set[int] | None = None,
        stats_out: dict[str, int] | None = None,
    ) -> list[AudioWindowMatch]:
        q = _l2_normalize_f32(np.asarray(query_vec, dtype=np.float32).reshape(-1))
        if q.shape[0] != self.profile.audio_dim:
            raise ValueError(f"Expected {self.profile.audio_dim}-d query vector, got {q.shape[0]}")

        top_k = max(1, int(top_k))
        with self._lock:
            fids, active, starts, ends = self._ensure_audio_meta()
            n_rows = min(
                len(fids),
                (self.audio_vec_path.stat().st_size // (self.profile.audio_dim * 2))
                if self.audio_vec_path.exists()
                else 0,
            )
            if n_rows <= 0:
                if stats_out is not None:
                    stats_out["matched_rows"] = 0
                return []

            allowed_arr = _allowed_mask(allowed_file_ids, fids[:n_rows])
            excluded = exclude_file_ids or set()
            excluded_arr = _allowed_mask(excluded, fids[:n_rows]) if excluded else None
            best_by_file: dict[int, AudioWindowMatch] = {}
            dim = self.profile.audio_dim
            base_min = float(min_score)
            eff_min = base_min
            matched_rows = 0

            torch_mod = _try_cuda_torch() if n_rows >= 8192 else None
            q_gpu = None
            if torch_mod is not None:
                try:
                    q_gpu = torch_mod.from_numpy(q).to(device="cuda", dtype=torch_mod.float16)
                except Exception:
                    torch_mod = None
                    q_gpu = None

            buf_rows = min(_CHUNK_ROWS, n_rows)
            host_buf = np.empty(buf_rows * dim, dtype=np.float16)
            prune_cap = max(top_k * 4, 2000)

            with self.audio_vec_path.open("rb") as fh:
                for start in range(0, n_rows, _CHUNK_ROWS):
                    count = min(_CHUNK_ROWS, n_rows - start)
                    scores = self._read_and_score_chunk(
                        fh, count, dim, q, host_buf, torch_mod, q_gpu
                    )
                    if scores.shape[0] <= 0:
                        break
                    c_len = scores.shape[0]
                    valid = active[start : start + c_len]
                    if allowed_arr is not None:
                        valid = valid & allowed_arr[start : start + c_len]
                    if excluded_arr is not None:
                        valid = valid & (~excluded_arr[start : start + c_len])
                    if stats_out is not None:
                        matched_rows += int(np.count_nonzero(valid & (scores >= base_min)))

                    pos = np.flatnonzero(valid & (scores >= eff_min))
                    if pos.size == 0:
                        continue
                    if pos.size > 1:
                        pos = pos[np.argsort(-scores[pos], kind="mergesort")]
                    for p in pos:
                        sc = float(scores[p])
                        if sc < eff_min:
                            break
                        row_i = start + int(p)
                        fid = int(fids[row_i])
                        if fid in excluded:
                            continue
                        prev = best_by_file.get(fid)
                        if prev is None or sc > prev.score:
                            best_by_file[fid] = AudioWindowMatch(
                                file_id=fid,
                                score=sc,
                                start_sec=float(starts[row_i]),
                                end_sec=float(ends[row_i]),
                            )
                    if len(best_by_file) >= top_k:
                        kth = self._kth_threshold((m.score for m in best_by_file.values()), top_k)
                        if kth > eff_min:
                            eff_min = kth
                        if len(best_by_file) > prune_cap:
                            trimmed = sorted(
                                best_by_file.items(), key=lambda kv: (-kv[1].score, kv[0])
                            )[:top_k]
                            best_by_file = dict(trimmed)

            if stats_out is not None:
                stats_out["matched_rows"] = matched_rows
            ordered = sorted(best_by_file.values(), key=lambda m: (-m.score, m.file_id))
            return ordered[:top_k]

    def get_file_audio_vector(self, file_id: int) -> np.ndarray | None:
        """Return the mean L2-normalized audio embedding for ``file_id`` if indexed."""
        with self._lock:
            rows = (
                self._conn()
                .execute(
                    "SELECT row_idx FROM audio_rows WHERE file_id = ? AND active = 1 ORDER BY row_idx ASC",
                    (int(file_id),),
                )
                .fetchall()
            )
            if not rows or not self.audio_vec_path.exists():
                return None
            dim = self.profile.audio_dim
            row_bytes = dim * 2
            file_bytes = self.audio_vec_path.stat().st_size
            vecs: list[np.ndarray] = []
            with self.audio_vec_path.open("rb") as fh:
                for r in rows:
                    idx = int(r["row_idx"])
                    offset = idx * row_bytes
                    if offset + row_bytes > file_bytes:
                        continue
                    fh.seek(offset)
                    buf = fh.read(row_bytes)
                    if len(buf) == row_bytes:
                        vecs.append(np.frombuffer(buf, dtype=np.float16).astype(np.float32))
            if not vecs:
                return None
            mean_vec = np.mean(np.stack(vecs, axis=0), axis=0)
            return _l2_normalize_f32(mean_vec)

    def warmup(
        self,
        *,
        include_text: bool = True,
        include_audio: bool = True,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Preload index metadata caches and initialize the CUDA runtime workspace."""

        def _cancelled() -> bool:
            return bool(cancel_check and cancel_check())

        text_rows = 0
        audio_rows = 0
        cuda_ready = False
        if _cancelled():
            return {
                "text_rows": 0,
                "audio_rows": 0,
                "cuda_ready": False,
                "cancelled": True,
            }
        with self._lock:
            if include_text and not _cancelled():
                fids, _ = self._ensure_text_meta()
                text_rows = int(fids.shape[0])
            if include_audio and not _cancelled():
                afids, _, _, _ = self._ensure_audio_meta()
                audio_rows = int(afids.shape[0])
        if _cancelled():
            return {
                "text_rows": text_rows,
                "audio_rows": audio_rows,
                "cuda_ready": False,
                "cancelled": True,
            }
        torch_mod = _try_cuda_torch()
        if torch_mod is not None and not _cancelled():
            try:
                with torch_mod.inference_mode():
                    mat = torch_mod.zeros(
                        (64, int(self.profile.text_dim)),
                        device="cuda",
                        dtype=torch_mod.float16,
                    )
                    vec = torch_mod.zeros(
                        (int(self.profile.text_dim),),
                        device="cuda",
                        dtype=torch_mod.float16,
                    )
                    _ = torch_mod.mv(mat, vec)
                cuda_ready = True
            except Exception:
                cuda_ready = False
        return {
            "text_rows": text_rows,
            "audio_rows": audio_rows,
            "cuda_ready": cuda_ready,
            "cancelled": _cancelled(),
        }


__all__ = [
    "CURRENT_VIDEO_AUDIO_DECODE_VERSION",
    "MODEL_PROFILES",
    "AiModelProfile",
    "AudioWindowMatch",
    "IndexCoverage",
    "LibraryVectorIndex",
    "resolve_profile",
    "vector_dir_for_db",
]
