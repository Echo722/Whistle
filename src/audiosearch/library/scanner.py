"""Incremental background audio library scanner with pause/resume/cancel."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from audiosearch.audioio.video import VIDEO_EXTENSIONS, is_video_path, probe_video
from audiosearch.audioio.wav import read_wav_info
from audiosearch.catalog.embedded import EmbeddedMetadata, read_embedded_metadata
from audiosearch.library.metadata_fields import EDITABLE_FIELD_KEYS, FIELD_SPEC_MAP
from audiosearch.library.natural_sort import natural_path_sort_key_with_leaf, natural_sort_key
from audiosearch.library.schema import ensure_schema, open_connection
from audiosearch.library.store import safe_path_exists

AUDIO_EXTENSIONS = frozenset({".wav", ".aif", ".aiff", ".flac", ".ogg", ".mp3", ".opus"})
MEDIA_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS
BATCH_SIZE = 500
MAX_SCAN_DEPTH = 64
_PROGRESS_INTERVAL_SEC = 0.15


def _is_case_insensitive_fs() -> bool:
    return os.name == "nt"


def _safe_is_dir(path: Path) -> bool:
    if not safe_path_exists(path):
        return False
    try:
        return path.is_dir()
    except OSError:
        return False


def _canonical_dir_identity(
    path: Path, *, case_insensitive: bool
) -> tuple[str | None, tuple[int, int] | None]:
    """Return ``(canonical_realpath_key, (st_dev, st_ino))`` following junctions/reparse points."""
    real_key: str | None = None
    inode_key: tuple[int, int] | None = None
    try:
        resolved = os.path.realpath(path)
        norm = os.path.normpath(resolved)
        real_key = norm.casefold() if case_insensitive else norm
    except OSError:
        real_key = None
    try:
        st = os.stat(path)
        if st.st_ino != 0:
            inode_key = (st.st_dev, st.st_ino)
    except OSError:
        inode_key = None
    return real_key, inode_key


def _is_protected_by_failure(
    rel_path: str,
    failed_prefixes: set[str],
    failed_rel_paths: set[str],
    *,
    case_insensitive: bool,
) -> bool:
    if "" in failed_prefixes:
        return True
    if not failed_prefixes and not failed_rel_paths:
        return False
    if case_insensitive:
        rp_cmp = rel_path.casefold()
        if any(rp_cmp == fr.casefold() for fr in failed_rel_paths):
            return True
        for fp in failed_prefixes:
            fp_cmp = fp.casefold()
            if rp_cmp == fp_cmp or rp_cmp.startswith(f"{fp_cmp}/"):
                return True
        return False
    if rel_path in failed_rel_paths:
        return True
    return any(rel_path == fp or rel_path.startswith(f"{fp}/") for fp in failed_prefixes)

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

            case_insensitive = _is_case_insensitive_fs()
            existing = _load_existing_files(conn, root_id)
            existing_by_cf: dict[str, str] = (
                {rp.casefold(): rp for rp in existing} if case_insensitive else {}
            )
            folders_by_rel = _load_existing_folders(conn, root_id)
            folders_by_cf: dict[str, str] = (
                {rp.casefold(): rp for rp in folders_by_rel} if case_insensitive else {}
            )
            seen_rel_paths: set[str] = set()
            failed_prefixes: set[str] = set()
            failed_rel_paths: set[str] = set()
            pending_rows: list[_ScannedFile] = []
            pending_case_renames: list[tuple[int, int | None, str, str]] = []

            scanned = added = updated = skipped = errors = 0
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
                    with os.scandir(cur_dir) as it:
                        entries = list(it)
                except OSError:
                    errors += 1
                    failed_prefixes.add(cur_rel)
                    if not safe_path_exists(root_path):
                        root_went_offline = True
                        break
                    continue

                allowed_exts = MEDIA_EXTENSIONS if self._include_videos else AUDIO_EXTENSIONS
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
                                continue
                            sub_real, sub_inode = _canonical_dir_identity(
                                Path(entry.path), case_insensitive=case_insensitive
                            )
                            if (sub_real is not None and sub_real in anc_reals) or (
                                sub_inode is not None and sub_inode in anc_inodes
                            ):
                                continue
                            subdirs.append((entry, sub_real, sub_inode))
                        elif entry.is_file(follow_symlinks=False):
                            ext = Path(entry.name).suffix.lower()
                            if ext in allowed_exts:
                                audio_entries.append(entry)
                    except OSError:
                        errors += 1
                        failed_rel_paths.add(entry_rel)
                        failed_prefixes.add(entry_rel)
                        if not safe_path_exists(root_path):
                            root_went_offline = True
                            break

                if root_went_offline:
                    break

                subdirs.sort(key=lambda item: natural_sort_key(item[0].name))
                audio_entries.sort(key=lambda e: natural_sort_key(e.name))
                missing_subs: list[tuple[os.DirEntry[str], str]] = []
                case_renamed_subs: list[tuple[os.DirEntry[str], str, str, int]] = []
                for sub, _sub_real, _sub_inode in subdirs:
                    sub_rel = f"{cur_rel}/{sub.name}" if cur_rel else sub.name
                    if sub_rel in folders_by_rel:
                        continue
                    if case_insensitive:
                        old_sub_rel = folders_by_cf.get(sub_rel.casefold())
                        if old_sub_rel is not None and old_sub_rel in folders_by_rel:
                            case_renamed_subs.append(
                                (sub, old_sub_rel, sub_rel, folders_by_rel[old_sub_rel])
                            )
                            continue
                    missing_subs.append((sub, sub_rel))

                if case_renamed_subs or missing_subs:
                    with conn:
                        for sub, old_sub_rel, sub_rel, fid in case_renamed_subs:
                            actual_fid = _rename_folder_in_place(
                                conn, root_id, fid, cur_folder_id, old_sub_rel, sub_rel, sub.name
                            )
                            folders_by_rel.pop(old_sub_rel, None)
                            folders_by_rel[sub_rel] = actual_fid
                            folders_by_cf[sub_rel.casefold()] = sub_rel
                        for sub, sub_rel in missing_subs:
                            new_fid = _insert_folder(
                                conn, root_id, cur_folder_id, sub_rel, sub.name
                            )
                            folders_by_rel[sub_rel] = new_fid
                            if case_insensitive:
                                folders_by_cf[sub_rel.casefold()] = sub_rel

                for sub, sub_real, sub_inode in subdirs:
                    sub_rel = f"{cur_rel}/{sub.name}" if cur_rel else sub.name
                    next_reals = anc_reals | ({sub_real} if sub_real is not None else set())
                    next_inodes = anc_inodes | ({sub_inode} if sub_inode is not None else set())
                    queue.append(
                        (
                            Path(sub.path),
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
                    if prev is None and case_insensitive:
                        old_rel = existing_by_cf.get(rel_path.casefold())
                        if old_rel is not None and old_rel in existing:
                            prev = existing[old_rel]
                            matched_existing_rel = old_rel
                            case_renamed = True
                    if matched_existing_rel is not None:
                        seen_rel_paths.add(matched_existing_rel)

                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        errors += 1
                        failed_rel_paths.add(rel_path)
                        if not safe_path_exists(root_path):
                            root_went_offline = True
                            break
                        continue

                    if (
                        prev is not None
                        and prev[1] == st.st_size
                        and prev[2] == st.st_mtime_ns
                        and prev[3] == 1
                        and prev[4] == cur_folder_id
                    ):
                        if case_renamed:
                            pending_case_renames.append(
                                (prev[0], cur_folder_id, rel_path, entry.name)
                            )
                            updated += 1
                        else:
                            skipped += 1
                    else:
                        record = _inspect_audio_file(
                            Path(entry.path),
                            root_id=root_id,
                            folder_id=cur_folder_id,
                            rel_path=rel_path,
                            root_label=root_label,
                            size_bytes=st.st_size,
                            mtime_ns=st.st_mtime_ns,
                            existing_id=None if prev is None else prev[0],
                        )
                        if record is None:
                            errors += 1
                        else:
                            if prev is None:
                                added += 1
                            else:
                                updated += 1
                            pending_rows.append(record)

                    if len(pending_case_renames) >= BATCH_SIZE:
                        _flush_case_renames(conn, pending_case_renames)
                        pending_case_renames.clear()
                    if len(pending_rows) >= BATCH_SIZE:
                        _flush_batch(conn, pending_rows)
                        pending_rows.clear()
                        emit_progress(str(cur_dir))
                    elif scanned == 1 or (on_progress is not None and scanned % 500 == 0):
                        emit_progress(str(cur_dir), force=(scanned == 1))

                if on_progress and audio_entries and not root_went_offline:
                    emit_progress(str(cur_dir))

            if pending_case_renames:
                _flush_case_renames(conn, pending_case_renames)
                pending_case_renames.clear()
            if pending_rows:
                _flush_batch(conn, pending_rows)
                pending_rows.clear()

            if root_went_offline:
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
                )

            removed = 0
            if not self._cancel.is_set():
                missing_ids = [
                    info[0]
                    for rp, info in existing.items()
                    if rp not in seen_rel_paths
                    and not _is_protected_by_failure(
                        rp,
                        failed_prefixes,
                        failed_rel_paths,
                        case_insensitive=case_insensitive,
                    )
                ]
                if missing_ids:
                    for i in range(0, len(missing_ids), 500):
                        chunk = missing_ids[i : i + 500]
                        placeholders = ",".join("?" for _ in chunk)
                        conn.execute(f"DELETE FROM files WHERE id IN ({placeholders})", chunk)
                    removed = len(missing_ids)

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
                protected_prefixes=failed_prefixes | failed_rel_paths,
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


def _load_existing_files(
    conn: sqlite3.Connection, root_id: int
) -> dict[str, tuple[int, int, int, int, int | None]]:
    rows = conn.execute(
        "SELECT id, rel_path, size_bytes, mtime_ns, is_available, folder_id FROM files WHERE root_id = ?",
        (root_id,),
    ).fetchall()
    return {
        str(r["rel_path"]): (
            int(r["id"]),
            int(r["size_bytes"]),
            int(r["mtime_ns"]),
            int(r["is_available"]),
            None if r["folder_id"] is None else int(r["folder_id"]),
        )
        for r in rows
    }


def _load_existing_folders(conn: sqlite3.Connection, root_id: int) -> dict[str, int]:
    rows = conn.execute("SELECT id, rel_path FROM folders WHERE root_id = ?", (root_id,)).fetchall()
    return {str(r["rel_path"]): int(r["id"]) for r in rows}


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
) -> int:
    """Update a folder's casing in place while preserving ``folder_id`` and collection mounts."""
    existing_target = conn.execute(
        "SELECT id FROM folders WHERE root_id = ? AND rel_path = ? AND id != ?",
        (root_id, new_rel, folder_id),
    ).fetchone()
    if existing_target is not None:
        return int(existing_target["id"])
    conn.execute(
        "UPDATE folders SET rel_path = ?, name = ?, parent_id = ? WHERE id = ?",
        (new_rel, new_name, parent_id, folder_id),
    )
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
        else:
            lbl = new_name if str(cfr["label"]) == old_name else str(cfr["label"])
            conn.execute(
                "UPDATE collection_folders SET folder_rel_path = ?, folder_id = ?, label = ? "
                "WHERE id = ?",
                (new_rel, folder_id, lbl, int(cfr["id"])),
            )
    return folder_id


def _flush_case_renames(
    conn: sqlite3.Connection, renames: list[tuple[int, int | None, str, str]]
) -> None:
    """Update case-only file path renames in place without changing ``files.id``."""
    if not renames:
        return
    with conn:
        for fid, folder_id, rel_path, filename in renames:
            fn_nat = natural_sort_key(filename)
            rp_nat = natural_path_sort_key_with_leaf(rel_path, fn_nat)
            conn.execute(
                "UPDATE files SET folder_id = ?, rel_path = ?, filename = ?, "
                "filename_nat = ?, rel_path_nat = ?, is_available = 1 WHERE id = ?",
                (folder_id, rel_path, filename, fn_nat, rp_nat, fid),
            )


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
) -> _ScannedFile | None:
    try:
        return _inspect_audio_file_impl(
            path,
            root_id=root_id,
            folder_id=folder_id,
            rel_path=rel_path,
            root_label=root_label,
            size_bytes=size_bytes,
            mtime_ns=mtime_ns,
            existing_id=existing_id,
        )
    except Exception:
        return None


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
) -> _ScannedFile | None:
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
        )

    try:
        import soundfile as sf

        info = sf.info(str(path))
        sample_rate = int(info.samplerate or 0)
        channels = int(info.channels or 0)
        duration_sec = float(info.duration or 0.0)
        bit_depth = _SUBTYPE_BITS.get(str(info.subtype or ""), 0)
    except Exception:
        if path.suffix.lower() == ".wav":
            try:
                wav = read_wav_info(path)
                sample_rate = wav.sample_rate_hz
                channels = wav.channel_count
                duration_sec = wav.duration_seconds
                bit_depth = wav.bit_depth
            except Exception:
                return None
        else:
            return None

    if path.suffix.lower() == ".wav":
        try:
            meta: EmbeddedMetadata = read_embedded_metadata(path)
            description = meta.description or ""
            text_parts: list[str] = []
            by_field: dict[str, str] = {}
            for item in meta.values:
                fields.append((item.source, item.value))
                text_parts.append(item.value)
                by_field.setdefault(item.field, item.value)
                if item.family == "bext":
                    bext_dict[item.source] = item.value
                elif item.family == "ixml":
                    ixml_dict[item.source] = item.value
            if not description:
                for fallback_field in (
                    "ixml_user_description",
                    "info_comment",
                    "info_subject",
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

    try:
        audio = mutagen.File(str(path), easy=False)
    except Exception:
        return "", "", []
    if audio is None or not getattr(audio, "tags", None):
        return "", "", []

    tags = audio.tags
    raw_map: dict[str, str] = {}

    if hasattr(tags, "values") and any(hasattr(v, "FrameID") for v in tags.values()):
        for frame in tags.values():
            fid = str(getattr(frame, "FrameID", "") or "").upper()
            if fid == "TXXX":
                desc = str(getattr(frame, "desc", "") or "").strip().upper()
                texts = getattr(frame, "text", []) or []
                val = " ".join(str(x).strip() for x in texts if str(x).strip())
                if desc and val:
                    raw_map[desc] = val
            elif fid == "COMM":
                texts = getattr(frame, "text", []) or []
                val = " ".join(str(x).strip() for x in texts if str(x).strip())
                if val and "COMMENT" not in raw_map:
                    raw_map["COMMENT"] = val
            elif fid in ("TIT2", "TPE1", "TALB", "TCON"):
                texts = getattr(frame, "text", []) or []
                val = " ".join(str(x).strip() for x in texts if str(x).strip())
                key_name = {"TIT2": "TITLE", "TPE1": "ARTIST", "TALB": "ALBUM", "TCON": "GENRE"}[fid]
                if val and key_name not in raw_map:
                    raw_map[key_name] = val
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
                        embedded_text, bext_json, ixml_json, is_available, indexed_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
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
                        indexed_at = excluded.indexed_at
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
                    ),
                ).fetchone()
                assert row is not None
                file_id = int(row["id"])
            else:
                file_id = item.existing_id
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
                        ixml_json = ?, is_available = 1, indexed_at = ?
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
                        file_id,
                    ),
                )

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
    prot = protected_prefixes or set()
    if "" in prot:
        return

    def _is_folder_protected(rel_path: str) -> bool:
        if not prot:
            return False
        rp = rel_path.casefold() if case_insensitive else rel_path
        for fp_raw in prot:
            fp = fp_raw.casefold() if case_insensitive else fp_raw
            if rp == fp or rp.startswith(f"{fp}/") or fp.startswith(f"{rp}/"):
                return True
        return False

    empty_ids = [
        fid
        for fid, count in totals.items()
        if count == 0 and not _is_folder_protected(rel_by_id.get(fid, ""))
    ]
    if empty_ids:
        for i in range(0, len(empty_ids), 500):
            chunk = empty_ids[i : i + 500]
            placeholders = ",".join("?" for _ in chunk)
            conn.execute(f"DELETE FROM folders WHERE id IN ({placeholders})", chunk)
