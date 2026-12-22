"""Behavioral regression tests for Phase 1 scanner, schema, store, and duplicate resilience."""

from __future__ import annotations

import os
import shutil
import sqlite3
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from audiosearch.library import scanner as scanner_mod
from audiosearch.library import store as store_mod
from audiosearch.library.duplicates import DuplicateProgress, DuplicateScanner
from audiosearch.library.peaks import compute_file_peaks
from audiosearch.library.scanner import (
    LibraryScanner,
    _FailureProtectionIndex,
    _flush_batch,
    _flush_case_renames,
    _insert_folder,
    _recompute_counts,
    _ScannedFile,
)
from audiosearch.library.schema import _sqlite_readonly_uri, ensure_schema, open_connection
from audiosearch.library.store import LibraryStore, QueryFilter


def _write_wav(
    path: Path,
    *,
    frames: int = 1600,
    rate: int = 16000,
    freq: float = 440.0,
    icmt: str = "",
    isrc: str = "",
    ikey: str = "",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        t = np.linspace(0.0, frames / rate, frames, endpoint=False)
        samples = (np.sin(2.0 * np.pi * freq * t) * 14000).astype("<i2")
        wf.writeframes(samples.tobytes())
    info_chunks = bytearray()
    for tag, value in ((b"ICMT", icmt), (b"ISRC", isrc), (b"IKEY", ikey)):
        if value:
            data = value.encode("utf-8") + b"\x00"
            if len(data) % 2:
                data += b"\x00"
            info_chunks.extend(tag + struct.pack("<I", len(data)) + data)
    if info_chunks:
        raw = path.read_bytes()
        list_chunk = (
            b"LIST" + struct.pack("<I", 4 + len(info_chunks)) + b"INFO" + bytes(info_chunks)
        )
        new_size = len(raw) - 8 + len(list_chunk)
        path.write_bytes(b"RIFF" + struct.pack("<I", new_size) + raw[8:] + list_chunk)


# -- LIB-9: Read-only SQLite URI encoding ------------------------------------


def test_readonly_uri_handles_special_chars_and_unc(tmp_path: Path) -> None:
    # Local special chars: #, %, space, Unicode
    special_dir = tmp_path / "pack #1 100% 中文"
    db_path = special_dir / "lib #2.sqlite3"
    rw = open_connection(db_path)
    try:
        ensure_schema(rw)
        rw.execute("INSERT INTO roots(path, label) VALUES ('C:/SFX', 'SFX')")
        rw.commit()
    finally:
        rw.close()

    ro = open_connection(db_path, read_only=True)
    try:
        row = ro.execute("SELECT label FROM roots").fetchone()
        assert row is not None and row["label"] == "SFX"
        with pytest.raises(sqlite3.OperationalError):
            ro.execute("INSERT INTO roots(path, label) VALUES ('C:/Other', 'Other')")
    finally:
        ro.close()

    # Non-existent file with '#' MUST NOT silently create an empty file in parent dir
    missing = special_dir / "missing #3.sqlite3"
    with pytest.raises(sqlite3.OperationalError):
        open_connection(missing, read_only=True)
    assert list(special_dir.glob("missing*")) == []

    # URI formatting for UNC (both backslashes & forward slashes & extended UNC) and '?'
    unc_bs = _sqlite_readonly_uri(Path(r"\\server\share\pack #1\100%?中文\lib.sqlite3"))
    assert unc_bs.startswith("file:////server/share/pack%20%231/100%25%3F")
    assert unc_bs.endswith("?mode=ro")
    assert not unc_bs.startswith("file://server/")

    unc_fs = _sqlite_readonly_uri(Path("//server/share/dir #2/lib.sqlite3"))
    assert unc_fs == "file:////server/share/dir%20%232/lib.sqlite3?mode=ro"

    unc_ext = _sqlite_readonly_uri(Path(r"\\?\UNC\server\share\a #b\lib.sqlite3"))
    assert unc_ext == "file:////server/share/a%20%23b/lib.sqlite3?mode=ro"

    local_q = _sqlite_readonly_uri(Path(r"C:\sfx #1\100%?test\lib.sqlite3"))
    assert local_q.startswith("file:///C:/sfx%20%231/100%25%3Ftest/lib.sqlite3?mode=ro")

    # Verify SQLite accepts 4-slash UNC URI syntax (no 'invalid uri authority' error)
    try:
        sqlite3.connect(
            "file:////127.0.0.1/__nonexistent_whistle_share__/lib.sqlite3?mode=ro", uri=True
        )
    except sqlite3.OperationalError as exc:
        assert "invalid uri authority" not in str(exc).lower()


# -- R2-LIB-3: Atomic FTS5 trigram migration & recovery ----------------------


def test_trigram_fts_migration_is_atomic_and_recovers_after_failure(tmp_path: Path) -> None:
    db_path = tmp_path / "fts_atomic.sqlite3"
    conn = open_connection(db_path)
    try:
        ensure_schema(conn)
        conn.execute("INSERT INTO roots(path, label) VALUES ('C:/SFX', 'SFX')")
        conn.execute(
            "INSERT INTO files(root_id, folder_id, rel_path, filename, ext, size_bytes, mtime_ns, "
            "duration_sec, sample_rate, channels, bit_depth, package, description, embedded_text) "
            "VALUES (1, NULL, 'Impact/explosion_boom.wav', 'explosion_boom.wav', 'wav', 100, 1, "
            "1.0, 48000, 1, 16, 'Impact', 'heavy sub boom', '')"
        )
        conn.commit()

        # Downgrade files_fts to legacy unicode61
        conn.executescript(
            """
            DROP TRIGGER IF EXISTS files_ai;
            DROP TRIGGER IF EXISTS files_ad;
            DROP TRIGGER IF EXISTS files_au;
            DROP TABLE IF EXISTS files_fts;
            CREATE VIRTUAL TABLE files_fts USING fts5(
                filename, rel_path, package, description, embedded_text,
                content='files', content_rowid='id', tokenize='unicode61'
            );
            """
        )

        # Inject a failure during 'rebuild' via SQLite authorizer blocking INSERT into files_fts
        def _deny_fts_insert(action, arg1, arg2, dbname, source):
            if action == sqlite3.SQLITE_INSERT and arg1 == "files_fts":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        conn.set_authorizer(_deny_fts_insert)
        with pytest.raises(sqlite3.DatabaseError):
            ensure_schema(conn)
        conn.set_authorizer(None)

        # Rollback must have preserved legacy unicode61 table instead of committing empty trigram!
        fts_sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'files_fts'"
        ).fetchone()
        assert fts_sql is not None and "unicode61" in str(fts_sql["sql"]).lower()

        # Next ensure_schema() automatically migrates and rebuilds index completely
        ensure_schema(conn)
        fts_sql_after = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'files_fts'"
        ).fetchone()
        assert fts_sql_after is not None and "trigram" in str(fts_sql_after["sql"]).lower()
        hits = conn.execute(
            'SELECT rowid FROM files_fts WHERE files_fts MATCH \'"oom"\''
        ).fetchall()
        assert len(hits) == 1

        # Missing files_fts while files already populated also recovers automatically
        conn.execute("DROP TABLE files_fts")
        conn.commit()
        ensure_schema(conn)
        hits2 = conn.execute(
            'SELECT rowid FROM files_fts WHERE files_fts MATCH \'"boom"\''
        ).fetchall()
        assert len(hits2) == 1
    finally:
        conn.close()


# -- LIB-1, LIB-7, LIB-8: Scanner OSError resilience & cancel/offline safety -


def test_scanner_subdir_and_entry_oserror_do_not_delete_subtree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root_dir = tmp_path / "sfx"
    _write_wav(root_dir / "sub1" / "keep_a.wav")
    _write_wav(root_dir / "sub2" / "keep_b.wav")
    _write_wav(root_dir / "sub3" / "gone_c.wav")

    db_path = tmp_path / "lib.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(root_dir)
    scanner = LibraryScanner(db_path)
    try:
        r1 = scanner.scan_root(root.id)
        assert r1.added == 3

        rec_a = next(
            f for f in store.query_page(offset=0, limit=10) if f.filename == "keep_a.wav"
        )
        sub1_folder = next(f for f in store.list_folders(root.id) if f.name == "sub1")
        store.set_favorites([rec_a.id], True)
        store.set_note(rec_a.id, "must survive")
        store.update_file_metadata(rec_a.id, {"notes": "dirty keep"})
        coll = store.create_collection("Protected")
        store.add_folder_to_collection(coll.id, root.id, sub1_folder.id, sub1_folder.rel_path)

        # Delete sub3/gone_c.wav genuinely on disk
        (root_dir / "sub3" / "gone_c.wav").unlink()

        # Fail os.scandir ONLY for sub1
        real_scandir = os.scandir

        def _flaky_scandir(path):
            if Path(path).name == "sub1":
                raise PermissionError("Simulated SMB/ACL failure")
            return real_scandir(path)

        monkeypatch.setattr(scanner_mod.os, "scandir", _flaky_scandir)
        r2 = scanner.scan_root(root.id)
        assert r2.status == "completed"
        assert r2.errors == 1
        assert r2.removed == 1  # Only gone_c.wav removed!

        fresh_a = store.get_file(rec_a.id)
        assert fresh_a is not None
        assert fresh_a.favorite is True
        assert fresh_a.note == "must survive"
        assert fresh_a.is_dirty is True
        assert store.get_folder(sub1_folder.id) is not None
        assert len(store.list_collection_folders(coll.id)) == 1

        # Entry-level is_dir/is_file OSError also protects that entry from deletion
        class _BrokenEntry:
            def __init__(self, inner):
                self._inner = inner
                self.name = inner.name
                self.path = inner.path

            def is_symlink(self):
                return False

            def is_dir(self, *, follow_symlinks=True):
                raise OSError("Simulated entry stat failure")

            def is_file(self, *, follow_symlinks=True):
                raise OSError("Simulated entry stat failure")

        class _WrappedScandir:
            def __init__(self, target):
                self._cm = real_scandir(target)

            def __enter__(self):
                it = self._cm.__enter__()
                return [
                    _BrokenEntry(e) if e.name == "keep_b.wav" else e
                    for e in it
                ]

            def __exit__(self, *args):
                return self._cm.__exit__(*args)

        monkeypatch.setattr(scanner_mod.os, "scandir", lambda p: _WrappedScandir(p))
        r3 = scanner.scan_root(root.id)
        assert r3.errors >= 1
        assert r3.removed == 0
        assert {f.filename for f in store.query_page(offset=0, limit=10)} == {
            "keep_a.wav",
            "keep_b.wav",
        }
    finally:
        store.close()


def test_scanner_mid_scan_unplug_marks_offline_and_skips_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root_dir = tmp_path / "ext_drive"
    _write_wav(root_dir / "sub1" / "a.wav")
    _write_wav(root_dir / "sub2" / "b.wav")

    db_path = tmp_path / "unplug.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(root_dir)
    scanner = LibraryScanner(db_path)
    try:
        assert scanner.scan_root(root.id).added == 2
        real_scandir = os.scandir
        unplugged = {"flag": False}

        def _scandir_unplug(path):
            if Path(path).name == "sub2":
                unplugged["flag"] = True
                raise OSError("Drive unplugged mid-scan")
            return real_scandir(path)

        monkeypatch.setattr(scanner_mod.os, "scandir", _scandir_unplug)
        monkeypatch.setattr(
            scanner_mod,
            "safe_path_exists",
            lambda p: False if unplugged["flag"] else store_mod.safe_path_exists(p),
        )
        rep = scanner.scan_root(root.id)
        assert rep.status == "offline"
        assert rep.removed == 0
        refreshed = store.get_root(root.id)
        assert refreshed is not None
        assert refreshed.is_online is False and refreshed.status == "offline"
        assert store.total_file_count() == 2
    finally:
        store.close()


def test_scanner_cancel_does_not_prune_empty_mounted_folder_and_root_oserror_marks_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root_dir = tmp_path / "sfx"
    _write_wav(root_dir / "a" / "f1.wav")
    _write_wav(root_dir / "b" / "f2.wav")

    db_path = tmp_path / "cancel.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(root_dir)
    scanner = LibraryScanner(db_path)
    try:
        assert scanner.scan_root(root.id).added == 2
        # Insert a mounted empty folder into DB to verify cancel never prunes it
        conn = store._conn()
        with conn:
            cur = conn.execute(
                "INSERT INTO folders(root_id, parent_id, rel_path, name, file_count) "
                "VALUES (?, NULL, 'empty_dir', 'empty_dir', 0)",
                (root.id,),
            )
            empty_fid = int(cur.lastrowid)
        coll = store.create_collection("KeepEmpty")
        store.add_folder_to_collection(coll.id, root.id, empty_fid, "empty_dir")

        def _cancel_early(p):
            if p.scanned >= 1:
                scanner.cancel()

        rep = scanner.scan_root(root.id, on_progress=_cancel_early)
        assert rep.status == "cancelled"
        assert store.get_folder(empty_fid) is not None
        assert len(store.list_collection_folders(coll.id)) == 1

        # LIB-8: root_path.exists()/is_dir() raising OSError at scan entry marks root offline
        target_root = root_dir.resolve()
        real_is_dir = Path.is_dir
        real_exists = Path.exists

        def _raise_is_dir(self: Path) -> bool:
            if self == target_root:
                raise OSError("WinError 21: device not ready")
            return real_is_dir(self)

        monkeypatch.setattr(Path, "is_dir", _raise_is_dir)
        rep_off = scanner.scan_root(root.id)
        assert rep_off.status == "offline"
        assert store.get_root(root.id).is_online is False
        monkeypatch.setattr(Path, "is_dir", real_is_dir)

        def _raise_exists(self: Path) -> bool:
            if self == target_root:
                raise OSError("WinError 64: network name no longer available")
            return real_exists(self)

        monkeypatch.setattr(Path, "exists", _raise_exists)
        rep_off2 = scanner.scan_root(root.id)
        assert rep_off2.status == "offline"
        assert store.get_root(root.id).is_online is False
    finally:
        store.close()


# -- LIB-2: NTFS Junction non-cyclic scan + cyclic junction skip + depth cap -


@pytest.mark.skipif(sys.platform != "win32", reason="Windows NTFS Junction test")
def test_scanner_allows_valid_junction_and_skips_cyclic_junction(tmp_path: Path) -> None:
    root_dir = tmp_path / "sfx_root"
    sub_dir = root_dir / "sub"
    ext_pack = tmp_path / "external_brand_pack"
    _write_wav(root_dir / "local.wav")
    _write_wav(sub_dir / "inner.wav")
    _write_wav(ext_pack / "ext_hit.wav")
    _write_wav(ext_pack / "nested" / "ext_deep.wav")

    valid_junction = root_dir / "mounted_pack"
    loop_root_junction = sub_dir / "loop_root"
    loop_sub_junction = sub_dir / "loop_sub"
    junctions = [valid_junction, loop_root_junction, loop_sub_junction]
    try:
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(valid_junction), str(ext_pack)],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(loop_root_junction), str(root_dir)],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(loop_sub_junction), str(sub_dir)],
            check=True,
            capture_output=True,
        )

        db_path = tmp_path / "junctions.sqlite3"
        store = LibraryStore(db_path)
        try:
            root = store.add_root(root_dir)
            rep = LibraryScanner(db_path).scan_root(root.id)
            assert rep.status == "completed"
            assert rep.errors == 0
            assert rep.added == 4
            rels = {f.rel_path for f in store.query_page(offset=0, limit=20)}
            assert rels == {
                "local.wav",
                "sub/inner.wav",
                "mounted_pack/ext_hit.wav",
                "mounted_pack/nested/ext_deep.wav",
            }
            folder_rels = set(store.list_all_folder_paths(root.id).keys())
            assert "sub/loop_root" not in folder_rels
            assert "sub/loop_sub" not in folder_rels
        finally:
            store.close()
    finally:
        for jp in junctions:
            if jp.exists() or os.path.lexists(jp):
                try:
                    os.rmdir(jp)
                except OSError:
                    pass


def test_scanner_respects_max_scan_depth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(scanner_mod, "MAX_SCAN_DEPTH", 3)
    root_dir = tmp_path / "deep_root"
    _write_wav(root_dir / "d1" / "d2" / "d3" / "at_limit.wav")
    _write_wav(root_dir / "d1" / "d2" / "d3" / "d4" / "too_deep.wav")

    db_path = tmp_path / "depth.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(root_dir)
        rep = LibraryScanner(db_path).scan_root(root.id)
        assert rep.status == "completed"
        names = [f.filename for f in store.query_page(offset=0, limit=10)]
        assert names == ["at_limit.wav"]
    finally:
        store.close()


# -- LIB-3: ON CONFLICT DO UPDATE returns exact row id (no stale lastrowid) --


def test_upsert_conflict_returns_exact_folder_and_file_ids(tmp_path: Path) -> None:
    db_path = tmp_path / "upsert.sqlite3"
    conn = open_connection(db_path)
    try:
        ensure_schema(conn)
        conn.execute("INSERT INTO roots(path, label) VALUES ('C:/SFX', 'SFX')")
        conn.commit()
        with conn:
            fa = _insert_folder(conn, 1, None, "A", "A")
            fb = _insert_folder(conn, 1, None, "B", "B")
            fa_conflict = _insert_folder(conn, 1, None, "A", "A")
            assert fa != fb
            assert fa_conflict == fa

        def _make_item(rel: str, name: str, desc: str) -> _ScannedFile:
            return _ScannedFile(
                existing_id=None,
                root_id=1,
                folder_id=fa,
                rel_path=rel,
                filename=name,
                ext="wav",
                size_bytes=100,
                mtime_ns=1,
                duration_sec=0.5,
                sample_rate=16000,
                channels=1,
                bit_depth=16,
                package="A",
                description=desc,
                embedded_text=desc,
                bext_json="{}",
                ixml_json="{}",
                indexed_at=1.0,
                fields=[("embedded:info:ICMT", desc)],
            )

        _flush_batch(
            conn,
            [
                _make_item("A/a.wav", "a.wav", "descA"),
                _make_item("A/b.wav", "b.wav", "descB"),
                # Conflict on a.wav immediately after inserting b.wav
                _make_item("A/a.wav", "a.wav", "descA_updated"),
            ],
        )
        rows = conn.execute(
            "SELECT f.filename, mf.value FROM files f "
            "JOIN metadata_fields mf ON mf.file_id = f.id ORDER BY f.filename"
        ).fetchall()
        assert [(str(r["filename"]), str(r["value"])) for r in rows] == [
            ("a.wav", "descA_updated"),
            ("b.wav", "descB"),
        ]
    finally:
        conn.close()


# -- LIB-12: Dirty field merge on rescan -------------------------------------


def test_dirty_clear_fx_name_fallback_and_new_embedded_tags_on_rescan(tmp_path: Path) -> None:
    root_dir = tmp_path / "dirty_sfx"
    wav_a = root_dir / "hit_a.wav"
    wav_b = root_dir / "hit_b.wav"
    _write_wav(wav_a, icmt="OldEmbeddedDesc", isrc="OldEmbLib")
    _write_wav(wav_b)

    db_path = tmp_path / "dirty.sqlite3"
    store = LibraryStore(db_path)
    scanner = LibraryScanner(db_path)
    try:
        root = store.add_root(root_dir)
        assert scanner.scan_root(root.id).added == 2
        by_name = {f.filename: f for f in store.query_page(offset=0, limit=10)}
        fa_id = by_name["hit_a.wav"].id
        fb_id = by_name["hit_b.wav"].id

        # Explicitly clear description & library on hit_a; set dirty fx_name + notes on hit_b
        store.update_file_metadata(fa_id, {"description": "", "library": ""})
        store.update_file_metadata(fb_id, {"fx_name": "PlasmaShot", "notes": "BossLayer"})

        # Modify both WAVs externally on disk with new embedded tags + different size/mtime
        _write_wav(
            wav_a,
            frames=2000,
            icmt="OldEmbeddedDesc",
            isrc="OldEmbLib",
            ikey="LaserBeamTag",
        )
        _write_wav(wav_b, frames=2000, ikey="SubImpactTag")

        rep = scanner.scan_root(root.id)
        assert rep.updated == 2

        fresh_a = store.get_file(fa_id)
        assert fresh_a is not None
        assert fresh_a.description == ""
        assert fresh_a.package == ""
        assert store.query_count(query="LaserBeamTag") == 1

        fresh_b = store.get_file(fb_id)
        assert fresh_b is not None
        assert fresh_b.description == "PlasmaShot"
        assert store.query_count(query="BossLayer") == 1
        assert store.query_count(query="SubImpactTag") == 1
    finally:
        store.close()


# -- LIB-13: Connection closed when ensure_schema raises ---------------------


def test_connection_closed_when_ensure_schema_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "fail_schema.sqlite3"
    closed_flags: list[bool] = []
    real_open = open_connection

    class _TrackedConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner
            self._idx = len(closed_flags)
            closed_flags.append(False)

        def close(self) -> None:
            closed_flags[self._idx] = True
            self._inner.close()

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

    monkeypatch.setattr(
        scanner_mod, "open_connection", lambda p, **kw: _TrackedConn(real_open(p, **kw))
    )
    monkeypatch.setattr(
        scanner_mod,
        "ensure_schema",
        lambda _c: (_ for _ in ()).throw(sqlite3.OperationalError("boom scanner")),
    )
    with pytest.raises(sqlite3.OperationalError, match="boom scanner"):
        LibraryScanner(db_path).scan_root(1)
    assert closed_flags == [True]

    monkeypatch.setattr(
        store_mod, "open_connection", lambda p, **kw: _TrackedConn(real_open(p, **kw))
    )
    monkeypatch.setattr(
        store_mod,
        "ensure_schema",
        lambda _c: (_ for _ in ()).throw(sqlite3.OperationalError("boom store")),
    )
    with pytest.raises(sqlite3.OperationalError, match="boom store"):
        LibraryStore(db_path)
    assert closed_flags == [True, True]


# -- LIB-14: Case-only folder & file rename preserves IDs and user state -----


@pytest.mark.skipif(sys.platform != "win32", reason="Windows case-insensitive filesystem test")
def test_case_only_rename_preserves_ids_metadata_collections_and_peaks(tmp_path: Path) -> None:
    root_dir = tmp_path / "case_lib"
    kick = root_dir / "SFX" / "Sub" / "Kick.wav"
    snare = root_dir / "SFX" / "Sub" / "Snare.wav"
    _write_wav(kick, frames=1600)
    _write_wav(snare, frames=1600)

    db_path = tmp_path / "case.sqlite3"
    store = LibraryStore(db_path)
    scanner = LibraryScanner(db_path)
    try:
        root = store.add_root(root_dir)
        assert scanner.scan_root(root.id).added == 2
        by_name = {f.filename: f for f in store.query_page(offset=0, limit=10)}
        kick_orig = by_name["Kick.wav"]
        snare_orig = by_name["Snare.wav"]
        sfx_folder = next(f for f in store.list_folders(root.id, None) if f.name == "SFX")
        sub_folder = next(f for f in store.list_folders(root.id, sfx_folder.id) if f.name == "Sub")

        store.set_favorites([kick_orig.id], True)
        store.set_note(kick_orig.id, "case note")
        store.update_file_metadata(kick_orig.id, {"notes": "dirty case"})
        coll = store.create_collection("CaseColl")
        store.add_folder_to_collection(coll.id, root.id, sfx_folder.id, sfx_folder.rel_path)
        store.add_folder_to_collection(coll.id, root.id, sub_folder.id, sub_folder.rel_path)
        store.add_files_to_collection(coll.id, [kick_orig.id])
        peaks = compute_file_peaks(kick, points=32, mtime_ns=kick_orig.mtime_ns)
        store.save_cached_peaks(kick_orig.id, kick_orig.mtime_ns, peaks, requested_points=32)

        # Case-only rename: SFX -> sfx, Kick.wav -> kick.wav (same mtime),
        # Snare.wav -> snare.wav (modified mtime/size)
        tmp_sfx = root_dir / "SFX_tmp_ren"
        (root_dir / "SFX").rename(tmp_sfx)
        tmp_sfx.rename(root_dir / "sfx")
        kick_cur = root_dir / "sfx" / "Sub" / "Kick.wav"
        kick_tmp = root_dir / "sfx" / "Sub" / "Kick_tmp.wav"
        kick_new = root_dir / "sfx" / "Sub" / "kick.wav"
        kick_cur.rename(kick_tmp)
        kick_tmp.rename(kick_new)
        os.utime(kick_new, ns=(kick_orig.mtime_ns, kick_orig.mtime_ns))

        snare_cur = root_dir / "sfx" / "Sub" / "Snare.wav"
        snare_tmp = root_dir / "sfx" / "Sub" / "Snare_tmp.wav"
        snare_new = root_dir / "sfx" / "Sub" / "snare.wav"
        snare_cur.rename(snare_tmp)
        snare_tmp.rename(snare_new)
        _write_wav(snare_new, frames=2000)

        rep = scanner.scan_root(root.id)
        assert rep.status == "completed"
        assert rep.removed == 0
        assert rep.added == 0
        assert rep.updated == 2

        fresh_kick = store.get_file(kick_orig.id)
        assert fresh_kick is not None
        assert fresh_kick.rel_path == "sfx/Sub/kick.wav"
        assert fresh_kick.filename == "kick.wav"
        assert fresh_kick.folder_id == sub_folder.id
        assert fresh_kick.favorite is True
        assert fresh_kick.note == "case note"
        assert fresh_kick.is_dirty is True
        assert store.get_cached_peaks(kick_orig.id, fresh_kick.mtime_ns, 32) is not None

        fresh_snare = store.get_file(snare_orig.id)
        assert fresh_snare is not None
        assert fresh_snare.rel_path == "sfx/Sub/snare.wav"
        assert fresh_snare.filename == "snare.wav"

        fresh_sfx = store.get_folder(sfx_folder.id)
        fresh_sub = store.get_folder(sub_folder.id)
        assert fresh_sfx is not None and fresh_sfx.rel_path == "sfx" and fresh_sfx.name == "sfx"
        assert fresh_sub is not None and fresh_sub.rel_path == "sfx/Sub"
        cf_rels = {cf.folder_rel_path for cf in store.list_collection_folders(coll.id)}
        assert cf_rels == {"sfx", "sfx/Sub"}
        assert store.query_count(filters=QueryFilter(collection_id=coll.id)) == 2
        assert store.query_count(query="sfx/Sub/kick.wav") == 1
    finally:
        store.close()


# -- LIB-5: refresh_roots_online cancel never leaves open write transaction --


def test_refresh_roots_online_cancel_leaves_no_open_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d1 = tmp_path / "r1"
    d2 = tmp_path / "r2"
    d1.mkdir()
    d2.mkdir()
    db_path = tmp_path / "online_cancel.sqlite3"
    store = LibraryStore(db_path)
    try:
        store.add_root(d1)
        store.add_root(d2)
        shutil.rmtree(d1)

        import threading

        cancel_ev = threading.Event()
        calls = {"n": 0}
        real_exists = store_mod.safe_path_exists

        def _probe_and_cancel(p):
            calls["n"] += 1
            res = real_exists(p)
            if calls["n"] >= 2:
                cancel_ev.set()
            return res

        monkeypatch.setattr(store_mod, "safe_path_exists", _probe_and_cancel)
        store.refresh_roots_online(cancel_event=cancel_ev)
        assert store._conn().in_transaction is False

        # Another connection can immediately write without database-is-locked
        other = LibraryStore(db_path)
        try:
            coll = other.create_collection("AfterCancelWrite")
            assert coll.name == "AfterCancelWrite"
        finally:
            other.close()
    finally:
        store.close()


# -- LIB-6: relocate_folder conflict safety, dedupe & case-insensitive guard -


def test_relocate_folder_conflicts_case_self_containment_and_no_orphan_root(
    tmp_path: Path,
) -> None:
    root1_dir = tmp_path / "root1"
    root2_dir = tmp_path / "root2"
    _write_wav(root1_dir / "SFX" / "child" / "hit.wav")
    _write_wav(root2_dir / "child" / "hit.wav")

    db_path = tmp_path / "relocate.sqlite3"
    store = LibraryStore(db_path)
    try:
        r1 = store.add_root(root1_dir)
        r2 = store.add_root(root2_dir)
        LibraryScanner(db_path).scan_root(r1.id)
        LibraryScanner(db_path).scan_root(r2.id)

        sfx_folder = next(f for f in store.list_folders(r1.id, None) if f.name == "SFX")

        # 1. Windows case-insensitive self-containment guard
        if sys.platform == "win32":
            sub_target = root1_dir / "SFX" / "sub_inside"
            sub_target.mkdir(parents=True, exist_ok=True)
            lower_target = Path(str(root1_dir) + "\\sfx\\sub_inside")
            with pytest.raises(ValueError, match="自身子目录"):
                store.relocate_folder(r1.id, sfx_folder.id, lower_target)

        # 2. Scenario B conflict pre-check against existing root2
        # (raises ValueError, not IntegrityError)
        with pytest.raises(ValueError, match="已存在同名索引"):
            store.relocate_folder(r1.id, sfx_folder.id, root2_dir)
        assert len(store.list_roots()) == 2

        # 3. Scenario B mid-transaction failure leaves NO orphan root in roots table
        brand_new_dir = tmp_path / "brand_new_target"
        brand_new_dir.mkdir()
        conn = store._conn()
        conn.execute(
            "CREATE TEMP TRIGGER fail_file_move BEFORE UPDATE ON files BEGIN "
            "SELECT RAISE(ABORT, 'simulated_move_failure'); END"
        )
        with pytest.raises(sqlite3.IntegrityError, match="simulated_move_failure"):
            store.relocate_folder(r1.id, sfx_folder.id, brand_new_dir)
        conn.execute("DROP TRIGGER temp.fail_file_move")
        assert len(store.list_roots()) == 2
        assert all(Path(r.path) != brand_new_dir.resolve() for r in store.list_roots())

        # 4. Scenario A collection_folders dedupe merge when target rel_path is already mounted
        coll = store.create_collection("MergeColl")
        store.add_folder_to_collection(coll.id, r1.id, sfx_folder.id, "SFX")
        store.add_folder_to_collection(coll.id, r1.id, None, "SFX_renamed")
        store.add_folder_to_collection(coll.id, r1.id, None, "SFX/child")
        store.add_folder_to_collection(coll.id, r1.id, None, "SFX_renamed/child")
        moved_dir = root1_dir / "SFX_renamed"
        shutil.move(str(root1_dir / "SFX"), str(moved_dir))
        new_rid, new_fid, new_rel, _ = store.relocate_folder(r1.id, sfx_folder.id, moved_dir)
        assert (new_rid, new_fid, new_rel) == (r1.id, sfx_folder.id, "SFX_renamed")
        cfs = store.list_collection_folders(coll.id)
        assert sorted(cf.folder_rel_path for cf in cfs) == ["SFX_renamed", "SFX_renamed/child"]
    finally:
        store.close()


# -- R2-LIB-6: refresh_folder_online recovers offline root -------------------


def test_refresh_folder_online_brings_offline_root_back_online(tmp_path: Path) -> None:
    root_dir = tmp_path / "removable"
    gone_dir = tmp_path / "removable_away"
    _write_wav(root_dir / "sub" / "hit.wav")

    db_path = tmp_path / "recover_root.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(root_dir)
        LibraryScanner(db_path).scan_root(root.id)
        fid = store.query_page(offset=0, limit=5)[0].id

        shutil.move(str(root_dir), str(gone_dir))
        store.refresh_roots_online()
        assert store.get_root(root.id).is_online is False
        assert store.get_file(fid).is_available is False

        shutil.move(str(gone_dir), str(root_dir))
        changed = store.refresh_folder_online(root.id, "sub")
        assert changed is True
        assert store.get_root(root.id).is_online is True
        assert store.get_file(fid).is_available is True
        assert store.query_count(filters=QueryFilter(online_only=True)) == 1
    finally:
        store.close()


# -- LIB-10 & R2-LIB-9: Duplicate primary validation, fallback & boundaries --


def test_duplicate_primary_validation_hidden_fallback_and_group_boundary_limit(
    tmp_path: Path,
) -> None:
    lib_dir = tmp_path / "dups"
    g1_a = lib_dir / "g1" / "a1.wav"
    g1_b = lib_dir / "g1" / "a2.wav"
    g1_c = lib_dir / "g1" / "a3.wav"
    g2_a = lib_dir / "g2" / "b1.wav"
    g2_b = lib_dir / "g2" / "b2.wav"
    _write_wav(g1_a, frames=1600, freq=220.0)
    shutil.copy2(g1_a, g1_b)
    shutil.copy2(g1_a, g1_c)
    _write_wav(g2_a, frames=2000, freq=550.0)
    shutil.copy2(g2_a, g2_b)

    db_path = tmp_path / "dups.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(lib_dir)
        LibraryScanner(db_path).scan_root(root.id)
        rep = DuplicateScanner(db_path).scan("exact")
        assert rep.groups_found == 2

        rows_all = store.list_duplicate_rows("exact", include_hidden=True)
        g1_rows = [r for r in rows_all if r.group_size == 3]
        g2_rows = [r for r in rows_all if r.group_size == 2]
        assert len(g1_rows) == 3 and len(g2_rows) == 2
        g1_id = g1_rows[0].group_id
        g1_primary = next(r for r in g1_rows if r.is_primary)
        g1_others = [r for r in g1_rows if not r.is_primary]

        # R2-LIB-9: invalid / cross-group / hidden targets must NOT clear primary
        assert store.set_duplicate_primary(g1_id, 999999) is False
        assert store.set_duplicate_primary(g1_id, g2_rows[0].file.id) is False
        store.hide_files([g1_others[0].file.id])
        assert store.set_duplicate_primary(g1_id, g1_others[0].file.id) is False
        store.unhide_files()
        after_invalid = [
            r
            for r in store.list_duplicate_rows("exact", include_hidden=True)
            if r.group_id == g1_id
        ]
        assert sum(1 for r in after_invalid if r.is_primary) == 1
        assert next(r for r in after_invalid if r.is_primary).file.id == g1_primary.file.id

        # LIB-10 (1 & 2): hiding primary preserves 1 fallback copy in summary and bulk hide
        store.hide_files([g1_primary.file.id])
        groups, tot, redundant, reclaim = store.duplicate_summary("exact")
        assert (groups, tot, redundant) == (2, 4, 2)
        expected_reclaim = g1_others[1].file.size_bytes + g2_rows[1].file.size_bytes
        assert reclaim == expected_reclaim

        # LIB-10 (3): list_duplicate_rows respects full group boundaries & visible totals
        lim1_vis = store.list_duplicate_rows("exact", include_hidden=False, limit=1)
        assert len(lim1_vis) == 2  # Never 0, never half a group!
        assert all(r.group_size == 2 for r in lim1_vis)
        assert all(r.total_bytes == sum(x.file.size_bytes for x in lim1_vis) for r in lim1_vis)
        assert sum(1 for r in lim1_vis if r.is_primary) == 1

        # hide_all_non_primary_duplicates keeps 1 visible member per group
        # even when primary is hidden
        hidden_now = store.hide_all_non_primary_duplicates("exact")
        assert hidden_now == 2
        vis_g1 = [
            f
            for f in store.query_page(offset=0, limit=10)
            if f.id in {r.file.id for r in g1_rows}
        ]
        assert len(vis_g1) == 1  # Never 0!

        # Unhide all & check include_hidden=True limit boundary (never truncates 3-row group to 2)
        store.unhide_files()
        lim2_all = store.list_duplicate_rows("exact", include_hidden=True, limit=2)
        assert len(lim2_all) == 3
        assert all(r.group_size == 3 for r in lim2_all)

        lim4_all = store.list_duplicate_rows("exact", include_hidden=True, limit=4)
        assert len(lim4_all) == 3  # Stops before splitting 2-member group 2

        lim5_all = store.list_duplicate_rows("exact", include_hidden=True, limit=5)
        assert len(lim5_all) == 5
    finally:
        store.close()


# -- LIB-8, R2-LIB-10, R2-LIB-15: DuplicateScanner resilience ----------------


def test_duplicate_scanner_reuse_oserror_fk_safety_and_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib_dir = tmp_path / "dup_resilience"
    # Create 60 groups * 3 equal-size files (180 candidates total)
    for g in range(60):
        base = lib_dir / f"grp_{g:02d}" / "a.wav"
        _write_wav(base, frames=800, freq=200.0 + g * 7.0)
        shutil.copy2(base, lib_dir / f"grp_{g:02d}" / "b.wav")
        shutil.copy2(base, lib_dir / f"grp_{g:02d}" / "c.wav")

    db_path = tmp_path / "dup_resilience.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(lib_dir)
        assert LibraryScanner(db_path).scan_root(root.id).added == 180

        # R2-LIB-10(b) + R2-LIB-15: progress updates fire inside bucket loop, cancel works,
        # and reusing the SAME scanner instance after cancel succeeds cleanly.
        scanner = DuplicateScanner(db_path)
        cancel_progress: list[DuplicateProgress] = []

        def _cancel_mid(p: DuplicateProgress) -> None:
            cancel_progress.append(p)
            if p.stage == "hashing":
                scanner.cancel()

        rep_cancel = scanner.scan("exact", on_progress=_cancel_mid)
        assert rep_cancel.status == "cancelled"
        assert any(p.stage == "hashing" and 0 < p.scanned < 180 for p in cancel_progress)

        # Reuse same instance without reconstructing (R2-LIB-15)
        full_progress: list[DuplicateProgress] = []
        rep_full = scanner.scan("exact", on_progress=full_progress.append)
        assert rep_full.status == "done"
        assert rep_full.groups_found == 60
        hashing_steps = [p.scanned for p in full_progress if p.stage == "hashing"]
        assert any(0 < s < 180 for s in hashing_steps)
        assert hashing_steps[-1] == 180

        # LIB-8: Path.is_file raising OSError for one group skips gracefully
        real_is_file = Path.is_file

        def _flaky_is_file(self: Path) -> bool:
            if self.parent.name == "grp_00":
                raise OSError("Simulated offline share")
            return real_is_file(self)

        monkeypatch.setattr(Path, "is_file", _flaky_is_file)
        rep_err = scanner.scan("exact")
        assert rep_err.status == "done"
        assert rep_err.groups_found == 59
        monkeypatch.setattr(Path, "is_file", real_is_file)

        # R2-LIB-10(a): concurrent file deletion during hashing never triggers FK error
        deleted_once = {"done": False}
        grp01_ids = [
            f.id
            for f in store.query_page(offset=0, limit=200)
            if f.rel_path.startswith("grp_01/")
        ]
        assert len(grp01_ids) == 3

        def _delete_concurrently(p: DuplicateProgress) -> None:
            if p.stage == "hashing" and not deleted_once["done"]:
                deleted_once["done"] = True
                # Delete 2 of 3 members in grp_01 so grp_01 drops below 2 live members
                conn = store._conn()
                with conn:
                    conn.execute(
                        "DELETE FROM files WHERE id IN (?, ?)",
                        (grp01_ids[0], grp01_ids[1]),
                    )

        rep_fk = scanner.scan("exact", on_progress=_delete_concurrently)
        assert rep_fk.status == "done"
        assert rep_fk.groups_found == 59
    finally:
        store.close()


# -- R2-LIB-5, R2-LIB-7, R2-LIB-11: Store query hardening --------------------


def test_collection_with_over_1000_mounted_folders_does_not_hit_depth_limit(
    tmp_path: Path,
) -> None:
    root_dir = tmp_path / "huge_coll"
    _write_wav(root_dir / "dir_0500" / "target.wav")
    _write_wav(root_dir / "other" / "outside.wav")

    db_path = tmp_path / "huge_coll.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(root_dir)
        LibraryScanner(db_path).scan_root(root.id)
        coll = store.create_collection("ManyMounts")
        conn = store._conn()
        with conn:
            conn.executemany(
                "INSERT INTO collection_folders"
                "(collection_id, root_id, folder_id, folder_rel_path, label, sort_order, added_at) "
                "VALUES (?, ?, NULL, ?, ?, 0, 1.0)",
                [(coll.id, root.id, f"dir_{i:04d}", f"dir_{i:04d}") for i in range(1050)],
            )
        filt = QueryFilter(collection_id=coll.id)
        assert store.query_count(filters=filt) == 1
        rows = store.query_page(offset=0, limit=10, filters=filt)
        assert [r.filename for r in rows] == ["target.wav"]
    finally:
        store.close()


def test_absolute_path_query_with_casefold_expanding_unicode_root(tmp_path: Path) -> None:
    root_dir = tmp_path / "Straße"
    wav_path = root_dir / "kick.wav"
    _write_wav(wav_path)

    db_path = tmp_path / "unicode_abs.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(root_dir)
        LibraryScanner(db_path).scan_root(root.id)

        exact_q = str(wav_path)
        assert [r.filename for r in store.query_page(offset=0, limit=10, query=exact_q)] == [
            "kick.wav"
        ]
        # Also test uppercase STRASSE (different char length from Straße)
        upper_q = exact_q.replace("Straße", "STRASSE")
        assert [r.filename for r in store.query_page(offset=0, limit=10, query=upper_q)] == [
            "kick.wav"
        ]
    finally:
        store.close()


def test_query_count_and_total_file_count_bypass_stale_cache_while_scanning(
    tmp_path: Path,
) -> None:
    root_dir = tmp_path / "scanning_root"
    _write_wav(root_dir / "a.wav")

    db_path = tmp_path / "scanning_count.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(root_dir)
        LibraryScanner(db_path).scan_root(root.id)
        assert store.total_file_count() == 1
        assert store.query_count(root_id=root.id) == 1

        # Simulate active rescan: status='scanning', stale roots.file_count=1, actual files=3
        conn = store._conn()
        with conn:
            conn.execute("UPDATE roots SET status = 'scanning' WHERE id = ?", (root.id,))
            conn.executemany(
                "INSERT INTO files(root_id, folder_id, rel_path, filename, ext, size_bytes, "
                "mtime_ns, duration_sec, sample_rate, channels, bit_depth, package, description, "
                "embedded_text) VALUES "
                "(?, NULL, ?, ?, 'wav', 100, 1, 0.5, 16000, 1, 16, 'p', '', '')",
                [(root.id, "b.wav", "b.wav"), (root.id, "c.wav", "c.wav")],
            )

        assert store.total_file_count() == 3
        assert store.query_count(root_id=root.id) == 3
        total = store.query_count(root_id=root.id)
        last_page = store.query_page(
            offset=2,
            limit=1,
            root_id=root.id,
            sort_column="filename",
            sort_asc=True,
            total_count=total,
        )
        assert [r.filename for r in last_page] == ["c.wav"]
    finally:
        store.close()


# -- Phase 1 polish regressions ----------------------------------------------


def test_scanner_windows_cached_stat_unplug_early_stops_without_deleting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When DirEntry.stat() succeeds from cache after unplug, inspect failure early-stops."""
    root_dir = tmp_path / "ext_cached_stat"
    _write_wav(root_dir / "existing_keep.wav")
    _write_wav(root_dir / "other_sub" / "also_keep.wav")

    db_path = tmp_path / "cached_stat_unplug.sqlite3"
    store = LibraryStore(db_path)
    scanner = LibraryScanner(db_path)
    try:
        root = store.add_root(root_dir)
        assert scanner.scan_root(root.id).added == 2

        # Add 60 new files in a single directory so scandir caches all entries before unplug.
        big_dir = root_dir / "big_batch"
        for i in range(60):
            _write_wav(big_dir / f"new_{i:03d}.wav")

        real_inspect = scanner_mod._inspect_audio_file
        unplugged = {"flag": False}
        big_inspect_calls = {"n": 0}

        def _inspect_with_unplug(path: Path, **kwargs):
            if path.parent.name == "big_batch":
                big_inspect_calls["n"] += 1
                if big_inspect_calls["n"] >= 3:
                    unplugged["flag"] = True
                    return None
            return real_inspect(path, **kwargs)

        monkeypatch.setattr(scanner_mod, "_inspect_audio_file", _inspect_with_unplug)
        monkeypatch.setattr(
            scanner_mod,
            "safe_path_exists",
            lambda p: False if unplugged["flag"] else store_mod.safe_path_exists(p),
        )

        rep = scanner.scan_root(root.id)
        assert rep.status == "offline"
        assert rep.removed == 0
        # Must early-stop right on the 3rd file instead of spinning through all 60 entries.
        assert big_inspect_calls["n"] == 3
        refreshed = store.get_root(root.id)
        assert refreshed is not None
        assert refreshed.is_online is False and refreshed.status == "offline"
        all_names = {f.filename for f in store.query_page(offset=0, limit=100)}
        assert {"existing_keep.wav", "also_keep.wav"}.issubset(all_names)
    finally:
        store.close()


def test_scanner_corrupt_new_file_online_leaves_no_dirty_row_and_keeps_existing(
    tmp_path: Path,
) -> None:
    root_dir = tmp_path / "corrupt_online"
    _write_wav(root_dir / "good.wav")
    db_path = tmp_path / "corrupt_online.sqlite3"
    store = LibraryStore(db_path)
    scanner = LibraryScanner(db_path)
    try:
        root = store.add_root(root_dir)
        assert scanner.scan_root(root.id).added == 1

        # Add an unreadable corrupt new WAV while disk remains online.
        (root_dir / "broken_new.wav").write_bytes(b"NOT_A_VALID_WAV")
        rep = scanner.scan_root(root.id)
        assert rep.status == "completed"
        assert rep.errors == 1
        assert rep.added == 0
        assert rep.removed == 0
        assert [f.filename for f in store.query_page(offset=0, limit=10)] == ["good.wav"]
    finally:
        store.close()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows case-insensitive filesystem test")
def test_parent_case_rename_cascades_atomically_on_early_cancel_and_subdir_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root_dir = tmp_path / "case_cascade"
    _write_wav(root_dir / "root_trigger.wav")
    _write_wav(root_dir / "PackA" / "top.wav")
    _write_wav(root_dir / "PackA" / "Sub1" / "mid.wav")
    _write_wav(root_dir / "PackA" / "Sub1" / "Deep" / "leaf.wav")

    db_path = tmp_path / "case_cascade.sqlite3"
    store = LibraryStore(db_path)
    scanner = LibraryScanner(db_path)
    try:
        root = store.add_root(root_dir)
        assert scanner.scan_root(root.id).added == 4

        pack_folder = next(f for f in store.list_folders(root.id, None) if f.name == "PackA")
        sub_folder = next(
            f for f in store.list_folders(root.id, pack_folder.id) if f.name == "Sub1"
        )
        deep_folder = next(
            f for f in store.list_folders(root.id, sub_folder.id) if f.name == "Deep"
        )
        coll = store.create_collection("CascadeColl")
        store.add_folder_to_collection(coll.id, root.id, pack_folder.id, "PackA")
        store.add_folder_to_collection(coll.id, root.id, sub_folder.id, "PackA/Sub1")
        store.add_folder_to_collection(coll.id, root.id, deep_folder.id, "PackA/Sub1/Deep")
        # Also insert a pre-existing lowercase duplicate mount to exercise dedupe merge.
        conn = store._conn()
        with conn:
            conn.execute(
                "INSERT INTO collection_folders"
                "(collection_id, root_id, folder_id, folder_rel_path, label, sort_order, added_at) "
                "VALUES (?, ?, NULL, 'packa/Sub1', 'Sub1', 0, 1.0)",
                (coll.id, root.id),
            )

        # Case-only rename parent directory: PackA -> packa
        tmp_dir = root_dir / "PackA_tmp_ren"
        (root_dir / "PackA").rename(tmp_dir)
        tmp_dir.rename(root_dir / "packa")

        # Scenario 1: cancel right after root-level folder rename (before entering packa/).
        def _cancel_after_root_file(p) -> None:
            if p.scanned >= 1:
                scanner.cancel()

        rep_cancel = scanner.scan_root(root.id, on_progress=_cancel_after_root_file)
        assert rep_cancel.status == "cancelled"

        # All descendants must already be visible under the new casing via store range queries.
        assert store.query_count(root_id=root.id, folder_rel_path="packa") == 3
        page_files = {
            f.rel_path
            for f in store.query_page(
                offset=0, limit=10, root_id=root.id, folder_rel_path="packa"
            )
        }
        assert page_files == {
            "packa/top.wav",
            "packa/Sub1/mid.wav",
            "packa/Sub1/Deep/leaf.wav",
        }
        assert store.query_count(root_id=root.id, folder_rel_path="packa/Sub1") == 2
        assert store.query_count(query="packa/Sub1/Deep/leaf.wav") == 1
        assert store.query_count(filters=QueryFilter(collection_id=coll.id)) == 3
        cf_map = {cf.folder_rel_path: cf.folder_id for cf in store.list_collection_folders(coll.id)}
        assert cf_map == {
            "packa": pack_folder.id,
            "packa/Sub1": sub_folder.id,
            "packa/Sub1/Deep": deep_folder.id,
        }

        # Scenario 2: rename packa -> PACKA and fail os.scandir on Sub1; files stay visible & safe.
        (root_dir / "packa").rename(tmp_dir)
        tmp_dir.rename(root_dir / "PACKA")
        real_scandir = os.scandir

        def _fail_sub1(path):
            if Path(path).name == "Sub1":
                raise PermissionError("Simulated ACL error on Sub1")
            return real_scandir(path)

        monkeypatch.setattr(scanner_mod.os, "scandir", _fail_sub1)
        rep_err = scanner.scan_root(root.id)
        assert rep_err.status == "completed"
        assert rep_err.errors == 1
        assert rep_err.removed == 0
        assert store.query_count(root_id=root.id, folder_rel_path="PACKA") == 3
        assert store.query_count(root_id=root.id, folder_rel_path="PACKA/Sub1") == 2
        assert store.query_count(query="PACKA/Sub1/Deep/leaf.wav") == 1
        assert store.query_count(filters=QueryFilter(collection_id=coll.id)) == 3

        # Scenario 3: full clean rescan hits fast path (0 case-rename DB writes needed).
        monkeypatch.setattr(scanner_mod.os, "scandir", real_scandir)
        rename_flush_calls = {"n": 0}
        real_flush_renames = scanner_mod._flush_case_renames

        def _spy_flush_renames(*args, **kwargs):
            rename_flush_calls["n"] += 1
            return real_flush_renames(*args, **kwargs)

        monkeypatch.setattr(scanner_mod, "_flush_case_renames", _spy_flush_renames)
        rep_fast = scanner.scan_root(root.id)
        assert rep_fast.status == "completed"
        assert rep_fast.updated == 0
        assert rep_fast.skipped == 4
        assert rename_flush_calls["n"] == 0
    finally:
        store.close()


def test_failure_protection_index_scales_linearly_and_protects_ancestors_and_descendants(
    tmp_path: Path,
) -> None:
    failed_prefixes = {f"Pack_{i:03d}/Sub/Blocked" for i in range(500)}
    failed_rel_paths = {f"Single_{i:03d}/item.wav" for i in range(500)}

    files_to_check = [f"pack_{i % 500:03d}/sub/blocked/leaf_{i}.wav" for i in range(4000)]
    files_to_check += [f"single_{i % 500:03d}/item.wav" for i in range(1000)]
    files_to_check += [f"pack_{i % 500:03d}/sub/blocked2/other_{i}.wav" for i in range(2500)]
    files_to_check += [f"unrelated_{i % 500:03d}/clean/file_{i}.wav" for i in range(2500)]

    t0 = time.perf_counter()
    idx = _FailureProtectionIndex.build(
        failed_prefixes, failed_rel_paths, case_insensitive=True
    )
    file_hits = sum(1 for rp in files_to_check if idx.is_file_protected(rp))
    elapsed = time.perf_counter() - t0

    assert file_hits == 5000
    assert elapsed < 1.5

    # Verify folder protection covers exact, ancestor, and descendant while excluding lookalikes.
    assert idx.is_folder_protected("pack_042") is True  # ancestor of prefix
    assert idx.is_folder_protected("PACK_042/sub") is True  # ancestor of prefix
    assert idx.is_folder_protected("pack_042/SUB/blocked") is True  # exact match
    assert idx.is_folder_protected("pack_042/sub/blocked/deep/child") is True  # descendant
    assert idx.is_folder_protected("single_010") is True  # ancestor of failed_rel_path
    assert idx.is_folder_protected("pack_042/sub/blocked2") is False  # sibling lookalike
    assert idx.is_folder_protected("unrelated_001") is False

    # End-to-end DB verification through _recompute_counts(prune_empty=True).
    db_path = tmp_path / "prot_counts.sqlite3"
    conn = open_connection(db_path)
    try:
        ensure_schema(conn)
        conn.execute("INSERT INTO roots(path, label) VALUES ('C:/SFX', 'SFX')")
        with conn:
            f_anc = _insert_folder(conn, 1, None, "Pack_001", "Pack_001")
            f_mid = _insert_folder(conn, 1, f_anc, "Pack_001/Sub", "Sub")
            f_exact = _insert_folder(conn, 1, f_mid, "Pack_001/Sub/Blocked", "Blocked")
            _insert_folder(conn, 1, f_exact, "Pack_001/Sub/Blocked/Child", "Child")
            _insert_folder(conn, 1, f_mid, "Pack_001/Sub/Blocked2", "Blocked2")
            _insert_folder(conn, 1, None, "Empty_Unrelated", "Empty_Unrelated")
        _recompute_counts(
            conn,
            1,
            prune_empty=True,
            protected_prefixes={"pack_001/sub/blocked"},
            case_insensitive=True,
        )
        remaining = {
            str(r["rel_path"])
            for r in conn.execute("SELECT rel_path FROM folders WHERE root_id = 1").fetchall()
        }
        assert remaining == {
            "Pack_001",
            "Pack_001/Sub",
            "Pack_001/Sub/Blocked",
            "Pack_001/Sub/Blocked/Child",
        }
    finally:
        conn.close()


def test_flush_case_renames_and_batch_skip_duplicate_case_conflicts_without_aborting(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "dup_case_conflict.sqlite3"
    conn = open_connection(db_path)
    try:
        ensure_schema(conn)
        conn.execute("INSERT INTO roots(path, label) VALUES ('C:/SFX', 'SFX')")
        with conn:
            folder_id = _insert_folder(conn, 1, None, "dir", "dir")
            cur1 = conn.execute(
                "INSERT INTO files(root_id, folder_id, rel_path, filename, ext, size_bytes, "
                "mtime_ns, duration_sec, sample_rate, channels, bit_depth, package, description, "
                "embedded_text) VALUES (1, ?, 'dir/Kick.wav', 'Kick.wav', 'wav', 100, 1, "
                "0.5, 16000, 1, 16, 'dir', 'orig_upper', '')",
                (folder_id,),
            )
            id_upper = int(cur1.lastrowid)
            cur2 = conn.execute(
                "INSERT INTO files(root_id, folder_id, rel_path, filename, ext, size_bytes, "
                "mtime_ns, duration_sec, sample_rate, channels, bit_depth, package, description, "
                "embedded_text) VALUES (1, ?, 'dir/kick.wav', 'kick.wav', 'wav', 100, 1, "
                "0.5, 16000, 1, 16, 'dir', 'existing_lower', '')",
                (folder_id,),
            )
            id_lower = int(cur2.lastrowid)
            cur3 = conn.execute(
                "INSERT INTO files(root_id, folder_id, rel_path, filename, ext, size_bytes, "
                "mtime_ns, duration_sec, sample_rate, channels, bit_depth, package, description, "
                "embedded_text) VALUES (1, ?, 'dir/Snare.wav', 'Snare.wav', 'wav', 100, 1, "
                "0.5, 16000, 1, 16, 'dir', 'snare_desc', '')",
                (folder_id,),
            )
            id_snare = int(cur3.lastrowid)
            cur4 = conn.execute(
                "INSERT INTO files(root_id, folder_id, rel_path, filename, ext, size_bytes, "
                "mtime_ns, duration_sec, sample_rate, channels, bit_depth, package, description, "
                "embedded_text) VALUES (1, ?, 'dir/Hat.wav', 'Hat.wav', 'wav', 100, 1, "
                "0.5, 16000, 1, 16, 'dir', 'hat_old', '')",
                (folder_id,),
            )
            id_hat = int(cur4.lastrowid)

        # 1. _flush_case_renames skips conflicting id_upper -> dir/kick.wav, commits id_snare.
        _flush_case_renames(
            conn,
            1,
            [
                (id_upper, folder_id, "dir/kick.wav", "kick.wav"),
                (id_snare, folder_id, "dir/snare.wav", "snare.wav"),
            ],
        )
        rows = {
            int(r["id"]): str(r["rel_path"])
            for r in conn.execute("SELECT id, rel_path FROM files").fetchall()
        }
        assert rows[id_upper] == "dir/Kick.wav"
        assert rows[id_lower] == "dir/kick.wav"
        assert rows[id_snare] == "dir/snare.wav"

        # 2. _flush_batch also skips conflicting id_upper -> dir/kick.wav, commits id_hat.
        _flush_batch(
            conn,
            [
                _ScannedFile(
                    existing_id=id_upper,
                    root_id=1,
                    folder_id=folder_id,
                    rel_path="dir/kick.wav",
                    filename="kick.wav",
                    ext="wav",
                    size_bytes=120,
                    mtime_ns=2,
                    duration_sec=0.6,
                    sample_rate=16000,
                    channels=1,
                    bit_depth=16,
                    package="dir",
                    description="conflict_should_skip",
                    embedded_text="conflict_should_skip",
                    bext_json="{}",
                    ixml_json="{}",
                    indexed_at=2.0,
                    fields=[],
                ),
                _ScannedFile(
                    existing_id=id_hat,
                    root_id=1,
                    folder_id=folder_id,
                    rel_path="dir/hat.wav",
                    filename="hat.wav",
                    ext="wav",
                    size_bytes=140,
                    mtime_ns=3,
                    duration_sec=0.7,
                    sample_rate=16000,
                    channels=1,
                    bit_depth=16,
                    package="dir",
                    description="hat_updated",
                    embedded_text="hat_updated",
                    bext_json="{}",
                    ixml_json="{}",
                    indexed_at=3.0,
                    fields=[],
                ),
            ],
        )
        by_id = {
            int(r["id"]): (str(r["rel_path"]), str(r["description"]))
            for r in conn.execute("SELECT id, rel_path, description FROM files").fetchall()
        }
        assert by_id[id_upper] == ("dir/Kick.wav", "orig_upper")
        assert by_id[id_lower] == ("dir/kick.wav", "existing_lower")
        assert by_id[id_hat] == ("dir/hat.wav", "hat_updated")
    finally:
        conn.close()


def test_duplicate_scanner_name_duration_notifies_paused_progress(tmp_path: Path) -> None:
    lib_dir = tmp_path / "dup_name_pause"
    _write_wav(lib_dir / "a" / "impact_hit.wav", frames=1600)
    _write_wav(lib_dir / "b" / "Impact_Hit.wav", frames=1600)
    _write_wav(lib_dir / "a" / "whoosh.wav", frames=2000)
    _write_wav(lib_dir / "b" / "WHOOSH.wav", frames=2000)

    db_path = tmp_path / "dup_name_pause.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(lib_dir)
        assert LibraryScanner(db_path).scan_root(root.id).added == 4

        scanner = DuplicateScanner(db_path)
        events: list[DuplicateProgress] = []
        paused_once = {"done": False}

        def _on_progress(p: DuplicateProgress) -> None:
            events.append(p)
            if p.stage == "clustering" and not paused_once["done"]:
                paused_once["done"] = True
                scanner.pause()
            elif p.stage == "paused":
                scanner.resume()

        rep = scanner.scan("name_duration", on_progress=_on_progress)
        assert rep.status == "done"
        assert rep.groups_found == 2
        paused_events = [p for p in events if p.stage == "paused"]
        assert len(paused_events) == 1
        assert paused_events[0].mode == "name_duration"
        assert paused_events[0].total == 4
        assert paused_events[0].message == "查重已暂停"
    finally:
        store.close()
