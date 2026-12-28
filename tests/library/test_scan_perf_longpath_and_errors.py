"""Behavioral regression tests for SQLite stat1 health, AI index prepare phase,
Windows extended-length (>260 char) paths, and persistent scan error management.
"""

from __future__ import annotations

import csv
import os
import shutil
import sqlite3
import struct
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from audiosearch.ai.indexer import IndexProgress, VectorIndexer
from audiosearch.audioio.decode import open_audio_file
from audiosearch.audioio.wav import read_wav_info
from audiosearch.catalog.embedded import read_embedded_metadata
from audiosearch.fs_paths import (
    EXTENDED_PATH_THRESHOLD,
    is_extended_path,
    safe_open,
    safe_path_exists,
    strip_extended_prefix,
    to_fs_path,
    to_win32_extended_path,
)
from audiosearch.library.batch_rename import execute_batch_rename, undo_rename_batch
from audiosearch.library.metadata_writer import execute_write_back, undo_write_batch
from audiosearch.library.scanner import LibraryScanner
from audiosearch.library.schema import (
    SCHEMA_USER_VERSION,
    is_natural_sort_indexed,
    is_sqlite_stat1_truncated,
    open_connection,
)
from audiosearch.library.store import LibraryStore, QueryFilter


def _build_wav_bytes(
    *,
    sr: int = 48000,
    nframes: int = 480,
    bext_description: str | None = None,
) -> bytes:
    pcm = b"\x00\x00" * nframes
    fmt = struct.pack("<HHIIHH", 1, 1, sr, sr * 2, 2, 16)
    chunks = [b"fmt " + struct.pack("<I", len(fmt)) + fmt]
    if bext_description is not None:
        desc_raw = bext_description.encode("ascii", errors="ignore")[:256].ljust(256, b"\x00")
        bext_body = desc_raw + b"\x00" * (602 - 256)
        chunks.append(b"bext" + struct.pack("<I", len(bext_body)) + bext_body)
    chunks.append(b"data" + struct.pack("<I", len(pcm)) + pcm)
    payload = b"WAVE" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(payload)) + payload


def _write_wav(path: Path, *, bext_description: str | None = None) -> Path:
    raw = _build_wav_bytes(bext_description=bext_description)
    if os.name == "nt" and len(str(path)) >= EXTENDED_PATH_THRESHOLD:
        os.makedirs(to_win32_extended_path(path.parent), exist_ok=True)
        with safe_open(path, "wb") as fh:
            fh.write(raw)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return path


def _fts_range_delete_plan(conn: sqlite3.Connection) -> str:
    rows = conn.execute(
        "EXPLAIN QUERY PLAN DELETE FROM files_fts_data WHERE id >= ? AND id <= ?",
        (100, 200),
    ).fetchall()
    return " | ".join(str(r[3]) for r in rows)


# ---------------------------------------------------------------------------
# 1. SQLite sqlite_stat1 health, FTS5 query plan, and query anti-degradation
# ---------------------------------------------------------------------------
def test_empty_db_analyze_never_poisons_fts_plan(tmp_path: Path) -> None:
    db_path = tmp_path / "empty.sqlite3"
    store = LibraryStore(db_path)
    try:
        assert store.run_analyze_if_needed(force=False) is False
        assert store.run_analyze_if_needed(force=True) is False
        conn = store._conn()
        plan = _fts_range_delete_plan(conn)
        assert "USING INTEGER PRIMARY KEY" in plan
        assert "SCAN files_fts_data" not in plan
    finally:
        store.close()


def test_scanner_repairs_poisoned_fts_stat1_and_refreshes_on_milestones(tmp_path: Path) -> None:
    db_path = tmp_path / "poisoned_fts.sqlite3"
    sfx_dir = tmp_path / "sfx_1100"
    sfx_dir.mkdir()

    # Pre-seed an empty DB and deliberately poison sqlite_stat1 exactly like v0.4.0 did.
    store = LibraryStore(db_path)
    root = store.add_root(sfx_dir)
    conn = store._conn()
    conn.execute("ANALYZE")
    conn.commit()
    poisoned_plan = _fts_range_delete_plan(conn)
    assert "SCAN files_fts_data" in poisoned_plan
    store.close()

    # Create 1,100 tiny WAV files to cross the 1,000-row FTS stat refresh milestone.
    wav_bytes = _build_wav_bytes(nframes=48)
    for i in range(1100):
        (sfx_dir / f"sfx_metal_hit_{i:04d}.wav").write_bytes(wav_bytes)

    report = LibraryScanner(db_path).scan_root(root.id)
    assert report.status == "completed"
    assert report.added == 1100
    assert report.errors == 0

    check_conn = open_connection(db_path)
    try:
        row = check_conn.execute(
            "SELECT stat FROM sqlite_stat1 WHERE tbl = 'files_fts_data'"
        ).fetchone()
        assert row is not None
        assert int(str(row[0]).split()[0]) >= 10
        plan_after = _fts_range_delete_plan(check_conn)
        assert "USING INTEGER PRIMARY KEY" in plan_after
        assert "SCAN files_fts_data" not in plan_after
    finally:
        check_conn.close()


def test_truncated_analysis_limit_stat1_auto_repaired_and_queries_avoid_temp_btree(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "truncated_stat1.sqlite3"
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    root_a.mkdir()
    root_b.mkdir()

    store = LibraryStore(db_path)
    try:
        ra = store.add_root(root_a)
        rb = store.add_root(root_b)
        conn = store._conn()
        with conn:
            rows = [
                (
                    ra.id if i < 520 else rb.id,
                    None,
                    f"f_{i:04d}.wav",
                    f"f_{i:04d}.wav",
                    f"f_{i:04d}.wav",
                    f"f_{i:04d}.wav",
                    "wav",
                    1024,
                    i + 1,
                    1.0,
                    48000,
                    2,
                    16,
                    "Pack",
                    "desc",
                    "",
                    "{}",
                    "{}",
                    1,
                    1.0,
                )
                for i in range(560)
            ]
            conn.executemany(
                """
                INSERT INTO files(
                    root_id, folder_id, rel_path, filename, filename_nat, rel_path_nat,
                    ext, size_bytes, mtime_ns, duration_sec, sample_rate, channels,
                    bit_depth, package, description, embedded_text, bext_json, ixml_json,
                    is_available, indexed_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                rows,
            )
            conn.execute("UPDATE roots SET file_count = 520 WHERE id = ?", (ra.id,))
            conn.execute("UPDATE roots SET file_count = 40 WHERE id = ?", (rb.id,))

        # Run real ANALYZE then inject legacy PRAGMA analysis_limit=1000 poisoned stats.
        conn.execute("ANALYZE")
        conn.execute(
            "UPDATE sqlite_stat1 SET stat = '500000 1001 19' "
            "WHERE tbl = 'files' AND idx = 'idx_files_root_folder'"
        )
        conn.commit()
        conn.execute("ANALYZE sqlite_master")
        assert is_sqlite_stat1_truncated(conn) is True

        # Even while sqlite_stat1 is poisoned, iter_files_for_indexing & online_only queries
        # must NEVER fall back to USE TEMP B-TREE FOR ORDER BY.
        for online_only in (True, False):
            batch_ids = [
                r.id
                for batch in store.iter_files_for_indexing(
                    online_only=online_only, batch_size=200
                )
                for r in batch
            ]
            assert len(batch_ids) == 560
            assert batch_ids == sorted(batch_ids)

        # Verify single-table keyset plan with +f.root_id = ? avoids temp B-tree
        plan_idx = conn.execute(
            "EXPLAIN QUERY PLAN SELECT f.* FROM files f "
            "WHERE f.id > ? AND f.is_available = 1 AND +f.root_id = ? "
            "ORDER BY f.id ASC LIMIT ?",
            (100, ra.id, 500),
        ).fetchall()
        plan_idx_txt = " | ".join(str(r[3]) for r in plan_idx)
        assert "USE TEMP B-TREE FOR ORDER BY" not in plan_idx_txt
        assert "USING INTEGER PRIMARY KEY" in plan_idx_txt

        # Verify online_only list query (both all-online and partially-offline) avoids temp sort
        from_where_all, params_all = store._build_id_query_parts(
            query="",
            root_id=None,
            folder_id=None,
            folder_rel_path=None,
            include_subfolders=True,
            sort_column="filename",
            filters=QueryFilter(online_only=True),
        )
        plan_online_all = conn.execute(
            f"EXPLAIN QUERY PLAN SELECT f.id {from_where_all} "
            "ORDER BY f.filename_nat ASC, f.id ASC LIMIT 100",
            params_all,
        ).fetchall()
        assert "USE TEMP B-TREE FOR ORDER BY" not in " | ".join(str(r[3]) for r in plan_online_all)

        with conn:
            conn.execute("UPDATE roots SET is_online = 0 WHERE id = ?", (rb.id,))
        from_where_part, params_part = store._build_id_query_parts(
            query="",
            root_id=None,
            folder_id=None,
            folder_rel_path=None,
            include_subfolders=True,
            sort_column="filename",
            filters=QueryFilter(online_only=True),
        )
        plan_online_part = conn.execute(
            f"EXPLAIN QUERY PLAN SELECT f.id {from_where_part} "
            "ORDER BY f.filename_nat ASC, f.id ASC LIMIT 100",
            params_part,
        ).fetchall()
        assert "USE TEMP B-TREE FOR ORDER BY" not in " | ".join(
            str(r[3]) for r in plan_online_part
        )

        # Auto-heal via run_analyze_if_needed(force=False)
        assert store.run_analyze_if_needed(force=False) is True
        assert is_sqlite_stat1_truncated(conn) is False
    finally:
        store.close()


def test_ai_indexer_prepare_phase_emits_progress_and_supports_pause_cancel(tmp_path: Path) -> None:
    db_path = tmp_path / "ai_prep.sqlite3"
    sfx_dir = tmp_path / "sfx"
    for i in range(4):
        _write_wav(sfx_dir / f"tone_{i}.wav")

    store = LibraryStore(db_path)
    root = store.add_root(sfx_dir)
    store.close()
    assert LibraryScanner(db_path).scan_root(root.id).added == 4

    class _FakeTextEnc:
        def load(self) -> None:
            return None

        def encode_documents(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
            arr = np.ones((len(texts), 512), dtype=np.float32)
            return arr / np.linalg.norm(arr, axis=1, keepdims=True)

    # 1. Normal run emits prepare progress phases before encoding.
    phases: list[tuple[str, str, str]] = []
    indexer = VectorIndexer(db_path, text_encoder=_FakeTextEnc())
    rep = indexer.run(
        text_only=True,
        on_progress=lambda p: phases.append((p.phase, p.status, p.message)),
    )
    assert rep.status == "done"
    assert rep.encoded_text == 4
    assert any(ph == "prepare" and st == "indexing" for ph, st, _ in phases)

    # 2. Pausing and cancelling during prepare immediately reports paused and exits cleanly.
    indexer2 = VectorIndexer(db_path, text_encoder=_FakeTextEnc())
    indexer2.pause()
    paused_seen = threading.Event()
    prep_events: list[IndexProgress] = []

    def _on_p(p: IndexProgress) -> None:
        prep_events.append(p)
        if p.phase == "prepare" and p.status == "paused":
            paused_seen.set()

    result_box: list[object] = []
    t = threading.Thread(
        target=lambda: result_box.append(indexer2.run(text_only=True, on_progress=_on_p)),
        daemon=True,
    )
    t.start()
    assert paused_seen.wait(timeout=3.0)
    indexer2.cancel()
    t.join(timeout=3.0)
    assert not t.is_alive()
    assert result_box and result_box[0].status == "cancelled"


# ---------------------------------------------------------------------------
# 2. Windows extended-length (>260 char) paths end-to-end
# ---------------------------------------------------------------------------
def test_fs_paths_normalization_local_unc_and_strip() -> None:
    if os.name != "nt":
        pytest.skip("Windows-specific extended path semantics")

    short = r"C:\SFX\hit.wav"
    assert to_fs_path(short) == short
    assert to_win32_extended_path(short) == r"\\?\C:\SFX\hit.wav"
    assert strip_extended_prefix(r"\\?\C:\SFX\hit.wav") == short

    long_local = "C:/SFX/" + "/".join(["Segment_" + "x" * 45 for _ in range(6)]) + "/../hit.wav"
    ext_local = to_fs_path(long_local)
    assert is_extended_path(ext_local)
    assert ext_local.startswith("\\\\?\\C:\\")
    assert ".." not in ext_local
    assert "/" not in ext_local
    assert not strip_extended_prefix(ext_local).startswith("\\\\?\\")

    long_unc = (
        "\\\\fileserver\\audio_share\\"
        + "\\".join(["Pack_" + "y" * 45 for _ in range(6)])
        + "\\clip.wav"
    )
    ext_unc = to_fs_path(long_unc)
    assert ext_unc.startswith("\\\\?\\UNC\\fileserver\\audio_share\\")
    assert strip_extended_prefix(ext_unc).startswith("\\\\fileserver\\audio_share\\")


def test_windows_long_path_end_to_end_scan_decode_metadata_write_and_rename(
    tmp_path: Path,
) -> None:
    if os.name != "nt":
        pytest.skip("Windows-specific >260 char path test")

    root_dir = tmp_path / "longroot"
    root_dir.mkdir()
    deep_dir = root_dir
    for seg in (
        "Library_" + "A" * 48,
        "Category_" + "B" * 48,
        "Sub_" + "C" * 48,
        "Deep_" + "D" * 48,
    ):
        deep_dir = deep_dir / seg
    wav_path = deep_dir / ("Long_Filename_Test_" + "E" * 30 + ".wav")
    assert len(str(wav_path)) > 290

    try:
        _write_wav(wav_path, bext_description="Initial Long Path Desc")
        assert safe_path_exists(wav_path)

        db_path = tmp_path / "longpath.sqlite3"
        store = LibraryStore(db_path)
        try:
            root = store.add_root(root_dir)
            rep = LibraryScanner(db_path).scan_root(root.id)
            assert rep.status == "completed"
            assert rep.added == 1
            assert rep.errors == 0
            assert store.scan_error_count() == 0

            # DB must store clean human-readable paths (no \\?\ prefix).
            page = store.query_page(offset=0, limit=10)
            assert len(page) == 1
            rec = page[0]
            assert not rec.root_path.startswith("\\\\?\\")
            assert not rec.rel_path.startswith("\\\\?\\")
            assert rec.description == "Initial Long Path Desc"
            assert rec.sample_rate == 48000

            # Online sync must keep long-path file online.
            store.refresh_root_folders_online(root_id=root.id)
            rec_after_sync = store.get_file(rec.id)
            assert rec_after_sync is not None and rec_after_sync.is_available is True

            # Direct decode, WAV info, and embedded metadata read must work.
            info = read_wav_info(rec.full_path)
            assert info.sample_rate_hz == 48000
            with open_audio_file(rec.full_path) as handle:
                assert int(handle.samplerate) == 48000
                frames = handle.read(128, dtype="float32", always_2d=True)
                assert frames.shape[0] == 128
            meta = read_embedded_metadata(rec.full_path)
            assert meta.description == "Initial Long Path Desc"

            # R5 safe metadata write-back + undo on >290-char WAV.
            store.update_file_metadata(rec.id, {"description": "Updated Long Path Desc"})
            wb = execute_write_back(store, [rec.id], backup_root=tmp_path / "backups")
            assert wb.status == "committed"
            assert len(wb.succeeded) == 1
            assert read_embedded_metadata(rec.full_path).description == "Updated Long Path Desc"

            ub = undo_write_batch(store, wb.batch_id)
            assert ub.status == "reverted"
            assert read_embedded_metadata(rec.full_path).description == "Initial Long Path Desc"

            # R5 batch rename + undo on >290-char WAV.
            rn = execute_batch_rename(
                store,
                [rec.id],
                "Renamed_{OrigName}",
                backup_root=tmp_path / "rename_backups",
            )
            assert rn.status == "committed"
            assert len(rn.renamed) == 1
            renamed_rec = store.get_file(rec.id)
            assert renamed_rec is not None and renamed_rec.filename.startswith("Renamed_")
            assert safe_path_exists(renamed_rec.full_path)

            un_rn = undo_rename_batch(store, rn.batch_id)
            assert un_rn.status == "reverted"
            restored_rec = store.get_file(rec.id)
            assert restored_rec is not None and restored_rec.filename == rec.filename
            assert safe_path_exists(restored_rec.full_path)
        finally:
            store.close()
    finally:
        shutil.rmtree(to_win32_extended_path(root_dir), ignore_errors=True)


# ---------------------------------------------------------------------------
# 3. Persistent scan errors, classification, targeted retry & UI dialog
# ---------------------------------------------------------------------------
def test_schema_v7_to_v8_upgrade_keeps_natural_sort_ready(tmp_path: Path) -> None:
    db_path = tmp_path / "v7_upgrade.sqlite3"
    store = LibraryStore(db_path)
    conn = store._conn()
    # Downgrade version to 7 (simulating an existing million-row v7 DB).
    conn.execute("PRAGMA user_version = 7")
    conn.execute("DROP TABLE scan_errors")
    conn.commit()
    store.close()

    upgraded = LibraryStore(db_path)
    try:
        uconn = upgraded._conn()
        assert int(uconn.execute("PRAGMA user_version").fetchone()[0]) == SCHEMA_USER_VERSION
        assert is_natural_sort_indexed(uconn) is True
        assert upgraded.is_natural_sort_ready is True
        assert upgraded.scan_error_count() == 0
    finally:
        upgraded.close()


def test_scan_errors_persist_classify_retry_ignore_and_auto_reactivate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import audiosearch.library.scanner as scanner_mod

    sfx_dir = tmp_path / "err_root"
    _write_wav(sfx_dir / "good.wav")
    empty_wav = sfx_dir / "empty.wav"
    empty_wav.write_bytes(b"")
    corrupt_wav = sfx_dir / "corrupt.wav"
    corrupt_wav.write_bytes(b"RIFF\x10\x00\x00\x00WAVEjunk")
    rifx_wav = sfx_dir / "big_endian.wav"
    rifx_wav.write_bytes(b"RIFX\x10\x00\x00\x00WAVEfmt ")
    locked_dir = sfx_dir / "locked_sub"
    _write_wav(locked_dir / "inside.wav")

    db_path = tmp_path / "scan_errors.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx_dir)

        real_scandir = scanner_mod.safe_scandir
        block_locked = {"on": True}

        def _guarded_scandir(p):
            if block_locked["on"] and Path(p).name == "locked_sub":
                raise PermissionError("Access is denied")
            return real_scandir(p)

        monkeypatch.setattr(scanner_mod, "safe_scandir", _guarded_scandir)
        scanner = LibraryScanner(db_path)
        rep = scanner.scan_root(root.id)
        assert rep.status == "completed"
        assert rep.added == 1
        assert rep.errors == 4

        assert store.scan_error_count(root_id=root.id) == 4
        errs = {e.rel_path: e for e in store.list_scan_errors(root_id=root.id)}
        assert errs["empty.wav"].error_code == "empty_file"
        assert errs["corrupt.wav"].error_code == "corrupt_header"
        assert errs["big_endian.wav"].error_code == "unsupported_format"
        assert errs["locked_sub"].entry_type == "dir"
        assert errs["locked_sub"].error_code == "permission_denied"
        assert errs["locked_sub"].raw_error

        # Ignore corrupt.wav -> active count drops to 3, ignored count becomes 1
        assert store.set_scan_errors_ignored([errs["corrupt.wav"].id], True) == 1
        assert store.scan_error_count(root_id=root.id) == 3
        assert store.scan_error_count(root_id=root.id, include_ignored=True) == 4
        by_code, ign_cnt = store.scan_error_category_counts(root_id=root.id)
        assert ign_cnt == 1
        assert "corrupt_header" not in by_code

        # Unchanged rescan preserves ignored=True on corrupt.wav
        scanner.scan_root(root.id)
        ign_list = store.list_scan_errors(root_id=root.id, ignored_only=True)
        assert [e.rel_path for e in ign_list] == ["corrupt.wav"]

        # Modifying corrupt.wav (different bytes/mtime) auto-reactivates it on rescan
        corrupt_wav.write_bytes(b"RIFF\x20\x00\x00\x00WAVEstill_broken_longer_payload")
        os.utime(corrupt_wav, (time.time() + 2, time.time() + 2))
        scanner.scan_root(root.id)
        assert store.scan_error_count(root_id=root.id) == 4
        assert store.list_scan_errors(root_id=root.id, ignored_only=True) == []

        # Fix empty.wav, delete big_endian.wav, unlock locked_sub, keep corrupt.wav broken
        _write_wav(empty_wav)
        rifx_wav.unlink()
        block_locked["on"] = False

        retry_rep = scanner.retry_scan_errors(root_id=root.id)
        assert retry_rep.attempted == 4
        assert retry_rep.recovered == 2  # empty.wav + locked_sub dir
        assert retry_rep.cleaned == 1  # big_endian.wav removed from disk
        assert retry_rep.still_failed == 1  # corrupt.wav still broken
        assert retry_rep.skipped_offline == 0

        # DB now has good.wav + empty.wav + locked_sub/inside.wav
        assert store.total_file_count() == 3
        remaining = store.list_scan_errors(root_id=root.id)
        assert len(remaining) == 1
        assert remaining[0].rel_path == "corrupt.wav"
        assert remaining[0].retry_count == 1
    finally:
        store.close()


def test_scan_errors_ui_badge_dialog_filter_retry_ignore_and_csv(tmp_path: Path) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from audiosearch.browser.main_window import BrowserWindow
    from audiosearch.browser.scan_errors_dialog import ScanErrorsDialog

    app = QApplication.instance() or QApplication([])
    assert app is not None

    sfx_dir = tmp_path / "ui_err_root"
    _write_wav(sfx_dir / "ok.wav")
    empty_wav = sfx_dir / "bad_empty.wav"
    empty_wav.write_bytes(b"")
    broken_wav = sfx_dir / "bad_broken.wav"
    broken_wav.write_bytes(b"NOT_A_WAV_HEADER_12345")

    db_path = tmp_path / "ui_err.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx_dir)
    store.close()
    assert LibraryScanner(db_path).scan_root(root.id).errors == 2

    win = BrowserWindow(
        db_path=db_path,
        enable_agent_ipc=False,
    )
    try:
        # Startup automatically shows clickable error badge when persisted errors exist.
        assert win.scan_error_btn.isHidden() is False
        assert "2" in win.scan_error_btn.text()

        dlg = ScanErrorsDialog(
            win.store,
            on_changed=win._on_scan_errors_changed,
            parent=win,
        )
        try:
            assert dlg.table.rowCount() == 2

            # Filter by empty_file chip
            dlg._select_chip("empty_file")
            assert dlg.table.rowCount() == 1
            assert dlg._records[0].filename == "bad_empty.wav"

            # Export CSV
            csv_out = tmp_path / "errors.csv"
            ScanErrorsDialog.export_records_to_csv(csv_out, dlg._records)
            with csv_out.open("r", encoding="utf-8-sig", newline="") as fh:
                csv_rows = list(csv.DictReader(fh))
            assert len(csv_rows) == 1
            assert csv_rows[0]["error_code"] == "empty_file"

            # Ignore bad_empty.wav -> main window badge updates to 1
            dlg.table.selectRow(0)
            dlg._on_toggle_ignore_selected()
            assert win.store.scan_error_count() == 1
            assert "1" in win.scan_error_btn.text()

            # Switch to ignored tab and restore it
            dlg._select_chip("__ignored__")
            assert dlg.table.rowCount() == 1
            dlg.table.selectRow(0)
            dlg._on_toggle_ignore_selected()
            assert win.store.scan_error_count() == 2

            # Fix both files and run targeted retry via dialog
            _write_wav(empty_wav)
            _write_wav(broken_wav)
            dlg._select_chip("__all__")
            dlg._on_retry_all()
            deadline = time.monotonic() + 5.0
            while dlg._is_retrying() and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.02)
            app.processEvents()

            assert win.store.scan_error_count() == 0
            assert win.store.total_file_count() == 3
            assert win.scan_error_btn.isHidden() is True
            assert "成功入库 2" in dlg.banner_label.text()
        finally:
            dlg.close()
    finally:
        win.close()
        app.processEvents()


def test_junction_loop_retry_never_duplicates_and_recovers_when_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import audiosearch.library.scanner as scanner_mod

    sfx_dir = tmp_path / "loop_root"
    _write_wav(sfx_dir / "a" / "one.wav")
    _write_wav(sfx_dir / "a" / "b" / "two.wav")
    locked_dir = sfx_dir / "a" / "locked"
    _write_wav(locked_dir / "inside.wav")
    link_dir = sfx_dir / "a" / "b" / "link"
    back_link = locked_dir / "back_to_a"

    def _make_dir_link(dst: Path, target: Path) -> None:
        if os.name == "nt":
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(dst), str(target)],
                check=True,
                capture_output=True,
            )
        else:
            os.symlink(target, dst, target_is_directory=True)

    def _remove_dir_link(dst: Path) -> None:
        if not os.path.lexists(dst):
            return
        if os.name == "nt":
            if os.path.isjunction(dst) or os.path.islink(dst):
                os.rmdir(dst)
        elif dst.is_symlink():
            dst.unlink()

    _make_dir_link(link_dir, sfx_dir / "a")
    _make_dir_link(back_link, sfx_dir / "a")
    try:
        db_path = tmp_path / "loop_retry.sqlite3"
        store = LibraryStore(db_path)
        try:
            root = store.add_root(sfx_dir)
            real_scandir = scanner_mod.safe_scandir
            block_locked = {"on": True}

            def _guarded_scandir(p):
                if block_locked["on"] and Path(p).name == "locked":
                    raise PermissionError("Access is denied")
                return real_scandir(p)

            monkeypatch.setattr(scanner_mod, "safe_scandir", _guarded_scandir)
            scanner = LibraryScanner(db_path)
            rep1 = scanner.scan_root(root.id)
            assert rep1.status == "completed"
            assert store.total_file_count() == 2
            errs1 = {e.rel_path: e for e in store.list_scan_errors(root_id=root.id)}
            assert errs1["a/b/link"].error_code == "dir_skipped"
            assert errs1["a/locked"].error_code == "permission_denied"

            # Unblock locked and retry both entries: loop must stay blocked, locked must not loop.
            block_locked["on"] = False
            retry1 = scanner.retry_scan_errors(root_id=root.id)
            assert retry1.recovered == 1
            assert retry1.still_failed == 1
            assert retry1.files_indexed == 1
            assert store.total_file_count() == 3
            conn = store._conn()
            dup_rows = conn.execute(
                "SELECT rel_path FROM files WHERE rel_path LIKE 'a/b/link/%' "
                "OR rel_path LIKE 'a/locked/back_to_a/%'"
            ).fetchall()
            assert dup_rows == []
            errs_after = store.list_scan_errors(root_id=root.id)
            assert len(errs_after) == 1
            assert errs_after[0].rel_path == "a/b/link"
            assert errs_after[0].retry_count == 1

            # Rescan remains stable with zero duplicates added or removed.
            rep2 = scanner.scan_root(root.id)
            assert rep2.added == 0
            assert rep2.removed == 0
            assert store.total_file_count() == 3

            # Replace junctions with a real directory at a/b/link -> retry recovers cleanly.
            _remove_dir_link(link_dir)
            _remove_dir_link(back_link)
            _write_wav(link_dir / "three.wav")
            retry2 = scanner.retry_scan_errors(root_id=root.id)
            assert retry2.recovered == 1
            assert retry2.still_failed == 0
            assert retry2.files_indexed == 1
            assert store.total_file_count() == 4
            assert store.scan_error_count(root_id=root.id) == 0
        finally:
            store.close()
    finally:
        _remove_dir_link(link_dir)
        _remove_dir_link(back_link)


def test_retry_respects_video_toggle_and_subtree_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import audiosearch.library.scanner as scanner_mod

    sfx_dir = tmp_path / "video_and_cancel"
    sfx_dir.mkdir()
    (sfx_dir / "clip.mp4").write_bytes(b"not_an_mp4")
    batch_dir = sfx_dir / "batch_dir"
    for i in range(8):
        _write_wav(batch_dir / f"tone_{i:02d}.wav")

    db_path = tmp_path / "video_cancel.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx_dir)
        real_scandir = scanner_mod.safe_scandir
        block_batch = {"on": True}

        def _guarded_scandir(p):
            if block_batch["on"] and Path(p).name == "batch_dir":
                raise PermissionError("Access is denied")
            return real_scandir(p)

        monkeypatch.setattr(scanner_mod, "safe_scandir", _guarded_scandir)
        scan_rep = LibraryScanner(db_path, include_videos=True).scan_root(root.id)
        assert scan_rep.status == "completed"
        errs = {e.rel_path: e for e in store.list_scan_errors(root_id=root.id)}
        assert errs["clip.mp4"].error_code == "video_probe_failed"
        assert errs["batch_dir"].error_code == "permission_denied"

        # With include_videos=False, retrying clip.mp4 cleans it without indexing.
        vid_retry = LibraryScanner(db_path, include_videos=False).retry_scan_errors(
            error_ids=[errs["clip.mp4"].id]
        )
        assert vid_retry.cleaned == 1
        assert vid_retry.recovered == 0
        assert store.total_file_count() == 0
        assert store.scan_error_count(root_id=root.id) == 1

        # Cancel mid-subtree retry after 2 files -> keeps directory error row for next retry.
        block_batch["on"] = False
        retry_scanner = LibraryScanner(db_path, include_videos=False)
        real_inspect = scanner_mod._inspect_audio_file_detailed
        seen = {"n": 0}

        def _cancel_after_two(*args, **kwargs):
            res = real_inspect(*args, **kwargs)
            seen["n"] += 1
            if seen["n"] >= 2:
                retry_scanner.cancel()
            return res

        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "_inspect_audio_file_detailed", _cancel_after_two)
            cancel_rep = retry_scanner.retry_scan_errors(error_ids=[errs["batch_dir"].id])
        assert seen["n"] == 2
        assert cancel_rep.files_indexed == 2
        assert cancel_rep.recovered == 0
        assert store.scan_error_count(root_id=root.id) == 1
        assert store.total_file_count() == 2

        # Retry again without cancellation -> finishes remaining 6 files and clears error.
        finish_rep = LibraryScanner(db_path, include_videos=False).retry_scan_errors(
            error_ids=[errs["batch_dir"].id]
        )
        assert finish_rep.recovered == 1
        assert finish_rep.files_indexed == 6
        assert store.total_file_count() == 8
        assert store.scan_error_count(root_id=root.id) == 0
    finally:
        store.close()


def test_minor_delta_analyze_threshold_error_classification_and_dialog_mutex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import audiosearch.library.scanner as scanner_mod
    from audiosearch.audioio.errors import UnsupportedFormatError

    # 1. Thresholded ANALYZE on a 600-row DB.
    db_path = tmp_path / "threshold_analyze.sqlite3"
    store = LibraryStore(db_path)
    try:
        r_dir = tmp_path / "r600"
        r_dir.mkdir()
        root = store.add_root(r_dir)
        conn = store._conn()
        with conn:
            conn.executemany(
                "INSERT INTO files(root_id, folder_id, rel_path, filename, ext, size_bytes, "
                "mtime_ns, duration_sec, sample_rate, channels, bit_depth, package, description, "
                "embedded_text, bext_json, ixml_json, is_available, indexed_at) "
                "VALUES (?, NULL, ?, ?, 'wav', 100, 1, 1.0, 48000, 1, 16, "
                "'', ?, ?, '{}', '{}', 1, 1.0)",
                [
                    (
                        root.id,
                        f"f_{i:04d}.wav",
                        f"f_{i:04d}.wav",
                        f"sfx impact foley metal hit texture layer_{i:04d}",
                        " ".join(f"tok_{i}_{j}_alpha_beta_gamma" for j in range(18)),
                    )
                    for i in range(600)
                ],
            )
            conn.execute("UPDATE roots SET file_count = 600 WHERE id = ?", (root.id,))
        assert store.run_analyze_if_needed(force=False) is True
        assert store.run_analyze_if_needed(force=False, changed_rows=10) is False
        assert store.run_analyze_if_needed(force=False, changed_rows=6_000) is True

        # 2. Refined error classification.
        def _deny_open(*_a, **_kw):
            raise PermissionError(13, "Access is denied")

        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "safe_open", _deny_open)
            code, _msg, _raw = scanner_mod._classify_scan_exception(
                RuntimeError("Error opening 'locked.flac': System error."),
                stage="inspect_audio",
                path=tmp_path / "locked.flac",
                size_bytes=1024,
            )
            assert code == "permission_denied"

        code_fmt, _m2, _r2 = scanner_mod._classify_scan_exception(
            RuntimeError("Error opening 'bad.flac': Format not recognised."),
            stage="inspect_audio",
            path=tmp_path / "bad.flac",
            size_bytes=1024,
        )
        assert code_fmt == "corrupt_header"

        code_rifx, _m3, _r3 = scanner_mod._classify_scan_exception(
            UnsupportedFormatError("big-endian RIFX is not supported"),
            stage="inspect_audio",
            path=tmp_path / "big.wav",
            size_bytes=1024,
        )
        assert code_rifx == "unsupported_format"

        # 3. list_scan_errors limit + ScanErrorsDialog mutual exclusion with background scan.
        with conn:
            conn.executemany(
                "INSERT INTO scan_errors(root_id, rel_path, filename, entry_type, stage, "
                "error_code, error_message, raw_error, size_bytes, mtime_ns, retry_count, "
                "ignored, first_seen_at, last_seen_at) "
                "VALUES (?, ?, ?, 'file', 'inspect_audio', 'corrupt_header', 'err', 'raw', "
                "100, 1, 0, 0, 1.0, ?)",
                [(root.id, f"bad_{i}.wav", f"bad_{i}.wav", float(i + 1)) for i in range(4)],
            )
        assert len(store.list_scan_errors(root_id=root.id, limit=2)) == 2
        assert len(store.list_scan_errors(root_id=root.id)) == 4

        pytest.importorskip("PySide6")
        from PySide6.QtWidgets import QApplication

        from audiosearch.browser.scan_errors_dialog import ScanErrorsDialog

        app = QApplication.instance() or QApplication([])
        assert app is not None
        busy = {"on": True}
        dlg = ScanErrorsDialog(store, is_scan_busy=lambda: busy["on"])
        try:
            assert dlg.retry_all_btn.isEnabled() is False
            assert dlg.retry_sel_btn.isEnabled() is False
            dlg._start_retry([r.id for r in dlg._records])
            assert dlg._is_retrying() is False

            busy["on"] = False
            dlg.reload()
            assert dlg.retry_all_btn.isEnabled() is True
            assert dlg.retry_sel_btn.isEnabled() is True
        finally:
            dlg.close()
    finally:
        store.close()


def test_first_small_scan_3000_files_gets_untruncated_stats_and_retry_lifecycle_guard(
    tmp_path: Path,
) -> None:
    from audiosearch.library.schema import has_files_stat1

    sfx_dir = tmp_path / "fresh_3000"
    sfx_dir.mkdir()
    wav_bytes = _build_wav_bytes(nframes=16)
    for i in range(3000):
        (sfx_dir / f"tone_{i:04d}.wav").write_bytes(wav_bytes)

    db_path = tmp_path / "fresh_3000.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx_dir)
        rep = LibraryScanner(db_path).scan_root(root.id)
        assert rep.status == "completed"
        assert rep.added == 3000

        conn = store._conn()
        # Mid-scan FTS milestone created sqlite_stat1 for files_fts_data only.
        assert (
            conn.execute(
                "SELECT 1 FROM sqlite_stat1 WHERE tbl = 'files_fts_data' LIMIT 1"
            ).fetchone()
            is not None
        )
        assert has_files_stat1(conn) is False

        # Post-scan call must still run full unthrottled ANALYZE on files.
        assert store.run_analyze_if_needed(force=False, changed_rows=rep.added) is True
        row = conn.execute(
            "SELECT stat FROM sqlite_stat1 WHERE tbl = 'files' AND idx = 'idx_files_root_folder'"
        ).fetchone()
        assert row is not None
        assert int(str(row[0]).split()[1]) == 3000

        # Subsequent tiny delta skips full ANALYZE.
        assert store.run_analyze_if_needed(force=False, changed_rows=5) is False

        # SQLite 3.46+ PRAGMA optimize 2001-row truncation is detected & auto-repaired.
        for bad_stat in ("75000 2001 667", "3000 2001 667"):
            conn.execute(
                "UPDATE sqlite_stat1 SET stat = ? "
                "WHERE tbl = 'files' AND idx = 'idx_files_root_folder'",
                (bad_stat,),
            )
            conn.commit()
            assert is_sqlite_stat1_truncated(conn) is True

        assert store.run_analyze_if_needed(force=False, changed_rows=5) is True
        row_fixed = conn.execute(
            "SELECT stat FROM sqlite_stat1 WHERE tbl = 'files' AND idx = 'idx_files_root_folder'"
        ).fetchone()
        assert row_fixed is not None
        assert int(str(row_fixed[0]).split()[1]) == 3000
    finally:
        store.close()

    # Verify late exit of an old retry thread never clears a newer retry registration.
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from audiosearch.browser.main_window import BrowserWindow

    app = QApplication.instance() or QApplication([])
    assert app is not None
    win = BrowserWindow(db_path=db_path, enable_agent_ipc=False)
    try:
        th_old = threading.Thread(target=lambda: None)
        th_new = threading.Thread(target=lambda: None)
        sc_old = LibraryScanner(db_path)
        sc_new = LibraryScanner(db_path)
        win._set_error_retry_task(th_old, sc_old)
        win._set_error_retry_task(th_new, sc_new)
        win._set_error_retry_task(th_old, None)
        assert win._error_retry_thread is th_new
        assert win._error_retry_scanner is sc_new
        win._set_error_retry_task(th_new, None)
        assert win._error_retry_thread is None
        assert win._error_retry_scanner is None
    finally:
        win.close()
        app.processEvents()


def test_case_only_rename_retry_preserves_id_favorites_dirty_and_single_root_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import audiosearch.library.scanner as scanner_mod

    if os.name != "nt":
        pytest.skip("Windows case-insensitive filesystem behavior")

    sfx_dir = tmp_path / "case_root"
    orig = _write_wav(sfx_dir / "Kick.wav", bext_description="OrigKick")
    db_path = tmp_path / "case_retry.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx_dir)
        scanner = LibraryScanner(db_path)
        assert scanner.scan_root(root.id).added == 1
        rec = store.get_file(1)
        assert rec is not None and rec.rel_path == "Kick.wav"
        orig_id = rec.id
        store.set_favorites([orig_id], True)
        store.update_file_metadata(orig_id, {"description": "Keep dirty kick"})
        col = store.create_collection("FavKicks")
        store.add_files_to_collection(col.id, [orig_id])

        # Rename case-only and temporarily corrupt to empty file so scan_root records an error.
        tmp_name = sfx_dir / "_tmp_kick.wav"
        orig.rename(tmp_name)
        lower_p = sfx_dir / "kick.wav"
        tmp_name.rename(lower_p)
        lower_p.write_bytes(b"")
        assert scanner.scan_root(root.id).errors == 1

        # Restore valid WAV and retry: single-file retry must do 0 full-root loads.
        _write_wav(lower_p, bext_description="RestoredKick")
        load_calls = {"n": 0}
        real_load = scanner_mod._load_existing_files

        def _count_load(conn, rid):
            load_calls["n"] += 1
            return real_load(conn, rid)

        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "_load_existing_files", _count_load)
            rep = scanner.retry_scan_errors(root_id=root.id)
        assert rep.recovered == 1
        assert load_calls["n"] == 0

        # Next full scan must keep original ID, favorite, dirty description, and collection.
        rep2 = scanner.scan_root(root.id)
        assert rep2.removed == 0
        assert store.total_file_count() == 1
        kept = store.get_file(orig_id)
        assert kept is not None
        assert kept.rel_path == "kick.wav"
        assert kept.favorite is True
        assert kept.is_dirty is True
        assert store.get_canonical_metadata(orig_id)["description"] == (
            "Keep dirty kick",
            "user",
            True,
        )
        col_ids = [
            int(r[0])
            for r in store._conn()
            .execute(
                "SELECT file_id FROM collection_files WHERE collection_id = ?",
                (col.id,),
            )
            .fetchall()
        ]
        assert col_ids == [orig_id]

        # Root with 20 broken files + 2 failed dirs loads full root index at most once.
        err_dir = tmp_path / "cache_root"
        for i in range(20):
            bad_p = err_dir / f"empty_{i:02d}.wav"
            bad_p.parent.mkdir(parents=True, exist_ok=True)
            bad_p.write_bytes(b"")
        _write_wav(err_dir / "d1" / "ok1.wav")
        _write_wav(err_dir / "d2" / "ok2.wav")
        root2 = store.add_root(err_dir)
        real_scandir = scanner_mod.safe_scandir
        block = {"on": True}

        def _block_dirs(p):
            if block["on"] and Path(p).name in ("d1", "d2"):
                raise PermissionError("denied")
            return real_scandir(p)

        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "safe_scandir", _block_dirs)
            assert scanner.scan_root(root2.id).errors == 22
        block["on"] = False
        load_calls["n"] = 0
        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "_load_existing_files", _count_load)
            scanner.retry_scan_errors(root_id=root2.id)
        assert load_calls["n"] <= 1
    finally:
        store.close()


def test_esc_reject_cancels_retry_and_relocated_root_never_corrupted_by_stale_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gc

    import audiosearch.library.scanner as scanner_mod

    old_root = tmp_path / "old_root"
    new_root = tmp_path / "new_root"
    old_wav = old_root / "a.wav"
    old_root.mkdir()
    old_wav.write_bytes(b"")
    _write_wav(new_root / "a.wav", bext_description="NEW_DESC")

    db_path = tmp_path / "relocate_guard.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(old_root)
        scanner = LibraryScanner(db_path)
        assert scanner.scan_root(root.id).errors == 1
        _write_wav(old_wav, bext_description="OLD_DESC")

        entered = threading.Event()
        release = threading.Event()
        real_inspect = scanner_mod._inspect_audio_file_detailed

        def _pause_inspect(*args, **kwargs):
            res = real_inspect(*args, **kwargs)
            entered.set()
            release.wait(timeout=5.0)
            return res

        # 1. In-transaction root relocation guard blocks stale retry writes.
        retry_holder: list[object] = []

        def _run_retry() -> None:
            retry_holder.append(scanner.retry_scan_errors(root_id=root.id))

        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "_inspect_audio_file_detailed", _pause_inspect)
            th = threading.Thread(target=_run_retry, daemon=True)
            th.start()
            assert entered.wait(timeout=5.0)
            store.relocate_root(root.id, new_root)
            scanner_new = LibraryScanner(db_path)
            scanner_new.scan_root(root.id)
            release.set()
            th.join(timeout=5.0)
        row = (
            store._conn()
            .execute(
                "SELECT description FROM files WHERE root_id = ? AND rel_path = 'a.wav'",
                (root.id,),
            )
            .fetchone()
        )
        assert row is not None and str(row[0]) == "NEW_DESC"
    finally:
        store.close()

    # 2. Esc/reject cancels running retry and open_scan_errors_dialog cleans up widgets.
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication

    from audiosearch.browser.main_window import BrowserWindow
    from audiosearch.browser.scan_errors_dialog import ScanErrorsDialog

    app = QApplication.instance() or QApplication([])
    assert app is not None

    esc_root = tmp_path / "esc_root"
    esc_wav = esc_root / "x.wav"
    esc_root.mkdir()
    esc_wav.write_bytes(b"")
    esc_db = tmp_path / "esc.sqlite3"
    esc_store = LibraryStore(esc_db)
    er = esc_store.add_root(esc_root)
    esc_store.close()
    assert LibraryScanner(esc_db).scan_root(er.id).errors == 1
    _write_wav(esc_wav, bext_description="ESC")

    win = BrowserWindow(db_path=esc_db, enable_agent_ipc=False)
    try:
        cancel_seen = threading.Event()
        entered2 = threading.Event()
        dlg = ScanErrorsDialog(win.store, parent=win)
        active_sc: list[LibraryScanner] = []

        def _slow_inspect(*args, **kwargs):
            entered2.set()
            sc = active_sc[0] if active_sc else None
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if sc is not None and sc._cancel.is_set():
                    cancel_seen.set()
                    break
                time.sleep(0.02)
            return None, ("inspect_audio", "unknown", "cancelled", "cancelled")

        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "_inspect_audio_file_detailed", _slow_inspect)
            dlg._on_retry_all()
            assert dlg._retry_scanner is not None
            active_sc.append(dlg._retry_scanner)
            assert entered2.wait(timeout=3.0)
            dlg.reject()
            assert cancel_seen.is_set() is True
        dlg.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        gc.collect()

        with monkeypatch.context() as mp:
            mp.setattr(ScanErrorsDialog, "exec", lambda _self: 0)
            win.open_scan_errors_dialog()
            win.open_scan_errors_dialog()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        gc.collect()
        assert win.findChildren(ScanErrorsDialog) == []
    finally:
        win.close()
        app.processEvents()


def test_live_roots_large_ids_perm_preserve_batch500_video_temp_and_stat1_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import audiosearch.library.scanner as scanner_mod
    from audiosearch.audioio.video import VideoProbeInfo
    from audiosearch.library.schema import (
        VIDEO_PROBE_VERSION,
        has_files_stat1,
        repair_fts_stat1_if_poisoned,
    )

    # P2-4: iter_files_for_indexing refreshes roots each batch & skips offline/empty root_path.
    r1_dir = tmp_path / "r1"
    r2_dir = tmp_path / "r2"
    _write_wav(r1_dir / "one.wav")
    _write_wav(r1_dir / "one_b.wav")
    _write_wav(r2_dir / "two.wav")
    db_iter = tmp_path / "iter_live.sqlite3"
    s_iter = LibraryStore(db_iter)
    try:
        r1 = s_iter.add_root(r1_dir)
        LibraryScanner(db_iter).scan_root(r1.id)
        it = s_iter.iter_files_for_indexing(online_only=True, batch_size=1)
        b1 = next(it)
        assert len(b1) == 1 and b1[0].root_path
        r2 = s_iter.add_root(r2_dir)
        LibraryScanner(db_iter).scan_root(r2.id)
        s_iter._conn().execute("UPDATE roots SET is_online = 0 WHERE id = ?", (r1.id,))
        s_iter._conn().commit()
        rest = [rec for batch in it for rec in batch]
        assert [rec.filename for rec in rest] == ["two.wav"]
        assert all(rec.root_path and rec.is_available for rec in rest)
    finally:
        s_iter.close()

    # P2-5: 35,005 IDs exceed SQLite's 32,766 bind-variable limit without failing.
    sc_iter = LibraryScanner(db_iter)
    big_rep = sc_iter.retry_scan_errors(error_ids=list(range(1, 35_006)))
    assert big_rep.attempted == 0

    # P2-6 & P2-7 & P2-8 & P2-9: permission preservation, batch<=500 + files stat1,
    # video reprobe, and .audiosearch_tmp_ skip.
    mix_dir = tmp_path / "mix_root"
    sub_prot = mix_dir / "sub_prot"
    sub_prot.mkdir(parents=True)
    (sub_prot / "bad.wav").write_bytes(b"")
    big_dir = mix_dir / "big_dir"
    wav_bytes = _build_wav_bytes(nframes=16)
    big_dir.mkdir()
    for i in range(600):
        (big_dir / f"t_{i:04d}.wav").write_bytes(wav_bytes)
    vsub = mix_dir / "vsub"
    vsub.mkdir()
    (vsub / "clip.mp4").write_bytes(b"fake_mp4")
    _write_wav(mix_dir / ".audiosearch_tmp_deadbeef12_keep.wav")

    db_mix = tmp_path / "mix.sqlite3"
    s_mix = LibraryStore(db_mix)
    try:
        rm = s_mix.add_root(mix_dir)
        sc_mix = LibraryScanner(db_mix, include_videos=True)
        probe_calls = {"n": 0}

        def _fake_probe(_p):
            probe_calls["n"] += 1
            return VideoProbeInfo(
                duration_sec=1.0,
                width=320,
                height=240,
                fps=30.0,
                video_codec="h264",
                has_audio=True,
                audio_sample_rate=48000,
                audio_channels=2,
                audio_codec="aac",
                title="",
                comment="",
                tags={},
            )

        real_scandir = scanner_mod.safe_scandir
        block_dirs: set[str] = {"big_dir"}

        def _guarded_sd(p):
            if Path(p).name in block_dirs:
                raise PermissionError("Access denied")
            return real_scandir(p)

        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "probe_video", _fake_probe)
            mp.setattr(scanner_mod, "safe_scandir", _guarded_sd)
            rep_m1 = sc_mix.scan_root(rm.id)
        assert rep_m1.status == "completed"
        # .audiosearch_tmp_* ignored; only clip.mp4 indexed.
        assert s_mix.total_file_count() == 1
        errs_m1 = {e.rel_path: e for e in s_mix.list_scan_errors(root_id=rm.id)}
        assert "sub_prot/bad.wav" in errs_m1
        assert "big_dir" in errs_m1

        # Ignore sub_prot/bad.wav, fail sub_prot on rescan -> ignored error row survives.
        bad_err_id = errs_m1["sub_prot/bad.wav"].id
        s_mix.set_scan_errors_ignored([bad_err_id], True)
        block_dirs.add("sub_prot")
        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "probe_video", _fake_probe)
            mp.setattr(scanner_mod, "safe_scandir", _guarded_sd)
            sc_mix.scan_root(rm.id)
        kept_ign = s_mix.list_scan_errors(root_id=rm.id, ignored_only=True)
        assert [(e.id, e.rel_path) for e in kept_ign] == [(bad_err_id, "sub_prot/bad.wav")]

        # Retrying sub_prot/bad.wav while sub_prot raises PermissionError must NOT delete it.
        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "safe_scandir", _guarded_sd)
            perm_rep = sc_mix.retry_scan_errors(error_ids=[bad_err_id])
        assert perm_rep.cleaned == 0
        assert perm_rep.still_failed == 1
        assert s_mix.scan_error_count(root_id=rm.id, include_ignored=True) == 3

        # Unblock big_dir and verify batch size <= 500 and files stat1 populated after retry.
        block_dirs.clear()
        batch_sizes: list[int] = []
        real_flush_tx = scanner_mod._flush_batch_in_tx

        def _spy_flush(conn, rows):
            batch_sizes.append(len(rows))
            return real_flush_tx(conn, rows)

        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "_flush_batch_in_tx", _spy_flush)
            big_retry = sc_mix.retry_scan_errors(error_ids=[errs_m1["big_dir"].id])
        assert big_retry.recovered == 1
        assert max(batch_sizes) <= 500
        assert has_files_stat1(s_mix._conn()) is True

        # Downgrade clip.mp4 to probe_version=0 inside a failed vsub -> retry re-probes it.
        conn_m = s_mix._conn()
        conn_m.execute(
            "UPDATE files SET probe_version = 0, sample_rate = 0 WHERE rel_path = 'vsub/clip.mp4'"
        )
        conn_m.commit()
        block_dirs.add("vsub")
        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "safe_scandir", _guarded_sd)
            sc_mix.scan_root(rm.id)
        v_err = {
            e.rel_path: e for e in s_mix.list_scan_errors(root_id=rm.id)
        }["vsub"]
        block_dirs.clear()
        probe_calls["n"] = 0
        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "probe_video", _fake_probe)
            sc_mix.retry_scan_errors(error_ids=[v_err.id])
        assert probe_calls["n"] == 1
        v_row = conn_m.execute(
            "SELECT probe_version, sample_rate FROM files WHERE rel_path = 'vsub/clip.mp4'"
        ).fetchone()
        assert v_row is not None and int(v_row[0]) == VIDEO_PROBE_VERSION
        assert int(v_row[1]) == 48000
    finally:
        s_mix.close()

    # Section 4 P3: empty DB repair reloads plan on the SAME connection immediately.
    db_same = tmp_path / "same_conn.sqlite3"
    s_same = LibraryStore(db_same)
    try:
        c_same = s_same._conn()
        c_same.execute("ANALYZE")
        c_same.commit()
        assert "SCAN files_fts_data" in _fts_range_delete_plan(c_same)
        assert repair_fts_stat1_if_poisoned(c_same) is True
        plan_now = " | ".join(
            str(r[3])
            for r in c_same.execute(
                "EXPLAIN QUERY PLAN DELETE FROM files_fts_data "
                "WHERE id >= ? AND id <= ? /* reloaded */",
                (10, 20),
            ).fetchall()
        )
        assert "USING INTEGER PRIMARY KEY" in plan_now
    finally:
        s_same.close()

    # Section 4 P2: when all errors are ignored, ScanErrorsDialog auto-opens on __ignored__.
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from audiosearch.browser.scan_errors_dialog import ScanErrorsDialog

    app = QApplication.instance() or QApplication([])
    assert app is not None
    db_ign = tmp_path / "only_ign.sqlite3"
    s_ign = LibraryStore(db_ign)
    try:
        ri_dir = tmp_path / "only_ign_dir"
        ri_dir.mkdir()
        (ri_dir / "only_bad.wav").write_bytes(b"")
        ri = s_ign.add_root(ri_dir)
        LibraryScanner(db_ign).scan_root(ri.id)
        e_list = s_ign.list_scan_errors(root_id=ri.id)
        s_ign.set_scan_errors_ignored([e_list[0].id], True)
        dlg = ScanErrorsDialog(s_ign, initial_root_id=ri.id)
        try:
            assert dlg._active_filter_key == "__ignored__"
            assert dlg.table.rowCount() == 1
        finally:
            dlg.close()
    finally:
        s_ign.close()


def test_recheck_tx_commit_ancestor_junction_child_clear_snapshot_and_single_analyze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import audiosearch.library.scanner as scanner_mod

    # 1. Explicit-ID retry commits temp-table setup so unrelated writes succeed
    #    and batch 1 (500 rows) is visible to another connection before row 501.
    sfx_dir = tmp_path / "tx_root"
    _write_wav(sfx_dir / "good.wav")
    bad_file = sfx_dir / "bad.wav"
    bad_file.write_bytes(b"")
    db_tx = tmp_path / "tx.sqlite3"
    store_tx = LibraryStore(db_tx)
    try:
        r_tx = store_tx.add_root(sfx_dir)
        sc_tx = LibraryScanner(db_tx)
        assert sc_tx.scan_root(r_tx.id).errors == 1
        good_id = store_tx.query_page(offset=0, limit=1)[0].id
        _write_wav(bad_file)
        err_id = store_tx.list_scan_errors()[0].id
        rep_fav = sc_tx.retry_scan_errors(
            error_ids=[err_id],
            on_progress=lambda *_a: store_tx.set_favorites([good_id], True),
        )
        assert rep_fav.recovered == 1
        good_rec = store_tx.get_file(good_id)
        assert good_rec is not None and good_rec.favorite is True

        blocked_dir = sfx_dir / "blocked_501"
        blocked_dir.mkdir()
        raw_wav = _build_wav_bytes(nframes=16)
        for i in range(501):
            (blocked_dir / f"s_{i:04d}.wav").write_bytes(raw_wav)
        real_sd = scanner_mod.safe_scandir

        def _deny_blk(p):
            if Path(p) == blocked_dir:
                raise PermissionError("denied")
            return real_sd(p)

        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "safe_scandir", _deny_blk)
            assert sc_tx.scan_root(r_tx.id).errors == 1
        dir_eid = store_tx.list_scan_errors()[0].id

        real_insp = scanner_mod._inspect_audio_file_detailed
        seen = {"n": 0}
        vis: list[int] = []

        def _spy_vis(*args, **kwargs):
            seen["n"] += 1
            if seen["n"] == 501:
                vis.append(
                    int(
                        store_tx._conn()
                        .execute("SELECT COUNT(*) FROM files")
                        .fetchone()[0]
                    )
                )
            return real_insp(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "_inspect_audio_file_detailed", _spy_vis)
            rep_blk = sc_tx.retry_scan_errors(error_ids=[dir_eid])
        assert rep_blk.files_indexed == 501
        assert vis == [502]  # good.wav + bad.wav + first committed 500-row batch
    finally:
        store_tx.close()

    # 2. Single-file retry checks ancestor junction loop (Windows).
    if os.name == "nt":
        import _winapi

        lp_root = tmp_path / "junc_file_root"
        _write_wav(lp_root / "one.wav")
        child = lp_root / "loop"
        child.mkdir()
        (child / "one.wav").write_bytes(b"")
        db_lp = tmp_path / "junc_file.sqlite3"
        s_lp = LibraryStore(db_lp)
        try:
            r_lp = s_lp.add_root(lp_root)
            sc_lp = LibraryScanner(db_lp)
            assert sc_lp.scan_root(r_lp.id).errors == 1
            child.rename(tmp_path / "old_loop_child")
            _winapi.CreateJunction(str(lp_root), str(child))
            try:
                assert sc_lp.scan_root(r_lp.id).skipped_dirs == 1
                ids_lp = [e.id for e in s_lp.list_scan_errors()]
                sc_lp.retry_scan_errors(error_ids=ids_lp)
                sc_lp.scan_root(r_lp.id)
                rels = [
                    str(r[0])
                    for r in s_lp._conn()
                    .execute("SELECT rel_path FROM files ORDER BY id")
                    .fetchall()
                ]
                assert rels == ["one.wav"]
            finally:
                if child.is_junction():
                    child.rmdir()
        finally:
            s_lp.close()

    # 3. Parent directory recovery clears child error & reports analyzed=True for >=500 rows.
    par_root = tmp_path / "par_root"
    pack = par_root / "pack"
    pack.mkdir(parents=True)
    target = pack / "sound.wav"
    target.write_bytes(b"")
    db_par = tmp_path / "par.sqlite3"
    s_par = LibraryStore(db_par)
    try:
        r_par = s_par.add_root(par_root)
        sc_par = LibraryScanner(db_par)
        assert sc_par.scan_root(r_par.id).errors == 1
        real_sd2 = scanner_mod.safe_scandir

        def _deny_pack(p):
            if Path(p) == pack:
                raise PermissionError("denied")
            return real_sd2(p)

        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "safe_scandir", _deny_pack)
            assert sc_par.scan_root(r_par.id).errors == 1
        assert s_par.scan_error_count() == 2
        _write_wav(target)
        par_eid = next(
            e.id for e in s_par.list_scan_errors() if e.entry_type == "dir"
        )
        rep_par = sc_par.retry_scan_errors(error_ids=[par_eid])
        assert rep_par.files_indexed == 1
        assert s_par.scan_error_count() == 0
    finally:
        s_par.close()

    # 4. iter_files_for_indexing keeps roots + files in one read snapshot per batch.
    snap_old = tmp_path / "snap_old"
    snap_new = tmp_path / "snap_new"
    snap_old.mkdir()
    snap_new.mkdir()
    (snap_old / "clip.wav").write_bytes(_build_wav_bytes(nframes=64))
    (snap_new / "clip.wav").write_bytes(_build_wav_bytes(nframes=128))
    db_snap = tmp_path / "snap.sqlite3"
    s_snap = LibraryStore(db_snap)
    s_sec = LibraryStore(db_snap)
    try:
        r_snap = s_snap.add_root(snap_old)
        sc_snap = LibraryScanner(db_snap)
        assert sc_snap.scan_root(r_snap.id).added == 1
        prim = s_snap._conn()
        switched = {"done": False}

        def _switch(sql: str) -> None:
            low = sql.casefold()
            if switched["done"] or not low.startswith("select") or "from files " not in low:
                return
            switched["done"] = True
            s_sec.relocate_root(r_snap.id, snap_new)
            sc_snap.scan_root(r_snap.id)

        prim.set_trace_callback(_switch)
        try:
            groups = list(s_snap.iter_files_for_indexing(online_only=True, batch_size=1))
        finally:
            prim.set_trace_callback(None)
        assert switched["done"] is True
        assert len(groups) == 1
        rec_s = groups[0][0]
        assert rec_s.full_path.stat().st_size == rec_s.size_bytes
    finally:
        s_sec.close()
        s_snap.close()

    # 5. _ParentScopedCaseIndex is built once per flat folder during single-file retry.
    flat_root = tmp_path / "flat_root"
    flat_root.mkdir()
    flat_raw = _build_wav_bytes(nframes=16)
    for i in range(5):
        (flat_root / f"ok_{i}.wav").write_bytes(flat_raw)
    for i in range(4):
        (flat_root / f"bad_{i}.wav").write_bytes(b"")
    db_flat = tmp_path / "flat.sqlite3"
    s_flat = LibraryStore(db_flat)
    try:
        r_flat = s_flat.add_root(flat_root)
        sc_flat = LibraryScanner(db_flat)
        assert sc_flat.scan_root(r_flat.id).errors == 4
        build_calls = {"n": 0}
        real_build = scanner_mod._ParentScopedCaseIndex.build

        @classmethod  # type: ignore[misc]
        def _spy_build(cls, rel_paths, *, cancel_event=None):
            build_calls["n"] += 1
            return real_build(rel_paths, cancel_event=cancel_event)

        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod._ParentScopedCaseIndex, "build", _spy_build)
            sc_flat.retry_scan_errors(root_id=r_flat.id)
        assert build_calls["n"] == 1
    finally:
        s_flat.close()


def test_recheck_35ab316_cancel_incremental_fold_nested_reconcile_and_banner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import time

    from audiosearch.library import scanner as scanner_mod

    wav_a = _build_wav_bytes(nframes=64)
    wav_b = _build_wav_bytes(nframes=128)

    # 1. Cancel on on_progress or mid-_ParentScopedCaseIndex.build keeps original file ID.
    if os.name == "nt":
        c_root = tmp_path / "case_cancel"
        c_root.mkdir()
        old_p = c_root / "Kick.wav"
        old_p.write_bytes(wav_a)
        db_c = tmp_path / "case_cancel.sqlite3"
        s_c = LibraryStore(db_c)
        try:
            r_c = s_c.add_root(c_root)
            sc_c = LibraryScanner(db_c)
            assert sc_c.scan_root(r_c.id).added == 1
            fid = s_c.query_page(offset=0, limit=1)[0].id
            s_c.set_favorites([fid], True)
            s_c.update_file_metadata(fid, {"description": "keep edit"})
            new_p = old_p.rename(c_root / "tmp_mid.wav").rename(c_root / "kick.wav")
            new_p.write_bytes(b"")
            assert sc_c.scan_root(r_c.id).errors == 1
            new_p.write_bytes(wav_b)
            eid = s_c.list_scan_errors()[0].id
            sc_c.retry_scan_errors(
                error_ids=[eid], on_progress=lambda *_: sc_c.cancel()
            )
            ev = threading.Event()
            ev.set()
            partial = scanner_mod._ParentScopedCaseIndex.build(
                ["Kick.wav"], cancel_event=ev
            )
            assert partial._cancelled is True
            assert s_c.scan_error_count() == 1
            sc_c.scan_root(r_c.id)
            rec = s_c.get_file(fid)
            assert rec is not None and rec.favorite and rec.is_dirty
            assert rec.rel_path == "kick.wav"
            assert rec.description == "keep edit"
            assert s_c.total_file_count() == 1
        finally:
            s_c.close()

    # 2. Incremental _folded update avoids rebuilding folded map on recovered files.
    f_root = tmp_path / "fold_inc"
    f_root.mkdir()
    for i in range(64):
        (f_root / f"ok_{i}.wav").write_bytes(wav_a)
    bad_files = [f_root / f"bad_{i}.wav" for i in range(8)]
    for p in bad_files:
        p.write_bytes(b"")
    db_f = tmp_path / "fold_inc.sqlite3"
    s_f = LibraryStore(db_f)
    try:
        r_f = s_f.add_root(f_root)
        sc_f = LibraryScanner(db_f)
        assert sc_f.scan_root(r_f.id).errors == len(bad_files)
        for p in bad_files:
            p.write_bytes(wav_a)
        idx_cls = scanner_mod._ParentScopedCaseIndex
        orig_get = idx_cls._get_folded_for_parent
        build_sizes: list[int] = []

        def _spy_get(self, key: str):
            if key not in self._folded:
                bkt = self._by_parent.get(key, {})
                build_sizes.append(len(bkt) if isinstance(bkt, dict) else 1)
            return orig_get(self, key)

        with monkeypatch.context() as mp:
            mp.setattr(idx_cls, "_get_folded_for_parent", _spy_get)
            rep_f = sc_f.retry_scan_errors(
                error_ids=[e.id for e in s_f.list_scan_errors()]
            )
        assert rep_f.recovered == len(bad_files)
        assert len(build_sizes) == 1
        assert build_sizes[0] == 64
    finally:
        s_f.close()

    # 3. Single scan_errors query per root + nested dir/removed subtree reconcile.
    n_root = tmp_path / "nested_root"
    n_root.mkdir()
    for i in range(4):
        (n_root / f"d{i}").mkdir()
    p_dir = n_root / "parent"
    ok_child = p_dir / "ok_sub"
    rm_child = p_dir / "rm_sub"
    locked_child = p_dir / "locked_sub"
    ok_child.mkdir(parents=True)
    rm_child.mkdir(parents=True)
    locked_child.mkdir(parents=True)
    (ok_child / "ok.wav").write_bytes(wav_a)
    (rm_child / "gone.wav").write_bytes(b"")
    (locked_child / "keep_bad.wav").write_bytes(b"")

    real_scandir = scanner_mod.safe_scandir

    def _deny_set(blocked: set[Path]):
        def _wrap(path: Path | str):
            if Path(path) in blocked:
                raise PermissionError("simulated")
            return real_scandir(path)

        return _wrap

    db_n = tmp_path / "nested.sqlite3"
    s_n = LibraryStore(db_n)
    try:
        r_n = s_n.add_root(n_root)
        sc_n = LibraryScanner(db_n)
        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "safe_scandir", _deny_set({ok_child}))
            assert sc_n.scan_root(r_n.id).errors == 3
        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "safe_scandir", _deny_set({p_dir}))
            assert sc_n.scan_root(r_n.id).errors == 1
        with s_n.transaction() as db:
            for i in range(4):
                db.execute(
                    "INSERT INTO scan_errors(root_id,rel_path,entry_type) "
                    "VALUES (?,?,'dir')",
                    (r_n.id, f"d{i}"),
                )
            db.executemany(
                "INSERT INTO scan_errors(root_id,rel_path,entry_type,ignored) "
                "VALUES (?,?,'file',1)",
                [(r_n.id, f"Other/x{i}.wav") for i in range(16)],
            )
        rm_child.rename(tmp_path / "moved_outside_sub")

        seen_other = 0
        old_open = scanner_mod.open_connection

        def _obs_open(*args, **kwargs):
            conn = old_open(*args, **kwargs)
            old_rf = conn.row_factory

            def _rf(cursor, values):
                nonlocal seen_other
                if any(
                    isinstance(v, str) and v.startswith("Other/") for v in values
                ):
                    seen_other += 1
                return old_rf(cursor, values)

            conn.row_factory = _rf
            return conn

        target_ids = [
            e.id
            for e in s_n.list_scan_errors()
            if e.rel_path == "parent" or e.rel_path.startswith("d")
        ]
        assert len(target_ids) == 5
        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "open_connection", _obs_open)
            mp.setattr(scanner_mod, "safe_scandir", _deny_set({locked_child}))
            rep_n = sc_n.retry_scan_errors(error_ids=target_ids)
        assert rep_n.recovered == 5
        assert seen_other <= 16
        rem_rels = sorted(e.rel_path for e in s_n.list_scan_errors())
        assert rem_rels == ["parent/locked_sub", "parent/locked_sub/keep_bad.wav"]
        assert s_n.total_file_count() == 1

        # Same-batch parent (smaller id) + child dir (larger id) must not double-recover.
        (locked_child / "keep_bad.wav").write_bytes(wav_a)
        with s_n.transaction() as db:
            db.execute(
                "DELETE FROM scan_errors WHERE root_id = ? AND rel_path = ?",
                (r_n.id, "parent/locked_sub"),
            )
            cur_p = db.execute(
                "INSERT INTO scan_errors(root_id,rel_path,entry_type) "
                "VALUES (?,'parent','dir')",
                (r_n.id,),
            )
            cur_c = db.execute(
                "INSERT INTO scan_errors(root_id,rel_path,entry_type) "
                "VALUES (?,'parent/locked_sub','dir')",
                (r_n.id,),
            )
            parent_eid = int(cur_p.lastrowid)
            child_eid = int(cur_c.lastrowid)
        assert parent_eid < child_eid
        rep_pair = sc_n.retry_scan_errors(error_ids=[parent_eid, child_eid])
        assert rep_pair.recovered == 1
        assert s_n.total_file_count() == 2
        assert s_n.list_scan_errors() == []
    finally:
        s_n.close()

    # 4. Banner distinguishes recovered dir entries from indexed files & remaining count.
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from audiosearch.browser.scan_errors_dialog import ScanErrorsDialog

    b_root = tmp_path / "banner_root"
    pack = b_root / "pack"
    pack.mkdir(parents=True)
    (pack / "empty.wav").write_bytes(b"")
    db_b = tmp_path / "banner.sqlite3"
    s_b = LibraryStore(db_b)
    try:
        r_b = s_b.add_root(b_root)
        sc_b = LibraryScanner(db_b)
        with monkeypatch.context() as mp:
            mp.setattr(scanner_mod, "safe_scandir", _deny_set({pack}))
            assert sc_b.scan_root(r_b.id).errors == 1
        app = QApplication.instance() or QApplication([])
        dlg = ScanErrorsDialog(s_b)
        try:
            dlg._on_retry_selected()
            deadline = time.monotonic() + 5.0
            while not dlg._notified_report and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.01)
            assert dlg._notified_report is True
            txt = dlg.banner_label.text()
            assert "成功入库 0 个文件" in txt
            assert "恢复异常项 1" in txt
            assert "当前列表剩余 1" in txt
            assert "成功入库 1" not in txt
        finally:
            dlg.close()
            app.processEvents()
    finally:
        s_b.close()


def test_recheck_8cb65b0_scoped_cache_exact_unicode_and_error_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from audiosearch.library import scanner as scanner_mod

    wav_raw = _build_wav_bytes(nframes=32)
    real_scandir = scanner_mod.safe_scandir

    def _deny_exact(blocked: set[str]):
        def _wrap(path: Path | str):
            if str(path) in blocked:
                raise PermissionError("simulated")
            return real_scandir(path)

        return _wrap

    # 1. Folder case rename updates only matching folder_ci_cache entry.
    if os.name == "nt":
        c_root = tmp_path / "scoped_cache"
        c_root.mkdir()
        for i in range(4):
            sub = c_root / f"A{i:02d}"
            sub.mkdir()
            (sub / "bad.wav").write_bytes(b"")
            (sub / "ok.wav").write_bytes(wav_raw)
        pack = c_root / "ZZPack"
        pack.mkdir()
        for i in range(8):
            (pack / f"t_{i:02d}.wav").write_bytes(wav_raw)
        (pack / "bad.wav").write_bytes(b"")
        db_c = tmp_path / "scoped_cache.sqlite3"
        s_c = LibraryStore(db_c)
        try:
            r_c = s_c.add_root(c_root)
            sc_c = LibraryScanner(db_c)
            assert sc_c.scan_root(r_c.id).errors == 5
            rows = sorted(s_c.list_scan_errors(), key=lambda e: e.id)
            pack.rename(c_root / "tmp_mid").rename(c_root / "zzpack")
            orig_move = scanner_mod._ParentScopedCaseIndex.move_many
            leaked: list[str] = []

            def _spy_move(self, pairs):
                moves = list(pairs)
                owned = set(self._by_parent)
                orig_move(self, moves)
                if "ZZPack" not in owned and "zzpack" not in owned:
                    leaked.extend(
                        n for _, n in moves if n.startswith("zzpack/")
                    )

            with monkeypatch.context() as mp:
                mp.setattr(
                    scanner_mod._ParentScopedCaseIndex, "move_many", _spy_move
                )
                res = sc_c.retry_scan_errors(error_ids=[e.id for e in rows])
            assert res.still_failed == 5
            assert leaked == []
        finally:
            s_c.close()

    # 2. Exact sibling keys preserve unreadable U+1C90 when U+10D0 is readable.
    if os.name == "nt":
        u_root = tmp_path / "unicode_sibs"
        u_par = u_root / "parent"
        blocked_d = u_par / "\u1c90"
        readable_d = u_par / "\u10d0"
        blocked_d.mkdir(parents=True)
        if not readable_d.exists():
            readable_d.mkdir(parents=True)
            (blocked_d / "blocked.wav").write_bytes(wav_raw)
            db_u = tmp_path / "unicode_sibs.sqlite3"
            s_u = LibraryStore(db_u)
            try:
                r_u = s_u.add_root(u_root)
                sc_u = LibraryScanner(db_u)
                with monkeypatch.context() as mp:
                    mp.setattr(
                        scanner_mod, "safe_scandir", _deny_exact({str(blocked_d)})
                    )
                    assert sc_u.scan_root(r_u.id).errors == 1
                with monkeypatch.context() as mp:
                    mp.setattr(
                        scanner_mod, "safe_scandir", _deny_exact({str(u_par)})
                    )
                    assert sc_u.scan_root(r_u.id).errors == 1
                (readable_d / "ok.wav").write_bytes(wav_raw)
                p_eid = next(
                    e.id for e in s_u.list_scan_errors() if e.rel_path == "parent"
                )
                with monkeypatch.context() as mp:
                    mp.setattr(
                        scanner_mod, "safe_scandir", _deny_exact({str(blocked_d)})
                    )
                    rep_u = sc_u.retry_scan_errors(error_ids=[p_eid])
                    assert rep_u.files_indexed == 1
                    assert [e.rel_path for e in s_u.list_scan_errors()] == [
                        "parent/\u1c90"
                    ]
                    assert sc_u.scan_root(r_u.id).errors == 1
                    assert [e.rel_path for e in s_u.list_scan_errors()] == [
                        "parent/\u1c90"
                    ]
            finally:
                s_u.close()

    # 3. Case-renamed denied child dir stays singular & ignored file keeps flag.
    if os.name == "nt":
        m_root = tmp_path / "migrate_case"
        m_par = m_root / "Pack"
        m_sub = m_par / "Sub"
        m_sub.mkdir(parents=True)
        bad_f = m_par / "bad.wav"
        bad_f.write_bytes(b"")
        db_m = tmp_path / "migrate_case.sqlite3"
        s_m = LibraryStore(db_m)
        try:
            r_m = s_m.add_root(m_root)
            sc_m = LibraryScanner(db_m)
            with monkeypatch.context() as mp:
                mp.setattr(scanner_mod, "safe_scandir", _deny_exact({str(m_sub)}))
                assert sc_m.scan_root(r_m.id).errors == 2
            file_err = next(
                e for e in s_m.list_scan_errors() if e.rel_path == "Pack/bad.wav"
            )
            s_m.set_scan_errors_ignored([file_err.id], True)
            with monkeypatch.context() as mp:
                mp.setattr(scanner_mod, "safe_scandir", _deny_exact({str(m_par)}))
                assert sc_m.scan_root(r_m.id).errors == 1
            m_sub = m_sub.rename(m_par / "tmp_sub").rename(m_par / "sub")
            bad_f = bad_f.rename(m_par / "tmp_bad.wav").rename(m_par / "BAD.wav")
            p_id = next(
                e.id for e in s_m.list_scan_errors() if e.rel_path == "Pack"
            )
            with monkeypatch.context() as mp:
                mp.setattr(scanner_mod, "safe_scandir", _deny_exact({str(m_sub)}))
                sc_m.retry_scan_errors(error_ids=[p_id])
                assert sc_m.scan_root(r_m.id).errors == 2
            assert [e.rel_path for e in s_m.list_scan_errors()] == ["Pack/sub"]
            ign_rows = s_m.list_scan_errors(ignored_only=True)
            assert [e.rel_path for e in ign_rows] == ["Pack/BAD.wav"]
        finally:
            s_m.close()

    # 4. Moved parent and replaced child directory clean stale descendant errors.
    for mode in ("moved_parent", "replaced_child"):
        rm_root = tmp_path / f"rm_{mode}"
        rm_par = rm_root / "Pack"
        rm_sub = rm_par / "Sub"
        rm_sub.mkdir(parents=True)
        (rm_sub / "bad.wav").write_bytes(b"")
        db_rm = tmp_path / f"rm_{mode}.sqlite3"
        s_rm = LibraryStore(db_rm)
        try:
            r_rm = s_rm.add_root(rm_root)
            sc_rm = LibraryScanner(db_rm)
            assert sc_rm.scan_root(r_rm.id).errors == 1
            with monkeypatch.context() as mp:
                mp.setattr(scanner_mod, "safe_scandir", _deny_exact({str(rm_par)}))
                assert sc_rm.scan_root(r_rm.id).errors == 1
            p_id = next(
                e.id for e in s_rm.list_scan_errors() if e.rel_path == "Pack"
            )
            target = rm_par if mode == "moved_parent" else rm_sub
            target.rename(tmp_path / f"out_{mode}")
            if mode == "replaced_child":
                rm_sub.write_bytes(b"regular file")
            sc_rm.retry_scan_errors(error_ids=[p_id])
            assert s_rm.list_scan_errors() == []
        finally:
            s_rm.close()
