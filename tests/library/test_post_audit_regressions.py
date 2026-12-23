"""Permanent behavioral regression tests for post-audit Track A fixes (#1-#8 + cleanup)."""

from __future__ import annotations

import errno
import json
import os
import sqlite3
import statistics
import struct
import subprocess
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
import soundfile as sf

import audiosearch.browser.reaper_setup as reaper_setup_mod
import audiosearch.library.batch_rename as rename_mod
import audiosearch.library.metadata_writer as writer_mod
import audiosearch.library.scanner as scanner_mod
from audiosearch.audioio.video import probe_video
from audiosearch.browser.main_window import create_app
from audiosearch.browser.metadata_dialogs import WriteBackDialog
from audiosearch.catalog.embedded import read_embedded_metadata
from audiosearch.library.batch_rename import execute_batch_rename, undo_rename_batch
from audiosearch.library.metadata_writer import (
    _active_write_batch,
    _hash_ogg_audio_packets_v1,
    build_write_back_preview,
    compute_audio_hash,
    execute_write_back,
    is_write_batch_active,
    is_write_batch_recoverable,
    undo_write_batch,
)
from audiosearch.library.peaks import PeakData, compute_file_peaks
from audiosearch.library.scanner import LibraryScanner, _case_fold_1to1, _ParentScopedCaseIndex
from audiosearch.library.schema import VIDEO_PROBE_VERSION
from audiosearch.library.store import LibraryStore, QueryFilter
from tests.ai.test_browser_ai_ui import _wait_until

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _tone(path: Path, *, frames: int = 8000, freq: float = 440.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 8000
    data = (0.25 * np.sin(np.arange(frames) * 2.0 * np.pi * freq / sr)).astype(np.float32)
    sf.write(str(path), data, sr)


def _chunk(tag: bytes, data: bytes) -> bytes:
    pad = b"\x00" if (len(data) & 1) else b""
    return tag + struct.pack("<I", len(data)) + data + pad


def _walk_riff_chunks_raw(path: Path) -> list[tuple[bytes, bytes]]:
    raw = path.read_bytes()
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
    pos = 12
    out: list[tuple[bytes, bytes]] = []
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        sz = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        out.append((cid, raw[pos + 8 : pos + 8 + sz]))
        pos = pos + 8 + sz + (sz & 1)
    return out


def _make_mp3(path: Path, n_frames: int = 6) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((b"\xff\xfb\x90\x00" + b"\x00" * 413) * n_frames)


def _init_library(tmp_path: Path):
    root = tmp_path / "sfx"
    root.mkdir(parents=True, exist_ok=True)
    store = LibraryStore(tmp_path / "lib.sqlite3")
    rid = store.add_root(root).id
    scanner = LibraryScanner(store.db_path)

    def scan():
        rep = scanner.scan_root(rid)
        return rep, store.query_page(offset=0, limit=50)

    return root, store, rid, scan


# --- #1 [P1]: Undo preserves unrelated edits & reports same-field conflicts ---


def test_undo_preserves_subsequent_unrelated_and_reports_same_field_conflict(
    tmp_path: Path,
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        wav = root / "sample.wav"
        _tone(wav)
        orig_bytes = wav.read_bytes()
        _rep, rows = scan()
        fid = rows[0].id

        # 1. Write fx_name, then edit unrelated field `notes` (DB-only), then undo batch.
        store.update_file_metadata(fid, {"fx_name": "new-name"}, source="user")
        b1 = execute_write_back(store, [fid])
        assert b1.status == "committed" and len(b1.succeeded) == 1

        store.update_file_metadata(fid, {"notes": "later"}, source="user")
        u1 = undo_write_batch(store, b1.batch_id)
        assert u1.status == "reverted"
        assert wav.read_bytes() == orig_bytes
        canon1 = store.get_canonical_metadata(fid)
        assert canon1["notes"] == ("later", "user", True)
        assert canon1["fx_name"] == ("new-name", "user", True)
        assert "保留后续编辑字段" not in u1.restored[0].message

        # 2. Discard, write fx_name="v1", then edit SAME field fx_name="v2" + notes="keep".
        store.discard_dirty_metadata([fid])
        store.update_file_metadata(fid, {"fx_name": "v1"}, source="user")
        b2 = execute_write_back(store, [fid])
        assert b2.status == "committed"

        store.update_file_metadata(fid, {"fx_name": "v2", "notes": "keep"}, source="user")
        u2 = undo_write_batch(store, b2.batch_id)
        assert u2.status == "reverted"
        assert wav.read_bytes() == orig_bytes
        canon2 = store.get_canonical_metadata(fid)
        assert canon2["fx_name"] == ("v2", "user", True)
        assert canon2["notes"] == ("keep", "user", True)
        assert "fx_name" in u2.restored[0].message
        assert "保留后续编辑字段" in u2.restored[0].message
    finally:
        store.close()


# --- #2 [P1]: 1:1 case key & Windows Straße/Strasse coexistence ---


def test_case_fold_1to1_avoids_multi_char_and_non_bijective_collisions() -> None:
    assert _case_fold_1to1("Straße.wav") != _case_fold_1to1("Strasse.wav")
    assert _case_fold_1to1("Foo.WAV") == _case_fold_1to1("foo.wav")
    assert _case_fold_1to1("Drums") == _case_fold_1to1("drums")
    assert _case_fold_1to1("ÄÖÜ.wav") == _case_fold_1to1("äöü.wav")
    assert _case_fold_1to1("straße.wav") != _case_fold_1to1("straẞe.wav")


@pytest.mark.skipif(os.name != "nt", reason="Windows NTFS filename coexistence test")
def test_windows_distinct_unicode_filenames_and_folders_never_merge_ids(
    tmp_path: Path,
) -> None:
    root, store, rid, scan = _init_library(tmp_path)
    try:
        # Files: Straße.wav + Strasse.wav in same directory
        _tone(root / "Straße.wav", frames=8000)
        # Folders: Straße/ + Strasse/ sibling directories
        _tone(root / "Straße" / "a.wav", frames=8000)
        # Normal ASCII case-rename candidate
        _tone(root / "drums" / "Kick.wav", frames=8000)

        _rep1, rows1 = scan()
        by_rel1 = {r.rel_path: r for r in rows1}
        fid_sharp = by_rel1["Straße.wav"].id
        fid_folder_a = by_rel1["Straße/a.wav"].id
        fid_kick = by_rel1["drums/Kick.wav"].id
        store.set_note(fid_sharp, "sharp-note")
        store.set_note(fid_folder_a, "sharp-folder-note")
        store.set_note(fid_kick, "kick-note")

        # Add Strasse.wav & Strasse/b.wav alongside existing Straße entries
        _tone(root / "Strasse.wav", frames=9000)
        _tone(root / "Strasse" / "b.wav", frames=9000)
        assert (root / "Straße.wav").is_file() and (root / "Strasse.wav").is_file()

        # Perform genuine ASCII case-only rename drums -> Drums, Kick.wav -> kick.wav
        tmp_dir = root / "_drums_tmp"
        (root / "drums").rename(tmp_dir)
        tmp_dir.rename(root / "Drums")
        k_old = root / "Drums" / "Kick.wav"
        k_tmp = root / "Drums" / "_kick_tmp.wav"
        k_new = root / "Drums" / "kick.wav"
        k_old.rename(k_tmp)
        k_tmp.rename(k_new)

        rep2, rows2 = scan()
        assert rep2.removed == 0
        rels = {r.rel_path for r in rows2}
        assert rels == {
            "Straße.wav",
            "Strasse.wav",
            "Straße/a.wav",
            "Strasse/b.wav",
            "Drums/kick.wav",
        }
        assert store.get_file(fid_sharp).filename == "Straße.wav"
        assert store.get_file(fid_sharp).note == "sharp-note"
        assert store.get_file(fid_folder_a).rel_path == "Straße/a.wav"
        assert store.get_file(fid_folder_a).note == "sharp-folder-note"
        assert store.get_file(fid_kick).rel_path == "Drums/kick.wav"
        assert store.get_file(fid_kick).note == "kick-note"

        # Even if Straße.wav is deleted and a new file Strasse2 isn't matched,
        # deleting Straße.wav while Strasse.wav already exists must NOT steal fid_sharp!
        (root / "Straße.wav").unlink()
        _rep3, rows3 = scan()
        assert {r.filename for r in rows3 if "/" not in r.rel_path} == {"Strasse.wav"}
        assert store.get_file(fid_sharp) is None

        # Even if Straße_only.wav is deleted and Strasse_only.wav is created in one step,
        # 1:1 case key ensures Strasse_only.wav gets a fresh ID rather than stealing the old ID!
        _tone(root / "Straße_only.wav", frames=8000)
        _rep4, _ = scan()
        fid_only = next(
            r.id for r in store.query_page(offset=0, limit=50) if r.filename == "Straße_only.wav"
        )
        store.set_note(fid_only, "old-only")
        (root / "Straße_only.wav").unlink()
        _tone(root / "Strasse_only.wav", frames=8000)
        _rep5, rows5 = scan()
        rec_new_only = next(r for r in rows5 if r.filename == "Strasse_only.wav")
        assert rec_new_only.id != fid_only
        assert rec_new_only.note == ""
        assert store.get_root(rid) is not None
    finally:
        store.close()


# --- #3 [P1]: Depth-limit skip protects existing deep records & reports reasons ---


def test_skipped_deep_tree_protects_records_and_reports_skip_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        deep_dir = root / "a" / "b"
        deep_dir.mkdir(parents=True)
        _tone(deep_dir / "deep.wav")
        shallow = root / "shallow_gone.wav"
        _tone(shallow)

        rep1, rows1 = scan()
        assert rep1.added == 2
        by_name = {r.filename: r for r in rows1}
        deep_id = by_name["deep.wav"].id
        store.set_note(deep_id, "must survive")
        store.set_favorites([deep_id], True)
        store.update_file_metadata(deep_id, {"notes": "dirty keep"})

        # Delete shallow sibling genuinely while clamping MAX_SCAN_DEPTH to 1
        shallow.unlink()
        monkeypatch.setattr(scanner_mod, "MAX_SCAN_DEPTH", 1)
        rep2, _rows2 = scan()

        assert rep2.status == "completed"
        assert rep2.removed == 1  # Only shallow_gone.wav deleted
        assert rep2.skipped_dirs == 1
        assert any("a/b" in r for r in rep2.skip_reasons)

        fresh = store.get_file(deep_id)
        assert fresh is not None
        assert fresh.note == "must survive"
        assert fresh.favorite is True
        assert fresh.is_dirty is True
        assert store.get_canonical_metadata(deep_id)["notes"] == ("dirty keep", "user", True)
        folder_rels = set(store.list_all_folder_paths(fresh.root_id).keys())
        assert "a" in folder_rels and "a/b" in folder_rels
    finally:
        store.close()


# --- #4 [P1]: Atomic batch rename & undo DB transaction + manifest retention ---


def test_batch_rename_and_undo_atomic_db_rollback_and_manifest_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        p_a = root / "alpha.wav"
        p_b = root / "beta.wav"
        _tone(p_a, freq=220.0)
        _tone(p_b, freq=880.0)
        bytes_a = p_a.read_bytes()
        bytes_b = p_b.read_bytes()

        _rep, rows = scan()
        by_name = {r.filename: r for r in rows}
        id_a = by_name["alpha.wav"].id
        id_b = by_name["beta.wav"].id

        # Cyclic swap alpha <-> beta with SQLite trigger failing status='committed'
        store.update_file_metadata(id_a, {"fx_name": "beta"})
        store.update_file_metadata(id_b, {"fx_name": "alpha"})
        store._conn().execute(
            "CREATE TRIGGER fail_ren_commit BEFORE UPDATE OF status ON rename_batches "
            "WHEN NEW.status='committed' BEGIN SELECT RAISE(ABORT, 'status failure'); END"
        )
        res_fail = execute_batch_rename(store, [id_a, id_b], "{FXName}")
        assert res_fail.status == "failed"
        # Both DB and disk rolled back atomically: no filename/content swap!
        assert store.get_file(id_a).filename == "alpha.wav"
        assert store.get_file(id_b).filename == "beta.wav"
        assert p_a.read_bytes() == bytes_a
        assert p_b.read_bytes() == bytes_b

        # Disk rollback failure keeps rename_manifest.json intact for recovery!
        real_two_phase = rename_mod._two_phase_rename
        calls = {"n": 0}

        def _fail_second_call(pairs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("disk locked during rollback")
            return real_two_phase(pairs)

        monkeypatch.setattr(rename_mod, "_two_phase_rename", _fail_second_call)
        res_rb_fail = execute_batch_rename(store, [id_a], "renamed_{OrigName}")
        monkeypatch.setattr(rename_mod, "_two_phase_rename", real_two_phase)
        assert res_rb_fail.status == "failed"
        assert Path(res_rb_fail.manifest_path).is_file()
        assert "保留恢复清单" in res_rb_fail.failed[0].message
        # Restore alpha.wav on disk manually before next sub-case
        (root / "renamed_alpha.wav").rename(p_a)

        # Drop commit trigger, run real rename, then fail status='reverted' on undo
        store._conn().execute("DROP TRIGGER fail_ren_commit")
        res_ok = execute_batch_rename(store, [id_a, id_b], "{FXName}")
        assert res_ok.status == "committed"
        assert store.get_file(id_a).filename == "beta.wav"
        assert store.get_file(id_b).filename == "alpha.wav"

        store._conn().execute(
            "CREATE TRIGGER fail_ren_revert BEFORE UPDATE OF status ON rename_batches "
            "WHEN NEW.status='reverted' BEGIN SELECT RAISE(ABORT, 'revert failure'); END"
        )
        with pytest.raises(sqlite3.IntegrityError, match="revert failure"):
            undo_rename_batch(store, res_ok.batch_id)
        # DB & disk both rolled back to committed post-rename state!
        assert store.get_file(id_a).filename == "beta.wav"
        assert store.get_file(id_b).filename == "alpha.wav"
        assert (root / "beta.wav").read_bytes() == bytes_a
        assert (root / "alpha.wav").read_bytes() == bytes_b
        assert store.get_rename_batch(res_ok.batch_id).status == "committed"
    finally:
        store.close()


# --- #5 [P1]: Interrupted pending write recovery & active-writer lock guard ---


def test_interrupted_pending_write_recoverable_while_active_writer_blocked(
    tmp_path: Path,
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    db_path = store.db_path
    path = root / "one.wav"
    _tone(path)
    orig_bytes = path.read_bytes()
    _rep, rows = scan()
    fid = rows[0].id

    # Inject final status='committed' update failure
    store._conn().execute(
        "CREATE TRIGGER fail_wb_commit BEFORE UPDATE OF status ON write_batches "
        "WHEN NEW.status='committed' BEGIN SELECT RAISE(ABORT, 'status failure'); END"
    )
    store.update_file_metadata(fid, {"description": "changed"}, source="user")
    with pytest.raises(sqlite3.IntegrityError, match="status failure"):
        execute_write_back(store, [fid])
    store.close()

    assert path.read_bytes() != orig_bytes
    reopened = LibraryStore(db_path)
    try:
        batch = reopened.list_write_batches()[0]
        assert batch.status == "pending"
        batch_dir = Path(batch.backup_dir)
        assert (batch_dir / "manifest.json").is_file()

        # 1. Active in-process lock strictly blocks undo
        entered = threading.Event()
        release = threading.Event()

        def _hold_in_process() -> None:
            with _active_write_batch(batch.batch_id, batch_dir):
                entered.set()
                release.wait(5)

        th = threading.Thread(target=_hold_in_process)
        th.start()
        try:
            assert entered.wait(2)
            assert is_write_batch_active(batch.batch_id, batch_dir) is True
            assert is_write_batch_recoverable(batch) is False
            with pytest.raises(ValueError, match="正在写回|仅支持撤销"):
                undo_write_batch(reopened, batch.batch_id)
        finally:
            release.set()
            th.join(3)

        # 2. Cross-process write.lock held by child process strictly blocks undo,
        #    and auto-releases when child exits!
        lock_script = (
            "import os, sys, time\n"
            "from pathlib import Path\n"
            "from audiosearch.library.metadata_writer import _acquire_batch_file_lock\n"
            "fd, p = _acquire_batch_file_lock(Path(sys.argv[1]))\n"
            "print('LOCKED', flush=True)\n"
            "sys.stdin.readline()\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", lock_script, str(batch_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            line = proc.stdout.readline().strip() if proc.stdout else ""
            assert line == "LOCKED"
            assert is_write_batch_active(batch.batch_id, batch_dir) is True
            assert is_write_batch_recoverable(batch) is False
            with pytest.raises(ValueError, match="正在写回|仅支持撤销"):
                undo_write_batch(reopened, batch.batch_id)
        finally:
            if proc.stdin:
                proc.stdin.write("\n")
                proc.stdin.flush()
            proc.wait(timeout=5)

        # After child process exits, stale write.lock is unlocked -> recoverable!
        assert is_write_batch_active(batch.batch_id, batch_dir) is False
        assert is_write_batch_recoverable(batch) is True

        # 3. WriteBackDialog displays interrupted pending batch as undoable & reverts it!
        create_app([])
        dlg = WriteBackDialog(reopened, None, async_preview=False)
        try:
            assert dlg.batches_table.rowCount() == 1
            assert dlg.batches_table.item(0, 3).text() == "中断（可撤销）"
            dlg.batches_table.setCurrentCell(0, 0)
            dlg.batches_table.selectRow(0)
            dlg._on_undo_selected()
            _wait_until(
                lambda: dlg.batches_table.item(0, 3).text() == "已撤销",
                timeout_ms=4000,
            )
        finally:
            dlg.close()

        assert path.read_bytes() == orig_bytes
        assert reopened.get_write_batch(batch.batch_id).status == "reverted"
    finally:
        reopened.close()


def test_empty_and_invalid_pending_batches_never_recoverable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _root, store, _rid, _scan = _init_library(tmp_path)
    try:
        # 1. Pending batch with no manifest.json
        dir_no_manifest = tmp_path / "b_no_manifest"
        dir_no_manifest.mkdir()
        b1 = store.create_write_batch(
            "b_no_manifest", file_count=1, backup_dir=str(dir_no_manifest), status="pending"
        )
        assert is_write_batch_recoverable(b1) is False
        with pytest.raises(ValueError, match="仅支持撤销"):
            undo_write_batch(store, b1.batch_id)

        # 2. Pending batch with empty entries: []
        dir_empty_entries = tmp_path / "b_empty_entries"
        dir_empty_entries.mkdir()
        (dir_empty_entries / "manifest.json").write_text(
            json.dumps({"batch_id": "b_empty_entries", "entries": []}), encoding="utf-8"
        )
        b2 = store.create_write_batch(
            "b_empty_entries",
            file_count=0,
            backup_dir=str(dir_empty_entries),
            status="pending",
        )
        assert is_write_batch_recoverable(b2) is False
        with pytest.raises(ValueError, match="仅支持撤销"):
            undo_write_batch(store, b2.batch_id)

        # 3. Pending batch whose manifest references missing backup file
        dir_missing_bak = tmp_path / "b_missing_bak"
        dir_missing_bak.mkdir()
        (dir_missing_bak / "manifest.json").write_text(
            json.dumps(
                {
                    "batch_id": "b_missing_bak",
                    "entries": [
                        {"file_id": 1, "backup_file": "1.json", "reverted": False}
                    ],
                }
            ),
            encoding="utf-8",
        )
        b3 = store.create_write_batch(
            "b_missing_bak", file_count=1, backup_dir=str(dir_missing_bak), status="pending"
        )
        assert is_write_batch_recoverable(b3) is False
        with pytest.raises(ValueError, match="仅支持撤销"):
            undo_write_batch(store, b3.batch_id)

        # 4. Pending batch with all entries already reverted
        dir_all_rev = tmp_path / "b_all_rev"
        dir_all_rev.mkdir()
        (dir_all_rev / "1.json").write_text("{}", encoding="utf-8")
        (dir_all_rev / "manifest.json").write_text(
            json.dumps(
                {
                    "batch_id": "b_all_rev",
                    "entries": [
                        {"file_id": 1, "backup_file": "1.json", "reverted": True}
                    ],
                }
            ),
            encoding="utf-8",
        )
        b4 = store.create_write_batch(
            "b_all_rev", file_count=1, backup_dir=str(dir_all_rev), status="pending"
        )
        assert is_write_batch_recoverable(b4) is False
        with pytest.raises(ValueError, match="仅支持撤销"):
            undo_write_batch(store, b4.batch_id)

        # 5. Empty / whitespace backup_dir MUST NOT fall back to CWD even with decoy manifest
        decoy_cwd = tmp_path / "decoy_cwd"
        decoy_cwd.mkdir()
        (decoy_cwd / "1.json").write_text("{}", encoding="utf-8")
        for bid, raw_dir in (("b_empty_dir", ""), ("b_space_dir", "   ")):
            (decoy_cwd / "manifest.json").write_text(
                json.dumps(
                    {
                        "batch_id": bid,
                        "entries": [
                            {"file_id": 1, "backup_file": "1.json", "reverted": False}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            monkeypatch.chdir(decoy_cwd)
            b_empty = store.create_write_batch(
                bid, file_count=1, backup_dir=raw_dir, status="pending"
            )
            assert is_write_batch_recoverable(b_empty) is False
            with pytest.raises(ValueError, match="仅支持撤销|备份目录"):
                undo_write_batch(store, b_empty.batch_id)
    finally:
        store.close()


# --- #6 [P1]: Legacy v1 Ogg/Opus backup undo compatibility & tamper guard ---


def test_legacy_ogg_v1_backup_undo_compat_and_tamper_guard(tmp_path: Path) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        ogg_ok = root / "legacy_ok.ogg"
        opus_ok = root / "legacy_ok.opus"
        ogg_tampered = root / "legacy_tampered.ogg"
        _tone(ogg_ok, freq=330.0)
        opus_samples = (0.25 * np.sin(np.arange(9600) * 2.0 * np.pi * 440.0 / 48000)).astype(
            np.float32
        )
        sf.write(str(opus_ok), opus_samples, 48000, format="OGG", subtype="OPUS")
        _tone(ogg_tampered, freq=660.0)
        v1_ok = _hash_ogg_audio_packets_v1(ogg_ok)
        v2_ok = compute_audio_hash(ogg_ok, "ogg")
        v1_opus = _hash_ogg_audio_packets_v1(opus_ok)
        v2_opus = compute_audio_hash(opus_ok, "opus")
        assert v1_ok != v2_ok and v1_opus != v2_opus

        _rep, rows = scan()
        by_name = {r.filename: r for r in rows}
        id_ok = by_name["legacy_ok.ogg"].id
        id_opus = by_name["legacy_ok.opus"].id
        id_tampered = by_name["legacy_tampered.ogg"].id

        store.update_file_metadata(id_ok, {"fx_name": "ogg-v1-compat"})
        store.update_file_metadata(id_opus, {"fx_name": "opus-v1-compat"})
        store.update_file_metadata(id_tampered, {"fx_name": "ogg-v1-tampered"})
        res = execute_write_back(store, [id_ok, id_opus, id_tampered])
        assert res.status == "committed" and len(res.succeeded) == 3

        # Verify new v2 backups record ogg_hash_version = 2
        bdir = Path(res.backup_dir)
        manifest_path = bdir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest["entries"]:
            assert entry["ogg_hash_version"] == 2
            # Downgrade manifest & backup JSON to exact legacy 092a95a v1 schema
            entry.pop("ogg_hash_version", None)
            bp = bdir / entry["backup_file"]
            brec = json.loads(bp.read_text(encoding="utf-8"))
            assert brec.pop("ogg_hash_version") == 2
            target_p = Path(brec["path"])
            brec["audio_sha256"] = _hash_ogg_audio_packets_v1(target_p)
            bp.write_text(json.dumps(brec, ensure_ascii=False), encoding="utf-8")
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

        # Tamper audio payload of legacy_tampered.ogg externally
        _tone(ogg_tampered, freq=990.0)

        undo_res = undo_write_batch(store, res.batch_id)
        assert undo_res.status == "partial_reverted"
        assert [o.file_id for o in undo_res.restored] == [id_ok, id_opus]
        assert [o.file_id for o in undo_res.failed] == [id_tampered]
        assert "不一致" in undo_res.failed[0].message
        # Verified intact v2 audio hash on restored legacy_ok.ogg & legacy_ok.opus
        assert compute_audio_hash(ogg_ok, "ogg") == v2_ok
        assert compute_audio_hash(opus_ok, "opus") == v2_opus
        assert store.get_canonical_metadata(id_ok)["fx_name"] == ("ogg-v1-compat", "user", True)
        assert store.get_canonical_metadata(id_opus)["fx_name"] == ("opus-v1-compat", "user", True)
    finally:
        store.close()


# --- #7 [P2]: WAV trailing managed chunks updated in place, no duplication ---


def test_wav_trailing_managed_chunks_updated_in_place_without_duplication(
    tmp_path: Path,
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
        bext = bytearray(602)
        bext[0:8] = b"old-desc"
        ixml = (
            b"<?xml version='1.0' encoding='UTF-8'?>"
            b"<BWFXML><IXML_VERSION>1.50</IXML_VERSION>"
            b"<USER><NOTES>old-note</NOTES></USER></BWFXML>"
        )
        body = (
            b"WAVE"
            + _chunk(b"fmt ", fmt)
            + _chunk(b"data", b"\x00" * 2000)
            + _chunk(b"LIST", b"INFO" + _chunk(b"INAM", b"old-name\x00"))
            + _chunk(b"bext", bytes(bext))
            + _chunk(b"iXML", ixml)
        )
        wav = root / "tail.wav"
        wav.write_bytes(_chunk(b"RIFF", body))

        _rep, rows = scan()
        fid = rows[0].id

        store.update_file_metadata(
            fid, {"fx_name": "new-name", "description": "new-desc", "notes": "new-note"}
        )
        b1 = execute_write_back(store, [fid])
        assert b1.status == "committed"

        chunks1 = _walk_riff_chunks_raw(wav)
        info_chunks1 = [b for cid, b in chunks1 if cid == b"LIST" and b.startswith(b"INFO")]
        bext_chunks1 = [b for cid, b in chunks1 if cid == b"bext"]
        ixml_chunks1 = [b for cid, b in chunks1 if cid == b"iXML"]
        assert len(info_chunks1) == 1
        assert len(bext_chunks1) == 1
        assert len(ixml_chunks1) == 1

        # Clear fx_name, description, notes -> LIST/INFO dropped completely, no stale resurrection!
        store.update_file_metadata(fid, {"fx_name": "", "description": "", "notes": ""})
        b2 = execute_write_back(store, [fid])
        assert b2.status == "committed"

        chunks2 = _walk_riff_chunks_raw(wav)
        info_chunks2 = [b for cid, b in chunks2 if cid == b"LIST" and b.startswith(b"INFO")]
        assert info_chunks2 == []
        assert store.get_canonical_metadata(fid)["fx_name"][0] == ""
        assert store.get_canonical_metadata(fid)["notes"][0] == ""

        # Undo clear restores new-name cleanly
        u2 = undo_write_batch(store, b2.batch_id)
        assert u2.status == "reverted"
        chunks3 = _walk_riff_chunks_raw(wav)
        info_chunks3 = [b for cid, b in chunks3 if cid == b"LIST" and b.startswith(b"INFO")]
        assert len(info_chunks3) == 1
        assert b"new-name" in info_chunks3[0]
    finally:
        store.close()


# --- #8 [P2]: Equal-length tag rewrites always advance mtime_ns ---


def test_equal_length_tag_rewrite_refreshes_mtime_across_formats(tmp_path: Path) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        mp3 = root / "sample.mp3"
        wav = root / "sample.wav"
        flac = root / "sample.flac"
        _make_mp3(mp3)
        _tone(wav)
        _tone(flac)
        for p in (mp3, wav, flac):
            os.utime(p, (1700000000, 1700000000))

        _rep, rows = scan()
        by_ext = {r.ext: r.id for r in rows}

        for ext, path in (("mp3", mp3), ("wav", wav), ("flac", flac)):
            fid = by_ext[ext]
            store.update_file_metadata(fid, {"fx_name": "new-name"})
            assert execute_write_back(store, [fid]).status == "committed"
            before = path.stat()
            content = path.read_bytes()

            store.update_file_metadata(fid, {"fx_name": "abc-name"})
            assert execute_write_back(store, [fid]).status == "committed"
            assert path.read_bytes() != content
            after = path.stat()
            assert (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
            assert after.st_mtime_ns > before.st_mtime_ns
    finally:
        store.close()


# --- Cleanup #9b: reaper_setup._atomic_write_bytes PermissionError retry ---


def test_reaper_setup_atomic_write_retries_transient_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "Scripts" / "audiosearch_spot_bridge.lua"
    real_replace = os.replace
    attempts = {"n": 0}

    def _flaky_replace(src, dst):
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise PermissionError(13, "transient sharing lock")
        return real_replace(src, dst)

    monkeypatch.setattr(reaper_setup_mod.os, "replace", _flaky_replace)
    monkeypatch.setattr(reaper_setup_mod.time, "sleep", lambda _s: None)
    reaper_setup_mod._atomic_write_bytes(target, b"-- ok\n")
    assert attempts["n"] == 3
    assert target.read_bytes() == b"-- ok\n"
    assert not list(target.parent.glob("*.tmp.*"))
    assert writer_mod.SUPPORTED_WRITE_EXTS >= {"wav", "mp3", "flac", "ogg", "opus"}


# --- Follow-up P1 #1: WAV undo preserves sibling LIST/INFO & exact chunk slots ---


def test_wav_undo_deleted_managed_chunk_preserves_following_sibling_chunks(
    tmp_path: Path,
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
        extra_info = _chunk(b"LIST", b"INFO" + _chunk(b"ISFT", b"Recorder ABC\x00"))
        adtl = _chunk(b"LIST", b"adtl" + _chunk(b"labl", b"\x01\x00\x00\x00Marker\x00"))

        # Case A: two trailing LIST/INFO chunks after data; deleting first must not touch second.
        body_a = (
            b"WAVE"
            + _chunk(b"fmt ", fmt)
            + _chunk(b"data", b"\x00" * 2000)
            + _chunk(b"LIST", b"INFO" + _chunk(b"INAM", b"Original\x00"))
            + extra_info
            + adtl
        )
        wav_a = root / "double_after.wav"
        orig_a = _chunk(b"RIFF", body_a)
        wav_a.write_bytes(orig_a)

        # Case B: first LIST/INFO before data, second LIST/INFO after data, plus simultaneous
        # iXML insertion and bext update.
        bext_old = bytearray(602)
        bext_old[0:7] = b"olddesc"
        body_b = (
            b"WAVE"
            + _chunk(b"fmt ", fmt)
            + _chunk(b"bext", bytes(bext_old))
            + _chunk(b"LIST", b"INFO" + _chunk(b"INAM", b"FrontName\x00"))
            + _chunk(b"data", b"\x01" * 2000)
            + extra_info
        )
        wav_b = root / "split_around_data.wav"
        orig_b = _chunk(b"RIFF", body_b)
        wav_b.write_bytes(orig_b)

        _rep, rows = scan()
        by_name = {r.filename: r.id for r in rows}
        fid_a = by_name["double_after.wav"]
        fid_b = by_name["split_around_data.wav"]

        store.update_file_metadata(fid_a, {"fx_name": ""})
        store.update_file_metadata(
            fid_b, {"fx_name": "", "description": "updateddesc", "notes": "added-ixml"}
        )
        written = execute_write_back(store, [fid_a, fid_b])
        assert written.status == "committed" and len(written.succeeded) == 2
        assert extra_info in wav_a.read_bytes()
        assert adtl in wav_a.read_bytes()
        assert extra_info in wav_b.read_bytes()

        undone = undo_write_batch(store, written.batch_id)
        assert undone.status == "reverted"
        assert wav_a.read_bytes() == orig_a
        assert wav_b.read_bytes() == orig_b

        # Case C: legacy backup without chunk_ops still undoes cleanly.
        store.discard_dirty_metadata([fid_a])
        store.update_file_metadata(fid_a, {"fx_name": "UpdatedLegacy"})
        b_legacy = execute_write_back(store, [fid_a])
        bak_path = Path(b_legacy.backup_dir) / f"{fid_a}.json"
        brec = json.loads(bak_path.read_text(encoding="utf-8"))
        assert "chunk_ops" in brec["payload"]
        brec["payload"].pop("chunk_ops")
        bak_path.write_text(json.dumps(brec, ensure_ascii=False), encoding="utf-8")
        u_legacy = undo_write_batch(store, b_legacy.batch_id)
        assert u_legacy.status == "reverted"
        assert wav_a.read_bytes() == orig_a
    finally:
        store.close()


# --- Follow-up P1 #2: Interrupted write-back WAL plan & full reconciliation ---


def test_interrupted_write_back_enospc_aborts_and_reconciles_unrecorded_backups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    db_path = store.db_path
    try:
        p1, p2, p3 = root / "a_first.wav", root / "b_second.wav", root / "c_third.wav"
        for p, freq in ((p1, 220.0), (p2, 440.0), (p3, 660.0)):
            _tone(p, freq=freq)
        orig_bytes = [p.read_bytes() for p in (p1, p2, p3)]
        _rep, rows = scan()
        ids = [r.id for r in sorted(rows, key=lambda r: r.filename)]

        # 1. ENOSPC on 2nd manifest.json write: file 1 & 2 replaced, file 3 MUST NOT be touched!
        for fid in ids:
            store.update_file_metadata(fid, {"description": "changed"})
        real_write_json = writer_mod._write_json_atomic
        attempts = {"n": 0}

        def _enospc_on_second_manifest(path: Path, payload: dict) -> None:
            if path.name == "manifest.json":
                attempts["n"] += 1
                if attempts["n"] >= 2:
                    raise OSError(errno.ENOSPC, "simulated full backup volume")
            return real_write_json(path, payload)

        monkeypatch.setattr(writer_mod, "_write_json_atomic", _enospc_on_second_manifest)
        with pytest.raises(OSError) as exc_info:
            execute_write_back(store, ids)
        monkeypatch.setattr(writer_mod, "_write_json_atomic", real_write_json)
        assert exc_info.value.errno == errno.ENOSPC
        assert p3.read_bytes() == orig_bytes[2], "ENOSPC 后仍继续改写了第 3 份文件"
    finally:
        store.close()

    reopened = LibraryStore(db_path)
    try:
        batch = reopened.list_write_batches()[0]
        assert batch.status == "pending"
        assert is_write_batch_recoverable(batch) is True
        manifest_data = json.loads(
            (Path(batch.backup_dir) / "manifest.json").read_text(encoding="utf-8")
        )
        assert len(manifest_data["entries"]) == 1

        # Undo reconciles entry #1 + unrecorded backup #2 + confirms untouched planned #3!
        undo_res = undo_write_batch(reopened, batch.batch_id)
        assert undo_res.status == "reverted"
        assert [p.read_bytes() for p in (p1, p2, p3)] == orig_bytes
        assert not any(read_embedded_metadata(p).description for p in (p1, p2, p3))

        # 2. Missing backup for a modified planned file MUST stay partial_reverted (never reverted).
        for fid in ids[:2]:
            reopened.update_file_metadata(fid, {"description": "changed2"})
        attempts["n"] = 0
        monkeypatch.setattr(writer_mod, "_write_json_atomic", _enospc_on_second_manifest)
        with pytest.raises(OSError):
            execute_write_back(reopened, ids[:2])
        monkeypatch.setattr(writer_mod, "_write_json_atomic", real_write_json)

        batch2 = reopened.list_write_batches()[0]
        b2_dir = Path(batch2.backup_dir)
        (b2_dir / f"{ids[1]}.json").unlink()
        u_part = undo_write_batch(reopened, batch2.batch_id)
        assert u_part.status == "partial_reverted"
        assert [o.file_id for o in u_part.restored] == [ids[0]]
        assert [o.file_id for o in u_part.failed] == [ids[1]]
        assert p1.read_bytes() == orig_bytes[0]
        assert read_embedded_metadata(p2).description == "changed2"
        # Retry still refuses to falsely mark as 'reverted'!
        u_retry = undo_write_batch(reopened, batch2.batch_id)
        assert u_retry.status == "partial_reverted"
        assert [o.file_id for o in u_retry.failed] == [ids[1]]

        # 3. ENOSPC on initial plan.json write touches ZERO audio files!
        reopened.update_file_metadata(ids[2], {"description": "never-written"})

        def _enospc_on_plan(path: Path, payload: dict) -> None:
            if path.name == "plan.json":
                raise OSError(errno.ENOSPC, "plan write failed")
            return real_write_json(path, payload)

        monkeypatch.setattr(writer_mod, "_write_json_atomic", _enospc_on_plan)
        with pytest.raises(OSError):
            execute_write_back(reopened, [ids[2]])
        monkeypatch.setattr(writer_mod, "_write_json_atomic", real_write_json)
        assert p3.read_bytes() == orig_bytes[2]
        assert reopened.list_write_batches()[0].status == "failed"
    finally:
        reopened.close()


# --- Follow-up P1 #3: Untagged Ogg/Opus v2 (f4342b1) & v1 (092a95a) undo compat ---


def test_untagged_ogg_and_opus_v2_and_v1_backups_and_explicit_version_guard(
    tmp_path: Path,
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        ogg = root / "f4342b1.ogg"
        opus = root / "f4342b1.opus"
        _tone(ogg, freq=330.0)
        opus_audio = (0.25 * np.sin(np.arange(9600) * 2.0 * np.pi * 440.0 / 48000)).astype(
            np.float32
        )
        sf.write(str(opus), opus_audio, 48000, format="OGG", subtype="OPUS")
        v2_ogg = compute_audio_hash(ogg, "ogg")
        v2_opus = compute_audio_hash(opus, "opus")

        _rep, rows = scan()
        ids = [r.id for r in rows]
        for fid in ids:
            store.update_file_metadata(fid, {"fx_name": "untagged-v2"})
        res = execute_write_back(store, ids)
        assert res.status == "committed" and len(res.succeeded) == 2

        # Strip ogg_hash_version while keeping v2 audio_sha256 (exact f4342b1 backup format).
        bdir = Path(res.backup_dir)
        mpath = bdir / "manifest.json"
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        for entry in manifest["entries"]:
            entry.pop("ogg_hash_version", None)
            bp = bdir / entry["backup_file"]
            brec = json.loads(bp.read_text(encoding="utf-8"))
            brec.pop("ogg_hash_version", None)
            bp.write_text(json.dumps(brec, ensure_ascii=False), encoding="utf-8")
        mpath.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

        u_v2 = undo_write_batch(store, res.batch_id)
        assert u_v2.status == "reverted", [f.message for f in u_v2.failed]
        assert compute_audio_hash(ogg, "ogg") == v2_ogg
        assert compute_audio_hash(opus, "opus") == v2_opus

        # Explicit ogg_hash_version=2 MUST reject a v1 hash (no silent downgrade).
        store.update_file_metadata(ids[0], {"fx_name": "strict-v2"})
        res2 = execute_write_back(store, [ids[0]])
        bp2 = Path(res2.backup_dir) / f"{ids[0]}.json"
        brec2 = json.loads(bp2.read_text(encoding="utf-8"))
        assert brec2["ogg_hash_version"] == 2
        brec2["audio_sha256"] = _hash_ogg_audio_packets_v1(Path(brec2["path"]))
        bp2.write_text(json.dumps(brec2, ensure_ascii=False), encoding="utf-8")
        u_strict = undo_write_batch(store, res2.batch_id)
        assert u_strict.status == "committed" and len(u_strict.failed) == 1
        assert "不一致" in u_strict.failed[0].message
    finally:
        store.close()


# --- Follow-up P1 #4: Deferred SQLite COMMIT failure rolls back tx & disk ---


def test_deferred_commit_failure_rolls_back_transaction_and_disk_for_rename_and_undo(
    tmp_path: Path,
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    db_path = store.db_path
    try:
        wav = root / "one.wav"
        _tone(wav)
        orig_bytes = wav.read_bytes()
        fid = scan()[1][0].id

        conn = store._conn()
        conn.executescript(
            """
            CREATE TABLE ft_parent(id INTEGER PRIMARY KEY);
            CREATE TABLE ft_child(
                id INTEGER REFERENCES ft_parent(id) DEFERRABLE INITIALLY DEFERRED
            );
            CREATE TRIGGER reject_commit AFTER UPDATE OF status ON rename_batches
            WHEN NEW.status='committed' BEGIN INSERT INTO ft_child VALUES(1); END;
            """
        )
        res = execute_batch_rename(store, [fid], "renamed_{OrigName}")
        assert res.status == "failed"
        assert conn.in_transaction is False
        assert wav.exists() and wav.read_bytes() == orig_bytes
        assert not (root / "renamed_one.wav").exists()

        # Drop commit trigger, run real rename, then fail undo COMMIT via deferred FK!
        conn.execute("DROP TRIGGER reject_commit")
        res_ok = execute_batch_rename(store, [fid], "renamed_{OrigName}")
        assert res_ok.status == "committed"
        assert (root / "renamed_one.wav").exists()

        conn.executescript(
            """
            CREATE TRIGGER reject_revert AFTER UPDATE OF status ON rename_batches
            WHEN NEW.status='reverted' BEGIN INSERT INTO ft_child VALUES(1); END;
            """
        )
        with pytest.raises(sqlite3.IntegrityError):
            undo_rename_batch(store, res_ok.batch_id)
        assert conn.in_transaction is False
        assert (root / "renamed_one.wav").exists()
        assert not wav.exists()
    finally:
        store.close()

    reopened = LibraryStore(db_path)
    try:
        rec = reopened.get_file(fid)
        assert rec is not None and rec.filename == "renamed_one.wav"
        assert reopened.get_rename_batch(res_ok.batch_id).status == "committed"
    finally:
        reopened.close()


# --- Follow-up P1 #5: Independent Unicode parent dirs & 50k path index perf ---


@pytest.mark.skipif(os.name != "nt", reason="Windows NTFS Unicode parent coexistence")
def test_independent_unicode_parent_dirs_never_exchange_ids(tmp_path: Path) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        first = root / "\u1c90" / "x.wav"
        second = root / "\u10d0" / "x.wav"
        first_nested = root / "\u1c90" / "sub" / "y.wav"
        second_nested = root / "\u10d0" / "sub" / "y.wav"
        _tone(first)
        _tone(first_nested)
        _rep1, rows1 = scan()
        by_rel1 = {r.rel_path: r.id for r in rows1}
        fid_first = by_rel1["\u1c90/x.wav"]
        fid_nested = by_rel1["\u1c90/sub/y.wav"]
        store.update_file_metadata(fid_first, {"notes": "first only"})
        store.set_note(fid_nested, "nested only")

        if second.exists():
            pytest.skip("当前卷将 U+1C90 与 U+10D0 视作同一目录")
        _tone(second, frames=9000)
        _tone(second_nested, frames=9000)
        assert not first.samefile(second)

        _rep2, rows2 = scan()
        assert len(rows2) == 4
        target = build_write_back_preview(store, [fid_first]).items[0].path
        assert target.samefile(first)
        assert store.get_file(fid_nested).full_path.samefile(first_nested)
        assert store.get_file(fid_nested).note == "nested only"
    finally:
        store.close()


def test_parent_scoped_case_index_50k_perf_and_cancel() -> None:
    prefix = (
        "音效素材库/电影大片/武器打击爆炸/核心素材包_2026_高清无损版/"
        "Metal_Impacts_Heavy_Library/SubFolder_"
    )
    paths = [f"{prefix}{i // 50:04d}/FX_Impact_Heavy_Metal_Hit_{i:05d}.wav" for i in range(50_000)]
    assert len(paths[0]) >= 109

    ev = threading.Event()
    times_ms: list[float] = []
    idx: _ParentScopedCaseIndex | None = None
    for _ in range(3):
        t0 = time.perf_counter()
        idx = _ParentScopedCaseIndex.build(paths, cancel_event=ev)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    assert idx is not None
    assert len(idx._by_parent) == 1000
    assert len(idx._folded) == 0  # Strictly lazy: zero upfront Unicode folding!
    assert statistics.median(times_ms) < 200.0, f"50k init regression: {times_ms}"

    # Cancellation stops build promptly.
    ev.set()
    cancelled = _ParentScopedCaseIndex.build(paths, cancel_event=ev)
    assert len(cancelled._by_parent) == 0


# --- Follow-up P2 #8: Upgrade refreshes legacy video metadata & waveform cache ---


def _make_synthetic_mp4(
    path: Path, *, video_sec: int, audio_sec: int, audio_delay_sec: int = 0
) -> Path:
    sr = 44100
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as dest:
        video = dest.add_stream("mpeg4", rate=15)
        video.width, video.height, video.pix_fmt = 64, 64, "yuv420p"
        audio = dest.add_stream("aac", rate=sr)
        audio.layout = "stereo"
        for _ in range(15 * video_sec):
            vf = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), dtype="uint8"), format="rgb24")
            for pkt in video.encode(vf):
                dest.mux(pkt)
        for pkt in video.encode():
            dest.mux(pkt)
        total_samples = audio_sec * sr
        for start in range(0, total_samples, 1024):
            t = np.arange(start, min(start + 1024, total_samples)) / sr
            mono = 0.35 * np.sin(2.0 * np.pi * 440.0 * t)
            af = av.AudioFrame.from_ndarray(
                np.stack([mono, mono]).astype("float32"), format="fltp", layout="stereo"
            )
            af.sample_rate = sr
            af.time_base = Fraction(1, sr)
            af.pts = start + audio_delay_sec * sr
            for pkt in audio.encode(af):
                dest.mux(pkt)
        for pkt in audio.encode():
            dest.mux(pkt)
    return path


def test_upgrade_migration_refreshes_legacy_video_metadata_and_peaks_preserving_audio(
    tmp_path: Path,
) -> None:
    root = tmp_path / "media"
    delayed = _make_synthetic_mp4(root / "lag.mp4", video_sec=3, audio_sec=2, audio_delay_sec=1)
    tail = _make_synthetic_mp4(root / "tail.mp4", video_sec=1, audio_sec=2, audio_delay_sec=0)
    wav = root / "keep.wav"
    _tone(wav)

    db_path = tmp_path / "upgrade_video.sqlite3"
    store = LibraryStore(db_path)
    try:
        rid = store.add_root(root).id
        LibraryScanner(db_path).scan_root(rid)
        recs = {r.filename: r for r in store.query_page(offset=0, limit=20)}
        lag_id, tail_id, wav_id = recs["lag.mp4"].id, recs["tail.mp4"].id, recs["keep.wav"].id

        # Attach user edits & collection membership that MUST survive upgrade re-probe.
        store.set_note(tail_id, "keep-video-note")
        store.set_favorites([tail_id], True)
        coll = store.create_collection("VideoFavs")
        store.add_files_to_collection(coll.id, [tail_id])
        store.update_file_metadata(tail_id, {"notes": "dirty-video-note"})

        # Seed stale legacy f4342b1 state: wrong duration on tail.mp4, bogus 2.023s peaks on lag,
        # valid peaks on keep.wav, and drop probe_version column to simulate pre-upgrade schema.
        stale_arr = np.zeros((2, 64, 2), dtype=np.float32)
        stale_arr[:, :, 0] = -0.5
        stale_arr[:, :, 1] = 0.5
        stale_lag_peaks = PeakData(
            duration_seconds=2.023,
            sample_rate_hz=44100,
            channel_count=2,
            points=64,
            peaks=stale_arr,
        )
        store.save_cached_peaks(
            lag_id, recs["lag.mp4"].mtime_ns, stale_lag_peaks, requested_points=64
        )
        wav_peaks = compute_file_peaks(wav, points=64, mtime_ns=recs["keep.wav"].mtime_ns)
        store.save_cached_peaks(wav_id, recs["keep.wav"].mtime_ns, wav_peaks, requested_points=64)

        conn = store._conn()
        with conn:
            conn.execute("UPDATE files SET duration_sec = 1.0 WHERE id = ?", (tail_id,))
            conn.execute("ALTER TABLE files DROP COLUMN probe_version")
    finally:
        store.close()

    # Reopen store: schema migration adds probe_version & purges ONLY video caches.
    upgraded = LibraryStore(db_path)
    try:
        recs_pre = {r.filename: r for r in upgraded.query_page(offset=0, limit=20)}
        assert upgraded.get_cached_peaks(lag_id, recs_pre["lag.mp4"].mtime_ns, 64) is None
        assert upgraded.get_cached_peaks(wav_id, recs_pre["keep.wav"].mtime_ns, 64) is not None

        # First rescan: videos re-probed in place (audio skipped at 0 ms overhead).
        rep1 = LibraryScanner(db_path).scan_root(rid)
        assert rep1.updated == 2 and rep1.skipped == 1 and rep1.added == 0 and rep1.removed == 0

        recs_after = {r.filename: r for r in upgraded.query_page(offset=0, limit=20)}
        assert recs_after["tail.mp4"].id == tail_id
        assert recs_after["lag.mp4"].id == lag_id
        assert recs_after["tail.mp4"].duration_sec == pytest.approx(
            probe_video(tail).duration_sec, abs=0.05
        )
        assert recs_after["tail.mp4"].note == "keep-video-note"
        assert recs_after["tail.mp4"].favorite is True
        assert upgraded.get_canonical_metadata(tail_id)["notes"] == (
            "dirty-video-note",
            "user",
            True,
        )
        coll_ids = [
            r.id
            for r in upgraded.query_page(
                offset=0, limit=20, filters=QueryFilter(collection_id=coll.id)
            )
        ]
        assert coll_ids == [tail_id]
        pv_row = upgraded._conn().execute(
            "SELECT probe_version FROM files WHERE id = ?", (tail_id,)
        ).fetchone()
        assert int(pv_row["probe_version"]) == VIDEO_PROBE_VERSION
        fresh_lag_dur = compute_file_peaks(delayed, points=64).duration_seconds
        assert fresh_lag_dur == pytest.approx(3.0, abs=0.1)

        # Second rescan: all 3 files skipped cleanly!
        rep2 = LibraryScanner(db_path).scan_root(rid)
        assert rep2.updated == 0 and rep2.skipped == 3
    finally:
        upgraded.close()


# --- Follow-up P2 #9: Rename manifest persisted before disk move & truthful error ---


def test_rename_persists_manifest_before_move_and_never_lies_about_missing_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        wav = root / "one.wav"
        _tone(wav)
        fid = scan()[1][0].id

        # 1. Manifest write failure MUST abort before _two_phase_rename touches disk.
        rename_called = {"n": 0}
        real_rename = rename_mod._two_phase_rename
        real_write_manifest = rename_mod._write_manifest_atomic

        def _fail_manifest(path: Path, data: dict) -> None:
            raise OSError(errno.ENOSPC, "simulated full backup volume")

        def _spy_rename(pairs):
            rename_called["n"] += 1
            return real_rename(pairs)

        monkeypatch.setattr(rename_mod, "_write_manifest_atomic", _fail_manifest)
        monkeypatch.setattr(rename_mod, "_two_phase_rename", _spy_rename)
        res = execute_batch_rename(store, [fid], "renamed_{OrigName}")
        assert res.status == "failed"
        assert rename_called["n"] == 0
        assert wav.is_file()
        assert res.manifest_path == ""
        assert "已保留恢复清单" not in res.failed[0].message

        # 2. If manifest disappears before DB failure + rollback failure, message MUST NOT lie.
        created_manifests: list[Path] = []

        def _record_manifest(path: Path, data: dict) -> None:
            created_manifests.append(path)
            return real_write_manifest(path, data)

        calls = {"n": 0}

        def _fail_second_rename_and_drop_manifest(pairs):
            calls["n"] += 1
            if calls["n"] == 2:
                for mp in created_manifests:
                    mp.unlink(missing_ok=True)
                raise PermissionError("locked during rollback")
            return real_rename(pairs)

        monkeypatch.setattr(rename_mod, "_write_manifest_atomic", _record_manifest)
        monkeypatch.setattr(rename_mod, "_two_phase_rename", _fail_second_rename_and_drop_manifest)
        store._conn().execute(
            "CREATE TRIGGER fail_commit_no_manifest BEFORE UPDATE OF status ON rename_batches "
            "WHEN NEW.status='committed' BEGIN SELECT RAISE(ABORT, 'db fail'); END"
        )
        res2 = execute_batch_rename(store, [fid], "renamed_{OrigName}")
        assert res2.status == "failed"
        assert res2.manifest_path == ""
        assert "已保留恢复清单" not in res2.failed[0].message
        assert "恢复清单未写入或不存在" in res2.failed[0].message
    finally:
        store.close()
