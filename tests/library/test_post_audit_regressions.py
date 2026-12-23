"""Permanent behavioral regression tests for post-audit Track A fixes (#1-#8 + cleanup)."""

from __future__ import annotations

import base64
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
from types import SimpleNamespace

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


# --- Recheck P0 #1: External audio save never overwritten on write-back or undo ---


def test_recheck_p0_external_audio_save_never_overwritten_during_write_or_undo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        wav = root / "one.wav"
        flac = root / "two.flac"
        _tone(wav, freq=440.0)
        _tone(flac, freq=440.0)
        _rep, rows = scan()
        by_name = {r.filename: r.id for r in rows}
        wav_id = by_name["one.wav"]
        flac_id = by_name["two.flac"]

        # 1. External 880 Hz WAV save after {fid}.json backup (even with preserved mtime_ns!).
        store.update_file_metadata(wav_id, {"description": "tag-only change"})
        real_write_json = writer_mod._write_json_atomic
        ext_hashes: list[str] = []

        def _after_backup(target: Path, payload: dict) -> None:
            real_write_json(target, payload)
            if target.name == f"{wav_id}.json":
                st_old = wav.stat()
                _tone(wav, freq=880.0)
                os.utime(wav, ns=(st_old.st_atime_ns, st_old.st_mtime_ns))
                ext_hashes.append(writer_mod.hash_wav_data_chunk(wav))

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_json_atomic", _after_backup)
            res = execute_write_back(store, [wav_id])
        assert res.status == "failed" and len(ext_hashes) == 1
        assert writer_mod.hash_wav_data_chunk(wav) == ext_hashes[0]
        assert store.get_canonical_metadata(wav_id)["description"] == (
            "tag-only change",
            "user",
            True,
        )
        assert not (Path(res.backup_dir) / f"{wav_id}.json").exists()
        assert not list(root.glob(".audiosearch_tmp_*"))

        # 2. External save immediately before os.replace (after tmp creation) on WAV & FLAC.
        _tone(wav, freq=440.0)
        store.update_file_metadata(flac_id, {"description": "flac-tag"})
        real_write_fast = writer_mod._write_bytes_fsync_fast
        wav_race_hashes: list[str] = []

        def _race_before_wav_replace(target: Path, data: bytes | bytearray) -> None:
            real_write_fast(target, data)
            if target.name.startswith(".audiosearch_tmp_") and target.name.endswith("one.wav"):
                st_old = wav.stat()
                _tone(wav, freq=880.0)
                os.utime(wav, ns=(st_old.st_atime_ns, st_old.st_mtime_ns))
                wav_race_hashes.append(writer_mod.hash_wav_data_chunk(wav))

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_bytes_fsync_fast", _race_before_wav_replace)
            res_wav_race = execute_write_back(store, [wav_id])
        assert res_wav_race.status == "failed" and len(wav_race_hashes) == 1
        assert writer_mod.hash_wav_data_chunk(wav) == wav_race_hashes[0]
        assert not list(root.glob(".audiosearch_tmp_*"))

        real_advance = writer_mod._ensure_mtime_advanced
        flac_race_hashes: list[str] = []

        def _race_before_flac_replace(target: Path, old_ns: int) -> None:
            real_advance(target, old_ns)
            if target.name.startswith(".audiosearch_tmp_") and target.name.endswith("two.flac"):
                st_old = flac.stat()
                _tone(flac, freq=880.0)
                os.utime(flac, ns=(st_old.st_atime_ns, st_old.st_mtime_ns))
                flac_race_hashes.append(compute_audio_hash(flac, "flac"))

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_ensure_mtime_advanced", _race_before_flac_replace)
            res_flac_race = execute_write_back(store, [flac_id])
        assert res_flac_race.status == "failed" and len(flac_race_hashes) == 1
        assert compute_audio_hash(flac, "flac") == flac_race_hashes[0]
        assert store.get_canonical_metadata(flac_id)["description"] == ("flac-tag", "user", True)

        # 3. Undo also aborts before os.replace if external audio changes during restore.
        _tone(wav, freq=440.0)
        b_ok = execute_write_back(store, [wav_id])
        assert b_ok.status == "committed"
        undo_race_hashes: list[str] = []

        def _race_before_undo_replace(target: Path, data: bytes | bytearray) -> None:
            real_write_fast(target, data)
            if target.name.startswith(".audiosearch_tmp_") and target.name.endswith("one.wav"):
                st_old = wav.stat()
                _tone(wav, freq=880.0)
                os.utime(wav, ns=(st_old.st_atime_ns, st_old.st_mtime_ns))
                undo_race_hashes.append(writer_mod.hash_wav_data_chunk(wav))

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_bytes_fsync_fast", _race_before_undo_replace)
            u_race = undo_write_batch(store, b_ok.batch_id)
        assert u_race.status == "committed" and len(u_race.failed) == 1
        assert len(undo_race_hashes) == 1
        assert writer_mod.hash_wav_data_chunk(wav) == undo_race_hashes[0]
    finally:
        store.close()


# --- Recheck P1 #2: Live per-file DB re-validation & compare-and-clear dirty sync ---


def test_recheck_p1_live_file_validation_and_compare_and_clear_dirty_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, rid, scan = _init_library(tmp_path)
    editor = LibraryStore(store.db_path)
    try:
        _tone(root / "a.wav")
        _tone(root / "b.wav")
        _rep, rows = scan()
        a, b = sorted(rows, key=lambda r: r.filename)

        # 1. Another connection edits B before B is written (during on_progress).
        for rec in (a, b):
            store.update_file_metadata(rec.id, {"description": "initial"})

        def _edit_b_on_progress(i: int, _total: int, name: str) -> None:
            if i == 2 and name == "b.wav":
                editor.update_file_metadata(b.id, {"description": "latest"})

        res_edit = execute_write_back(store, [a.id, b.id], on_progress=_edit_b_on_progress)
        assert res_edit.status == "committed" and len(res_edit.succeeded) == 2
        assert read_embedded_metadata(b.full_path).description == "latest"
        assert editor.get_canonical_metadata(b.id)["description"] == ("latest", "embedded", False)

        # 2. Concurrent DB edit DURING disk write (after read, before sync): compare-and-clear
        #    MUST preserve the newer dirty=1 value and refresh files.description to "newer".
        store.update_file_metadata(a.id, {"description": "mid-old"})
        real_wav_write = writer_mod._write_wav_chunks_atomic

        def _concurrent_edit_after_disk_write(path: Path, **kwargs) -> None:
            real_wav_write(path, **kwargs)
            if path == a.full_path:
                editor.update_file_metadata(a.id, {"description": "mid-newer"})

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_wav_chunks_atomic", _concurrent_edit_after_disk_write)
            res_cc = execute_write_back(store, [a.id])
        assert res_cc.status == "committed" and len(res_cc.succeeded) == 1
        assert read_embedded_metadata(a.full_path).description == "mid-old"
        assert editor.get_canonical_metadata(a.id)["description"] == ("mid-newer", "user", True)
        assert editor.get_file(a.id).description == "mid-newer"
        assert editor.get_file(a.id).is_dirty is True
        assert "保留最新待写回字段" in res_cc.succeeded[0].message

        # 3. Root removed before B is written: B must NOT be touched on disk.
        root2 = tmp_path / "sfx2"
        root2.mkdir()
        p_c = root2 / "c.wav"
        _tone(p_c)
        rid2 = store.add_root(root2).id
        LibraryScanner(store.db_path).scan_root(rid2)
        c = next(r for r in store.query_page(offset=0, limit=50) if r.filename == "c.wav")
        store.update_file_metadata(a.id, {"description": "a-again"})
        store.update_file_metadata(c.id, {"description": "should-not-write"})

        def _remove_root2_on_progress(i: int, _total: int, name: str) -> None:
            if i == 2 and name == "c.wav":
                editor.remove_root(rid2)

        res_rm = execute_write_back(store, [a.id, c.id], on_progress=_remove_root2_on_progress)
        assert len(res_rm.succeeded) == 1 and len(res_rm.failed) == 1
        assert editor.get_file(c.id) is None
        assert read_embedded_metadata(p_c).description is None
        assert store.get_root(rid) is not None
    finally:
        editor.close()
        store.close()


# --- Recheck P1 #3: Committed batch ignores orphan backups; interrupted checks written state ---


def test_recheck_p1_undo_committed_ignores_orphan_and_interrupted_checks_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        _tone(root / "a.wav")
        _tone(root / "b.wav")
        _rep, rows = scan()
        a, b = sorted(rows, key=lambda r: r.filename)

        # 1. Failed pre-replace file cleans up its temporary backup JSON automatically.
        for rec in (a, b):
            store.update_file_metadata(rec.id, {"description": "initial"})
        real_wav_write = writer_mod._write_wav_chunks_atomic
        captured_orphan: dict[str, bytes] = {}

        def _lock_b(path: Path, **kwargs) -> None:
            if path == b.full_path:
                raise PermissionError("simulated lock")
            return real_wav_write(path, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_wav_chunks_atomic", _lock_b)
            batch1 = execute_write_back(store, [a.id, b.id])
        assert batch1.status == "committed" and len(batch1.succeeded) == 1
        b1_dir = Path(batch1.backup_dir)
        assert not (b1_dir / f"{b.id}.json").exists()

        # Simulate legacy 44aa4ad committed batch: remove plan.json & completed flag, plant an
        # orphan pre-write backup for failed file B, then write B in a subsequent batch.
        (b1_dir / "plan.json").unlink(missing_ok=True)
        m1_path = b1_dir / "manifest.json"
        m1 = json.loads(m1_path.read_text(encoding="utf-8"))
        m1.pop("completed", None)
        m1_path.write_text(json.dumps(m1, ensure_ascii=False), encoding="utf-8")

        orphan_b = {
            "file_id": b.id,
            "filename": b.filename,
            "path": str(b.full_path),
            "ext": "wav",
            "audio_sha256": writer_mod.hash_wav_data_chunk(b.full_path),
            "before_canonical": {},
            "after_canonical": {"description": "initial"},
            "dirty_updates": {"description": "initial"},
            "payload": {"format": "wav", "bext_b64": None, "info_b64": None, "ixml_b64": None},
        }
        captured_orphan["raw"] = json.dumps(orphan_b, ensure_ascii=False).encode("utf-8")
        (b1_dir / f"{b.id}.json").write_bytes(captured_orphan["raw"])

        store.update_file_metadata(b.id, {"description": "later valid writing"})
        batch2 = execute_write_back(store, [b.id])
        assert batch2.status == "committed"
        assert read_embedded_metadata(b.full_path).description == "later valid writing"

        u1 = undo_write_batch(store, batch1.batch_id)
        assert u1.status == "reverted"
        assert read_embedded_metadata(a.full_path).description is None
        assert read_embedded_metadata(b.full_path).description == "later valid writing"

        # 2. Interrupted pending batch with orphan backup for B MUST refuse to overwrite B's
        #    subsequent batch write because disk state does not match interrupted batch's intent.
        store.update_file_metadata(a.id, {"description": "pend-a"})
        b_pend = execute_write_back(store, [a.id])
        bp_dir = Path(b_pend.backup_dir)
        (bp_dir / f"{b.id}.json").write_bytes(captured_orphan["raw"])
        store.update_write_batch_status(b_pend.batch_id, "pending")
        u_pend = undo_write_batch(store, b_pend.batch_id)
        assert u_pend.status == "partial_reverted"
        assert [o.file_id for o in u_pend.restored] == [a.id]
        assert [o.file_id for o in u_pend.failed] == [b.id]
        assert read_embedded_metadata(b.full_path).description == "later valid writing"
    finally:
        store.close()


# --- Recheck P1 #4: Legacy WAV backup without chunk_ops preserves survivor / rejects conflict ---


def test_recheck_p1_legacy_wav_backup_preserves_survivor_and_rejects_conflict(
    tmp_path: Path,
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
        extra_info = _chunk(b"LIST", b"INFO" + _chunk(b"ISFT", b"Recorder ABC\x00"))
        extra_ixml = _chunk(
            b"iXML",
            b"<?xml version='1.0' encoding='UTF-8'?>"
            b"<BWFXML><IXML_VERSION>1.50</IXML_VERSION><SCENE>S01</SCENE></BWFXML>",
        )
        first_ixml = _chunk(
            b"iXML",
            b"<?xml version='1.0' encoding='UTF-8'?>"
            b"<BWFXML><IXML_VERSION>1.50</IXML_VERSION>"
            b"<USER><NOTES>FirstNote</NOTES></USER></BWFXML>",
        )
        body = (
            b"WAVE"
            + _chunk(b"fmt ", fmt)
            + _chunk(b"data", b"\x00" * 2000)
            + _chunk(b"LIST", b"INFO" + _chunk(b"INAM", b"Original\x00"))
            + extra_info
            + first_ixml
            + extra_ixml
        )
        wav = root / "legacy_deleted.wav"
        orig_bytes = _chunk(b"RIFF", body)
        wav.write_bytes(orig_bytes)

        _rep, rows = scan()
        fid = rows[0].id
        store.update_file_metadata(fid, {"fx_name": "", "notes": ""})
        b1 = execute_write_back(store, [fid])
        assert b1.status == "committed"
        assert extra_info in wav.read_bytes() and b"INAM" not in wav.read_bytes()
        assert extra_ixml in wav.read_bytes() and b"FirstNote" not in wav.read_bytes()

        # Strip chunk_ops to match legacy 44aa4ad backup format.
        bak_path = Path(b1.backup_dir) / f"{fid}.json"
        brec = json.loads(bak_path.read_text(encoding="utf-8"))
        brec["payload"].pop("chunk_ops", None)
        bak_path.write_text(json.dumps(brec, ensure_ascii=False), encoding="utf-8")

        u1 = undo_write_batch(store, b1.batch_id)
        assert u1.status == "reverted", [f.message for f in u1.failed]
        assert wav.read_bytes() == orig_bytes

        # Ambiguous legacy backup: write updated fx_name="Changed" (did NOT delete LIST/INFO),
        # but disk now only has an independent ISFT chunk -> MUST refuse & preserve ISFT!
        store.discard_dirty_metadata([fid])
        wav2 = root / "legacy_conflict.wav"
        body2 = (
            b"WAVE"
            + _chunk(b"fmt ", fmt)
            + _chunk(b"data", b"\x01" * 2000)
            + _chunk(b"LIST", b"INFO" + _chunk(b"INAM", b"Orig2\x00"))
        )
        wav2.write_bytes(_chunk(b"RIFF", body2))
        _rep2, rows2 = scan()
        fid2 = next(r.id for r in rows2 if r.filename == "legacy_conflict.wav")
        store.update_file_metadata(fid2, {"fx_name": "Changed"})
        b2 = execute_write_back(store, [fid2])
        bak2 = Path(b2.backup_dir) / f"{fid2}.json"
        brec2 = json.loads(bak2.read_text(encoding="utf-8"))
        brec2["payload"].pop("chunk_ops", None)
        bak2.write_text(json.dumps(brec2, ensure_ascii=False), encoding="utf-8")

        # Replace disk LIST/INFO with foreign ISFT chunk while keeping identical audio data.
        conflict_body = (
            b"WAVE" + _chunk(b"fmt ", fmt) + _chunk(b"data", b"\x01" * 2000) + extra_info
        )
        wav2.write_bytes(_chunk(b"RIFF", conflict_body))
        u2 = undo_write_batch(store, b2.batch_id)
        assert u2.status == "committed" and len(u2.failed) == 1
        assert "冲突" in u2.failed[0].message
        assert extra_info in wav2.read_bytes()
    finally:
        store.close()


# --- Recheck P2 #5: Idempotent retry undo after manifest ENOSPC ---


def test_recheck_p2_retry_undo_idempotent_after_manifest_enospc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
        inam_chunk = _chunk(b"LIST", b"INFO" + _chunk(b"INAM", b"Original\x00"))
        wav_single = root / "single.wav"
        orig_single = _chunk(
            b"RIFF", b"WAVE" + _chunk(b"fmt ", fmt) + _chunk(b"data", b"\x00" * 2000) + inam_chunk
        )
        wav_single.write_bytes(orig_single)

        wav_twin = root / "twin.wav"
        orig_twin = _chunk(
            b"RIFF",
            b"WAVE"
            + _chunk(b"fmt ", fmt)
            + _chunk(b"data", b"\x02" * 2000)
            + inam_chunk
            + inam_chunk,
        )
        wav_twin.write_bytes(orig_twin)

        _rep, rows = scan()
        by_name = {r.filename: r.id for r in rows}
        fid_s, fid_t = by_name["single.wav"], by_name["twin.wav"]

        store.update_file_metadata(fid_s, {"fx_name": ""})
        b_s = execute_write_back(store, [fid_s])
        assert b_s.status == "committed" and b"INAM" not in wav_single.read_bytes()

        real_write_json = writer_mod._write_json_atomic

        def _enospc_manifest(target: Path, obj: dict) -> None:
            if target.name == "manifest.json":
                raise OSError(errno.ENOSPC, "backup volume full")
            real_write_json(target, obj)

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_json_atomic", _enospc_manifest)
            u_fail = undo_write_batch(store, b_s.batch_id)
        assert u_fail.status == "committed" and wav_single.read_bytes().count(b"INAM") == 1

        # Retry undo succeeds idempotently without duplicating INAM.
        u_ok = undo_write_batch(store, b_s.batch_id)
        assert u_ok.status == "reverted"
        assert wav_single.read_bytes() == orig_single
        assert wav_single.read_bytes().count(b"INAM") == 1

        # Twin identical LIST/INFO chunks: delete 1 of 2 -> 1st undo restores to 2 -> retry keeps 2.
        store.update_file_metadata(fid_t, {"fx_name": ""})
        b_t = execute_write_back(store, [fid_t])
        assert b_t.status == "committed" and wav_twin.read_bytes().count(b"INAM") == 1
        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_json_atomic", _enospc_manifest)
            undo_write_batch(store, b_t.batch_id)
        assert wav_twin.read_bytes().count(b"INAM") == 2
        u_twin = undo_write_batch(store, b_t.batch_id)
        assert u_twin.status == "reverted"
        assert wav_twin.read_bytes() == orig_twin
        assert wav_twin.read_bytes().count(b"INAM") == 2

        # Direct anti-duplicate guard inside _write_wav_chunks_atomic itself.
        info_body = b"INFO" + _chunk(b"INAM", b"Original\x00")
        ops = {
            "bext": {"action": "unchanged"},
            "info": {"action": "deleted", "after_data": True, "before_same_kind": False},
            "ixml": {"action": "unchanged"},
        }
        writer_mod._write_wav_chunks_atomic(
            wav_single,
            new_bext=None,
            new_info=info_body,
            new_ixml=None,
            drop_absent_managed=True,
            verify_embedded=False,
            chunk_ops=ops,
        )
        assert wav_single.read_bytes().count(b"INAM") == 1
    finally:
        store.close()


# --- Recheck Perf #6: 100 WAV manifest I/O budget & large-batch journal recovery ---


def test_recheck_perf_100_wav_manifest_volume_and_large_batch_journal_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        for i in range(100):
            _tone(root / f"clip_{i:03d}.wav", frames=2000)
        LibraryScanner(store.db_path).scan_root(store.list_roots()[0].id)
        rows = store.query_page(offset=0, limit=200)
        assert len(rows) == 100
        ids = [r.id for r in rows]
        for fid in ids:
            store.update_file_metadata(fid, {"description": f"desc-{fid}", "fx_name": f"fx-{fid}"})

        real_write_fast = writer_mod._write_bytes_fsync_fast
        real_append = writer_mod._append_progress_record
        io_bytes = {"plan": 0, "manifest": 0, "progress": 0}

        def _spy_write(path: Path, data: bytes | bytearray) -> None:
            name = path.name
            if "plan.json" in name:
                io_bytes["plan"] += len(data)
            elif "manifest.json" in name:
                io_bytes["manifest"] += len(data)
            real_write_fast(path, data)

        def _spy_append(path: Path, rec: dict) -> None:
            line = (json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
                "utf-8"
            )
            io_bytes["progress"] += len(line)
            real_append(path, rec)

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_bytes_fsync_fast", _spy_write)
            mp.setattr(writer_mod, "_append_progress_record", _spy_append)
            res = execute_write_back(store, ids)
        assert res.status == "committed" and len(res.succeeded) == 100
        write_meta_total = io_bytes["plan"] + io_bytes["manifest"] + io_bytes["progress"]
        assert write_meta_total < 250_000, io_bytes

        bdir = Path(res.backup_dir)
        manifest_obj = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        assert "planned" not in manifest_obj
        assert len(manifest_obj["entries"]) == 100
        assert not (bdir / "progress.jsonl").exists()

        io_bytes["plan"] = io_bytes["manifest"] = io_bytes["progress"] = 0
        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_bytes_fsync_fast", _spy_write)
            mp.setattr(writer_mod, "_append_progress_record", _spy_append)
            u_res = undo_write_batch(store, res.batch_id)
        assert u_res.status == "reverted" and len(u_res.restored) == 100
        undo_meta_total = io_bytes["manifest"] + io_bytes["progress"]
        assert undo_meta_total < 150_000, io_bytes
        assert not (bdir / "progress.jsonl").exists()

        # Interrupted large batch (> 10 files) hitting ENOSPC on 12th progress.jsonl append.
        sub_ids = ids[:12]
        sub_paths = [store.get_file(fid).full_path for fid in sub_ids]
        orig_sub = [p.read_bytes() for p in sub_paths]
        for fid in sub_ids:
            store.update_file_metadata(fid, {"description": "journal-enospc"})
        appends = {"n": 0}

        def _enospc_on_12th_progress(path: Path, rec: dict) -> None:
            appends["n"] += 1
            if appends["n"] >= 12:
                raise OSError(errno.ENOSPC, "journal disk full")
            real_append(path, rec)

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_append_progress_record", _enospc_on_12th_progress)
            with pytest.raises(OSError) as exc_info:
                execute_write_back(store, sub_ids)
        assert exc_info.value.errno == errno.ENOSPC
        pend_batch = store.list_write_batches()[0]
        assert pend_batch.status == "pending"
        assert not (Path(pend_batch.backup_dir) / "manifest.json").exists()
        assert (Path(pend_batch.backup_dir) / "progress.jsonl").is_file()
        assert is_write_batch_recoverable(pend_batch) is True

        u_pend = undo_write_batch(store, pend_batch.batch_id)
        assert u_pend.status == "reverted"
        assert [p.read_bytes() for p in sub_paths] == orig_sub
        assert not (Path(pend_batch.backup_dir) / "progress.jsonl").exists()

        # Committed large batch whose undo hits ENOSPC on final manifest.json retry cleanly
        # without misclassifying undo progress.jsonl as an interrupted write batch.
        for fid in sub_ids:
            store.update_file_metadata(fid, {"description": "undo-journal-retry"})
        b_large = execute_write_back(store, sub_ids)
        assert b_large.status == "committed"
        real_write_json = writer_mod._write_json_atomic

        def _fail_final_manifest(target: Path, data: dict) -> None:
            if target.name == "manifest.json":
                raise OSError(errno.ENOSPC, "final manifest full")
            real_write_json(target, data)

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_json_atomic", _fail_final_manifest)
            u_part = undo_write_batch(store, b_large.batch_id)
        assert u_part.status == "partial_reverted"
        assert (Path(b_large.backup_dir) / "progress.jsonl").is_file()
        u_retry = undo_write_batch(store, b_large.batch_id)
        assert u_retry.status == "reverted"
        assert [p.read_bytes() for p in sub_paths] == orig_sub
        assert not (Path(b_large.backup_dir) / "progress.jsonl").exists()

        # Interrupted 12-file batch with <= 10 written items + truncated UTF-8 tail in
        # progress.jsonl recovers cleanly and removes progress.jsonl after undo!
        for fid in sub_ids:
            store.update_file_metadata(fid, {"description": "trunc-journal"})
        appends2 = {"n": 0}

        def _enospc_on_7th_progress(path: Path, rec: dict) -> None:
            appends2["n"] += 1
            if appends2["n"] >= 7:
                raise OSError(errno.ENOSPC, "power loss on 7th")
            real_append(path, rec)

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_append_progress_record", _enospc_on_7th_progress)
            with pytest.raises(OSError) as exc_info2:
                execute_write_back(store, sub_ids)
        assert exc_info2.value.errno == errno.ENOSPC
        trunc_batch = store.list_write_batches()[0]
        trunc_prog = Path(trunc_batch.backup_dir) / "progress.jsonl"
        assert trunc_prog.is_file()
        # Append a corrupted/truncated UTF-8 trailing line to simulate mid-write power loss.
        with trunc_prog.open("ab") as fh:
            fh.write(b'{"batch_id":"bad","op":"written","entry":{"file_id":\xe4\xb8')
        u_trunc = undo_write_batch(store, trunc_batch.batch_id)
        assert u_trunc.status == "reverted"
        assert [p.read_bytes() for p in sub_paths] == orig_sub
        assert not trunc_prog.exists()
    finally:
        store.close()


def test_recheck_p0_large_over_1mib_wav_and_mp3_pre_replace_same_mtime_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        # > 1 MiB WAV (~1.4 MiB: 360,000 stereo/mono float32 or int16 frames).
        big_wav = root / "big.wav"
        n_frames = 720_000  # 1,440,000 bytes of int16 PCM (> 1 MiB)
        pcm_440 = (np.sin(np.arange(n_frames) * 2.0 * np.pi * 440.0 / 16000) * 12000).astype(
            "<i2"
        )
        pcm_880 = (np.sin(np.arange(n_frames) * 2.0 * np.pi * 880.0 / 16000) * 12000).astype(
            "<i2"
        )
        fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
        wav_440_bytes = _chunk(
            b"RIFF", b"WAVE" + _chunk(b"fmt ", fmt) + _chunk(b"data", pcm_440.tobytes())
        )
        wav_880_bytes = _chunk(
            b"RIFF", b"WAVE" + _chunk(b"fmt ", fmt) + _chunk(b"data", pcm_880.tobytes())
        )
        assert len(wav_440_bytes) == len(wav_880_bytes) > 1_048_576
        big_wav.write_bytes(wav_440_bytes)

        # > 1 MiB MP3 (~1.13 MiB: 2,800 MPEG frames of 417 bytes).
        big_mp3 = root / "big.mp3"
        mp3_a = (b"\xff\xfb\x90\x00" + b"\x11" * 413) * 2800
        mp3_b = (b"\xff\xfb\x90\x00" + b"\x22" * 413) * 2800
        assert len(mp3_a) == len(mp3_b) > 1_048_576
        big_mp3.write_bytes(mp3_a)

        _rep, rows = scan()
        by_name = {r.filename: r.id for r in rows}
        wav_id = by_name["big.wav"]
        mp3_id = by_name["big.mp3"]

        # 1. > 1 MiB WAV write-back: external same-size same-mtime overwrite right before replace.
        store.update_file_metadata(wav_id, {"description": "big-wav-tag"})
        real_verify = writer_mod._verify_target_unchanged_before_replace
        wav_ext_hashes: list[str] = []

        def _overwrite_big_wav_before_replace(path: Path, ext: str, **kwargs) -> None:
            if path == big_wav and not wav_ext_hashes:
                st_old = big_wav.stat()
                big_wav.write_bytes(wav_880_bytes)
                os.utime(big_wav, ns=(st_old.st_atime_ns, st_old.st_mtime_ns))
                wav_ext_hashes.append(writer_mod.hash_wav_data_chunk(big_wav))
            return real_verify(path, ext, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(
                writer_mod,
                "_verify_target_unchanged_before_replace",
                _overwrite_big_wav_before_replace,
            )
            res_w = execute_write_back(store, [wav_id])
        assert res_w.status == "failed" and len(wav_ext_hashes) == 1
        assert writer_mod.hash_wav_data_chunk(big_wav) == wav_ext_hashes[0]
        assert store.get_canonical_metadata(wav_id)["description"] == ("big-wav-tag", "user", True)

        # 2. > 1 MiB WAV undo: external same-size same-mtime overwrite right before replace.
        big_wav.write_bytes(wav_440_bytes)
        b_ok = execute_write_back(store, [wav_id])
        assert b_ok.status == "committed"
        written_bytes = big_wav.read_bytes()
        assert len(written_bytes) > 1_048_576
        # Replace data chunk payload in-place with equal-length 880 Hz PCM (keeping tags).
        idx_data = written_bytes.index(b"data") + 8
        tampered_written = (
            written_bytes[:idx_data]
            + pcm_880.tobytes()
            + written_bytes[idx_data + len(pcm_880.tobytes()) :]
        )
        assert len(tampered_written) == len(written_bytes)
        undo_ext_hashes: list[str] = []

        def _overwrite_big_wav_before_undo_replace(path: Path, ext: str, **kwargs) -> None:
            if path == big_wav and not undo_ext_hashes:
                st_old = big_wav.stat()
                big_wav.write_bytes(tampered_written)
                os.utime(big_wav, ns=(st_old.st_atime_ns, st_old.st_mtime_ns))
                undo_ext_hashes.append(writer_mod.hash_wav_data_chunk(big_wav))
            return real_verify(path, ext, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(
                writer_mod,
                "_verify_target_unchanged_before_replace",
                _overwrite_big_wav_before_undo_replace,
            )
            u_w = undo_write_batch(store, b_ok.batch_id)
        assert u_w.status == "committed" and len(u_w.failed) == 1
        assert len(undo_ext_hashes) == 1
        assert writer_mod.hash_wav_data_chunk(big_wav) == undo_ext_hashes[0]

        # 3. > 1 MiB MP3 write-back: external same-size same-mtime overwrite right before replace.
        store.update_file_metadata(mp3_id, {"description": "big-mp3-tag"})
        mp3_ext_hashes: list[str] = []

        def _overwrite_big_mp3_before_replace(path: Path, ext: str, **kwargs) -> None:
            if path == big_mp3 and not mp3_ext_hashes:
                st_old = big_mp3.stat()
                big_mp3.write_bytes(mp3_b)
                os.utime(big_mp3, ns=(st_old.st_atime_ns, st_old.st_mtime_ns))
                mp3_ext_hashes.append(compute_audio_hash(big_mp3, "mp3"))
            return real_verify(path, ext, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(
                writer_mod,
                "_verify_target_unchanged_before_replace",
                _overwrite_big_mp3_before_replace,
            )
            res_m = execute_write_back(store, [mp3_id])
        assert res_m.status == "failed" and len(mp3_ext_hashes) == 1
        assert compute_audio_hash(big_mp3, "mp3") == mp3_ext_hashes[0]
        assert store.get_canonical_metadata(mp3_id)["description"] == ("big-mp3-tag", "user", True)
    finally:
        store.close()


# --- R4 Track A #1 [P0]: Windows sharing-lock retry re-verifies target before EVERY replace ---


@pytest.mark.skipif(os.name != "nt", reason="Windows 共享锁")
@pytest.mark.parametrize("undo", [False, True])
def test_r4_p0_windows_sharing_lock_retry_rechecks_wav_and_mp3_write_and_undo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, undo: bool
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        # 1. WAV write-back & undo with genuine Windows r+b sharing violation.
        wav = root / "retry_race.wav"
        sr = 8000
        samples_440 = 0.3 * np.sin(2.0 * np.pi * 440.0 * np.arange(sr) / sr)
        samples_880 = 0.3 * np.sin(2.0 * np.pi * 880.0 * np.arange(sr) / sr)
        sf.write(str(wav), samples_440, sr)
        pcm_880 = (samples_880 * 32767).astype("<i2").tobytes()

        # 2. MP3 write-back & undo with genuine Windows r+b sharing violation.
        mp3 = root / "retry_race.mp3"
        mp3_a = (b"\xff\xfb\x90\x00" + b"\x11" * 413) * 8
        mp3_b = (b"\xff\xfb\x90\x00" + b"\x22" * 413) * 8
        mp3.write_bytes(mp3_a)

        # 3. FLAC write-back & undo with genuine Windows r+b sharing violation.
        flac = root / "retry_race.flac"
        sf.write(str(flac), samples_440, sr)

        _rep, rows = scan()
        by_name = {r.filename: r.id for r in rows}
        wav_id = by_name["retry_race.wav"]
        mp3_id = by_name["retry_race.mp3"]
        flac_id = by_name["retry_race.flac"]

        store.update_file_metadata(wav_id, {"description": "wav-tag-only"})
        store.update_file_metadata(mp3_id, {"description": "mp3-tag-only"})
        store.update_file_metadata(flac_id, {"description": "flac-tag-only"})

        written_wav = written_mp3 = written_flac = None
        if undo:
            written_wav = execute_write_back(store, [wav_id])
            written_mp3 = execute_write_back(store, [mp3_id])
            written_flac = execute_write_back(store, [flac_id])
            assert len(written_wav.succeeded) == 1
            assert len(written_mp3.succeeded) == 1
            assert len(written_flac.succeeded) == 1

        real_replace = os.replace

        # WAV retry race: external editor saves 880 Hz PCM on first sharing conflict.
        wav_attempts: list[int | None] = []
        with wav.open("r+b") as editor:

            def _replace_wav(source: Path, target: Path) -> None:
                try:
                    return real_replace(source, target)
                except PermissionError as exc:
                    if target == wav and not editor.closed:
                        wav_attempts.append(exc.winerror)
                        editor.seek(0)
                        raw = editor.read()
                        off = raw.index(b"data") + 8
                        editor.seek(off)
                        editor.write(pcm_880)
                        editor.close()
                    raise

            with monkeypatch.context() as mp:
                mp.setattr(
                    writer_mod,
                    "os",
                    SimpleNamespace(**{**vars(os), "replace": _replace_wav}),
                )
                res_wav = (
                    undo_write_batch(store, written_wav.batch_id)
                    if undo
                    else execute_write_back(store, [wav_id])
                )
        assert wav_attempts
        assert len(res_wav.failed) == 1
        y_wav, sr_wav = sf.read(wav)
        hz_wav = int(np.argmax(abs(np.fft.rfft(y_wav))) * sr_wav / len(y_wav))
        assert hz_wav == 880, (wav_attempts, res_wav.status, hz_wav)
        assert not list(root.glob(".audiosearch_tmp_*"))
        if not undo:
            assert store.get_canonical_metadata(wav_id)["description"] == (
                "wav-tag-only",
                "user",
                True,
            )

        # MP3 retry race: external editor overwrites MPEG frames on first sharing conflict.
        mp3_attempts: list[int | None] = []
        with mp3.open("r+b") as editor:

            def _replace_mp3(source: Path, target: Path) -> None:
                try:
                    return real_replace(source, target)
                except PermissionError as exc:
                    if target == mp3 and not editor.closed:
                        mp3_attempts.append(exc.winerror)
                        editor.seek(0)
                        raw = editor.read()
                        off = raw.index(b"\xff\xfb\x90\x00")
                        editor.seek(off)
                        editor.write(mp3_b)
                        editor.close()
                    raise

            with monkeypatch.context() as mp:
                mp.setattr(
                    writer_mod,
                    "os",
                    SimpleNamespace(**{**vars(os), "replace": _replace_mp3}),
                )
                res_mp3 = (
                    undo_write_batch(store, written_mp3.batch_id)
                    if undo
                    else execute_write_back(store, [mp3_id])
                )
        assert mp3_attempts
        assert len(res_mp3.failed) == 1
        ext_mp3_ref = tmp_path / "ref_b.mp3"
        ext_mp3_ref.write_bytes(mp3_b)
        assert compute_audio_hash(mp3, "mp3") == compute_audio_hash(ext_mp3_ref, "mp3")
        assert not list(root.glob(".audiosearch_tmp_*"))

        # FLAC retry race: external editor replaces with 880 Hz FLAC on first sharing conflict.
        flac_880_ref = tmp_path / "ref_880.flac"
        sf.write(str(flac_880_ref), samples_880, sr)
        flac_880_bytes = flac_880_ref.read_bytes()
        flac_attempts: list[int | None] = []
        with flac.open("r+b") as editor:

            def _replace_flac(source: Path, target: Path) -> None:
                try:
                    return real_replace(source, target)
                except PermissionError as exc:
                    if target == flac and not editor.closed:
                        flac_attempts.append(exc.winerror)
                        editor.seek(0)
                        editor.truncate(0)
                        editor.write(flac_880_bytes)
                        editor.close()
                    raise

            with monkeypatch.context() as mp:
                mp.setattr(
                    writer_mod,
                    "os",
                    SimpleNamespace(**{**vars(os), "replace": _replace_flac}),
                )
                res_flac = (
                    undo_write_batch(store, written_flac.batch_id)
                    if undo
                    else execute_write_back(store, [flac_id])
                )
        assert flac_attempts
        assert len(res_flac.failed) == 1
        assert compute_audio_hash(flac, "flac") == compute_audio_hash(flac_880_ref, "flac")
        assert not list(root.glob(".audiosearch_tmp_*"))
    finally:
        store.close()


def test_r4_p0_replace_atomic_pre_check_retries_lock_and_aborts_immediately_on_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "new.tmp"
    dst = tmp_path / "target.wav"
    src.write_bytes(b"new-payload")
    dst.write_bytes(b"old-payload")

    # 1. Transient PermissionError inside pre_replace_check retries and succeeds once released.
    check_calls = {"n": 0}

    def _transient_locked_check() -> None:
        check_calls["n"] += 1
        if check_calls["n"] <= 2:
            raise PermissionError(13, "exclusive lock held")

    monkeypatch.setattr(writer_mod.time, "sleep", lambda _s: None)
    if os.name == "nt":
        writer_mod._replace_file_atomic(src, dst, pre_replace_check=_transient_locked_check)
        assert check_calls["n"] == 3
        assert dst.read_bytes() == b"new-payload"
    else:
        writer_mod._replace_file_atomic(src, dst)

    # 2. Non-PermissionError (AudioIntegrityError) aborts on the spot with zero retries.
    src2 = tmp_path / "new2.tmp"
    dst2 = tmp_path / "target2.wav"
    src2.write_bytes(b"stale-tmp")
    dst2.write_bytes(b"fresh-external")
    abort_calls = {"n": 0}

    def _detect_change() -> None:
        abort_calls["n"] += 1
        raise writer_mod.AudioIntegrityError("external modification detected")

    with pytest.raises(writer_mod.AudioIntegrityError, match="external modification"):
        writer_mod._replace_file_atomic(src2, dst2, pre_replace_check=_detect_change)
    assert abort_calls["n"] == 1
    assert dst2.read_bytes() == b"fresh-external"


# --- R4 Track A #2 [P1]: Truncated progress.jsonl tail never swallows later undo records ---


def test_r4_p1_progress_log_truncated_tail_and_interrupted_undo_preserves_newer_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        for i in range(12):
            _tone(root / f"clip_{i:02d}.wav", freq=440.0 + i)
        _rep, rows = scan()
        rows_sorted = sorted(rows, key=lambda r: r.filename)
        ids = [r.id for r in rows_sorted]
        first_path = rows_sorted[0].full_path
        for fid in ids:
            store.update_file_metadata(fid, {"description": "initial"})

        real_append = writer_mod._append_progress_record

        def _truncate_12th(progress: Path, obj: dict) -> None:
            if obj.get("op") == "written" and obj["entry"]["file_id"] == ids[-1]:
                with progress.open("ab") as fh:
                    fh.write(b'{"op":"written","ent')
                raise OSError(errno.ENOSPC, "simulated short write")
            return real_append(progress, obj)

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_append_progress_record", _truncate_12th)
            with pytest.raises(OSError):
                execute_write_back(store, ids)

        interrupted = store.list_write_batches()[0]
        assert interrupted.status == "pending"

        # First recovery restores file #1 then crashes during file #2.
        def _crash_on_second(idx: int, _total: int, _name: str) -> None:
            if idx == 2:
                raise RuntimeError("interrupted during recovery")

        with pytest.raises(RuntimeError, match="interrupted during recovery"):
            undo_write_batch(store, interrupted.batch_id, on_progress=_crash_on_second)

        # Independent newer batch updates file #1.
        store.update_file_metadata(ids[0], {"description": "new description"})
        later = execute_write_back(store, [ids[0]])
        assert len(later.succeeded) == 1
        saved_first = first_path.read_bytes()

        # Retrying undo MUST NOT re-revert file #1!
        res = undo_write_batch(store, interrupted.batch_id)
        assert res.status == "reverted"
        assert first_path.read_bytes() == saved_first
        assert ids[0] not in {r.file_id for r in res.restored}
        assert len(res.restored) == 11

        # Direct low-level guardrail: _append_progress_record never glues onto an
        # unterminated corrupt tail, and _sanitize_progress_log strips corrupt middle lines.
        prog = tmp_path / "direct_progress.jsonl"
        prog.write_bytes(b'{"batch_id":"b1","op":"written","file_id":1}\n{"op":"written","ent')
        writer_mod._append_progress_record(
            prog, {"batch_id": "b1", "op": "reverted", "file_id": 1}
        )
        recs, exists = writer_mod._read_progress_journal(prog, "b1")
        assert exists is True
        assert [r["op"] for r in recs] == ["written", "reverted"]
        writer_mod._sanitize_progress_log(prog)
        assert prog.read_bytes().endswith(b"\n")
        recs_clean, _ = writer_mod._read_progress_journal(prog, "b1")
        assert [r["op"] for r in recs_clean] == ["written", "reverted"]
    finally:
        store.close()


# --- R4 Track A #3 [P1]: Interrupted cleared field never overwrites later batch ---


def test_r4_p1_recover_deleted_field_does_not_overwrite_later_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        # Subcase A: single LIST/INFO cleared (1 -> 0) -> interrupted -> later batch writes ->
        # undo pending batch MUST refuse overwrite and leave single later INAM intact.
        for i in range(12):
            _tone(root / f"clip_{i:02d}.wav", freq=440.0 + i)
        _rep, rows = scan()
        rows_sorted = sorted(rows, key=lambda r: r.filename)
        ids = [r.id for r in rows_sorted]
        first_path = rows_sorted[0].full_path

        store.update_file_metadata(ids[0], {"fx_name": "original"})
        assert len(execute_write_back(store, [ids[0]]).succeeded) == 1
        assert first_path.read_bytes().count(b"INAM") == 1

        for fid in ids[1:]:
            store.update_file_metadata(fid, {"description": "initial"})
        store.update_file_metadata(ids[0], {"fx_name": ""})

        def _disk_full(*_args) -> None:
            raise OSError(errno.ENOSPC, "simulated full volume")

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_append_progress_record", _disk_full)
            with pytest.raises(OSError):
                execute_write_back(store, ids)

        pending = store.list_write_batches()[0]
        assert pending.status == "pending"
        assert b"INAM" not in first_path.read_bytes()

        store.update_file_metadata(ids[0], {"fx_name": "later batch"})
        assert len(execute_write_back(store, [ids[0]]).succeeded) == 1
        saved_after_later = first_path.read_bytes()

        res_a = undo_write_batch(store, pending.batch_id)
        assert first_path.read_bytes() == saved_after_later
        assert first_path.read_bytes().count(b"INAM") == 1
        assert ids[0] in {f.file_id for f in res_a.failed}

        # Subcase B & C: 2 LIST/INFO chunks ([INAM, ISFT]) cleared (2 -> 1) -> interrupted:
        # B) when a later batch edits the surviving chunk, recovery refuses overwrite;
        # C) when untouched since interruption, recovery restores exact original bytes!
        fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
        inam = _chunk(b"LIST", b"INFO" + _chunk(b"INAM", b"OrigTwin\x00"))
        isft = _chunk(b"LIST", b"INFO" + _chunk(b"ISFT", b"Recorder ABC\x00"))
        two_body = b"WAVE" + _chunk(b"fmt ", fmt) + _chunk(b"data", b"\x00" * 2000) + inam + isft
        two_orig = _chunk(b"RIFF", two_body)

        wav_conflict = root / "two_conflict.wav"
        wav_clean = root / "two_clean.wav"
        wav_conflict.write_bytes(two_orig)
        wav_clean.write_bytes(two_orig)
        _rep2, rows2 = scan()
        by_name = {r.filename: r.id for r in rows2}
        fid_conf = by_name["two_conflict.wav"]
        fid_clean = by_name["two_clean.wav"]

        # B) Clear first INFO -> manifest ENOSPC -> later batch writes fx_name="later2".
        store.update_file_metadata(fid_conf, {"fx_name": ""})
        real_write_json = writer_mod._write_json_atomic

        def _fail_manifest(target: Path, data: dict) -> None:
            if target.name == "manifest.json":
                raise OSError(errno.ENOSPC, "manifest full")
            real_write_json(target, data)

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_json_atomic", _fail_manifest)
            with pytest.raises(OSError):
                execute_write_back(store, [fid_conf])
        pend_conf = store.list_write_batches()[0]
        assert b"INAM" not in wav_conflict.read_bytes() and isft in wav_conflict.read_bytes()

        store.update_file_metadata(fid_conf, {"fx_name": "later2"})
        assert len(execute_write_back(store, [fid_conf]).succeeded) == 1
        saved_conf = wav_conflict.read_bytes()
        u_conf = undo_write_batch(store, pend_conf.batch_id)
        assert wav_conflict.read_bytes() == saved_conf
        assert fid_conf in {f.file_id for f in u_conf.failed}

        # C) Clear first INFO -> manifest ENOSPC -> NO later batch -> clean recovery!
        store.update_file_metadata(fid_clean, {"fx_name": ""})
        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_json_atomic", _fail_manifest)
            with pytest.raises(OSError):
                execute_write_back(store, [fid_clean])
        pend_clean = store.list_write_batches()[0]
        u_clean = undo_write_batch(store, pend_clean.batch_id)
        assert u_clean.status == "reverted", [f.message for f in u_clean.failed]
        assert wav_clean.read_bytes() == two_orig
    finally:
        store.close()


# --- R4 Track A #4 [P1]: Legacy 092a95a bext WAV backup undo & conflict guard ---


def test_r4_p1_legacy_092a95a_bext_wav_backup_undo_and_conflict_guard(
    tmp_path: Path,
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
        old_bext = b"head".ljust(602, b"\x00")
        orig_with_bext = _chunk(
            b"RIFF",
            b"WAVE"
            + _chunk(b"fmt ", fmt)
            + _chunk(b"bext", old_bext)
            + _chunk(b"data", b"\x00" * 2000),
        )
        orig_no_bext = _chunk(
            b"RIFF",
            b"WAVE" + _chunk(b"fmt ", fmt) + _chunk(b"data", b"\x01" * 2000),
        )
        wav_with_bext = root / "legacy_bext.wav"
        wav_no_bext = root / "legacy_nobext.wav"
        wav_tampered = root / "legacy_bext_tampered.wav"
        wav_with_bext.write_bytes(orig_with_bext)
        wav_no_bext.write_bytes(orig_no_bext)
        wav_tampered.write_bytes(orig_with_bext)

        _rep, rows = scan()
        by_name = {r.filename: r.id for r in rows}
        fid_b = by_name["legacy_bext.wav"]
        fid_nb = by_name["legacy_nobext.wav"]
        fid_t = by_name["legacy_bext_tampered.wav"]

        def _simulate_092a95a_write(
            path: Path, fid: int, old_b: bytes | None, after_canon: dict[str, str]
        ) -> str:
            sha = writer_mod.hash_wav_data_chunk(path)
            bdir = tmp_path / "metadata-backups" / f"legacy_{fid}"
            bdir.mkdir(parents=True, exist_ok=True)
            # Exact 092a95a backup schema: no dirty_updates, no chunk_ops.
            brec = {
                "file_id": fid,
                "path": str(path),
                "ext": "wav",
                "audio_sha256": sha,
                "before_canonical": {"description": "head"} if old_b else {},
                "after_canonical": dict(after_canon),
                "payload": {
                    "format": "wav",
                    "bext_b64": (
                        None if old_b is None else base64.b64encode(old_b).decode("ascii")
                    ),
                    "info_b64": None,
                    "ixml_b64": None,
                },
            }
            (bdir / f"{fid}.json").write_text(
                json.dumps(brec, ensure_ascii=False), encoding="utf-8"
            )
            (bdir / "manifest.json").write_text(
                json.dumps(
                    {
                        "batch_id": f"legacy_{fid}",
                        "created_at": time.time(),
                        "entries": [
                            {
                                "file_id": fid,
                                "filename": path.name,
                                "path": str(path),
                                "backup_file": f"{fid}.json",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            store.create_write_batch(
                f"legacy_{fid}", file_count=1, backup_dir=str(bdir), status="committed"
            )
            # Apply exact 092a95a WAV chunks (bext backfills Originator from library).
            new_bext = writer_mod._build_bext_body_legacy_v1(old_b, after_canon)
            new_info = writer_mod._build_list_info_body(None, after_canon)
            new_ixml = writer_mod._build_ixml_body(None, after_canon)
            writer_mod._write_wav_chunks_atomic(
                path,
                new_bext=new_bext,
                new_info=new_info,
                new_ixml=new_ixml,
                drop_absent_managed=True,
                verify_embedded=False,
            )
            return f"legacy_{fid}"

        # Case A: existing bext where 092a95a backfilled empty Originator with library="sfx".
        bid_b = _simulate_092a95a_write(
            wav_with_bext,
            fid_b,
            old_bext,
            {"description": "head", "fx_name": "Changed", "library": "sfx"},
        )
        assert b"sfx" in wav_with_bext.read_bytes()
        u_b = undo_write_batch(store, bid_b)
        assert u_b.status == "reverted", [f.message for f in u_b.failed]
        assert wav_with_bext.read_bytes() == orig_with_bext

        # Case B: no original bext where 092a95a inserted a 602-byte bext using fx_name/library.
        bid_nb = _simulate_092a95a_write(
            wav_no_bext,
            fid_nb,
            None,
            {"fx_name": "Changed", "library": "sfx"},
        )
        assert b"bext" in wav_no_bext.read_bytes()
        u_nb = undo_write_batch(store, bid_nb)
        assert u_nb.status == "reverted", [f.message for f in u_nb.failed]
        assert wav_no_bext.read_bytes() == orig_no_bext

        # Case C: foreign external edit to bext MUST still be rejected as conflict.
        bid_t = _simulate_092a95a_write(
            wav_tampered,
            fid_t,
            old_bext,
            {"description": "head", "fx_name": "Changed", "library": "sfx"},
        )
        foreign_bext = bytearray(602)
        foreign_bext[0:7] = b"foreign"
        foreign_bext[256:266] = b"OtherTool!"
        writer_mod._write_wav_chunks_atomic(
            wav_tampered,
            new_bext=bytes(foreign_bext),
            new_info=None,
            new_ixml=None,
            drop_absent_managed=False,
            verify_embedded=False,
        )
        saved_t = wav_tampered.read_bytes()
        u_t = undo_write_batch(store, bid_t)
        assert u_t.status == "committed" and len(u_t.failed) == 1
        assert "冲突" in u_t.failed[0].message
        assert wav_tampered.read_bytes() == saved_t
    finally:
        store.close()


# --- R4 Track A #5 [P2]: 3 LIST/INFO (first two identical) undo restores all 3 idempotently ---


def test_r4_p2_three_list_info_first_two_identical_undo_and_idempotent_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
        name_chunk = _chunk(b"LIST", b"INFO" + _chunk(b"INAM", b"Original\x00"))
        rec_chunk = _chunk(b"LIST", b"INFO" + _chunk(b"ISFT", b"Recorder ABC\x00"))
        orig_bytes = _chunk(
            b"RIFF",
            b"WAVE"
            + _chunk(b"fmt ", fmt)
            + _chunk(b"data", b"\x00" * 2000)
            + name_chunk
            + name_chunk
            + rec_chunk,
        )
        wav = root / "three_info.wav"
        wav.write_bytes(orig_bytes)

        fid = scan()[1][0].id
        store.update_file_metadata(fid, {"fx_name": ""})
        written = execute_write_back(store, [fid])
        assert written.status == "committed" and len(written.succeeded) == 1
        assert wav.read_bytes().count(b"LIST") == 2

        # Verify chunk_ops recorded exact orig_count=3 and post_count=2.
        brec = json.loads(
            (Path(written.backup_dir) / f"{fid}.json").read_text(encoding="utf-8")
        )
        assert brec["payload"]["chunk_ops"]["info"]["orig_count"] == 3
        assert brec["payload"]["chunk_ops"]["info"]["post_count"] == 2

        # First undo hits manifest ENOSPC right after disk restore -> disk MUST already have 3.
        real_write_json = writer_mod._write_json_atomic

        def _enospc_manifest(target: Path, data: dict) -> None:
            if target.name == "manifest.json":
                raise OSError(errno.ENOSPC, "manifest volume full")
            real_write_json(target, data)

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_json_atomic", _enospc_manifest)
            u_part = undo_write_batch(store, written.batch_id)
        assert u_part.status == "committed"
        assert wav.read_bytes().count(b"LIST") == 3
        assert wav.read_bytes() == orig_bytes

        # Retry undo succeeds idempotently: stays 3 LIST/INFO (never duplicates to 4)!
        u_ok = undo_write_batch(store, written.batch_id)
        assert u_ok.status == "reverted"
        assert wav.read_bytes().count(b"LIST") == 3
        assert wav.read_bytes() == orig_bytes
    finally:
        store.close()


# --- R4 Track A #6 [P2]: Known untouched failures/skips never trap recovery in partial_reverted ---


def test_r4_p2_mixed_failure_and_db_status_failure_reverts_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        for i in range(12):
            _tone(root / f"clip_{i:02d}.wav", freq=440.0 + i)
        _rep, rows = scan()
        rows_sorted = sorted(rows, key=lambda r: r.filename)
        ids = [r.id for r in rows_sorted]
        paths = [r.full_path for r in rows_sorted]
        real_wav_write = writer_mod._write_wav_chunks_atomic

        # Case A: 12-file batch, #1 locked before replace, #2..#12 succeed, DB status update fails.
        for fid in ids:
            store.update_file_metadata(fid, {"description": "batch-a"})

        def _lock_first(src: Path, **kwargs) -> None:
            if src == paths[0]:
                raise PermissionError("locked")
            return real_wav_write(src, **kwargs)

        def _db_unavailable(*_args, **_kwargs) -> None:
            raise RuntimeError("database unavailable")

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_wav_chunks_atomic", _lock_first)
            mp.setattr(store, "update_write_batch_status", _db_unavailable)
            with pytest.raises(RuntimeError, match="database unavailable"):
                execute_write_back(store, ids)

        pending_a = store.list_write_batches()[0]
        assert pending_a.status == "pending"
        store.update_file_metadata(ids[0], {"description": "later-a"})
        assert len(execute_write_back(store, [ids[0]]).succeeded) == 1
        saved_0 = paths[0].read_bytes()

        res_a = undo_write_batch(store, pending_a.batch_id)
        assert res_a.status == "reverted", [(f.filename, f.message) for f in res_a.failed]
        assert len(res_a.restored) == 11
        assert paths[0].read_bytes() == saved_0
        assert store.get_write_batch(pending_a.batch_id).status == "reverted"

        # Case B: 12-file batch, #1 locked, #2 skipped (dirty cleared mid-batch), #3..#8 succeed,
        # #9 hits ENOSPC on progress.jsonl (no manifest.json!). Later batch updates #1 and #2.
        for fid in ids:
            store.update_file_metadata(fid, {"description": "batch-b"})
        real_append = writer_mod._append_progress_record
        written_count = {"n": 0}

        def _enospc_on_7th_written(progress: Path, obj: dict) -> None:
            if obj.get("op") == "written":
                written_count["n"] += 1
                if written_count["n"] >= 7:
                    raise OSError(errno.ENOSPC, "progress disk full")
            return real_append(progress, obj)

        def _clear_second_before_write(idx: int, _total: int, _name: str) -> None:
            if idx == 2:
                store.discard_dirty_metadata([ids[1]])

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_wav_chunks_atomic", _lock_first)
            mp.setattr(writer_mod, "_append_progress_record", _enospc_on_7th_written)
            with pytest.raises(OSError):
                execute_write_back(store, ids, on_progress=_clear_second_before_write)

        pending_b = store.list_write_batches()[0]
        assert pending_b.status == "pending"
        assert not (Path(pending_b.backup_dir) / "manifest.json").exists()
        store.update_file_metadata(ids[0], {"description": "later-b0"})
        store.update_file_metadata(ids[1], {"description": "later-b1"})
        assert len(execute_write_back(store, ids[:2]).succeeded) == 2
        saved_b0, saved_b1 = paths[0].read_bytes(), paths[1].read_bytes()

        res_b = undo_write_batch(store, pending_b.batch_id)
        assert res_b.status == "reverted", [(f.filename, f.message) for f in res_b.failed]
        assert paths[0].read_bytes() == saved_b0
        assert paths[1].read_bytes() == saved_b1
        assert len(res_b.restored) == 7

        # Case C: small batch (<= 10 files) where LAST file fails pre-replace + DB status fails.
        sub_ids = ids[:3]
        for fid in sub_ids:
            store.update_file_metadata(fid, {"description": "batch-c"})

        def _lock_third(src: Path, **kwargs) -> None:
            if src == paths[2]:
                raise PermissionError("locked-last")
            return real_wav_write(src, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_wav_chunks_atomic", _lock_third)
            mp.setattr(store, "update_write_batch_status", _db_unavailable)
            with pytest.raises(RuntimeError, match="database unavailable"):
                execute_write_back(store, sub_ids)

        pending_c = store.list_write_batches()[0]
        assert pending_c.status == "pending"
        store.update_file_metadata(sub_ids[2], {"description": "later-c2"})
        assert len(execute_write_back(store, [sub_ids[2]]).succeeded) == 1
        saved_c2 = paths[2].read_bytes()

        res_c = undo_write_batch(store, pending_c.batch_id)
        assert res_c.status == "reverted", [(f.filename, f.message) for f in res_c.failed]
        assert len(res_c.restored) == 2
        assert paths[2].read_bytes() == saved_c2

        # Case D: small batch (<= 10 files) where #1 succeeds, #2 fails pre-replace,
        # and #3 crashes mid-batch during on_progress (before loop end!).
        # Later batch writes #2; recovering pending batch D must revert cleanly to "reverted".
        for fid in sub_ids:
            store.update_file_metadata(fid, {"description": "batch-d"})

        def _lock_second(src: Path, **kwargs) -> None:
            if src == paths[1]:
                raise PermissionError("locked-second")
            return real_wav_write(src, **kwargs)

        def _crash_on_third(idx: int, _total: int, _name: str) -> None:
            if idx == 3:
                raise RuntimeError("interrupted on third file")

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_wav_chunks_atomic", _lock_second)
            with pytest.raises(RuntimeError, match="interrupted on third file"):
                execute_write_back(store, sub_ids, on_progress=_crash_on_third)

        pending_d = store.list_write_batches()[0]
        assert pending_d.status == "pending"
        m_d = json.loads(
            (Path(pending_d.backup_dir) / "manifest.json").read_text(encoding="utf-8")
        )
        assert sub_ids[1] in m_d.get("untouched_file_ids", [])
        assert "completed" not in m_d
        store.update_file_metadata(sub_ids[1], {"description": "later-d1"})
        assert len(execute_write_back(store, [sub_ids[1]]).succeeded) == 1
        saved_d1 = paths[1].read_bytes()

        res_d = undo_write_batch(store, pending_d.batch_id)
        assert res_d.status == "reverted", [(f.filename, f.message) for f in res_d.failed]
        assert [r.file_id for r in res_d.restored] == [sub_ids[0]]
        assert paths[1].read_bytes() == saved_d1
    finally:
        store.close()


# --- R5 Final Track A #1 [P0]: Concurrent PCM save during final stream verify & Win32 guard ---


def _make_large_wave_bytes(*, before: bytes = b"", after: bytes = b"", frames: int = 2000) -> bytes:
    fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    return _chunk(
        b"RIFF",
        b"WAVE" + _chunk(b"fmt ", fmt) + before + _chunk(b"data", b"\x00" * (frames * 2)) + after,
    )


@pytest.mark.parametrize("undo", [False, True])
def test_r5_p0_save_during_final_stream_read_aborts_and_preserves_pcm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, undo: bool
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        src = root / "large.wav"
        src.write_bytes(_make_large_wave_bytes(frames=4 * 1024 * 1024))
        fid = scan()[1][0].id
        store.update_file_metadata(fid, {"description": "change tags only"})
        written = None
        if undo:
            written = execute_write_back(store, [fid])
            assert len(written.succeeded) == 1

        orig_stream_hash = writer_mod._stream_hash
        orig_verify = writer_mod._verify_target_unchanged_before_replace
        in_verification = False
        saved: list[int] = []
        first_read = threading.Event()
        done = threading.Event()
        change = b"\x11\x12" * 32768

        def _editor() -> None:
            if first_read.wait(5):
                try:
                    with src.open("r+b") as output:
                        offset = output.read(65536).index(b"data") + 8
                        output.seek(offset)
                        output.write(change)
                        output.flush()
                        os.fsync(output.fileno())
                    saved.append(src.stat().st_mtime_ns)
                finally:
                    done.set()

        def _mark_phase(*args, **kwargs):
            nonlocal in_verification
            in_verification = True
            try:
                return orig_verify(*args, **kwargs)
            finally:
                in_verification = False

        def _observe_reads(stream, start: int, length: int) -> str:
            if not in_verification or Path(stream.name) != src:
                return orig_stream_hash(stream, start, length)

            class _Reader:
                seek = stream.seek

                def read(self, n: int) -> bytes:
                    data = stream.read(n)
                    if not first_read.is_set():
                        first_read.set()
                        assert done.wait(3)
                    return data

            return orig_stream_hash(_Reader(), start, length)

        before_mtime = src.stat().st_mtime_ns
        monkeypatch.setattr(writer_mod, "_stream_hash", _observe_reads)
        monkeypatch.setattr(writer_mod, "_verify_target_unchanged_before_replace", _mark_phase)
        th = threading.Thread(target=_editor)
        th.start()
        try:
            if undo:
                assert written is not None
                result = undo_write_batch(store, written.batch_id)
            else:
                result = execute_write_back(store, [fid])
        finally:
            th.join(6)

        assert saved and saved[0] != before_mtime
        assert len(result.failed) == 1
        assert "外部修改" in result.failed[0].message
        raw = src.read_bytes()
        offset = raw.index(b"data") + 8
        assert raw[offset : offset + len(change)] == change
        assert not list(root.glob(".audiosearch_tmp_*"))
    finally:
        store.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows FileRenameInfoEx guarded replace")
def test_r5_p0_win_guarded_replace_blocks_stale_and_concurrent_writers(
    tmp_path: Path,
) -> None:
    # 1. Matching expected_version replaces atomically via FileRenameInfoEx POSIX semantics.
    dst = tmp_path / "target_\U0001f3b5.wav"
    src = tmp_path / "staged.tmp"
    dst.write_bytes(b"old-content")
    src.write_bytes(b"new-content")
    ver_ok = writer_mod._file_version_key(dst.stat())
    writer_mod._win_guarded_replace_atomic(src, dst, ver_ok)
    assert dst.read_bytes() == b"new-content"
    assert not src.exists()

    # 2. Stale expected_version aborts immediately with AudioIntegrityError (zero overwrite).
    src2 = tmp_path / "staged2.tmp"
    src2.write_bytes(b"stale-tmp")
    stale_ver = (ver_ok[0], ver_ok[1], ver_ok[2], ver_ok[3] - 1_000_000)
    with pytest.raises(writer_mod.AudioIntegrityError):
        writer_mod._replace_file_atomic(src2, dst, expected_version=stale_ver)
    assert dst.read_bytes() == b"new-content"
    assert src2.exists()

    # 3. External open("r+b") forces sharing violation on deny-write guard; once external
    #    writer saves and closes, retry detects changed version and aborts cleanly.
    src3 = tmp_path / "staged3.tmp"
    src3.write_bytes(b"stale-tmp-3")
    ver_before = writer_mod._file_version_key(dst.stat())
    opened = threading.Event()
    saved_ext = threading.Event()

    def _external_writer() -> None:
        with dst.open("r+b") as fh:
            opened.set()
            time.sleep(0.05)
            fh.seek(0)
            fh.write(b"EXTERNAL-NEW-PCM")
            fh.flush()
            os.fsync(fh.fileno())
        saved_ext.set()

    th = threading.Thread(target=_external_writer)
    th.start()
    try:
        assert opened.wait(3)
        with pytest.raises(writer_mod.AudioIntegrityError):
            writer_mod._replace_file_atomic(src3, dst, expected_version=ver_before)
    finally:
        th.join(5)
    assert saved_ext.is_set()
    assert dst.read_bytes() == b"EXTERNAL-NEW-PCM"


# --- R5 Final Track A #2 [P1]: Interrupted recovery verifies recorded & unrecorded items ---


def test_r5_p1_interrupted_recovery_guards_both_recorded_and_unrecorded_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        for i in range(12):
            _tone(root / f"clip_{i:02d}.wav", freq=440.0 + i)
        rows = sorted(scan()[1], key=lambda r: r.filename)
        ids = [r.id for r in rows]
        paths = [r.full_path for r in rows]
        orig_1 = paths[1].read_bytes()
        for fid in ids:
            store.update_file_metadata(fid, {"fx_name": "name"})

        real_append = writer_mod._append_progress_record

        def _stop_after_two(progress: Path, obj: dict) -> None:
            if obj.get("op") == "written" and obj["entry"]["file_id"] == ids[2]:
                raise OSError(errno.ENOSPC, "simulated full volume")
            return real_append(progress, obj)

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_append_progress_record", _stop_after_two)
            with pytest.raises(OSError):
                execute_write_back(store, ids)

        pending = store.list_write_batches()[0]
        assert pending.status == "pending"

        # Later batch writes fx_name="later" to both recorded ids[0] and unrecorded ids[2].
        for fid in (ids[0], ids[2]):
            store.update_file_metadata(fid, {"fx_name": "later"})
        assert len(execute_write_back(store, [ids[0], ids[2]]).succeeded) == 2
        saved_0, saved_2 = paths[0].read_bytes(), paths[2].read_bytes()

        res = undo_write_batch(store, pending.batch_id)
        assert res.status == "partial_reverted"
        assert [r.file_id for r in res.restored] == [ids[1]]
        assert {f.file_id for f in res.failed} == {ids[0], ids[2]}
        assert paths[0].read_bytes() == saved_0 and b"later" in saved_0
        assert paths[2].read_bytes() == saved_2 and b"later" in saved_2
        assert paths[1].read_bytes() == orig_1
    finally:
        store.close()


# --- R5 Final Track A #3 [P1]: aborted_untouched excludes residual <fid>.json backup ---


@pytest.mark.parametrize("n", [2, 12])
def test_r5_p1_aborted_untouched_excludes_residual_backup_on_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n: int
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        for i in range(n):
            _tone(root / f"clip_{i:02d}.wav", freq=440.0 + i)
        rows = sorted(scan()[1], key=lambda r: r.filename)
        ids = [r.id for r in rows]
        paths = [r.full_path for r in rows]
        for fid in ids:
            store.update_file_metadata(fid, {"fx_name": "name"})

        real_write_json = writer_mod._write_json_atomic
        real_wav_write = writer_mod._write_wav_chunks_atomic
        locks: list = []

        def _hold_backup_or_block_unlink(target: Path, obj: dict) -> None:
            real_write_json(target, obj)
            if os.name == "nt" and target.name == f"{ids[0]}.json":
                locks.append(target.open("rb"))

        def _fail_first_replace(path: Path, **kwargs) -> None:
            if path == paths[0]:
                raise PermissionError(13, "target file locked")
            return real_wav_write(path, **kwargs)

        def _stop_second(idx: int, _total: int, _name: str) -> None:
            if idx == 2:
                raise RuntimeError("interrupted")

        real_unlink = Path.unlink

        def _block_backup_unlink(self: Path, missing_ok: bool = False) -> None:
            if self.name == f"{ids[0]}.json":
                raise PermissionError(13, "backup locked")
            return real_unlink(self, missing_ok=missing_ok)

        try:
            with monkeypatch.context() as mp:
                mp.setattr(writer_mod, "_write_json_atomic", _hold_backup_or_block_unlink)
                mp.setattr(writer_mod, "_write_wav_chunks_atomic", _fail_first_replace)
                if os.name != "nt":
                    mp.setattr(Path, "unlink", _block_backup_unlink)
                with pytest.raises(RuntimeError, match="interrupted"):
                    execute_write_back(store, ids, on_progress=_stop_second)
        finally:
            for fh in locks:
                fh.close()

        pending = store.list_write_batches()[0]
        bdir = Path(pending.backup_dir)
        assert b"INAM" not in paths[0].read_bytes()
        assert (bdir / f"{ids[0]}.json").is_file()
        if n == 2:
            meta = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
            assert ids[0] in meta["untouched_file_ids"]
        else:
            first_line = (bdir / "progress.jsonl").read_text(encoding="utf-8").splitlines()[0]
            assert json.loads(first_line)["touched_disk"] is False

        # Independent newer batch writes ids[0] with the same value.
        assert len(execute_write_back(store, ids[:1]).succeeded) == 1
        later_bytes = paths[0].read_bytes()
        assert b"INAM" in later_bytes

        # Pending batch had zero disk writes; residual <ids[0]>.json MUST NOT make it recoverable.
        assert is_write_batch_recoverable(pending) is False

        # Even if ids[1] was genuinely written in another interrupted batch where ids[0] was
        # aborted_untouched with a residual backup, undo restores ids[1] and preserves ids[0].
        store.update_file_metadata(ids[0], {"fx_name": "again"})
        store.update_file_metadata(ids[1], {"fx_name": "second-written"})
        locks2: list = []

        def _hold_backup2(target: Path, obj: dict) -> None:
            real_write_json(target, obj)
            if os.name == "nt" and target.name == f"{ids[0]}.json":
                locks2.append(target.open("rb"))

        def _stop_after_second(idx: int, _total: int, _name: str) -> None:
            if idx == 3:
                raise RuntimeError("interrupted-3")

        def _db_fail(*_a, **_kw) -> None:
            raise RuntimeError("db interrupted")

        orig_1 = paths[1].read_bytes()
        try:
            with monkeypatch.context() as mp:
                mp.setattr(writer_mod, "_write_json_atomic", _hold_backup2)
                mp.setattr(writer_mod, "_write_wav_chunks_atomic", _fail_first_replace)
                if os.name != "nt":
                    mp.setattr(Path, "unlink", _block_backup_unlink)
                if n == 2:
                    mp.setattr(store, "update_write_batch_status", _db_fail)
                    with pytest.raises(RuntimeError, match="db interrupted"):
                        execute_write_back(store, ids)
                else:
                    with pytest.raises(RuntimeError, match="interrupted-3"):
                        execute_write_back(store, ids, on_progress=_stop_after_second)
        finally:
            for fh in locks2:
                fh.close()

        pending2 = store.list_write_batches()[0]
        assert (Path(pending2.backup_dir) / f"{ids[0]}.json").is_file()
        assert len(execute_write_back(store, ids[:1]).succeeded) == 1
        later_again = paths[0].read_bytes()
        assert is_write_batch_recoverable(pending2) is True
        u2 = undo_write_batch(store, pending2.batch_id)
        assert u2.status == "reverted", [(f.filename, f.message) for f in u2.failed]
        assert [r.file_id for r in u2.restored] == [ids[1]]
        assert paths[1].read_bytes() == orig_1
        assert paths[0].read_bytes() == later_again
    finally:
        store.close()


# --- R5 Final Track A #4 & #7 [P1/P2]: Legacy 092a95a inserted bext & NUL-padded iXML ---


def test_r5_p1_p2_legacy_092a95a_inserted_bext_conflict_and_nul_padded_ixml_undo(
    tmp_path: Path,
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        orig_no_bext = _make_large_wave_bytes()
        orig_ixml_nul = _make_large_wave_bytes(
            before=_chunk(b"iXML", b"<BWFXML><SCENE>SC_A</SCENE></BWFXML>\x00")
        )
        wav_bext_edit = root / "legacy_ins_bext.wav"
        wav_bext_desc_empty = root / "legacy_ins_bext_nodesc.wav"
        wav_ixml_ok = root / "legacy_ixml_ok.wav"
        wav_ixml_conflict = root / "legacy_ixml_conflict.wav"
        wav_bext_edit.write_bytes(orig_no_bext)
        wav_bext_desc_empty.write_bytes(orig_no_bext)
        wav_ixml_ok.write_bytes(orig_ixml_nul)
        wav_ixml_conflict.write_bytes(orig_ixml_nul)

        rows = scan()[1]
        by_name = {r.filename: r.id for r in rows}

        def _write_092a95a(path: Path, fid: int, after_canon: dict[str, str]) -> str:
            old_bext, old_info, old_ixml = writer_mod._read_wav_managed_chunks(path)
            sha = writer_mod.hash_wav_data_chunk(path)
            bid = f"legacy_092_{fid}"
            bdir = tmp_path / "metadata-backups" / bid
            bdir.mkdir(parents=True, exist_ok=True)
            brec = {
                "file_id": fid,
                "path": str(path),
                "ext": "wav",
                "audio_sha256": sha,
                "before_canonical": {},
                "after_canonical": dict(after_canon),
                "payload": {
                    "format": "wav",
                    "bext_b64": (
                        None if old_bext is None else base64.b64encode(old_bext).decode("ascii")
                    ),
                    "info_b64": (
                        None if old_info is None else base64.b64encode(old_info).decode("ascii")
                    ),
                    "ixml_b64": (
                        None if old_ixml is None else base64.b64encode(old_ixml).decode("ascii")
                    ),
                },
            }
            (bdir / f"{fid}.json").write_text(
                json.dumps(brec, ensure_ascii=False), encoding="utf-8"
            )
            (bdir / "manifest.json").write_text(
                json.dumps(
                    {
                        "batch_id": bid,
                        "created_at": time.time(),
                        "entries": [
                            {
                                "file_id": fid,
                                "filename": path.name,
                                "path": str(path),
                                "backup_file": f"{fid}.json",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            store.create_write_batch(bid, file_count=1, backup_dir=str(bdir), status="committed")
            writer_mod._write_wav_chunks_atomic(
                path,
                new_bext=writer_mod._build_bext_body_legacy_v1(old_bext, after_canon),
                new_info=writer_mod._build_list_info_body(old_info, after_canon),
                new_ixml=writer_mod._build_ixml_body_legacy_v1(old_ixml, after_canon),
                drop_absent_managed=True,
                verify_embedded=False,
            )
            return bid

        # #4 Case A: 092a95a inserted bext with fallback description + external edit -> conflict!
        bid_a = _write_092a95a(
            wav_bext_edit,
            by_name["legacy_ins_bext.wav"],
            {"description": "legacy_ins_bext", "fx_name": "Changed", "library": "sfx"},
        )
        raw_a = bytearray(wav_bext_edit.read_bytes())
        off_a = raw_a.index(b"bext") + 8
        raw_a[off_a : off_a + 256] = b"Recorded by user".ljust(256, b"\x00")
        wav_bext_edit.write_bytes(raw_a)
        u_a = undo_write_batch(store, bid_a)
        assert u_a.status == "committed" and len(u_a.failed) == 1
        assert "冲突" in u_a.failed[0].message
        assert b"Recorded by user" in wav_bext_edit.read_bytes()

        # #4 Case B: 092a95a inserted bext with empty description (fx_name fallback) + ext edit.
        bid_b = _write_092a95a(
            wav_bext_desc_empty,
            by_name["legacy_ins_bext_nodesc.wav"],
            {"fx_name": "Changed"},
        )
        raw_b = bytearray(wav_bext_desc_empty.read_bytes())
        off_b = raw_b.index(b"bext") + 8
        raw_b[off_b : off_b + 256] = b"External BWF Edit".ljust(256, b"\x00")
        wav_bext_desc_empty.write_bytes(raw_b)
        u_b = undo_write_batch(store, bid_b)
        assert u_b.status == "committed" and len(u_b.failed) == 1
        assert "冲突" in u_b.failed[0].message
        assert b"External BWF Edit" in wav_bext_desc_empty.read_bytes()

        # #7 Case A: 092a95a overwrote NUL-padded iXML (losing SCENE) -> upgrade undo restores it!
        bid_ixml_ok = _write_092a95a(
            wav_ixml_ok,
            by_name["legacy_ixml_ok.wav"],
            {"fx_name": "Changed", "library": "sfx"},
        )
        assert b"SC_A" not in wav_ixml_ok.read_bytes()
        u_ixml = undo_write_batch(store, bid_ixml_ok)
        assert u_ixml.status == "reverted", [f.message for f in u_ixml.failed]
        assert wav_ixml_ok.read_bytes() == orig_ixml_nul

        # #7 Case B: external edit to iXML after 092a95a write MUST still raise conflict!
        bid_ixml_conf = _write_092a95a(
            wav_ixml_conflict,
            by_name["legacy_ixml_conflict.wav"],
            {"fx_name": "Changed", "library": "sfx"},
        )
        ext_ixml = (
            b"<?xml version='1.0' encoding='utf-8'?>"
            b"<BWFXML><IXML_VERSION>1.50</IXML_VERSION><TAPE>EXT_TAPE</TAPE></BWFXML>"
        )
        writer_mod._write_wav_chunks_atomic(
            wav_ixml_conflict,
            new_bext=None,
            new_info=None,
            new_ixml=ext_ixml,
            drop_absent_managed=False,
            verify_embedded=False,
        )
        saved_conf = wav_ixml_conflict.read_bytes()
        u_ixml_conf = undo_write_batch(store, bid_ixml_conf)
        assert u_ixml_conf.status == "committed" and len(u_ixml_conf.failed) == 1
        assert "冲突" in u_ixml_conf.failed[0].message
        assert wav_ixml_conflict.read_bytes() == saved_conf
    finally:
        store.close()


# --- R5 Final Track A #5 [P2]: Failed skip/pre-fail log aborts before touching next file ---


@pytest.mark.parametrize("n", [2, 12])
def test_r5_p2_enospc_while_logging_skip_or_prefail_stops_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n: int
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        for i in range(n):
            _tone(root / f"clip_{i:02d}.wav", freq=440.0 + i)
        rows = sorted(scan()[1], key=lambda r: r.filename)
        ids = [r.id for r in rows]
        paths = [r.full_path for r in rows]

        real_write_json = writer_mod._write_json_atomic

        # Case A: first item skipped via discard_dirty_metadata; log write hits ENOSPC.
        for fid in ids:
            store.update_file_metadata(fid, {"fx_name": "name"})
        before_1 = paths[1].read_bytes()
        failed_targets: list[str] = []

        def _fail_log_json(target: Path, obj: dict) -> None:
            if target.name == "manifest.json":
                failed_targets.append(target.name)
                raise OSError(errno.ENOSPC, "simulated full volume")
            return real_write_json(target, obj)

        def _fail_log_prog(target: Path, obj: dict) -> None:
            failed_targets.append(target.name)
            raise OSError(errno.ENOSPC, "simulated full volume")

        def _skip_first(idx: int, _total: int, _name: str) -> None:
            if idx == 1:
                store.discard_dirty_metadata(ids[:1])

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_json_atomic", _fail_log_json)
            mp.setattr(writer_mod, "_append_progress_record", _fail_log_prog)
            with pytest.raises(OSError) as exc_info:
                execute_write_back(store, ids, on_progress=_skip_first)
        assert exc_info.value.errno == errno.ENOSPC
        assert failed_targets
        assert paths[1].read_bytes() == before_1

        # Case B: first item fails pre-replace (PermissionError); logging failure hits ENOSPC.
        for fid in ids:
            store.update_file_metadata(fid, {"fx_name": "name2"})
        real_wav_write = writer_mod._write_wav_chunks_atomic
        failed_targets.clear()

        def _fail_first_disk(path: Path, **kwargs) -> None:
            if path == paths[0]:
                raise PermissionError(13, "locked")
            return real_wav_write(path, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_wav_chunks_atomic", _fail_first_disk)
            mp.setattr(writer_mod, "_write_json_atomic", _fail_log_json)
            mp.setattr(writer_mod, "_append_progress_record", _fail_log_prog)
            with pytest.raises(OSError) as exc_info2:
                execute_write_back(store, ids)
        assert exc_info2.value.errno == errno.ENOSPC
        assert failed_targets
        assert paths[1].read_bytes() == before_1
    finally:
        store.close()


# --- R5 Final Track A #6 [P2]: Partial recovery persists confirmed untouched planned items ---


def test_r5_p2_partial_recovery_persists_untouched_planned_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        for i in range(12):
            _tone(root / f"clip_{i:02d}.wav", freq=440.0 + i)
        rows = sorted(scan()[1], key=lambda r: r.filename)
        ids = [r.id for r in rows]
        paths = [r.full_path for r in rows]
        for fid in ids:
            store.update_file_metadata(fid, {"fx_name": "name"})

        real_append = writer_mod._append_progress_record

        def _stop_on_third(progress: Path, obj: dict) -> None:
            if obj.get("op") == "written" and obj["entry"]["file_id"] == ids[2]:
                raise OSError(errno.ENOSPC, "simulated full volume")
            return real_append(progress, obj)

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_append_progress_record", _stop_on_third)
            with pytest.raises(OSError):
                execute_write_back(store, ids)

        pending = store.list_write_batches()[0]
        moved = tmp_path / "offline.wav"
        paths[0].rename(moved)
        try:
            partial = undo_write_batch(store, pending.batch_id)
            assert partial.status == "partial_reverted"
            assert len(partial.restored) == 2
        finally:
            moved.rename(paths[0])

        manifest_after = json.loads(
            (Path(pending.backup_dir) / "manifest.json").read_text(encoding="utf-8")
        )
        assert set(ids[3:]).issubset(set(manifest_after.get("untouched_file_ids", [])))

        # Another batch modifies clip 03 (ids[3]); retrying undo of first batch still succeeds!
        store.update_file_metadata(ids[3], {"fx_name": "later"})
        assert len(execute_write_back(store, [ids[3]]).succeeded) == 1
        saved_3 = paths[3].read_bytes()

        retry = undo_write_batch(store, pending.batch_id)
        assert retry.status == "reverted", [(r.filename, r.message) for r in retry.failed]
        assert [r.file_id for r in retry.restored] == [ids[0]]
        assert paths[3].read_bytes() == saved_3 and b"later" in saved_3
    finally:
        store.close()


# --- R5 Final Track A #8 [P2]: b2429f3 legacy chunk_ops without orig_count ---


def test_r5_p2_legacy_b2429f3_three_info_chunks_undo_idempotent_and_unconfirmable_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store, _rid, scan = _init_library(tmp_path)
    try:
        name_chunk = _chunk(b"LIST", b"INFO" + _chunk(b"INAM", b"Original\x00"))
        rec_chunk = _chunk(b"LIST", b"INFO" + _chunk(b"ISFT", b"Recorder ABC\x00"))
        orig_bytes = _make_large_wave_bytes(after=name_chunk + name_chunk + rec_chunk)

        wav_ok = root / "three_b2429f3_ok.wav"
        wav_retry = root / "three_b2429f3_retry.wav"
        wav_unconfirm = root / "three_b2429f3_unconfirm.wav"
        for p in (wav_ok, wav_retry, wav_unconfirm):
            p.write_bytes(orig_bytes)

        rows = scan()[1]
        by_name = {r.filename: r.id for r in rows}

        def _write_and_downgrade_to_b2429f3(fid: int, *, strip_size: bool = False) -> str:
            store.update_file_metadata(fid, {"fx_name": ""})
            wb = execute_write_back(store, [fid])
            assert wb.status == "committed"
            bp = Path(wb.backup_dir) / f"{fid}.json"
            brec = json.loads(bp.read_text(encoding="utf-8"))
            for op in brec["payload"]["chunk_ops"].values():
                op.pop("orig_count", None)
                op.pop("post_count", None)
                op.pop("next_sibling_sha256", None)
            if strip_size:
                brec.pop("file_size_before", None)
            bp.write_text(json.dumps(brec, ensure_ascii=False), encoding="utf-8")
            return wb.batch_id

        # Case A: exact b2429f3 backup (has file_size_before, lacks orig_count) restores all 3!
        bid_ok = _write_and_downgrade_to_b2429f3(by_name["three_b2429f3_ok.wav"])
        assert wav_ok.read_bytes().count(b"LIST") == 2
        u_ok = undo_write_batch(store, bid_ok)
        assert u_ok.status == "reverted", [f.message for f in u_ok.failed]
        assert wav_ok.read_bytes() == orig_bytes
        assert wav_ok.read_bytes().count(b"LIST") == 3

        # Case B: idempotent retry after manifest ENOSPC stays at 3 (never duplicates to 4).
        bid_retry = _write_and_downgrade_to_b2429f3(by_name["three_b2429f3_retry.wav"])
        real_write_json = writer_mod._write_json_atomic

        def _enospc_manifest(target: Path, data: dict) -> None:
            if target.name == "manifest.json":
                raise OSError(errno.ENOSPC, "manifest volume full")
            real_write_json(target, data)

        with monkeypatch.context() as mp:
            mp.setattr(writer_mod, "_write_json_atomic", _enospc_manifest)
            u_part = undo_write_batch(store, bid_retry)
        assert u_part.status == "committed"
        assert wav_retry.read_bytes() == orig_bytes
        u_done = undo_write_batch(store, bid_retry)
        assert u_done.status == "reverted"
        assert wav_retry.read_bytes() == orig_bytes
        assert wav_retry.read_bytes().count(b"LIST") == 3

        # Case C: missing BOTH orig_count AND file_size_before MUST refuse rather than declare
        #         reverted with only 2 LIST/INFO chunks!
        bid_unconf = _write_and_downgrade_to_b2429f3(
            by_name["three_b2429f3_unconfirm.wav"], strip_size=True
        )
        u_unconf = undo_write_batch(store, bid_unconf)
        assert u_unconf.status == "committed" and len(u_unconf.failed) == 1
        assert "orig_count" in u_unconf.failed[0].message
        assert wav_unconfirm.read_bytes().count(b"LIST") == 2
    finally:
        store.close()
