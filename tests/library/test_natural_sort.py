"""Behavioral tests for natural sorting across SQLite, trees, AI table, and v7 migration."""

from __future__ import annotations

import os
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import audiosearch.library.schema as schema_mod
from audiosearch.browser.main_window import BrowserWindow, create_app
from audiosearch.library.batch_rename import execute_batch_rename, undo_rename_batch
from audiosearch.library.natural_sort import natural_path_sort_key, natural_sort_key
from audiosearch.library.scanner import LibraryScanner
from audiosearch.library.schema import SCHEMA_USER_VERSION, open_connection
from audiosearch.library.store import LibraryStore


def _make_wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(400, dtype="<i2").tobytes())


class _FakeAudition(QObject):
    positionChanged = Signal(int, float)
    stateChanged = Signal(str)
    failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.current_file_id: int | None = None
        self.state = "stopped"
        self.position_seconds = 0.0
        self.device_error = None
        self.output_rate_hz = 48000
        self.active_device_name = "FakeDevice"
        self.device_fallback = False

    def set_volume_db(self, _db: float) -> None:
        pass

    def set_loop(self, _loop: bool) -> None:
        pass

    def set_selection(self, _sel) -> None:
        pass

    def set_pitch_rate(self, _p: float, _r: float) -> None:
        pass

    def set_preserve_pitch(self, _p: bool) -> None:
        pass

    def set_output_device(self, _name: str) -> None:
        pass

    def play_file(self, file_id: int, _path: Path, start: float = 0.0, **_kw) -> None:
        self.current_file_id = file_id
        self.state = "playing"
        self.position_seconds = start

    def toggle_pause_resume(self) -> None:
        pass

    def stop(self) -> None:
        self.state = "stopped"

    def close(self) -> None:
        self.state = "stopped"


def test_natural_sort_key_edge_cases() -> None:
    fire_names = [
        "Element Fire Hit 1.wav",
        "Element Fire Hit 10.wav",
        "Element Fire Hit 100.wav",
        "Element Fire Hit 11.wav",
        "Element Fire Hit 19.wav",
        "Element Fire Hit 2.wav",
        "Element Fire Hit 20.wav",
        "Element Fire Hit 3.wav",
        "Element Fire Hit 30.wav",
    ]
    assert sorted(fire_names, key=natural_sort_key) == [
        "Element Fire Hit 1.wav",
        "Element Fire Hit 2.wav",
        "Element Fire Hit 3.wav",
        "Element Fire Hit 10.wav",
        "Element Fire Hit 11.wav",
        "Element Fire Hit 19.wav",
        "Element Fire Hit 20.wav",
        "Element Fire Hit 30.wav",
        "Element Fire Hit 100.wav",
    ]

    # Leading zeros, multi-number segments, Chinese prefixes, and >12 digit timestamps
    zeros = ["Take 1.wav", "Take 01.wav", "Take 001.wav", "Take 2.wav", "Take 10.wav"]
    assert sorted(zeros, key=natural_sort_key) == [
        "Take 001.wav",
        "Take 01.wav",
        "Take 1.wav",
        "Take 2.wav",
        "Take 10.wav",
    ]

    multi = [
        "魔法_Scene10_Take1.wav",
        "魔法_Scene2_Take10.wav",
        "魔法_Scene2_Take2.wav",
        "魔法_Scene1_Take9.wav",
    ]
    assert sorted(multi, key=natural_sort_key) == [
        "魔法_Scene1_Take9.wav",
        "魔法_Scene2_Take2.wav",
        "魔法_Scene2_Take10.wav",
        "魔法_Scene10_Take1.wav",
    ]

    big_nums = [
        "rec_99999999.wav",
        "rec_100000000.wav",
        "rec_20261215114734.wav",
        "rec_9.wav",
    ]
    assert sorted(big_nums, key=natural_sort_key) == [
        "rec_9.wav",
        "rec_99999999.wav",
        "rec_100000000.wav",
        "rec_20261215114734.wav",
    ]

    # Segment-aware path sort keeps "Fire/..." grouped together before "Fire 2/..."
    paths = [
        "Fire 10/Hit 1.wav",
        "Fire 2/Hit 1.wav",
        "Fire/Hit 10.wav",
        "Fire/Hit 2.wav",
        "Fire/Hit 1.wav",
    ]
    assert sorted(paths, key=natural_path_sort_key) == [
        "Fire/Hit 1.wav",
        "Fire/Hit 2.wav",
        "Fire/Hit 10.wav",
        "Fire 2/Hit 1.wav",
        "Fire 10/Hit 1.wav",
    ]


def test_store_natural_sort_files_paths_folders_collections_and_renames(tmp_path: Path) -> None:
    sfx = tmp_path / "SFX"
    for folder_name in ("Pack 1", "Pack 2", "Pack 10"):
        for n in (1, 2, 3, 10, 11, 20, 100):
            _make_wav(sfx / folder_name / f"Element Fire Hit {n}.wav")

    db_path = tmp_path / "nat_store.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx, label="Sound Effects")
        LibraryScanner(db_path).scan_root(root.id)

        # 1. Folder tree natural order
        folders = store.list_folders(root.id, parent_id=None)
        assert [f.name for f in folders] == ["Pack 1", "Pack 2", "Pack 10"]

        # 2. Collection & collection_folders natural order when sort_order == 0
        store.create_collection("Magic 10")
        c2 = store.create_collection("Magic 2")
        # Force equal sort_order to test tie-breaker natural order
        with store._conn():
            store._conn().execute("UPDATE collections SET sort_order = 1")
        assert [c.name for c in store.list_collections()] == ["Magic 2", "Magic 10"]

        for f in reversed(folders):
            store.add_folder_to_collection(c2.id, root.id, f.id, f.rel_path, label=f.name)
        assert [cf.label for cf in store.list_collection_folders(c2.id)] == [
            "Pack 1",
            "Pack 2",
            "Pack 10",
        ]
        assert [cf.label for cf in store.list_all_collection_folders()[c2.id]] == [
            "Pack 1",
            "Pack 2",
            "Pack 10",
        ]

        # 3. File natural sort in folder (ASC, DESC, reversed_scan paging, sorted ID array)
        pack1 = folders[0]
        expected_asc = [
            "Element Fire Hit 1.wav",
            "Element Fire Hit 2.wav",
            "Element Fire Hit 3.wav",
            "Element Fire Hit 10.wav",
            "Element Fire Hit 11.wav",
            "Element Fire Hit 20.wav",
            "Element Fire Hit 100.wav",
        ]
        recs_asc = store.query_page(
            offset=0,
            limit=50,
            root_id=root.id,
            folder_id=pack1.id,
            folder_rel_path=pack1.rel_path,
            sort_column="filename",
            sort_asc=True,
        )
        assert [r.filename for r in recs_asc] == expected_asc

        recs_desc = store.query_page(
            offset=0,
            limit=50,
            root_id=root.id,
            folder_id=pack1.id,
            folder_rel_path=pack1.rel_path,
            sort_column="filename",
            sort_asc=False,
        )
        assert [r.filename for r in recs_desc] == list(reversed(expected_asc))

        # Tail paging via reversed_scan (offset > total_count // 2)
        tail = store.query_page(
            offset=4,
            limit=3,
            root_id=root.id,
            folder_id=pack1.id,
            folder_rel_path=pack1.rel_path,
            sort_column="filename",
            sort_asc=True,
            total_count=7,
        )
        assert [r.filename for r in tail] == expected_asc[4:7]

        arr = store.query_sorted_id_array(
            root_id=root.id,
            folder_id=pack1.id,
            folder_rel_path=pack1.rel_path,
            sort_column="filename",
            sort_asc=True,
        )
        assert arr is not None and arr.tolist() == [r.id for r in recs_asc]
        for pos, rec in enumerate(recs_asc):
            assert (
                store.query_file_position(
                    rec.id,
                    root_id=root.id,
                    folder_id=pack1.id,
                    folder_rel_path=pack1.rel_path,
                    sort_column="filename",
                    sort_asc=True,
                )
                == pos
            )

        # 4. Global rel_path natural sort groups Pack 1 -> Pack 2 -> Pack 10, and 1..100 inside each
        all_by_path = store.query_page(offset=0, limit=100, sort_column="rel_path", sort_asc=True)
        expected_paths = [
            f"{p}/Element Fire Hit {n}.wav"
            for p in ("Pack 1", "Pack 2", "Pack 10")
            for n in (1, 2, 3, 10, 11, 20, 100)
        ]
        assert [r.rel_path for r in all_by_path] == expected_paths

        # 5. Batch rename + Undo updates filename_nat & rel_path_nat cleanly
        target_rec = recs_asc[0]  # Element Fire Hit 1.wav -> rename to Element Fire Hit 50.wav
        ren_res = execute_batch_rename(
            store,
            [target_rec.id],
            "Element Fire Hit 50",
            backup_root=tmp_path / "backups",
        )
        assert ren_res.status == "committed"
        after_ren = store.query_page(
            offset=0,
            limit=50,
            root_id=root.id,
            folder_id=pack1.id,
            folder_rel_path=pack1.rel_path,
            sort_column="filename",
            sort_asc=True,
        )
        assert [r.filename for r in after_ren] == [
            "Element Fire Hit 2.wav",
            "Element Fire Hit 3.wav",
            "Element Fire Hit 10.wav",
            "Element Fire Hit 11.wav",
            "Element Fire Hit 20.wav",
            "Element Fire Hit 50.wav",
            "Element Fire Hit 100.wav",
        ]
        undo_res = undo_rename_batch(store, ren_res.batch_id)
        assert undo_res.status == "reverted"
        after_undo = store.query_page(
            offset=0,
            limit=50,
            root_id=root.id,
            folder_id=pack1.id,
            folder_rel_path=pack1.rel_path,
            sort_column="filename",
            sort_asc=True,
        )
        assert [r.filename for r in after_undo] == expected_asc

        # 6. Folder relocation updates rel_path_nat cleanly
        moved_dir = sfx / "Pack 9"
        (sfx / "Pack 10").rename(moved_dir)
        store.relocate_folder(root.id, folders[2].id, moved_dir)
        relocated_paths = [
            r.rel_path
            for r in store.query_page(offset=0, limit=100, sort_column="rel_path", sort_asc=True)
        ]
        assert relocated_paths[-7:] == [
            f"Pack 9/Element Fire Hit {n}.wav" for n in (1, 2, 3, 10, 11, 20, 100)
        ]
    finally:
        store.close()


def test_deferred_large_db_v6_migration_and_browser_ui_sort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sfx = tmp_path / "SFX"
    for n in (1, 10, 100, 11, 2, 20, 3):
        _make_wav(sfx / "Fire" / f"Element Fire Hit {n}.wav")
    for sub in ("Sub 1", "Sub 10", "Sub 2"):
        _make_wav(sfx / "Fire" / sub / "clip.wav")

    db_path = tmp_path / "legacy_v6.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    # Downgrade DB state back to legacy v6 (empty nat columns, old NOCASE indexes)
    raw_conn = open_connection(db_path)
    try:
        raw_conn.executescript(
            """
            DROP INDEX IF EXISTS idx_files_filename_nat;
            DROP INDEX IF EXISTS idx_files_relpath_nat;
            CREATE INDEX IF NOT EXISTS idx_files_filename ON files(filename COLLATE NOCASE);
            CREATE INDEX IF NOT EXISTS idx_files_relpath_nocase ON files(rel_path COLLATE NOCASE);
            UPDATE files SET filename_nat = '', rel_path_nat = '';
            PRAGMA user_version = 6;
            """
        )
        raw_conn.commit()
    finally:
        raw_conn.close()

    # Force deferred background backfill threshold below 10 files
    monkeypatch.setattr(schema_mod, "SYNC_NAT_BACKFILL_MAX_ROWS", 3)

    deferred_store = LibraryStore(db_path)
    try:
        assert deferred_store.is_natural_sort_ready is False
        fire_direct = next(f for f in deferred_store.list_folders(root.id) if f.name == "Fire")
        # Scoped folder query STILL sorts naturally immediately before backfill runs!
        scoped = deferred_store.query_page(
            offset=0,
            limit=50,
            root_id=root.id,
            folder_id=fire_direct.id,
            folder_rel_path="Fire",
            include_subfolders=False,
            sort_column="filename",
            sort_asc=True,
        )
        assert [r.filename for r in scoped] == [
            "Element Fire Hit 1.wav",
            "Element Fire Hit 2.wav",
            "Element Fire Hit 3.wav",
            "Element Fire Hit 10.wav",
            "Element Fire Hit 11.wav",
            "Element Fire Hit 20.wav",
            "Element Fire Hit 100.wav",
        ]
    finally:
        deferred_store.close()

    # Opening BrowserWindow auto-schedules background backfill and upgrades to v7 cleanly
    app = create_app()
    win = BrowserWindow(db_path, audition=_FakeAudition())
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            app.processEvents()
            if win.store.is_natural_sort_ready and win.table_model.rowCount() == 10:
                break
            time.sleep(0.01)
        app.processEvents()

        assert win.store.is_natural_sort_ready is True
        ver = int(win.store._conn().execute("PRAGMA user_version").fetchone()[0])
        assert ver == SCHEMA_USER_VERSION

        # Verify directory browse mode shows subfolders & files in natural order
        fire_folder = next(f for f in win.store.list_folders(root.id) if f.name == "Fire")
        win._on_tree_location_selected(
            type(win._location)(root.id, fire_folder.id, fire_folder.rel_path, str(sfx / "Fire"))
        )
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            app.processEvents()
            if win.table_model.folder_count == 3 and win.table_model.rowCount() == 10:
                break
            time.sleep(0.01)

        folder_names = [win.table_model.folder_at(i)[0].name for i in range(3)]
        assert folder_names == ["Sub 1", "Sub 2", "Sub 10"]
        file_names = [win.table_model.record_at(i).filename for i in range(3, 10)]
        assert file_names == [
            "Element Fire Hit 1.wav",
            "Element Fire Hit 2.wav",
            "Element Fire Hit 3.wav",
            "Element Fire Hit 10.wav",
            "Element Fire Hit 11.wav",
            "Element Fire Hit 20.wav",
            "Element Fire Hit 100.wav",
        ]

        # AI mode sorting by filename / package / hit_reason also uses natural sort
        recs = [win.table_model.record_at(i) for i in range(3, 10)]
        hits = {
            rec.id: SimpleNamespace(
                relevance_pct=80, score=0.8, rank=idx + 1, hit_reason=f"命中 {idx + 1}"
            )
            for idx, rec in enumerate(reversed(recs))
        }
        win.table_model.apply_ai_results(
            list(reversed(recs)), hits, sort_column="filename", sort_asc=True
        )
        assert [win.table_model.record_at(i).filename for i in range(7)] == [
            "Element Fire Hit 1.wav",
            "Element Fire Hit 2.wav",
            "Element Fire Hit 3.wav",
            "Element Fire Hit 10.wav",
            "Element Fire Hit 11.wav",
            "Element Fire Hit 20.wav",
            "Element Fire Hit 100.wav",
        ]
    finally:
        win.close()
        app.processEvents()
