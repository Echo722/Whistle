"""Offscreen PySide6 behavioral tests for Wave 5 (#014, #015, #016)."""

from __future__ import annotations

import os
import time
import wave
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from audiosearch.ai.search_engine import AiSearchEngine
from audiosearch.ai.vector_store import LibraryVectorIndex, vector_dir_for_db
from audiosearch.browser.collections_tree import (
    KIND_COLLECTION,
    KIND_COLLECTION_FOLDER,
    KIND_FAVORITES,
    SidebarViewTarget,
)
from audiosearch.browser.file_table import MountedFolderNode
from audiosearch.browser.main_window import BrowserWindow, create_app
from audiosearch.browser.settings import load_settings, settings_path_for_db
from audiosearch.browser.settings_dialog import SettingsDialog
from audiosearch.browser.theme import build_stylesheet
from audiosearch.library.scanner import LibraryScanner
from audiosearch.library.store import LibraryStore

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class _FakeAudition(QObject):
    positionChanged = Signal(int, float)
    stateChanged = Signal(str)
    failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.output_rate_hz = 48000
        self.device_error = None
        self.state = "empty"
        self.position_seconds = 0.0
        self.current_file_id: int | None = None

    def set_volume_db(self, _db: float) -> None:
        return None

    def set_loop(self, _enabled: bool) -> None:
        return None

    def set_selection(self, _sel) -> None:
        return None

    def set_pitch_rate(self, _pitch: float, _rate: float) -> None:
        return None

    def set_preserve_pitch(self, _enabled: bool) -> None:
        return None

    def play_file(
        self, file_id: int, _path: Path, start_seconds: float = 0.0, *, end_seconds=None
    ) -> None:
        self.current_file_id = file_id
        self.state = "playing"
        self.position_seconds = float(start_seconds)
        self.stateChanged.emit("playing")

    def toggle_pause_resume(self) -> None:
        return None

    def stop(self) -> None:
        self.state = "paused"
        self.stateChanged.emit("paused")

    def close(self) -> None:
        return None


class _FakeSpotClient:
    def status(self):
        return type("S", (), {"connected": False, "track_name": "", "project_name": "", "cursor_sec": 0.0})()

    def spot(self, _files):
        return True, "ok"


def _write_wav(path: Path, seconds: float = 0.25) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 16000
    frames = int(sr * seconds)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.zeros(frames, dtype="<i2").tobytes())


def _pump(app: QApplication, *, timeout_sec: float = 3.0, cond=None) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        app.processEvents()
        if cond is not None and cond():
            return
        time.sleep(0.01)
    app.processEvents()
    if cond is not None:
        assert cond(), f"Condition timed out after {timeout_sec}s"


def test_014_input_selection_highlight_contrast(tmp_path: Path) -> None:
    qss = build_stylesheet("standard")
    for block_header in (
        "QLineEdit {",
        "QSpinBox {",
        "QLineEdit#searchInput {",
        "QPlainTextEdit, QPlainTextEdit#noteEdit {",
    ):
        start = qss.index(block_header)
        end = qss.index("}", start)
        block = qss[start:end]
        assert "selection-background-color: #C46545;" in block, block_header
        assert "selection-color: #FFFFFF;" in block, block_header

    # Table row selection stays warm charcoal/terracotta
    assert "selection-background-color: #47332A;" in qss

    app = create_app([])
    db_path = tmp_path / "theme_test.sqlite3"
    win = BrowserWindow(db_path, audition=_FakeAudition(), spot_client=_FakeSpotClient())
    try:
        win.search_input.setText("卡通爆炸")
        win.search_input.selectAll()
        assert win.search_input.selectedText() == "卡通爆炸"
        win._set_search_mode(True, dispatch=False)
        assert win.search_input.property("aiMode") is True
        win.search_input.selectAll()
        assert win.search_input.selectedText() == "卡通爆炸"
    finally:
        win.close()
        app.processEvents()


def test_015_ai_warmup_engine_and_startup_toggle(tmp_path: Path) -> None:
    class _StubTextEncoder:
        def __init__(self) -> None:
            self.load_calls = 0
            self.queries: list[list[str]] = []

        def load(self) -> None:
            self.load_calls += 1

        def encode_queries(self, texts: list[str]) -> np.ndarray:
            self.queries.append(list(texts))
            return np.ones((len(texts), 512), dtype=np.float32)

        def close(self) -> None:
            return None

    class _StubAudioEncoder:
        def __init__(self) -> None:
            self.load_calls = 0
            self.texts: list[list[str]] = []

        def load(self) -> None:
            self.load_calls += 1

        def encode_texts(self, texts: list[str]) -> np.ndarray:
            self.texts.append(list(texts))
            return np.ones((len(texts), 960), dtype=np.float32)

        def close(self) -> None:
            return None

    lib_dir = tmp_path / "lib"
    _write_wav(lib_dir / "boom.wav")
    db_path = tmp_path / "warmup.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(lib_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    store = LibraryStore(db_path)
    files = store.query_page(offset=0, limit=10)
    fid = files[0].id
    vec_dir = vector_dir_for_db(db_path, "large")
    index = LibraryVectorIndex(vec_dir, profile="large")

    # 1. Cancelled warmup must exit early without loading encoders
    t_enc = _StubTextEncoder()
    a_enc = _StubAudioEncoder()
    engine = AiSearchEngine(store, index, text_encoder=t_enc, audio_encoder=a_enc)
    cancelled_res = engine.warmup(cancel_check=lambda: True)
    assert cancelled_res["cancelled"] is True
    assert t_enc.load_calls == 0
    assert a_enc.load_calls == 0

    # 2. Normal warmup loads both encoders, runs dummy encode, and leaves query caches empty
    index.append_text_batch(
        [(fid, 1, "h1")],
        np.ones((1, index.profile.text_dim), dtype=np.float32),
    )
    index.append_audio_batch(
        [(fid, 1)],
        [(fid, 1, 0.0, 0.5)],
        np.ones((1, index.profile.audio_dim), dtype=np.float32),
    )
    warm_res = engine.warmup()
    assert warm_res["cancelled"] is False
    assert warm_res["text_ready"] is True
    assert warm_res["audio_ready"] is True
    assert t_enc.load_calls == 1 and t_enc.queries == [["warmup"]]
    assert a_enc.load_calls == 1 and a_enc.texts == [["warmup"]]
    assert len(engine._text_query_cache) == 0
    assert len(engine._audio_prompt_cache) == 0

    # 3. BrowserWindow skips warmup on unindexed DB, runs on indexed DB, and honors setting toggle
    class _SpyEngine:
        def __init__(self) -> None:
            self.calls: list[tuple[bool, bool]] = []

        def warmup(self, *, include_text: bool = True, include_audio: bool = True, cancel_check=None):
            if callable(cancel_check) and cancel_check():
                return {"cancelled": True}
            self.calls.append((include_text, include_audio))
            return {"cancelled": False, "text_ready": include_text, "audio_ready": include_audio}

        def close(self) -> None:
            return None

    app = create_app([])

    # Empty DB skips warmup (isolated directory so vector_dir_for_db doesn't share tmp_path/vectors)
    empty_db = tmp_path / "empty_dir" / "empty_warmup.sqlite3"
    empty_db.parent.mkdir(parents=True, exist_ok=True)
    empty_idx = LibraryVectorIndex(vector_dir_for_db(empty_db, "large"), profile="large")
    empty_spy = _SpyEngine()
    win_empty = BrowserWindow(
        empty_db,
        audition=_FakeAudition(),
        spot_client=_FakeSpotClient(),
        ai_index=empty_idx,
        ai_engine=empty_spy,
    )
    try:
        assert win_empty._schedule_ai_warmup() is False
        assert empty_spy.calls == []
    finally:
        win_empty.close()
        app.processEvents()
        empty_idx.close()

    # Indexed DB schedules and runs warmup cleanly on worker thread
    spy = _SpyEngine()
    win = BrowserWindow(
        db_path,
        audition=_FakeAudition(),
        spot_client=_FakeSpotClient(),
        ai_index=index,
        ai_engine=spy,
    )
    try:
        assert win._ai_warmup_on_startup is True
        assert win._schedule_ai_warmup() is True
        _pump(app, timeout_sec=3.0, cond=lambda: len(spy.calls) == 1)
        assert spy.calls == [(True, True)]

        dlg = SettingsDialog(win, initial_tab="search", parent=win)
        try:
            assert dlg.ai_warmup_cb.isChecked() is True
            dlg.ai_warmup_cb.setChecked(False)
            assert win._ai_warmup_on_startup is False
        finally:
            dlg.close()
        win._flush_saved_settings()
        saved = load_settings(settings_path_for_db(db_path))
        assert saved.ai_warmup_on_startup is False
    finally:
        win.close()
        app.processEvents()
        engine.close()
        index.close()
        store.close()

    # Subsequent BrowserWindow honors persisted False setting
    spy2 = _SpyEngine()
    idx2 = LibraryVectorIndex(vec_dir, profile="large")
    win2 = BrowserWindow(
        db_path,
        audition=_FakeAudition(),
        spot_client=_FakeSpotClient(),
        ai_index=idx2,
        ai_engine=spy2,
    )
    try:
        assert win2._ai_warmup_on_startup is False
        assert win2._schedule_ai_warmup() is False
        assert spy2.calls == []
    finally:
        win2.close()
        app.processEvents()
        idx2.close()


def test_016_collection_browse_folders_direct_files_drilldown_and_search(tmp_path: Path) -> None:
    app = create_app([])

    root_a_dir = tmp_path / "RootA"
    root_b_dir = tmp_path / "RootB"
    _write_wav(root_a_dir / "PackA" / "top_in_packa.wav")
    _write_wav(root_a_dir / "PackA" / "Sub1" / "deep_hit.wav")
    _write_wav(root_a_dir / "Loose" / "single_dragged.wav")
    _write_wav(root_b_dir / "SubB" / "only_in_b.wav")

    db_path = tmp_path / "coll_browse.sqlite3"
    store = LibraryStore(db_path)
    ra = store.add_root(root_a_dir, label="RootA")
    rb = store.add_root(root_b_dir, label="RootB")
    coll = store.create_collection("Magic")
    store.close()

    LibraryScanner(db_path).scan_root(ra.id)
    LibraryScanner(db_path).scan_root(rb.id)

    store = LibraryStore(db_path)
    top_a = {f.name: f for f in store.list_folders(ra.id, None)}
    pack_a = top_a["PackA"]
    single_rec = next(f for f in store.query_page(offset=0, limit=20) if f.filename == "single_dragged.wav")
    # Mount full RootB first, then PackA subfolder, set custom sort order ["RootB", "PackA"], and add 1 single direct file
    store.add_folder_to_collection(coll.id, rb.id, None, "", label="RootB")
    store.add_folder_to_collection(coll.id, ra.id, pack_a.id, pack_a.rel_path, label="PackA")
    by_label = {c.label: c for c in store.list_collection_folders(coll.id)}
    store.move_or_reorder_collection_folder(by_label["RootB"].id, coll.id, 0)
    store.add_files_to_collection(coll.id, [single_rec.id])
    cfs = store.list_collection_folders(coll.id)
    assert [c.label for c in cfs] == ["RootB", "PackA"]
    store.close()

    win = BrowserWindow(db_path, audition=_FakeAudition(), spot_client=_FakeSpotClient())
    try:
        # 1. Selecting collection home shows the 2 mounted folders + ONLY the 1 single direct file
        coll_target = SidebarViewTarget(KIND_COLLECTION, collection_id=coll.id, display_path="Magic")
        win._on_sidebar_view_selected(coll_target)
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.table_model.folder_count == 2 and win.table_model.rowCount() == 3,
        )
        node0 = win.table_model.folder_at(0)[0]
        node1 = win.table_model.folder_at(1)[0]
        assert isinstance(node0, MountedFolderNode)
        assert isinstance(node1, MountedFolderNode)
        assert [node0.name, node1.name] == ["RootB", "PackA"]
        assert win.table_model.record_at(2).filename == "single_dragged.wav"
        assert win.path_edit.text() == "Magic"
        assert win.up_btn.isEnabled() is False

        # 2. Activate mounted subfolder PackA -> enters PackA (shows Sub1 + top_in_packa.wav)
        win._on_table_folder_activated(node1)
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.table_model.folder_count == 1 and win.table_model.rowCount() == 2,
        )
        assert win.path_edit.text() == str(root_a_dir / "PackA")
        assert win.up_btn.isEnabled() is True
        assert win._active_sidebar is not None
        assert win._active_sidebar.kind == KIND_COLLECTION_FOLDER
        assert win.folder_tree.currentItem() is not None
        assert win.folder_tree.currentItem().text(0) == "PackA"
        sub1 = win.table_model.folder_at(0)[0]
        assert sub1.name == "Sub1"
        assert win.table_model.record_at(1).filename == "top_in_packa.wav"

        # 3. Drill deeper into Sub1 -> shows deep_hit.wav, real physical path, sidebar stays on PackA
        win._on_table_folder_activated(sub1)
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.table_model.folder_count == 0 and win.table_model.rowCount() == 1,
        )
        assert win.path_edit.text() == str(root_a_dir / "PackA" / "Sub1")
        assert win.table_model.record_at(0).filename == "deep_hit.wav"
        assert win.folder_tree.currentItem() is not None
        assert win.folder_tree.currentItem().text(0) == "PackA"

        # 4. go_up() steps up real physical parents: Sub1 -> PackA -> RootA -> 全部素材
        win.go_up()
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.table_model.folder_count == 1 and win.table_model.rowCount() == 2,
        )
        assert win.path_edit.text() == str(root_a_dir / "PackA")
        assert win.folder_tree.currentItem() is not None
        assert win.folder_tree.currentItem().text(0) == "PackA"

        win.go_up()
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.table_model.folder_count == 2 and win.table_model.rowCount() == 2,
        )
        assert win.path_edit.text() == str(root_a_dir)
        assert win._active_sidebar is None
        assert [win.table_model.folder_at(i)[0].name for i in range(2)] == ["Loose", "PackA"]

        win.go_up()
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.path_edit.text() == "全部素材" and win.table_model.folder_count == 0,
        )
        assert win.up_btn.isEnabled() is False

        # Unwind history step-by-step back to Magic collection home
        win.go_back()
        _pump(app, timeout_sec=3.0, cond=lambda: win.path_edit.text() == str(root_a_dir))
        win.go_back()
        _pump(app, timeout_sec=3.0, cond=lambda: win.path_edit.text() == str(root_a_dir / "PackA"))
        win.go_back()
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.path_edit.text() == str(root_a_dir / "PackA" / "Sub1"),
        )
        assert win.folder_tree.currentItem() is not None
        assert win.folder_tree.currentItem().text(0) == "PackA"
        win.go_back()
        _pump(app, timeout_sec=3.0, cond=lambda: win.path_edit.text() == str(root_a_dir / "PackA"))
        win.go_back()
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.table_model.folder_count == 2 and win.table_model.rowCount() == 3,
        )
        assert win.path_edit.text() == "Magic"
        assert win._active_sidebar is not None
        assert win._active_sidebar.kind == KIND_COLLECTION

        # 5. Full-root mount drilldown: go_up() goes to 全部素材, go_back() returns RootB -> Magic
        root_b_node = win.table_model.folder_at(0)[0]
        win._on_table_folder_activated(root_b_node)
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.table_model.folder_count == 1 and win.table_model.rowCount() == 1,
        )
        assert win.path_edit.text() == str(root_b_dir)
        assert win.table_model.folder_at(0)[0].name == "SubB"
        win.go_up()
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.path_edit.text() == "全部素材" and win.table_model.folder_count == 0,
        )
        assert win.up_btn.isEnabled() is False

        # 6. History Back / Forward restores RootB <-> Magic home
        win.go_back()
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.path_edit.text() == str(root_b_dir) and win.table_model.rowCount() == 1,
        )
        win.go_back()
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.path_edit.text() == "Magic" and win.table_model.folder_count == 2,
        )
        win.go_forward()
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.path_edit.text() == str(root_b_dir) and win.table_model.rowCount() == 1,
        )
        win.go_back()
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.path_edit.text() == "Magic" and win.table_model.folder_count == 2,
        )

        # 7. Keyword search inside collection stays recursive across all mounted folders + direct files
        win.scope_btn.setChecked(False)
        win.search_input.setText("deep_hit")
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.table_model.folder_count == 0 and win.table_model.rowCount() == 1,
        )
        assert win.table_model.record_at(0).filename == "deep_hit.wav"

        # Clearing search restores mounted folders + single direct file
        win.search_input.clear()
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.table_model.folder_count == 2 and win.table_model.rowCount() == 3,
        )

        # 8. Quick filter on collection home recursively filters entire collection; reset restores folders
        wav_idx = win.filter_ext_combo.findData("wav")
        assert wav_idx >= 0
        win.filter_ext_combo.setCurrentIndex(wav_idx)
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.table_model.folder_count == 0 and win.table_model.rowCount() == 4,
        )
        win._reset_filters()
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.table_model.folder_count == 2 and win.table_model.rowCount() == 3,
        )

        # 9. Removing mounted folder via table action refreshes collection home immediately
        pack_a_entry_id = win.table_model.folder_at(1)[0].collection_entry_id
        assert pack_a_entry_id is not None
        win.table_view.collectionFolderRemoveRequested.emit(int(pack_a_entry_id))
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.table_model.folder_count == 1 and win.table_model.rowCount() == 2,
        )
    finally:
        win.close()
        app.processEvents()


def test_shortcut_navigation_up_physical_parent_and_back_previous_view(tmp_path: Path) -> None:
    app = create_app([])

    root_dir = tmp_path / "Sound Effects"
    bundle_dir = root_dir / "Bundle"
    category_dir = bundle_dir / "Category"
    pack_sample_dir = category_dir / "PackSample"
    _write_wav(pack_sample_dir / "wobble.wav")
    _write_wav(pack_sample_dir / "Inner" / "inner_hit.wav")
    _write_wav(category_dir / "OtherPack" / "other.wav")

    db_path = tmp_path / "shortcut_nav.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(root_dir, label="Sound Effects")
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    store = LibraryStore(db_path)
    folder_map = store.list_all_folder_paths(root.id)
    pack_sample_id, pack_sample_rel = folder_map["bundle/category/packsample"]
    coll = store.create_collection("Cartoon")
    store.add_folder_to_collection(
        coll.id,
        root.id,
        pack_sample_id,
        pack_sample_rel,
        label="PackSample",
    )
    store.close()

    win = BrowserWindow(db_path, audition=_FakeAudition(), spot_client=_FakeSpotClient())
    try:
        # 1. Start on 我的收藏, then click left shortcut PackSample directly
        fav_item = win.folder_tree.find_quick_item(KIND_FAVORITES)
        assert fav_item is not None
        win.folder_tree.setCurrentItem(fav_item)
        _pump(app, timeout_sec=3.0, cond=lambda: win.path_edit.text() == "我的收藏")

        coll_item = next(
            win.folder_tree.topLevelItem(i)
            for i in range(win.folder_tree.topLevelItemCount())
            if win.folder_tree.topLevelItem(i).text(0) == "Cartoon"
        )
        cf_item = coll_item.child(0)
        assert cf_item.text(0) == "PackSample"

        win.folder_tree.setCurrentItem(cf_item)
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.path_edit.text() == str(pack_sample_dir)
            and win.table_model.folder_count == 1
            and win.table_model.rowCount() == 2,
        )
        assert win.up_btn.isEnabled() is True

        # Back returns to previous screen (我的收藏), NOT Cartoon group!
        win.go_back()
        _pump(app, timeout_sec=3.0, cond=lambda: win.path_edit.text() == "我的收藏")
        assert win.folder_tree.currentItem() is fav_item

        # Forward returns to PackSample shortcut
        win.go_forward()
        _pump(app, timeout_sec=3.0, cond=lambda: win.path_edit.text() == str(pack_sample_dir))
        assert win.folder_tree.currentItem() is cf_item

        # Up walks physical parent chain: PackSample -> Category -> Bundle -> Root -> 全部素材
        win.go_up()
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.path_edit.text() == str(category_dir)
            and win.table_model.folder_count == 2,
        )
        assert [win.table_model.folder_at(i)[0].name for i in range(2)] == [
            "OtherPack",
            "PackSample",
        ]
        assert win._active_sidebar is None

        win.go_up()
        _pump(app, timeout_sec=3.0, cond=lambda: win.path_edit.text() == str(bundle_dir))
        win.go_up()
        _pump(app, timeout_sec=3.0, cond=lambda: win.path_edit.text() == str(root_dir))
        win.go_up()
        _pump(app, timeout_sec=3.0, cond=lambda: win.path_edit.text() == "全部素材")
        assert win.up_btn.isEnabled() is False

        # Back unwinds Root -> Bundle -> Category -> PackSample -> 我的收藏
        for expected_path in (
            str(root_dir),
            str(bundle_dir),
            str(category_dir),
            str(pack_sample_dir),
            "我的收藏",
        ):
            win.go_back()
            _pump(app, timeout_sec=3.0, cond=lambda p=expected_path: win.path_edit.text() == p)

        # 2. Enter Cartoon collection home, double-click PackSample, verify Backspace vs Alt+Left
        win.folder_tree.setCurrentItem(coll_item)
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.path_edit.text() == "Cartoon"
            and win.table_model.folder_count == 1,
        )
        mounted_node = win.table_model.folder_at(0)[0]
        win._on_table_folder_activated(mounted_node)
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.path_edit.text() == str(pack_sample_dir)
            and win.table_model.rowCount() == 2,
        )

        # Table Backspace triggers navigateUpRequested -> Category (physical parent, NOT Cartoon)
        win.table_view.navigateUpRequested.emit()
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.path_edit.text() == str(category_dir)
            and win.table_model.folder_count == 2,
        )

        # Alt+Left goes back to PackSample, then back to Cartoon (previous screen)
        alt_left = QKeyEvent(
            QKeyEvent.Type.KeyPress,
            Qt.Key.Key_Left,
            Qt.KeyboardModifier.AltModifier,
        )
        assert win._handle_key_press(alt_left) is True
        _pump(app, timeout_sec=3.0, cond=lambda: win.path_edit.text() == str(pack_sample_dir))
        assert win.folder_tree.currentItem() is cf_item

        assert win._handle_key_press(alt_left) is True
        _pump(app, timeout_sec=3.0, cond=lambda: win.path_edit.text() == "Cartoon")
        assert win.folder_tree.currentItem() is coll_item

        # 3. Expand shortcut PackSample in sidebar, click child Inner, then go_up() highlights shortcut
        cf_item.setExpanded(True)
        _pump(app, timeout_sec=3.0, cond=lambda: cf_item.childCount() == 1)
        inner_tree_item = cf_item.child(0)
        assert inner_tree_item.text(0) == "Inner"
        win.folder_tree.setCurrentItem(inner_tree_item)
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.path_edit.text() == str(pack_sample_dir / "Inner")
            and win.table_model.rowCount() == 1,
        )
        win.go_up()
        _pump(app, timeout_sec=3.0, cond=lambda: win.path_edit.text() == str(pack_sample_dir))
        assert win.folder_tree.currentItem() is cf_item

        win.go_up()
        _pump(app, timeout_sec=3.0, cond=lambda: win.path_edit.text() == str(category_dir))
        assert win._active_sidebar is None
        assert win.folder_tree.currentItem() is not cf_item
    finally:
        win.close()
        app.processEvents()


def test_collapsed_collection_stays_collapsed_when_entering_table_folders(tmp_path: Path) -> None:
    app = create_app([])

    root_dir = tmp_path / "Sound Effects"
    category_dir = root_dir / "Bundle" / "Category"
    pack_sample_dir = category_dir / "PackSample"
    _write_wav(pack_sample_dir / "wobble.wav")
    _write_wav(pack_sample_dir / "Inner" / "inner_hit.wav")
    _write_wav(category_dir / "OtherPack" / "other.wav")

    db_path = tmp_path / "collapsed_coll_nav.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(root_dir, label="Sound Effects")
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    store = LibraryStore(db_path)
    folder_map = store.list_all_folder_paths(root.id)
    pack_sample_id, pack_sample_rel = folder_map["bundle/category/packsample"]
    coll = store.create_collection("Cartoon")
    store.add_folder_to_collection(
        coll.id,
        root.id,
        pack_sample_id,
        pack_sample_rel,
        label="PackSample",
    )
    store.close()

    win = BrowserWindow(db_path, audition=_FakeAudition(), spot_client=_FakeSpotClient())
    win.show()
    try:
        win.folder_tree.set_collapsed_collection_ids([coll.id])
        _pump(app, timeout_sec=1.0)
        coll_item = next(
            win.folder_tree.topLevelItem(i)
            for i in range(win.folder_tree.topLevelItemCount())
            if win.folder_tree.topLevelItem(i).text(0) == "Cartoon"
        )
        assert coll_item.isExpanded() is False
        assert coll.id in win.folder_tree.collapsed_collection_ids()

        # 1. Click collapsed collection Cartoon -> opens collection home, keeps Cartoon collapsed
        win.folder_tree.setCurrentItem(coll_item)
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.path_edit.text() == "Cartoon"
            and win.table_model.folder_count == 1,
        )
        assert coll_item.isExpanded() is False

        # 2. Double-click mounted PackSample in middle table -> stays collapsed, proxy highlight on Cartoon
        mounted_node = win.table_model.folder_at(0)[0]
        win._on_table_folder_activated(mounted_node)
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.path_edit.text() == str(pack_sample_dir)
            and win.table_model.folder_count == 1
            and win.table_model.rowCount() == 2,
        )
        assert coll_item.isExpanded() is False
        assert coll.id in win.folder_tree.collapsed_collection_ids()
        assert win.folder_tree.currentItem() is coll_item
        assert win.folder_tree._selection_is_ancestor_proxy is True

        # 3. Drill deeper into Inner -> stays collapsed, proxy highlight stays on Cartoon
        inner_node = win.table_model.folder_at(0)[0]
        assert inner_node.name == "Inner"
        win._on_table_folder_activated(inner_node)
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.path_edit.text() == str(pack_sample_dir / "Inner")
            and win.table_model.rowCount() == 1,
        )
        assert coll_item.isExpanded() is False
        assert coll.id in win.folder_tree.collapsed_collection_ids()
        assert win.folder_tree.currentItem() is coll_item
        assert win.folder_tree._selection_is_ancestor_proxy is True

        # 4. go_up() to PackSample, then to Category (outside collection), then go_back() & reload()
        win.go_up()
        _pump(app, timeout_sec=3.0, cond=lambda: win.path_edit.text() == str(pack_sample_dir))
        assert coll_item.isExpanded() is False
        assert win.folder_tree.currentItem() is coll_item

        win.go_up()
        _pump(app, timeout_sec=3.0, cond=lambda: win.path_edit.text() == str(category_dir))
        assert coll_item.isExpanded() is False
        assert win._active_sidebar is None

        win.go_back()
        _pump(app, timeout_sec=3.0, cond=lambda: win.path_edit.text() == str(pack_sample_dir))
        assert coll_item.isExpanded() is False
        assert coll.id in win.folder_tree.collapsed_collection_ids()
        assert win.folder_tree.currentItem() is coll_item
        assert win.folder_tree._selection_is_ancestor_proxy is True

        win.folder_tree.reload(keep_location=win._location, keep_target=win._active_sidebar)
        _pump(app, timeout_sec=1.0)
        coll_item = next(
            win.folder_tree.topLevelItem(i)
            for i in range(win.folder_tree.topLevelItemCount())
            if win.folder_tree.topLevelItem(i).text(0) == "Cartoon"
        )
        assert coll_item.isExpanded() is False
        assert win.folder_tree.currentItem() is coll_item
        assert win.folder_tree._selection_is_ancestor_proxy is True

        # 5. Clicking proxy-highlighted Cartoon header again returns to Cartoon collection home
        coll_rect = win.folder_tree.visualItemRect(coll_item)
        assert not coll_rect.isNull()
        QTest.mouseClick(
            win.folder_tree.viewport(), Qt.MouseButton.LeftButton, pos=coll_rect.center()
        )
        _pump(
            app,
            timeout_sec=3.0,
            cond=lambda: win.path_edit.text() == "Cartoon"
            and win.table_model.folder_count == 1,
        )
        assert coll_item.isExpanded() is False
        assert coll.id in win.folder_tree.collapsed_collection_ids()
    finally:
        win.close()
        app.processEvents()
