"""Offscreen PySide6 behavioral tests for table scroll-to-top vs preserve position."""

from __future__ import annotations

import os
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from audiosearch.ai.search_engine import AiSearchHit, AiSearchResponse
from audiosearch.ai.vector_store import IndexCoverage
from audiosearch.browser.folder_tree import TreeLocation
from audiosearch.browser.main_window import BrowserWindow, create_app
from audiosearch.library.scanner import LibraryScanner
from audiosearch.library.store import LibraryStore

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class _StubAudition(QObject):
    positionChanged = Signal(int, float)
    stateChanged = Signal(str)
    failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.output_rate_hz = 24000
        self.device_error = None
        self.state = "empty"
        self.position_seconds = 0.0
        self.current_file_id: int | None = None
        self.play_calls: list[int] = []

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
        self.play_calls.append(file_id)
        self.state = "playing"
        self.position_seconds = start_seconds
        self.stateChanged.emit("playing")

    def toggle_pause_resume(self) -> None:
        return None

    def stop(self) -> None:
        self.state = "paused"
        self.stateChanged.emit("paused")

    def close(self) -> None:
        return None


class _StubAiIndex:
    def __init__(self, total: int) -> None:
        self._total = total
        self.profile = "large"

    def coverage(self, total_files: int) -> IndexCoverage:
        return IndexCoverage(
            profile=self.profile,
            total_files=total_files,
            text_files=min(self._total, total_files),
            audio_files=min(self._total, total_files),
            audio_windows=min(self._total, total_files),
        )

    def close(self) -> None:
        return None


class _StubAiEngine:
    def __init__(self, records_provider) -> None:
        self._records_provider = records_provider
        self.calls: list[tuple[str, dict]] = []
        self.fail_next: str | None = None
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self._lock = threading.Lock()

    def _build_response(self, mode: str, query_text: str, limit: int, *, reverse: bool = False):
        recs = list(self._records_provider())
        if reverse:
            recs.reverse()
        has_more = len(recs) >= 60 and limit < 1000
        cap = min(60, len(recs)) if limit <= 200 else min(len(recs), limit)
        shown = recs[: max(1, cap)]
        hits = tuple(
            AiSearchHit(
                file_id=r.id,
                rank=idx + 1,
                score=1.0 - idx * 0.005,
                relevance_pct=max(1, 99 - idx),
                hit_reason="stub",
            )
            for idx, r in enumerate(shown)
        )
        return AiSearchResponse(
            mode=mode,
            query_text=query_text,
            hits=hits,
            records=tuple(shown),
            total_indexed_text=len(recs),
            total_indexed_audio=len(recs),
            elapsed_ms=2.0,
            total_candidates=len(recs),
            has_more=has_more,
            result_limit=limit,
        )

    def _wait_and_check_fail(self, kind: str, payload: dict) -> None:
        with self._lock:
            self.calls.append((kind, dict(payload)))
            gate = self.gate
            err = self.fail_next
            self.fail_next = None
        self.entered.set()
        if gate is not None:
            gate.wait(timeout=3.0)
        if err is not None:
            raise RuntimeError(err)

    def search_semantic(self, **payload) -> AiSearchResponse:
        self._wait_and_check_fail("semantic", payload)
        q = str(payload.get("query") or "")
        limit = int(payload.get("limit") or 500)
        return self._build_response("semantic", q, limit, reverse=("reverse" in q))

    def find_similar_file(self, **payload) -> AiSearchResponse:
        self._wait_and_check_fail("similar_file", payload)
        limit = int(payload.get("limit") or 500)
        exclude = bool(payload.get("exclude_same_folder_or_package"))
        return self._build_response("similar", "", limit, reverse=exclude)

    def find_similar_range(self, **payload) -> AiSearchResponse:
        self._wait_and_check_fail("similar_range", payload)
        limit = int(payload.get("limit") or 500)
        return self._build_response("similar", "", limit)

    def warmup(self, **_kwargs) -> None:
        return None

    def close(self) -> None:
        return None


def _write_tiny_wav(path: Path, frames: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(frames)


def _pump_until(predicate, timeout_sec: float = 4.0) -> bool:
    app = QApplication.instance()
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if app is not None:
            app.processEvents()
        if predicate():
            if app is not None:
                app.processEvents()
            return True
        time.sleep(0.01)
    return bool(predicate())


def _pump(ms: int = 40) -> None:
    app = QApplication.instance()
    deadline = time.monotonic() + ms / 1000.0
    while time.monotonic() < deadline:
        if app is not None:
            app.processEvents()
        time.sleep(0.005)


def _scroll_table_down(win: BrowserWindow, target_v: int = 35, target_h: int | None = None) -> int:
    app = QApplication.instance()
    if app is not None:
        app.processEvents()
    vbar = win.table_view.verticalScrollBar()
    assert vbar.maximum() > 10, f"expected scrollable table, got max={vbar.maximum()}"
    actual = min(target_v, vbar.maximum())
    vbar.setValue(actual)
    if target_h is not None:
        hbar = win.table_view.horizontalScrollBar()
        if hbar.maximum() > 0:
            hbar.setValue(min(target_h, hbar.maximum()))
    if app is not None:
        app.processEvents()
    assert vbar.value() == actual
    return actual


@pytest.fixture()
def browser_env(tmp_path: Path):
    create_app([])
    audio_root = tmp_path / "audio"
    pack_a = audio_root / "pack_a"
    pack_b = audio_root / "pack_b"
    pcm = b"\x00\x00" * 80
    for i in range(60):
        _write_tiny_wav(pack_a / f"kick_impact_{i:03d}.wav", pcm)
    for i in range(60):
        _write_tiny_wav(pack_b / f"snare_impact_{i:03d}.wav", pcm)

    db_path = tmp_path / "lib.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(audio_root, label="TestRoot")
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    read_store = LibraryStore(db_path)
    all_records = read_store.query_page(limit=200, offset=0)
    folders = read_store.list_folders(root.id, None)
    read_store.close()
    assert len(all_records) == 120

    audition = _StubAudition()
    ai_index = _StubAiIndex(len(all_records))
    ai_engine = _StubAiEngine(lambda: all_records)
    win = BrowserWindow(
        db_path,
        audition=audition,
        ai_engine=ai_engine,
        ai_index=ai_index,
    )
    win.resize(900, 420)
    win.show()
    assert _pump_until(lambda: win.table_model.rowCount() == 120)
    try:
        yield SimpleNamespace(
            win=win,
            root=root,
            folders={f.name: f for f in folders},
            records=all_records,
            audition=audition,
            ai_engine=ai_engine,
        )
    finally:
        win.close()
        _pump(50)


def test_ai_semantic_search_scrolls_to_top_but_load_more_and_refresh_preserve(browser_env) -> None:
    win = browser_env.win
    engine = browser_env.ai_engine
    audition = browser_env.audition

    win._set_search_mode(True)
    win._set_ai_limit_combo(200)
    win.search_input.setText("金属撞击")
    win.search_input.returnPressed.emit()
    assert _pump_until(lambda: win.table_model.is_ai_mode and len(engine.calls) == 1)
    assert win.table_view.verticalScrollBar().value() == 0

    # Scroll vertically and horizontally, then modify query and submit via Enter.
    _scroll_table_down(win, target_v=40, target_h=60)
    h_before = win.table_view.horizontalScrollBar().value()
    win.search_input.setText("火焰呼啸 reverse")
    win.search_input.returnPressed.emit()
    assert _pump_until(
        lambda: len(engine.calls) == 2
        and win.table_model.record_at(0).id == browser_env.records[-1].id
    )
    assert win.table_view.verticalScrollBar().value() == 0
    assert win.table_view.rowAt(0) == 0
    assert win.table_view.horizontalScrollBar().value() == h_before
    assert not win.table_view.currentIndex().isValid()
    assert not win.table_view.selected_rows()
    assert not audition.play_calls

    # Click the search button after scrolling down -> resets to top.
    _scroll_table_down(win, target_v=35)
    win.search_input.setText("清脆金币")
    win.ai_search_btn.click()
    assert _pump_until(
        lambda: len(engine.calls) == 3
        and win.table_model.record_at(0).id == browser_env.records[0].id
    )
    assert win.table_model.rowCount() == 60
    assert win.table_view.verticalScrollBar().value() == 0

    # "Load more" (60 -> 120 rows) must preserve scroll position.
    pos = _scroll_table_down(win, target_v=42)
    win._on_ai_load_more()
    assert _pump_until(
        lambda: len(engine.calls) == 4
        and win._current_ai_limit() == 500
        and win.table_model.rowCount() == 120
    )
    assert win.table_view.verticalScrollBar().value() == pos

    # Changing AI result limit combo must preserve scroll position.
    win._on_ai_limit_changed()
    assert _pump_until(lambda: len(engine.calls) == 5)
    assert win.table_view.verticalScrollBar().value() == pos

    # Background / in-place refresh must preserve scroll position.
    win._refresh_active_view()
    assert _pump_until(lambda: len(engine.calls) == 6)
    assert win.table_view.verticalScrollBar().value() == pos

    # Filter change, scope toggle & history apply must scroll to top.
    win._on_filter_changed()
    assert _pump_until(lambda: len(engine.calls) == 7)
    assert win.table_view.verticalScrollBar().value() == 0

    _scroll_table_down(win, target_v=30)
    win._on_scope_toggled(not win.scope_btn.isChecked())
    assert _pump_until(lambda: len(engine.calls) == 8)
    assert win.table_view.verticalScrollBar().value() == 0

    _scroll_table_down(win, target_v=30)
    win._apply_history_entry(SimpleNamespace(mode="ai", query="历史词 reverse"))
    assert _pump_until(lambda: len(engine.calls) == 9)
    assert win.table_view.verticalScrollBar().value() == 0

    # Sorting inside AI mode must scroll to top.
    _scroll_table_down(win, target_v=30)
    win._on_sort_changed("filename", True)
    _pump(20)
    assert win.table_view.verticalScrollBar().value() == 0


def test_ai_pending_scroll_survives_background_refresh_and_clears_on_failure(browser_env) -> None:
    win = browser_env.win
    engine = browser_env.ai_engine

    win._set_search_mode(True)
    win._set_ai_limit_combo(200)
    win.search_input.setText("初始搜索")
    win._dispatch_ai_search()
    assert _pump_until(lambda: len(engine.calls) == 1 and win.table_model.is_ai_mode)

    # Hold the new search in-flight while a background refresh supersedes it.
    _scroll_table_down(win, target_v=38)
    gate = threading.Event()
    engine.gate = gate
    engine.entered.clear()
    win.search_input.setText("新词 reverse")
    win._dispatch_ai_search()
    assert engine.entered.wait(timeout=2.0)
    win._refresh_active_view()  # scroll_to_top defaults to False
    engine.gate = None
    gate.set()
    assert _pump_until(
        lambda: len(engine.calls) == 3
        and win.table_model.record_at(0).id == browser_env.records[-1].id
    )
    assert win.table_view.verticalScrollBar().value() == 0

    # A failed new search must clear _pending_ai_scroll_top so next load-more stays put.
    pos = _scroll_table_down(win, target_v=33)
    engine.fail_next = "boom"
    win.search_input.setText("失败词")
    win._dispatch_ai_search()
    assert _pump_until(lambda: "失败" in win.ai_banner_label.text())
    assert win.table_view.verticalScrollBar().value() == pos

    win._on_ai_load_more()
    assert _pump_until(lambda: len(engine.calls) == 5)
    assert win.table_view.verticalScrollBar().value() == pos


def test_find_similar_scroll_reset_and_load_more_preserve(browser_env) -> None:
    win = browser_env.win
    engine = browser_env.ai_engine

    _scroll_table_down(win, target_v=45)
    win._on_find_similar_row(45)
    assert _pump_until(lambda: len(engine.calls) == 1 and win.table_model.is_ai_mode)
    assert win.table_view.verticalScrollBar().value() == 0

    pos = _scroll_table_down(win, target_v=36)
    win._set_ai_limit_combo(200)
    win._on_ai_load_more()
    assert _pump_until(lambda: len(engine.calls) == 2)
    assert win.table_view.verticalScrollBar().value() == pos

    win.exclude_same_pkg_btn.setChecked(not win.exclude_same_pkg_btn.isChecked())
    assert _pump_until(lambda: len(engine.calls) == 3)
    assert win.table_view.verticalScrollBar().value() == 0

    _scroll_table_down(win, target_v=32)
    win._exit_similar_mode()
    assert _pump_until(lambda: not win.table_model.is_ai_mode and win.table_model.rowCount() == 120)
    assert win.table_view.verticalScrollBar().value() == 0


def test_keyword_navigation_sort_reveal_and_refresh_scroll_behavior(browser_env) -> None:
    win = browser_env.win
    root = browser_env.root
    pack_a = browser_env.folders["pack_a"]
    pack_b = browser_env.folders["pack_b"]

    # Normal keyword search via debounce timer resets to top.
    _scroll_table_down(win, target_v=40)
    win.search_input.setText("impact")
    assert _pump_until(
        lambda: win.table_model.rowCount() == 120
        and win.table_view.verticalScrollBar().value() == 0
    )

    # Pressing Enter on already-settled keyword query scrolls back to top.
    _scroll_table_down(win, target_v=35)
    assert not win._search_timer.isActive()
    win.search_input.returnPressed.emit()
    _pump(20)
    assert win.table_view.verticalScrollBar().value() == 0

    # Changing keyword text scrolls back to top.
    _scroll_table_down(win, target_v=35)
    win.search_input.setText("kick")
    assert _pump_until(lambda: win.table_model.rowCount() == 60)
    assert win.table_view.verticalScrollBar().value() == 0

    # Background / in-place refresh preserves scroll position after model actually resets.
    resets = [0]
    win.table_model.modelReset.connect(lambda: resets.__setitem__(0, resets[0] + 1))
    pos = _scroll_table_down(win, target_v=25)
    before_resets = resets[0]
    win._refresh_active_view()
    assert _pump_until(lambda: resets[0] > before_resets)
    assert win.table_view.verticalScrollBar().value() == pos

    # Sorting resets to top.
    win._on_sort_changed("filename", False)
    assert _pump_until(lambda: win.table_model.record_at(0).filename.endswith("059.wav"))
    assert win.table_view.verticalScrollBar().value() == 0

    # Clear search, navigate between folders + back/forward -> resets to top.
    win.search_input.clear()
    assert _pump_until(lambda: win.table_model.rowCount() == 120)
    _scroll_table_down(win, target_v=40)
    loc_a = TreeLocation(root.id, pack_a.id, pack_a.rel_path, "pack_a")
    loc_b = TreeLocation(root.id, pack_b.id, pack_b.rel_path, "pack_b")
    win._set_location(loc_a, record_history=True)
    assert _pump_until(lambda: win.table_model.rowCount() == 60)
    assert win.table_view.verticalScrollBar().value() == 0

    _scroll_table_down(win, target_v=25)
    win._set_location(loc_b, record_history=True)
    assert _pump_until(
        lambda: win.table_model.rowCount() == 60
        and win.table_model.record_at(0).filename.startswith("snare_")
    )
    assert win.table_view.verticalScrollBar().value() == 0

    _scroll_table_down(win, target_v=25)
    win.go_back()
    assert _pump_until(
        lambda: win.table_model.rowCount() == 60
        and win.table_model.record_at(0).filename.startswith("kick_")
    )
    assert win.table_view.verticalScrollBar().value() == 0

    _scroll_table_down(win, target_v=25)
    win.go_forward()
    assert _pump_until(
        lambda: win.table_model.rowCount() == 60
        and win.table_model.record_at(0).filename.startswith("snare_")
    )
    assert win.table_view.verticalScrollBar().value() == 0

    # Navigating with reveal_file_id must center the target file, not force row 0.
    win._on_sort_changed("filename", True)
    assert _pump_until(lambda: win.table_model.record_at(0).filename == "snare_impact_000.wav")
    target = next(r for r in browser_env.records if r.filename == "kick_impact_045.wav")
    win._set_location(
        TreeLocation(root.id, pack_a.id, pack_a.rel_path, "pack_a"),
        record_history=True,
        reveal_file_id=target.id,
    )
    assert _pump_until(lambda: win.table_view.currentIndex().row() == 45)
    assert win.table_view.verticalScrollBar().value() > 0


def test_duplicate_table_enter_and_mode_switch_scroll_while_reload_preserves(browser_env) -> None:
    win = browser_env.win
    dup_rows = [
        SimpleNamespace(file=r, group_index=idx // 2, is_primary=(idx % 2 == 0))
        for idx, r in enumerate(browser_env.records[:80])
    ]
    win.store.list_duplicate_rows = lambda **_kw: dup_rows  # type: ignore[method-assign]
    win.store.duplicate_summary = lambda **_kw: (40, 80, 40, 1024 * 1024)  # type: ignore[method-assign]

    _scroll_table_down(win, target_v=40)
    win._enter_duplicate_mode()
    _pump(20)
    assert win.table_view.verticalScrollBar().value() == 0

    pos = _scroll_table_down(win, target_v=30)
    win._load_duplicate_table()
    _pump(20)
    assert win.table_view.verticalScrollBar().value() == pos

    win._set_duplicate_mode("exact")
    _pump(20)
    assert win.table_view.verticalScrollBar().value() == 0

    _scroll_table_down(win, target_v=28)
    win._exit_duplicate_mode()
    assert _pump_until(
        lambda: not win.table_model.is_duplicate_mode and win.table_model.rowCount() == 120
    )
    assert win.table_view.verticalScrollBar().value() == 0
