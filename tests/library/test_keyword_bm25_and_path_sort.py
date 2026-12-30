"""Tests for keyword BM25/LIKE relevance sorting and REAPER-style path sort on 名称 column."""

from __future__ import annotations

import os
import struct
import time
import wave
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QApplication

from audiosearch.browser.file_table import MARK_COL, WAVEFORM_COL
from audiosearch.browser.main_window import BrowserWindow, create_app
from audiosearch.browser.settings import load_settings, settings_path_for_db
from audiosearch.library.scanner import LibraryScanner
from audiosearch.library.search_syntax import (
    extract_positive_like_patterns,
    has_positive_keyword_terms,
)
from audiosearch.library.store import KEYWORD_RELEVANCE_SORT, LibraryStore, QueryFilter


class _FakeAudition(QObject):
    positionChanged = Signal(float)
    stateChanged = Signal(str)
    failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.current_file_id: int | None = None
        self.state = "empty"
        self.can_resume_buffered = False
        self.output_rate_hz = 48000
        self.device_error: str | None = None
        self.position_seconds = 0.0

    def set_loop(self, _loop: bool) -> None:
        pass

    def set_volume_db(self, _db: float) -> None:
        pass

    def set_preserve_pitch(self, _enabled: bool) -> None:
        pass

    def set_pitch_rate(self, _pitch: float, _rate: float) -> None:
        pass

    def set_selection(self, _sel: tuple[float, float] | None) -> None:
        pass

    def play_file(
        self,
        file_id: int,
        _path: Path,
        start_seconds: float = 0.0,
        *,
        end_seconds: float | None = None,
    ) -> None:
        self.current_file_id = file_id
        self.position_seconds = start_seconds
        self.state = "playing"
        self.can_resume_buffered = True
        self.stateChanged.emit("playing")

    def toggle_pause_resume(self) -> None:
        pass

    def stop(self) -> None:
        self.state = "empty"
        self.stateChanged.emit("empty")

    def close(self) -> None:
        pass


class _FakeSpotClient:
    def status(self):
        return type(
            "S",
            (),
            {"connected": False, "track_name": "", "project_name": "", "cursor_sec": 0.0},
        )()


def _write_wav(path: Path, *, title: str = "", frames: int = 4410) -> None:
    """Write a short PCM WAV, optionally embedding a RIFF LIST INFO INAM/ICMT description."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not title:
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(44100)
            wf.writeframes(b"\x00\x00" * frames)
        return

    pcm = b"\x00\x00" * frames
    fmt_body = struct.pack("<HHIIHH", 1, 1, 44100, 44100 * 2, 2, 16)
    cmt = title.encode("utf-8") + b"\x00"
    if len(cmt) % 2:
        cmt += b"\x00"
    list_body = b"INFOICMT" + struct.pack("<I", len(cmt)) + cmt
    riff_body = (
        b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt_body))
        + fmt_body
        + b"data"
        + struct.pack("<I", len(pcm))
        + pcm
        + b"LIST"
        + struct.pack("<I", len(list_body))
        + list_body
    )
    path.write_bytes(b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body)


def _pump(app: QApplication, *, timeout_sec: float = 2.5, cond=None) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        app.processEvents()
        if cond is not None and cond():
            return
        time.sleep(0.01)


SPAM_DESC = (
    "ui, system, click, button, menu, confirm, approve, error, alert, fail, "
    "success, notification, ding, ping, beep, bell, chime, sparkle, pop, swoosh, "
    "reward, bonus, coin, game, level, collect, foley, paper, door, zipper, crack"
)


def test_search_syntax_positive_term_helpers() -> None:
    assert has_positive_keyword_terms("") is False
    assert has_positive_keyword_terms("   ") is False
    assert has_positive_keyword_terms("-loop") is False
    assert has_positive_keyword_terms("NOT fail") is False
    assert has_positive_keyword_terms(r"C:\Audio\UI\click.wav") is False
    assert has_positive_keyword_terms("game fail") is True
    assert has_positive_keyword_terms("ui -loop") is True
    assert has_positive_keyword_terms("爆炸") is True

    assert extract_positive_like_patterns("") == []
    assert extract_positive_like_patterns(r"C:\Audio\UI") == []
    assert extract_positive_like_patterns("game -fail") == ["%game%"]
    assert extract_positive_like_patterns("ui fail", non_fts_only=True) == ["%ui%"]
    assert extract_positive_like_patterns("ui fail ui fire*01", non_fts_only=True) == [
        "%ui%",
        "%fire%01%",
    ]
    assert extract_positive_like_patterns("a b c d e f g h i j", limit=3) == [
        "%a%",
        "%b%",
        "%c%",
    ]


def test_store_bm25_relevance_paging_mixed_like_and_online_plan(tmp_path: Path) -> None:
    root_a = tmp_path / "RootA"
    root_b = tmp_path / "RootB"

    # Spam-metadata pack whose filenames do NOT contain game/fail
    _write_wav(root_a / "Hybrid" / "A4 Printing Paper.wav", title=SPAM_DESC)
    _write_wav(root_a / "Hybrid" / "Accept Ding.wav", title=SPAM_DESC)
    _write_wav(root_a / "Hybrid" / "Door Zipper Crack.wav", title=SPAM_DESC)
    _write_wav(root_a / "Hybrid" / "Paper Turn 2.wav", title=SPAM_DESC)

    # Filename hits that must rank above spam metadata
    _write_wav(root_a / "SFX" / "game_fail.wav", frames=2205)
    _write_wav(root_a / "SFX" / "UI_Game_Fail_01.wav", frames=3300)
    _write_wav(root_a / "SFX" / "UI_Game_Fail_02.wav", frames=4400)
    _write_wav(root_a / "SFX" / "z_misc_game.wav", title="retro fail tone")

    # Short / wildcard / CJK terms
    _write_wav(root_a / "Short" / "ui_button.wav", title="click")
    _write_wav(root_a / "Short" / "other_tone.wav", title="soft ui texture")
    _write_wav(root_a / "Short" / "fire_hit_01.wav", title="impact")
    _write_wav(root_a / "Short" / "爆炸音效.wav", title="boom")
    _write_wav(root_a / "Short" / "氛围铺底.wav", title="包含爆炸元素")

    # Second root for partial online_only plan test
    _write_wav(root_b / "OfflinePack" / "game_fail_offline.wav")

    db_path = tmp_path / "lib.sqlite3"
    store = LibraryStore(db_path)
    ra = store.add_root(root_a, label="RootA")
    rb = store.add_root(root_b, label="RootB")
    store.close()
    scanner = LibraryScanner(db_path)
    scanner.scan_root(ra.id)
    scanner.scan_root(rb.id)

    store = LibraryStore(db_path)
    try:
        # 1. BM25 ranks filename hits ahead of spam-metadata files
        total = store.query_count(query="game fail")
        assert total == 9
        all_recs = store.query_page(
            offset=0,
            limit=50,
            query="game fail",
            sort_column=KEYWORD_RELEVANCE_SORT,
            sort_asc=True,
        )
        names = [r.filename for r in all_recs]
        assert len(names) == total
        top_names = set(names[:4])
        assert {"game_fail.wav", "UI_Game_Fail_01.wav", "UI_Game_Fail_02.wav", "game_fail_offline.wav"} == top_names
        assert names.index("A4 Printing Paper.wav") > names.index("UI_Game_Fail_02.wav")
        assert names.index("Accept Ding.wav") > names.index("game_fail.wav")

        # 2. Paging parity across forward offsets, tail reversed_scan, sorted ID array & position
        full_ids = [r.id for r in all_recs]
        for off in range(0, total + 2, 2):
            page = store.query_page(
                offset=off,
                limit=2,
                query="game fail",
                sort_column=KEYWORD_RELEVANCE_SORT,
                sort_asc=True,
                total_count=total,
            )
            assert [r.id for r in page] == full_ids[off : off + 2]

        arr = store.query_sorted_id_array(
            query="game fail",
            sort_column=KEYWORD_RELEVANCE_SORT,
            sort_asc=True,
        )
        assert arr is not None and arr.tolist() == full_ids
        for pos, fid in enumerate(full_ids):
            assert (
                store.query_file_position(
                    fid,
                    query="game fail",
                    sort_column=KEYWORD_RELEVANCE_SORT,
                    sort_asc=True,
                )
                == pos
            )

        # 3. Mixed FTS + short LIKE ("ui fail") prioritizes filename containing both
        ui_fail = store.query_page(
            offset=0,
            limit=20,
            query="ui fail",
            sort_column=KEYWORD_RELEVANCE_SORT,
            sort_asc=True,
        )
        ui_fail_names = [r.filename for r in ui_fail]
        assert ui_fail_names[:2] == ["UI_Game_Fail_01.wav", "UI_Game_Fail_02.wav"]

        # 4. Pure short LIKE ("ui", "爆炸"), wildcard ("fire*01"), OR with short term
        ui_only = store.query_page(
            offset=0,
            limit=20,
            query="ui",
            sort_column=KEYWORD_RELEVANCE_SORT,
            sort_asc=True,
        )
        ui_names = [r.filename for r in ui_only]
        assert "ui_button.wav" in ui_names
        assert "other_tone.wav" in ui_names
        assert ui_names.index("ui_button.wav") < ui_names.index("other_tone.wav")
        assert ui_names.index("UI_Game_Fail_01.wav") < ui_names.index("other_tone.wav")

        boom_only = store.query_page(
            offset=0,
            limit=20,
            query="爆炸",
            sort_column=KEYWORD_RELEVANCE_SORT,
            sort_asc=True,
        )
        assert [r.filename for r in boom_only] == ["爆炸音效.wav", "氛围铺底.wav"]

        wild = store.query_page(
            offset=0,
            limit=20,
            query="fire*01",
            sort_column=KEYWORD_RELEVANCE_SORT,
            sort_asc=True,
        )
        assert [r.filename for r in wild] == ["fire_hit_01.wav"]

        or_short = store.query_page(
            offset=0,
            limit=20,
            query="game OR ui",
            sort_column=KEYWORD_RELEVANCE_SORT,
            sort_asc=True,
        )
        assert len(or_short) >= 6

        # 5. Pure negation, empty query, and absolute path do not raise
        neg_only = store.query_page(
            offset=0,
            limit=50,
            query="-loop",
            sort_column=KEYWORD_RELEVANCE_SORT,
            sort_asc=True,
        )
        assert len(neg_only) == store.total_file_count()

        empty_res = store.query_page(
            offset=0,
            limit=50,
            query="",
            sort_column=KEYWORD_RELEVANCE_SORT,
            sort_asc=True,
        )
        assert len(empty_res) == store.total_file_count()

        abs_res = store.query_page(
            offset=0,
            limit=50,
            query=str(root_a / "SFX"),
            sort_column=KEYWORD_RELEVANCE_SORT,
            sort_asc=True,
        )
        assert {r.filename for r in abs_res} == {
            "game_fail.wav",
            "UI_Game_Fail_01.wav",
            "UI_Game_Fail_02.wav",
            "z_misc_game.wav",
        }

        # 6. Partially offline roots + online_only + FTS BM25 drives from files_fts (no SCAN f)
        with store._conn() as conn:
            conn.execute("UPDATE roots SET is_online = 0 WHERE id = ?", (rb.id,))
        id_body, id_params, has_fts, is_abs = store._build_id_query_with_meta(
            query="game fail",
            root_id=None,
            folder_id=None,
            folder_rel_path=None,
            include_subfolders=True,
            sort_column=KEYWORD_RELEVANCE_SORT,
            filters=QueryFilter(online_only=True),
        )
        assert has_fts is True and is_abs is False
        order_sql, order_params = store._build_order_by(
            KEYWORD_RELEVANCE_SORT,
            sort_asc=True,
            query="game fail",
            has_fts_join=has_fts,
            is_abs_path=is_abs,
        )
        plan_rows = store._conn().execute(
            f"EXPLAIN QUERY PLAN SELECT f.id {id_body} ORDER BY {order_sql} LIMIT 20",
            [*id_params, *order_params],
        ).fetchall()
        plan_details = [str(r[3]) for r in plan_rows]
        assert any("SCAN files_fts" in d for d in plan_details)
        assert not any(d.strip() == "SCAN f" for d in plan_details)

        online_hits = store.query_page(
            offset=0,
            limit=20,
            query="game fail",
            sort_column=KEYWORD_RELEVANCE_SORT,
            sort_asc=True,
            filters=QueryFilter(online_only=True),
        )
        assert "game_fail_offline.wav" not in [r.filename for r in online_hits]
        assert online_hits[0].filename in {"game_fail.wav", "UI_Game_Fail_01.wav", "UI_Game_Fail_02.wav"}
    finally:
        store.close()


def test_browser_window_bm25_default_override_reset_and_path_sort(tmp_path: Path) -> None:
    lib_dir = tmp_path / "SFX"
    # Multi-folder natural path layout
    _write_wav(lib_dir / "Pack 1" / "a_2.wav", frames=2205)
    _write_wav(lib_dir / "Pack 1" / "a_10.wav", frames=4410)
    _write_wav(lib_dir / "Pack 1" / "z.wav", frames=6615)
    _write_wav(lib_dir / "Pack 2" / "a.wav", frames=8820)
    _write_wav(lib_dir / "Pack 10" / "b.wav", frames=11025)

    # Spam-metadata vs filename hits for "game fail"
    _write_wav(lib_dir / "A_Spam" / "A4 Printing Paper.wav", title=SPAM_DESC, frames=1102)
    _write_wav(lib_dir / "Z_Real" / "game_fail.wav", frames=13230)

    db_path = tmp_path / "ui.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(lib_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    app = create_app()
    win = BrowserWindow(db_path, audition=_FakeAudition(), spot_client=_FakeSpotClient())
    win.show()
    try:
        header = win.table_view.horizontalHeader()
        _pump(app, cond=lambda: win.table_model.rowCount() == 7)

        # 1. Default 名称 (col 0) sorts by natural path across folders (ASC and DESC)
        expected_paths_asc = [
            "A_Spam/A4 Printing Paper.wav",
            "Pack 1/a_2.wav",
            "Pack 1/a_10.wav",
            "Pack 1/z.wav",
            "Pack 2/a.wav",
            "Pack 10/b.wav",
            "Z_Real/game_fail.wav",
        ]
        assert [win.table_model.record_at(i).rel_path for i in range(7)] == expected_paths_asc
        assert win.table_model.sort_column == "filename"
        assert header.sortIndicatorSection() == 0

        win.table_model.sort(0, Qt.SortOrder.DescendingOrder)
        _pump(
            app,
            cond=lambda: (
                win.table_model.record_at(0) is not None
                and win.table_model.record_at(0).rel_path == "Z_Real/game_fail.wav"
            ),
        )
        assert [win.table_model.record_at(i).rel_path for i in range(7)] == list(
            reversed(expected_paths_asc)
        )
        assert win.table_model.sort_column == "filename"
        assert header.sortIndicatorSection() == 0

        # 2. Keyword search defaults to BM25 relevance, indicator == -1, filename hit first
        win.search_input.setText("game fail")
        _pump(
            app,
            cond=lambda: (
                win.table_model.sort_column == KEYWORD_RELEVANCE_SORT
                and win.table_model.rowCount() == 2
            ),
        )
        assert win.table_model.record_at(0).filename == "game_fail.wav"
        assert win.table_model.record_at(1).filename == "A4 Printing Paper.wav"
        assert header.sortIndicatorSection() == -1
        assert "按相关度" in win.status_view.text()

        # 3. Clicking non-sortable columns keeps BM25 and indicator == -1
        for col in (WAVEFORM_COL, MARK_COL):
            win.table_model.sort(col, Qt.SortOrder.DescendingOrder)
            header.sectionClicked.emit(col)
            app.processEvents()
            assert win.table_model.sort_column == KEYWORD_RELEVANCE_SORT
            assert header.sortIndicatorSection() == -1

        # 4. Clicking sortable column header (名称 col 0) overrides BM25 with natural path sort
        win.table_model.sort(0, Qt.SortOrder.AscendingOrder)
        _pump(
            app,
            cond=lambda: (
                win.table_model.sort_column == "filename"
                and win.table_model.record_at(0) is not None
                and win.table_model.record_at(0).filename == "A4 Printing Paper.wav"
            ),
        )
        assert header.sortIndicatorSection() == 0
        assert "按相关度" not in win.status_view.text()

        # 5. Editing keyword query resets back to BM25
        win.search_input.setText("game  fail")
        _pump(
            app,
            cond=lambda: (
                win.table_model.sort_column == KEYWORD_RELEVANCE_SORT
                and win.table_model.record_at(0) is not None
                and win.table_model.record_at(0).filename == "game_fail.wav"
            ),
        )
        assert header.sortIndicatorSection() == -1

        # 6. Override with duration_sec, then apply keyword history -> resets to BM25
        dur_col = [i for i in range(win.table_model.columnCount()) if win.table_model.headerData(i, Qt.Orientation.Horizontal) == "时长"][0]
        win.table_model.sort(dur_col, Qt.SortOrder.AscendingOrder)
        _pump(
            app,
            cond=lambda: (
                win.table_model.sort_column == "duration_sec"
                and win.table_model.record_at(0).filename == "A4 Printing Paper.wav"
            ),
        )
        win._apply_history_entry(SimpleNamespace(mode="keyword", query="game fail"))
        _pump(
            app,
            cond=lambda: (
                win.table_model.sort_column == KEYWORD_RELEVANCE_SORT
                and win.table_model.record_at(0).filename == "game_fail.wav"
            ),
        )

        # 7. Override, switch AI -> Keyword -> resets to BM25
        win.table_model.sort(0, Qt.SortOrder.AscendingOrder)
        _pump(app, cond=lambda: win.table_model.sort_column == "filename")
        win._set_search_mode(True, dispatch=False)
        win._set_search_mode(False, dispatch=True)
        _pump(
            app,
            cond=lambda: (
                win.table_model.sort_column == KEYWORD_RELEVANCE_SORT
                and win.table_model.record_at(0).filename == "game_fail.wav"
            ),
        )
        assert header.sortIndicatorSection() == -1

        # 8. In AI mode, sorting by 名称 (col 0) sorts in-memory records by natural path
        recs = [
            win.store.query_page(
                offset=0, limit=50, sort_column="rel_path", sort_asc=True
            )
        ][0]
        hits = {
            r.id: SimpleNamespace(relevance_pct=80, score=0.8, rank=i + 1, hit_reason="命中")
            for i, r in enumerate(recs)
        }
        win.table_model.apply_ai_results(list(reversed(recs)), hits, sort_column="relevance", sort_asc=False)
        win.table_model.sort_ai_records("filename", True)
        assert [win.table_model.record_at(i).rel_path for i in range(7)] == expected_paths_asc
        win.table_model.sort_ai_records("filename", False)
        assert [win.table_model.record_at(i).rel_path for i in range(7)] == list(
            reversed(expected_paths_asc)
        )

        # 9. Clearing search restores browse sort and indicator
        win.search_input.clear()
        _pump(
            app,
            cond=lambda: (
                not win.table_model.is_ai_mode
                and win.table_model.rowCount() == 7
                and win.table_model.sort_column == "filename"
                and header.sortIndicatorSection() == 0
            ),
        )
        assert header.sortIndicatorSection() == 0
    finally:
        win.close()
        app.processEvents()

    # 10. Settings never persist "keyword_relevance"
    saved = load_settings(settings_path_for_db(db_path))
    assert saved.sort_column != KEYWORD_RELEVANCE_SORT
    assert saved.sort_column == "filename"
