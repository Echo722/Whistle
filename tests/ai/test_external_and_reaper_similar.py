"""Behavioral and UI tests for zero-import external similarity & REAPER smart Find Similar."""

from __future__ import annotations

import os
import time
import wave
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import (
    QDragEnterEvent,
    QDropEvent,
    QGuiApplication,
    QKeyEvent,
)
from PySide6.QtWidgets import QApplication, QMessageBox

from audiosearch.ai.search_engine import AiSearchEngine, AiSearchHit, AiSearchResponse
from audiosearch.ai.vector_store import AudioWindowMatch
from audiosearch.browser.file_drag import FILE_IDS_MIME
from audiosearch.browser.main_window import BrowserWindow, create_app
from audiosearch.browser.reaper_spot import SPOT_PROTOCOL, ReaperSpotClient
from audiosearch.integrations.reaper.channel import atomic_write, encode_message
from audiosearch.library.scanner import LibraryScanner
from audiosearch.library.store import LibraryStore
from tests.ai.test_browser_ai_ui import _FakeAudition, _wait_until

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _make_tone_wav(path: Path, seconds: float = 0.6, freq: float = 440.0, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = max(160, int(sr * seconds))
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class _FakeCoverage:
    overall_percent = 100.0
    text_files = 2
    audio_files = 2
    total_files = 2


class _FakeAudioEncoder:
    def __init__(self, vec: np.ndarray) -> None:
        self.vec = vec
        self.calls: list[int] = []

    def load(self) -> None:
        return None

    def encode_audio_items(self, items, batch_size: int = 16):
        self.calls.append(len(items))
        return np.tile(self.vec[None, :], (len(items), 1))


class _FakeVectorIndex:
    def __init__(self, matches: list[AudioWindowMatch], cached_vec: dict[int, np.ndarray]) -> None:
        self._matches = matches
        self._cached_vec = cached_vec
        self.search_calls: list[dict] = []

    def coverage(self, _total: int):
        return _FakeCoverage()

    def get_file_audio_vector(self, file_id: int):
        return self._cached_vec.get(file_id)

    def search_audio(
        self,
        query_vec,
        *,
        top_k: int,
        min_score: float,
        allowed_file_ids=None,
        exclude_file_ids=None,
        stats_out=None,
    ):
        self.search_calls.append(
            {
                "top_k": top_k,
                "min_score": min_score,
                "allowed_file_ids": allowed_file_ids,
                "exclude_file_ids": exclude_file_ids,
            }
        )
        out = []
        for m in self._matches:
            if m.score < min_score:
                continue
            if exclude_file_ids and m.file_id in exclude_file_ids:
                continue
            if allowed_file_ids is not None and m.file_id not in allowed_file_ids:
                continue
            out.append(m)
        return out[:top_k]

    def close(self) -> None:
        return None


class _ExternalSimilarFakeEngine:
    def __init__(self, rec_a, rec_b) -> None:
        self.rec_a = rec_a
        self.rec_b = rec_b
        self.calls: list[tuple[str, dict]] = []

    def search_semantic(self, **kwargs) -> AiSearchResponse:
        self.calls.append(("semantic", kwargs))
        return AiSearchResponse(
            mode="semantic",
            query_text=kwargs["query"],
            hits=(
                AiSearchHit(
                    file_id=self.rec_a.id,
                    rank=1,
                    score=0.88,
                    relevance_pct=88,
                    hit_reason="文本+声波",
                    text_score=0.8,
                    audio_score=0.7,
                ),
            ),
            records=(self.rec_a,),
            total_indexed_text=2,
            total_indexed_audio=2,
            elapsed_ms=4.0,
        )

    def refine_similar_semantic(
        self, query: str, *, base_resp: AiSearchResponse
    ) -> AiSearchResponse:
        self.calls.append(("refine", {"query": query}))
        hit_a = base_resp.hits[0]
        return AiSearchResponse(
            mode="similar_refined",
            query_text=query,
            hits=(
                AiSearchHit(
                    file_id=self.rec_a.id,
                    rank=1,
                    score=0.90,
                    relevance_pct=90,
                    hit_reason=f"同类 {hit_a.relevance_pct}% · 语义匹配",
                    text_score=0.82,
                    audio_score=hit_a.audio_score,
                ),
            ),
            records=(self.rec_a,),
            total_indexed_text=2,
            total_indexed_audio=2,
            elapsed_ms=3.0,
            seed_file_id=base_resp.seed_file_id,
            seed_label=base_resp.seed_label,
            seed_range=base_resp.seed_range,
            seed_path=base_resp.seed_path,
            note=f"参考：{base_resp.seed_label}",
        )

    def find_similar_file(self, **kwargs) -> AiSearchResponse:
        self.calls.append(("similar_file", kwargs))
        return AiSearchResponse(
            mode="similar",
            query_text=self.rec_a.filename,
            hits=(
                AiSearchHit(
                    file_id=self.rec_b.id,
                    rank=1,
                    score=0.85,
                    relevance_pct=85,
                    hit_reason="音色相似 85%",
                    audio_score=0.85,
                ),
            ),
            records=(self.rec_b,),
            total_indexed_text=2,
            total_indexed_audio=2,
            elapsed_ms=2.5,
            seed_file_id=kwargs["file_id"],
            seed_label=self.rec_a.filename,
            seed_path=str(self.rec_a.full_path),
        )

    def find_similar_range(self, **kwargs) -> AiSearchResponse:
        self.calls.append(("similar_range", kwargs))
        return self.find_similar_file(file_id=kwargs["file_id"])

    def find_similar_external(self, **kwargs) -> AiSearchResponse:
        self.calls.append(("similar_external", kwargs))
        p = Path(kwargs["seed_path"])
        sr = kwargs.get("seed_range")
        if sr is not None:
            s0_m, s0_s = divmod(int(sr[0]), 60)
            s1_m, s1_s = divmod(int(sr[1]), 60)
            default_lbl = f"{p.name} [{s0_m}:{s0_s:02d}-{s1_m}:{s1_s:02d}]"
        else:
            default_lbl = p.name
        lbl = str(kwargs.get("seed_label") or "").strip() or default_lbl
        return AiSearchResponse(
            mode="similar",
            query_text=lbl,
            hits=(
                AiSearchHit(
                    file_id=self.rec_a.id,
                    rank=1,
                    score=0.92,
                    relevance_pct=92,
                    hit_reason="音色相似 92%",
                    audio_score=0.92,
                ),
                AiSearchHit(
                    file_id=self.rec_b.id,
                    rank=2,
                    score=0.79,
                    relevance_pct=79,
                    hit_reason="音色相似 79%",
                    audio_score=0.79,
                ),
            ),
            records=(self.rec_a, self.rec_b),
            total_indexed_text=2,
            total_indexed_audio=2,
            elapsed_ms=6.5,
            seed_file_id=None,
            seed_label=lbl,
            seed_range=sr,
            seed_path=str(p),
            note=f"外部参考：{lbl}",
            total_candidates=2,
            has_more=False,
        )


def test_find_file_by_path_longest_root_boundary_and_case(tmp_path: Path):
    root1 = tmp_path / "sfx"
    root2 = tmp_path / "sfx_extra"
    root_nested = root1 / "Magic"
    _make_tone_wav(root1 / "UI" / "Click.wav")
    _make_tone_wav(root2 / "boom.wav")
    _make_tone_wav(root_nested / "Spark.wav")
    ext_wav = tmp_path / "outside" / "temp.wav"
    _make_tone_wav(ext_wav)

    db_path = tmp_path / "lookup.sqlite3"
    store = LibraryStore(db_path)
    try:
        r1 = store.add_root(root1)
        r_nested = store.add_root(root_nested)
        scanner = LibraryScanner(db_path)
        scanner.scan_root(r1.id)
        scanner.scan_root(r_nested.id)

        hit_ui = store.find_file_by_path(root1 / "UI" / "Click.wav")
        assert hit_ui is not None
        assert hit_ui.root_id == r1.id
        assert hit_ui.filename == "Click.wav"

        if os.name == "nt":
            hit_case = store.find_file_by_path(str(root1 / "ui" / "click.wav").upper())
            assert hit_case is not None
            assert hit_case.id == hit_ui.id

        # Longest matching root wins for nested root
        hit_nested = store.find_file_by_path(root_nested / "Spark.wav")
        assert hit_nested is not None
        assert hit_nested.root_id == r_nested.id

        # Prefix-collision sibling directory (sfx_extra vs sfx) must NOT match
        assert store.find_file_by_path(root2 / "boom.wav") is None
        assert store.find_file_by_path(ext_wav) is None
    finally:
        store.close()


def test_find_file_by_path_skips_realpath_for_offline_root(tmp_path: Path, monkeypatch):
    from audiosearch.library import store as store_mod

    online_root = tmp_path / "online_sfx"
    offline_root = tmp_path / "offline_nas"
    _make_tone_wav(online_root / "hit.wav")
    offline_root.mkdir(parents=True)
    ext_wav = tmp_path / "other" / "clip.wav"
    _make_tone_wav(ext_wav)

    db_path = tmp_path / "offline_lookup.sqlite3"
    store = LibraryStore(db_path)
    try:
        r_on = store.add_root(online_root)
        r_off = store.add_root(offline_root)
        LibraryScanner(db_path).scan_root(r_on.id)
        store._conn().execute(
            "UPDATE roots SET is_online = 0, status = 'offline' WHERE id = ?",
            (r_off.id,),
        )
        store._conn().commit()

        realpath_calls: list[str] = []
        orig_realpath = store_mod.safe_realpath

        def _spy_realpath(p):
            realpath_calls.append(str(p))
            return orig_realpath(p)

        monkeypatch.setattr(store_mod, "safe_realpath", _spy_realpath)

        # Lexical hit on online root requires zero realpath calls
        hit = store.find_file_by_path(online_root / "hit.wav")
        assert hit is not None
        assert realpath_calls == []

        # External miss falls back to Pass 2 but MUST never probe offline roots
        assert store.find_file_by_path(ext_wav) is None
        assert not any("offline_nas" in c for c in realpath_calls)
    finally:
        store.close()


def test_engine_external_no_per_candidate_resolve_and_multi_window_long_file(
    tmp_path: Path, monkeypatch
):
    sfx = tmp_path / "lib"
    _make_tone_wav(sfx / "c1.wav", 0.5, 440.0)
    _make_tone_wav(sfx / "c2.wav", 0.5, 550.0)
    long_ext = tmp_path / "outside" / "long_20s.wav"
    _make_tone_wav(long_ext, 20.0, 330.0)

    db_path = tmp_path / "engine_perf.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx)
        LibraryScanner(db_path).scan_root(root.id)
        rec1 = store.find_file_by_path(sfx / "c1.wav")
        rec2 = store.find_file_by_path(sfx / "c2.wav")
        assert rec1 is not None and rec2 is not None

        vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        a_enc = _FakeAudioEncoder(vec)
        idx = _FakeVectorIndex(
            matches=[
                AudioWindowMatch(file_id=rec1.id, score=0.91, start_sec=0.0, end_sec=0.5),
                AudioWindowMatch(file_id=rec2.id, score=0.82, start_sec=0.0, end_sec=0.5),
            ],
            cached_vec={rec1.id: vec, rec2.id: vec},
        )
        engine = AiSearchEngine(store, idx, audio_encoder=a_enc)

        # Spy on Path.resolve during find_similar_external with skip_library_lookup=True
        resolve_calls: list[str] = []
        orig_resolve = Path.resolve

        def _spy_resolve(self, strict=False):
            resolve_calls.append(str(self))
            return orig_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", _spy_resolve)

        # Also assert library lookup is bypassed when skip_library_lookup=True
        lookup_calls: list[str] = []
        orig_lookup = store.find_file_by_path

        def _spy_lookup(p):
            lookup_calls.append(str(p))
            return orig_lookup(p)

        monkeypatch.setattr(store, "find_file_by_path", _spy_lookup)

        resp = engine.find_similar_external(long_ext, skip_library_lookup=True)
        assert lookup_calls == []
        # 20s external file should be encoded as multiple >10s windows
        assert len(a_enc.calls) == 1
        assert a_enc.calls[0] >= 2
        assert [r.id for r in resp.records] == [rec1.id, rec2.id]
        # Candidate paths (c1.wav / c2.wav) must never be resolve()'d
        assert not any(c.endswith("c1.wav") or c.endswith("c2.wav") for c in resolve_calls)

        # Custom seed_label on in-library fast path is preserved in label & note
        resp_lib = engine.find_similar_file(
            rec1.id, seed_label="c1.wav [0:00.10-0:00.40] · REAPER 切片"
        )
        assert resp_lib.seed_label == "c1.wav [0:00.10-0:00.40] · REAPER 切片"
        assert "REAPER 切片" in resp_lib.note
    finally:
        store.close()


def test_engine_find_similar_external_and_in_library_fast_path(tmp_path: Path):
    sfx = tmp_path / "lib"
    _make_tone_wav(sfx / "pack_a" / "hit_a.wav", 0.5, 440.0)
    _make_tone_wav(sfx / "pack_b" / "hit_b.wav", 0.5, 550.0)
    ext_wav = tmp_path / "external_dir" / "chat_ref.wav"
    _make_tone_wav(ext_wav, 0.8, 460.0)
    sibling_in_lib = sfx / "pack_a" / "sibling_ref.wav"
    _make_tone_wav(sibling_in_lib, 0.5, 445.0)

    db_path = tmp_path / "engine_ext.sqlite3"
    store = LibraryStore(db_path)
    try:
        root = store.add_root(sfx)
        LibraryScanner(db_path).scan_root(root.id)
        rec_a = store.find_file_by_path(sfx / "pack_a" / "hit_a.wav")
        rec_b = store.find_file_by_path(sfx / "pack_b" / "hit_b.wav")
        assert rec_a is not None and rec_b is not None

        vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        a_enc = _FakeAudioEncoder(vec)
        idx = _FakeVectorIndex(
            matches=[
                AudioWindowMatch(file_id=rec_a.id, score=0.93, start_sec=0.0, end_sec=0.5),
                AudioWindowMatch(file_id=rec_b.id, score=0.81, start_sec=0.0, end_sec=0.5),
            ],
            cached_vec={rec_a.id: vec, rec_b.id: vec},
        )
        engine = AiSearchEngine(store, idx, audio_encoder=a_enc)

        # 1. Pure external file (whole & ranged) does not insert into library DB
        before_count = store.total_file_count()
        resp = engine.find_similar_external(ext_wav, limit=1)
        assert store.total_file_count() == before_count
        assert resp.mode == "similar"
        assert resp.seed_file_id is None
        assert resp.seed_path == str(ext_wav)
        assert resp.seed_label == "chat_ref.wav"
        assert resp.total_candidates == 2
        assert resp.has_more is True
        assert [r.id for r in resp.records] == [rec_a.id]
        assert len(a_enc.calls) == 1

        # 2. Range query encodes the requested window and labels it
        resp_rng = engine.find_similar_external(
            ext_wav, seed_range=(0.1, 0.5), seed_label="自定义片段"
        )
        assert resp_rng.seed_label == "自定义片段"
        assert resp_rng.seed_range == (0.1, 0.5)
        assert len(a_enc.calls) == 2

        # 3. Same-directory exclusion filters out pack_a sibling when pointing at pack_a file
        resp_excl = engine.find_similar_external(
            sibling_in_lib, exclude_same_folder_or_package=True
        )
        assert [r.id for r in resp_excl.records] == [rec_b.id]

        # 4. In-library file hits fast path reusing cached vector without decoding audio
        calls_before = len(a_enc.calls)
        resp_lib = engine.find_similar_external(rec_a.full_path)
        assert len(a_enc.calls) == calls_before
        assert resp_lib.seed_file_id == rec_a.id
        assert [r.id for r in resp_lib.records] == [rec_b.id]

        # 5. Missing and unreadable files return graceful Chinese notes
        resp_missing = engine.find_similar_external(tmp_path / "missing.wav")
        assert resp_missing.records == ()
        assert "不存在" in resp_missing.note

        corrupt = tmp_path / "external_dir" / "broken.wav"
        corrupt.write_bytes(b"NOT_A_WAV")
        resp_bad = engine.find_similar_external(corrupt)
        assert resp_bad.records == ()
        assert "外部参考" in resp_bad.note
    finally:
        store.close()


def test_browser_external_reference_ui_ab_waveform_drag_paste_and_reaper_focus(tmp_path: Path):
    create_app([])
    sfx = tmp_path / "lib"
    _make_tone_wav(sfx / "alpha_hit.wav", 0.5, 440.0)
    _make_tone_wav(sfx / "beta_boom.wav", 0.5, 220.0)
    ext_wav = tmp_path / "outside" / "ref_drop.wav"
    _make_tone_wav(ext_wav, 0.8, 520.0)
    ext_wav2 = tmp_path / "outside" / "reaper_item.wav"
    _make_tone_wav(ext_wav2, 0.9, 310.0)

    db_path = tmp_path / "ui_ext.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx)
    LibraryScanner(db_path).scan_root(root.id)
    rec_a = store.find_file_by_path(sfx / "alpha_hit.wav")
    rec_b = store.find_file_by_path(sfx / "beta_boom.wav")
    assert rec_a is not None and rec_b is not None
    store.close()

    aud = _FakeAudition()
    fake_engine = _ExternalSimilarFakeEngine(rec_a, rec_b)
    spot_dir = tmp_path / "spot_ipc"
    spot_client = ReaperSpotClient(spot_dir)
    win = BrowserWindow(
        db_path,
        audition=aud,
        ai_engine=fake_engine,
        ai_index=_FakeVectorIndex([], {}),
        spot_client=spot_client,
    )
    win.show()
    _wait_until(lambda: win.table_model.rowCount() == 2)

    brought_to_front = []
    orig_btf = win.bring_to_front
    win.bring_to_front = lambda: brought_to_front.append(True)

    try:
        # 1. External drag-and-drop into main window triggers zero-import find similar
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(ext_wav))])
        enter_ev = QDragEnterEvent(
            QPointF(200, 200).toPoint(),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win.dragEnterEvent(enter_ev)
        assert enter_ev.isAccepted() is True

        drop_ev = QDropEvent(
            QPointF(200, 200),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win.dropEvent(drop_ev)
        assert drop_ev.isAccepted() is True
        _wait_until(
            lambda: win.ai_banner.isVisible()
            and win.table_model.rowCount() == 2
            and "ref_drop.wav" in win.ai_banner_label.text()
        )

        # Negative virtual FileRecord keeps DB completely isolated and disables write buttons
        assert win._current_file is not None
        ext_id = win._current_file.id
        assert ext_id < 0
        assert win.store.total_file_count() == 2
        assert win.inspector.fav_btn.isEnabled() is False
        assert win.inspector.edit_meta_btn.isEnabled() is False
        assert win.inspector.note_edit.isEnabled() is False
        assert win.ai_audition_seed_btn.isVisible() is True
        assert aud.play_calls == []  # drop does not unexpectedly blast audio

        # Ensure negative file_id never enters SQLite cache/history tables
        conn = win.store._conn()
        neg_cache = conn.execute(
            "SELECT COUNT(*) FROM waveform_cache WHERE file_id < 0"
        ).fetchone()[0]
        neg_thumbs = conn.execute(
            "SELECT COUNT(*) FROM waveform_thumbs WHERE file_id < 0"
        ).fetchone()[0]
        neg_plays = conn.execute(
            "SELECT COUNT(*) FROM recent_plays WHERE file_id < 0"
        ).fetchone()[0]
        assert neg_cache == 0
        assert neg_thumbs == 0
        assert neg_plays == 0

        # Internal FILE_IDS_MIME drag must be ignored so self-drag never hijacks window
        internal_mime = QMimeData()
        internal_mime.setData(FILE_IDS_MIME, b"[1]")
        internal_mime.setUrls([QUrl.fromLocalFile(str(ext_wav))])
        int_enter = QDragEnterEvent(
            QPointF(200, 200).toPoint(),
            Qt.DropAction.CopyAction,
            internal_mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win.dragEnterEvent(int_enter)
        assert int_enter.isAccepted() is False

        # Audition candidate row, then click "▶ 试听参考" to A/B back to external ref
        win._on_audition_row(0)
        assert win._current_file.id == rec_a.id
        win.ai_audition_seed_btn.click()
        assert win._current_file.id == ext_id
        assert aud.play_calls[-1][1] == "ref_drop.wav"

        # Waveform range re-search works on external negative-id file
        win.waveform.findSimilarRangeRequested.emit((0.1, 0.45))
        _wait_until(
            lambda: len([c for c in fake_engine.calls if c[0] == "similar_external"]) >= 2
            and win._similar_base_resp is not None
        )
        last_ext_kwargs = [c[1] for c in fake_engine.calls if c[0] == "similar_external"][-1]
        assert last_ext_kwargs["seed_range"] == (0.1, 0.45)

        # Keyword sub-filter & AI semantic refinement both work on external similar pool
        win.search_input.setText("alpha")
        assert win.table_model.rowCount() == 1
        win.mode_ai_btn.click()
        win.search_input.setText("清脆打击")
        win._dispatch_ai_search()
        _wait_until(
            lambda: any(c[0] == "refine" for c in fake_engine.calls)
            and win.table_model.rowCount() == 1
        )
        assert win.table_model.rowCount() == 1

        # Exit returns to normal browse mode and hides seed audition button
        win.ai_exit_similar_btn.click()
        _wait_until(lambda: win._similar_request is None and win.table_model.rowCount() == 2)
        assert win.ai_audition_seed_btn.isVisible() is False

        # 2. Ctrl+V with audio URL triggers external find similar; plain text pastes normally
        cb = QGuiApplication.clipboard()
        url_mime = QMimeData()
        url_mime.setUrls([QUrl.fromLocalFile(str(ext_wav))])
        cb.setMimeData(url_mime)
        win.search_input.setFocus()
        paste_ev = QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_V,
            Qt.KeyboardModifier.ControlModifier,
        )
        assert win._handle_key_press(paste_ev, win.search_input) is True
        _wait_until(lambda: win._similar_request is not None and win._similar_base_resp is not None)
        win.ai_exit_similar_btn.click()
        _wait_until(lambda: win._similar_request is None)

        text_mime = QMimeData()
        text_mime.setText("magic keyword")
        cb.setMimeData(text_mime)
        win.search_input.setText("")
        assert win._handle_key_press(paste_ev, win.search_input) is False

        # 3. REAPER incoming request respects dual-screen no_focus setting
        req_dir = spot_client.to_whistle_dir
        req_dir.mkdir(parents=True, exist_ok=True)
        win.set_reaper_similar_no_focus(True)
        play_count_before = len(aud.play_calls)
        brought_to_front.clear()
        atomic_write(
            req_dir / "001.req",
            encode_message(
                {
                    "protocol": SPOT_PROTOCOL,
                    "command": "find_similar",
                    "request_id": "r1",
                    "epoch": time.time(),
                    "mode": "slice",
                    "path": str(ext_wav2),
                    "start_sec": 0.1,
                    "end_sec": 0.5,
                    "label": "reaper_item.wav [0:00.10-0:00.50] · REAPER 切片",
                }
            ),
        )
        win._poll_reaper_similar_requests()
        _wait_until(lambda: "reaper_item.wav" in win.ai_banner_label.text())
        assert brought_to_front == []
        assert len(aud.play_calls) == play_count_before
        assert win._selection == (0.1, 0.5)

        # Turning off no_focus calls bring_to_front()
        win.set_reaper_similar_no_focus(False)
        atomic_write(
            req_dir / "002.req",
            encode_message(
                {
                    "protocol": SPOT_PROTOCOL,
                    "command": "find_similar",
                    "request_id": "r2",
                    "epoch": time.time(),
                    "mode": "bounce",
                    "path": str(ext_wav),
                    "start_sec": "",
                    "end_sec": "",
                    "label": "2 个选中 Item · Post-FX",
                }
            ),
        )
        win._poll_reaper_similar_requests()
        _wait_until(lambda: "Post-FX" in win.ai_banner_label.text())
        assert len(brought_to_front) == 1
        assert len(aud.play_calls) == play_count_before

        # In-library REAPER slice preserves custom seed_label in banner
        custom_slice_lbl = "alpha_hit.wav [0:00.10-0:00.40] · REAPER 切片"
        win.handle_external_similar_request(
            {
                "path": str(rec_a.full_path),
                "start_sec": 0.1,
                "end_sec": 0.4,
                "label": custom_slice_lbl,
                "mode": "slice",
            }
        )
        _wait_until(lambda: custom_slice_lbl in win.ai_banner_label.text())
        last_lib_kwargs = [c[1] for c in fake_engine.calls if c[0] == "similar_range"][-1]
        assert last_lib_kwargs["seed_label"] == custom_slice_lbl
    finally:
        cb_cleanup = QGuiApplication.clipboard()
        if cb_cleanup is not None:
            cb_cleanup.clear()
        win.bring_to_front = orig_btf
        win.close()
        QApplication.processEvents()


def test_folder_drop_prompts_confirmation(tmp_path: Path, monkeypatch):
    create_app([])
    sfx = tmp_path / "lib"
    _make_tone_wav(sfx / "one.wav", 0.4, 440.0)
    dropped_dir = tmp_path / "new_pack"
    _make_tone_wav(dropped_dir / "two.wav", 0.4, 520.0)

    db_path = tmp_path / "folder_drop.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(sfx)
    LibraryScanner(db_path).scan_root(root.id)
    store.close()

    win = BrowserWindow(db_path, audition=_FakeAudition())
    win.show()
    _wait_until(lambda: win.table_model.rowCount() == 1)

    added_dirs: list[Path] = []
    prompt_calls: list[str] = []
    monkeypatch.setattr(win, "add_and_scan_root", lambda p: added_dirs.append(Path(p)))
    try:
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(dropped_dir))])
        drop_ev = QDropEvent(
            QPointF(200, 200),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )

        # Answering No must be deferred past dropEvent and must NOT call add_and_scan_root
        def _ask_no(*_a, **_kw):
            prompt_calls.append("no")
            return QMessageBox.StandardButton.No

        monkeypatch.setattr(QMessageBox, "question", _ask_no)
        win.dropEvent(drop_ev)
        assert drop_ev.isAccepted() is True
        assert prompt_calls == []
        _wait_until(lambda: len(prompt_calls) == 1)
        QApplication.processEvents()
        assert added_dirs == []

        # Answering Yes is deferred past dropEvent and calls add_and_scan_root once
        def _ask_yes(*_a, **_kw):
            prompt_calls.append("yes")
            return QMessageBox.StandardButton.Yes

        monkeypatch.setattr(QMessageBox, "question", _ask_yes)
        win.dropEvent(drop_ev)
        assert drop_ev.isAccepted() is True
        assert len(prompt_calls) == 1
        _wait_until(lambda: added_dirs == [dropped_dir])
        assert len(prompt_calls) == 2
        assert added_dirs == [dropped_dir]
    finally:
        win.close()
        QApplication.processEvents()
