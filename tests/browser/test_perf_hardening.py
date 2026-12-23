"""Behavioral regression tests for Batch 1 + Batch 2 freeze/stutter hardening."""

from __future__ import annotations

import os
import shutil
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QObject, QPoint, Qt, Signal
from PySide6.QtGui import QImage, QKeyEvent, QPainter
from PySide6.QtTest import QTest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from audiosearch.ai.vector_store import LibraryVectorIndex
from audiosearch.audition.covers import CoverResolver, embedded_picture
from audiosearch.audition.stream import FractionalResampler, StreamingPlayer
from audiosearch.browser.main_window import BrowserWindow, create_app
from audiosearch.browser.waveform_widget import WaveformWidget
from audiosearch.library.peaks import PeakCancelledError, PeakData, compute_file_peaks
from audiosearch.library.scanner import LibraryScanner
from audiosearch.library.schema import SCHEMA_USER_VERSION, ensure_schema
from audiosearch.library.store import LibraryStore, QueryFilter


def _write_wav(path: Path, *, duration_sec: float = 0.25, freq: float = 440.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 48000
    n = max(1, int(round(sr * duration_sec)))
    t = np.arange(n, dtype=np.float64) / sr
    pcm = (np.sin(2.0 * np.pi * freq * t) * 12000.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _pump(app, timeout_sec: float = 1.0, cond=None) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        app.processEvents()
        if cond is not None and cond():
            return
        time.sleep(0.01)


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
        self.play_calls: list[int] = []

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
        self.play_calls.append(file_id)

    def toggle_pause_resume(self) -> None:
        self.state = "paused" if self.state == "playing" else "playing"

    def stop(self) -> None:
        self.state = "stopped"

    def close(self) -> None:
        self.state = "stopped"


def test_schema_v6_migration_indexes_and_fts_trigger(tmp_path: Path) -> None:
    lib_dir = tmp_path / "sfx"
    _write_wav(lib_dir / "z_folder" / "laser_beam.wav")
    _write_wav(lib_dir / "a_folder" / "coin_drop.wav")

    db_path = tmp_path / "lib.sqlite3"
    store = LibraryStore(db_path)
    try:
        conn = store._conn()
        # Simulate an older v5 schema state with legacy trigger & index
        conn.executescript(
            """
            DROP TRIGGER IF EXISTS files_au;
            CREATE TRIGGER files_au AFTER UPDATE ON files BEGIN
                INSERT INTO files_fts(files_fts, rowid, filename, rel_path, package, description, embedded_text)
                VALUES ('delete', old.id, old.filename, old.rel_path, old.package, old.description, old.embedded_text);
                INSERT INTO files_fts(rowid, filename, rel_path, package, description, embedded_text)
                VALUES (new.id, new.filename, new.rel_path, new.package, new.description, new.embedded_text);
            END;
            DROP INDEX IF EXISTS idx_files_relpath_nocase;
            CREATE INDEX IF NOT EXISTS idx_files_root_relpath ON files(root_id, rel_path);
            PRAGMA user_version = 5;
            """
        )
        ensure_schema(conn)
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == SCHEMA_USER_VERSION

        indexes = {
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'").fetchall()
        }
        assert "idx_files_relpath_nat" in indexes
        assert "idx_files_filename_nat" in indexes
        assert "idx_files_root_relpath" not in indexes

        root = store.add_root(lib_dir)
        store.close()
        LibraryScanner(db_path).scan_root(root.id)

        store = LibraryStore(db_path)
        conn = store._conn()
        eqp_rel = " | ".join(
            str(r["detail"])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN SELECT f.id FROM files f ORDER BY f.rel_path_nat LIMIT 10"
            ).fetchall()
        )
        assert "idx_files_relpath_nat" in eqp_rel
        assert "USE TEMP B-TREE" not in eqp_rel.upper()

        eqp_ext = " | ".join(
            str(r["detail"])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN SELECT COUNT(*) FROM files f WHERE f.ext COLLATE NOCASE = 'wav'"
            ).fetchall()
        )
        assert "idx_files_ext" in eqp_ext

        body_dur, params_dur = store._build_query_parts(
            query="",
            root_id=None,
            folder_id=None,
            folder_rel_path=None,
            include_subfolders=True,
            filters=QueryFilter(min_duration=0.1, max_duration=1.0),
        )
        assert "JOIN roots" not in body_dur
        assert "JOIN user_meta" not in body_dur
        assert "hidden_files" not in body_dur
        assert store.query_count(filters=QueryFilter(min_duration=0.1, max_duration=1.0)) == 2

        # Marking offline updates is_available without disturbing FTS, while description update syncs FTS
        rows = store.query_page(offset=0, limit=10, sort_column="rel_path")
        target = next(r for r in rows if r.filename == "laser_beam.wav")
        assert store.mark_file_available(target.id, False) is True
        assert store.query_count(query="laser") == 1

        store.record_recent_play(target.id)
        eqp_recent = " | ".join(
            str(r["detail"])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN SELECT COUNT(*) AS c FROM recent_plays rp "
                "CROSS JOIN files f ON f.id = rp.file_id"
            ).fetchall()
        )
        assert "SCAN rp" in eqp_recent or "recent_plays" in eqp_recent
        assert "SCAN f" not in eqp_recent

        store.update_file_metadata(target.id, {"description": "plasma cannon blast"}, source="user")
        assert store.query_count(query="plasma") == 1
        assert store.query_page(offset=0, limit=10, query="plasma")[0].id == target.id
    finally:
        store.close()


def test_online_check_worker_does_not_leak_sqlite_connections(tmp_path: Path) -> None:
    lib_dir = tmp_path / "sfx"
    _write_wav(lib_dir / "btn.wav")
    db_path = tmp_path / "lib.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(lib_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    app = create_app()
    win = BrowserWindow(db_path, audition=_FakeAudition())
    try:
        _pump(app, timeout_sec=0.8, cond=lambda: win.table_model.rowCount() == 1)
        for _ in range(20):
            win._schedule_online_check()
            _pump(app, timeout_sec=0.05)
        assert len(win.store._conns) <= 4
    finally:
        win.close()
        app.processEvents()
    shutil.rmtree(tmp_path)


def test_covers_flac_streaming_skips_audio_payload_and_threadsafe(tmp_path: Path) -> None:
    def _block(block_type: int, payload: bytes, *, is_last: bool) -> bytes:
        hdr = ((0x80 if is_last else 0) | block_type).to_bytes(1, "big") + len(payload).to_bytes(
            3, "big"
        )
        return hdr + payload

    def _pic_payload(png_bytes: bytes) -> bytes:
        mime = b"image/png"
        return (
            (3).to_bytes(4, "big")
            + len(mime).to_bytes(4, "big")
            + mime
            + (0).to_bytes(4, "big")
            + (0).to_bytes(16, "big")
            + len(png_bytes).to_bytes(4, "big")
            + png_bytes
        )

    png_fake = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24
    padding = b"\x00" * (2 * 1024 * 1024)

    with_pic = tmp_path / "with_pic.flac"
    with_pic.write_bytes(
        b"fLaC"
        + _block(0, b"\x00" * 34, is_last=False)
        + _block(6, _pic_payload(png_fake), is_last=True)
        + padding
    )
    pic = embedded_picture(with_pic)
    assert pic is not None
    assert pic[0] == png_fake and pic[1] == "image/png"

    no_pic = tmp_path / "no_pic.flac"
    no_pic.write_bytes(
        b"fLaC" + _block(0, b"\x00" * 34, is_last=True) + padding
    )
    orig_open = Path.open
    read_totals: list[int] = []

    class _CountingFile:
        def __init__(self, inner) -> None:
            self._inner = inner
            self.total = 0

        def read(self, size: int = -1) -> bytes:
            chunk = self._inner.read(size)
            self.total += len(chunk)
            return chunk

        def seek(self, offset: int, whence: int = 0) -> int:
            return self._inner.seek(offset, whence)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            read_totals.append(self.total)
            return self._inner.__exit__(*args)

    try:
        Path.open = lambda self, mode="r", *a, **kw: (  # type: ignore[method-assign]
            _CountingFile(orig_open(self, mode, *a, **kw))
            if self == no_pic and "b" in mode
            else orig_open(self, mode, *a, **kw)
        )
        assert embedded_picture(no_pic) is None
    finally:
        Path.open = orig_open  # type: ignore[method-assign]

    assert read_totals and max(read_totals) < 1024

    resolver = CoverResolver()
    errs: list[Exception] = []

    def _worker() -> None:
        try:
            for _ in range(10):
                res = resolver.resolve(with_pic)
                assert res is not None and res.data == png_fake
        except Exception as exc:
            errs.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=3.0)
    assert not errs


def test_peaks_cancellation_and_stream_loop_nonblocking(tmp_path: Path) -> None:
    wav_path = tmp_path / "tone.wav"
    _write_wav(wav_path, duration_sec=0.5, freq=440.0)

    ev = threading.Event()
    ev.set()
    with pytest.raises(PeakCancelledError):
        compute_file_peaks(wav_path, points=512, cancel_event=ev)

    class _FakeSink:
        def __init__(self) -> None:
            self.pull = None
            self.device_error = None

        def available(self) -> bool:
            return True

        def start(self, pull, channel_count: int = 2) -> None:
            self.pull = pull

        def stop(self) -> None:
            self.pull = None

        def close(self) -> None:
            self.pull = None

    class _SlowSeekHandle:
        def __init__(self, inner, seek_gate: threading.Event) -> None:
            self._inner = inner
            self._seek_gate = seek_gate
            self.frames = inner.frames
            self.samplerate = inner.samplerate
            self.channels = inner.channels

        def seek(self, frame: int) -> None:
            if frame == 0:
                self._seek_gate.wait(timeout=0.35)
            self._inner.seek(frame)

        def read(self, frames: int, dtype: str = "float32", always_2d: bool = True):
            return self._inner.read(frames=frames, dtype=dtype, always_2d=always_2d)

        def close(self) -> None:
            self._inner.close()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    import audiosearch.audition.stream as stream_mod

    seek_gate = threading.Event()
    orig_open = stream_mod.open_audio_file
    sink = _FakeSink()
    player = StreamingPlayer(sink, 48000)
    ready = threading.Event()
    try:
        player.set_loop(True)
        # First pass at 1:1 passthrough verifies audio matches input without distorting
        player.load_and_play(wav_path, 0.0, on_ready=lambda _g, _s: ready.set())
        assert ready.wait(timeout=2.0)
        b0 = sink.pull(2048)
        assert b0.shape == (2048, 1) and float(np.max(np.abs(b0))) > 0.1

        # Wrap seek_gate around loop seek and ensure position_seconds getter stays non-blocking
        stream_mod.open_audio_file = lambda p: _SlowSeekHandle(orig_open(p), seek_gate)  # type: ignore[assignment]
        ready.clear()
        player.load_and_play(wav_path, 0.45, on_ready=lambda _g, _s: ready.set())
        assert ready.wait(timeout=2.0)
        t0 = time.perf_counter()
        _ = player.position_seconds
        _ = player.state
        assert (time.perf_counter() - t0) < 0.05
    finally:
        stream_mod.open_audio_file = orig_open  # type: ignore[assignment]
        seek_gate.set()
        player.close()


def test_vector_index_coverage_not_blocked_by_worker_lock(tmp_path: Path) -> None:
    idx = LibraryVectorIndex(tmp_path / "vec", profile="small")
    try:
        v = np.zeros((1, 512), dtype=np.float32)
        v[0, 0] = 1.0
        idx.append_text_batch([(1, 100, "sha256:" + "a" * 64)], v)
        # Clear cached coverage so coverage() must actually query SQLite
        idx._coverage_cache = None

        entered = threading.Event()
        release = threading.Event()

        def _hold_lock() -> None:
            with idx._lock:
                entered.set()
                release.wait(timeout=2.0)

        th = threading.Thread(target=_hold_lock, daemon=True)
        th.start()
        assert entered.wait(timeout=1.0)
        try:
            t0 = time.perf_counter()
            cov = idx.coverage(total_files=10)
            elapsed = time.perf_counter() - t0
            assert elapsed < 0.5
            assert cov.text_files == 1
        finally:
            release.set()
            th.join(timeout=2.0)
    finally:
        idx.close()


def test_waveform_cache_favorite_slot_and_key_repeat_debounce(tmp_path: Path) -> None:
    lib_dir = tmp_path / "sfx"
    _write_wav(lib_dir / "a_ui.wav", duration_sec=0.2)
    _write_wav(lib_dir / "b_ui.wav", duration_sec=0.2)
    _write_wav(lib_dir / "c_ui.wav", duration_sec=0.2)
    db_path = tmp_path / "lib.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(lib_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    app = create_app()
    fake = _FakeAudition()
    win = BrowserWindow(db_path, audition=fake)
    try:
        _pump(app, timeout_sec=1.5, cond=lambda: win.table_model.rowCount() == 3)

        # Dual-pixmap WaveformWidget renders cleanly across playback head + spectral toggles
        wf = WaveformWidget()
        wf.resize(640, 140)
        rng = np.random.default_rng(7)
        peaks = PeakData(
            duration_seconds=1.0,
            sample_rate_hz=48000,
            channel_count=2,
            points=2048,
            peaks=rng.uniform(-0.8, 0.8, (2, 2048, 2)).astype(np.float32),
            start_seconds=0.0,
            end_seconds=1.0,
            spectral=rng.integers(0, 255, (2, 2048, 2), dtype=np.uint8),
        )
        wf.set_peaks(peaks)
        wf.set_spectral_peaks(True)
        img = QImage(640, 140, QImage.Format.Format_ARGB32_Premultiplied)
        wf.set_playback_head(None)
        p = QPainter(img)
        wf.render(p, QPoint(0, 0))
        p.end()
        assert wf._unplayed_pixmap is not None and wf._played_pixmap is None

        for head in (0.25, 0.75):
            wf.set_playback_head(head)
            p = QPainter(img)
            wf.render(p, QPoint(0, 0))
            p.end()
        assert wf._unplayed_pixmap is not None and wf._played_pixmap is not None

        # Favorite toggling via table slot AND inspector favorite button must not TypeError
        r0 = win.table_model.record_at(0)
        assert r0 is not None
        win._prepare_file_selection(r0)
        win._on_toggle_favorite(r0.id)
        assert win.store.get_file(r0.id).favorite is True
        assert win.inspector.fav_btn.isChecked() is True
        win.inspector.fav_btn.click()
        assert win.store.get_file(r0.id).favorite is False

        # Key press: non-autorepeat triggers immediately, autorepeat is debounced
        win.table_view.setCurrentIndex(win.table_model.index(0, 0))
        emitted_rows: list[int] = []
        win.table_view.auditionRowRequested.connect(emitted_rows.append)
        QTest.keyClick(win.table_view, Qt.Key.Key_Down)
        assert emitted_rows == [1]

        emitted_rows.clear()
        ev_rep = QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_Down,
            Qt.KeyboardModifier.NoModifier,
            "",
            True,
            1,
        )
        win.table_view.keyPressEvent(ev_rep)
        assert emitted_rows == []
        _pump(app, timeout_sec=0.25, cond=lambda: len(emitted_rows) == 1)
        assert emitted_rows == [2]
    finally:
        win.close()
        app.processEvents()


def test_root_file_offline_does_not_trigger_full_root_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib_dir = tmp_path / "sfx"
    root_wav = lib_dir / "root_top.wav"
    _write_wav(root_wav, duration_sec=0.2)
    _write_wav(lib_dir / "sub" / "nested.wav", duration_sec=0.2)
    db_path = tmp_path / "lib.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(lib_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    app = create_app()
    win = BrowserWindow(db_path, audition=_FakeAudition())
    try:
        _pump(app, timeout_sec=1.5, cond=lambda: win.table_model.rowCount() == 2)
        folder_calls: list[tuple[int, str]] = []
        roots_calls: list[int] = []
        orig_folder_online = win.store.refresh_folder_online
        orig_roots_online = win.store.refresh_roots_online

        def _spy_folder(rid: int, rel: str, **kw):
            folder_calls.append((rid, rel))
            return orig_folder_online(rid, rel, **kw)

        def _spy_roots(**kw):
            roots_calls.append(1)
            return orig_roots_online(**kw)

        monkeypatch.setattr(win.store, "refresh_folder_online", _spy_folder)
        monkeypatch.setattr(win.store, "refresh_roots_online", _spy_roots)

        # Delete file directly under root (rel_dir == ".") and select it
        root_wav.unlink()
        rec = next(
            win.table_model.record_at(i)
            for i in range(win.table_model.rowCount())
            if win.table_model.record_at(i).filename == "root_top.wav"
        )
        assert win._prepare_file_selection(rec) is False
        _pump(app, timeout_sec=1.0, cond=lambda: len(roots_calls) >= 1)
        assert roots_calls
        assert folder_calls == []
    finally:
        win.close()
        app.processEvents()


def test_return_pressed_records_history_without_resetting_settled_search(
    tmp_path: Path,
) -> None:
    lib_dir = tmp_path / "sfx"
    _write_wav(lib_dir / "laser_a.wav", duration_sec=0.2)
    _write_wav(lib_dir / "laser_b.wav", duration_sec=0.2)
    _write_wav(lib_dir / "coin_c.wav", duration_sec=0.2)
    db_path = tmp_path / "lib.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(lib_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    app = create_app()
    win = BrowserWindow(db_path, audition=_FakeAudition())
    try:
        _pump(app, timeout_sec=1.5, cond=lambda: win.table_model.rowCount() == 3)
        # Debounce settled -> search results shown -> select 2nd row, press Enter
        win.search_input.setText("laser")
        _pump(app, timeout_sec=1.5, cond=lambda: win.table_model.rowCount() == 2)
        assert not win._search_timer.isActive()
        win.table_view.selectRow(1)
        gen_before = win._query_gen
        win._on_search_return_pressed()
        _pump(
            app,
            timeout_sec=1.0,
            cond=lambda: any(h.query == "laser" for h in win.store.list_search_history()),
        )
        assert win._query_gen == gen_before
        assert win.table_view.currentIndex().row() == 1

        # Typing new text within debounce window -> pressing Enter triggers immediate query + history
        win.search_input.setText("coin")
        assert win._search_timer.isActive()
        win._on_search_return_pressed()
        _pump(
            app,
            timeout_sec=1.5,
            cond=lambda: (
                win.table_model.rowCount() == 1
                and any(h.query == "coin" for h in win.store.list_search_history())
            ),
        )
    finally:
        win.close()
        app.processEvents()


def test_fractional_resampler_seed_last_sample_seamless_transition() -> None:
    res = FractionalResampler(48000, 48000, 1, speed=1.0)
    assert res.is_idle is True
    # Constant DC passthrough block of 0.5 -> switching to 1.5x speed should stay near 0.5 (no jump to 0)
    dc = np.full((64, 1), 0.5, dtype=np.float32)
    res.seed_last_sample(dc)
    assert res.is_idle is True
    res.set_speed(1.5)
    out = res.process(dc, eof=True)
    assert out.shape[0] > 0
    assert float(np.min(out)) > 0.45 and float(np.max(out)) < 0.55
