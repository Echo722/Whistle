"""End-to-end offscreen PySide6 tests for Sound Lab dock/tear-off, Sustain->Pad, and Spot."""

from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, Qt, Signal
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from audiosearch.browser.main_window import BrowserWindow, create_app
from audiosearch.browser.reaper_spot import SPOT_PROTOCOL, ReaperSpotClient
from audiosearch.browser.sound_lab_panel import TAB_PAD, TAB_SUSTAIN
from audiosearch.integrations.reaper.channel import atomic_write, decode_message, encode_message
from audiosearch.library.scanner import LibraryScanner
from audiosearch.library.store import LibraryStore
from audiosearch.pad import format_fx_param_value
from audiosearch.pad.models import TrajectoryPoint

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
        self.position_seconds = start_seconds
        self.stateChanged.emit("playing")

    def toggle_pause_resume(self) -> None:
        return None

    def stop(self) -> None:
        self.state = "paused"
        self.stateChanged.emit("paused")

    def close(self) -> None:
        return None


def _pump_until(predicate, timeout_sec: float = 3.0) -> bool:
    app = QApplication.instance()
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if app is not None:
            app.processEvents()
        if predicate():
            return True
        time.sleep(0.015)
    if app is not None:
        app.processEvents()
    return bool(predicate())


def _write_textured_wav(path: Path, freq_hz: float, dur_sec: float = 1.2, sr: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(freq_hz))
    t = np.arange(int(dur_sec * sr)) / sr
    sig = (0.25 * np.sin(2.0 * math.pi * freq_hz * t) + 0.06 * rng.standard_normal(t.size)).astype(
        np.float32
    )
    sf.write(str(path), np.column_stack([sig, sig]), sr, subtype="PCM_24")


def test_sound_lab_lazy_dock_tearoff_pipe_and_multitrack_spot(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("AUDIOSEARCH_DATA_DIR", str(tmp_path / "data"))
    create_app()
    audio_dir = tmp_path / "sfx"
    _write_textured_wav(audio_dir / "fire_burn.wav", 240.0, dur_sec=1.3)
    _write_textured_wav(audio_dir / "blade_whoosh.wav", 420.0, dur_sec=0.9)

    db_path = tmp_path / "library.sqlite3"
    store = LibraryStore(db_path)
    root = store.add_root(audio_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root.id)

    # Start mock REAPER bridge supporting loop_src and spot_multitrack
    spot_dir = tmp_path / "reaper_spot"
    (spot_dir / "inbox").mkdir(parents=True, exist_ok=True)
    (spot_dir / "outbox").mkdir(parents=True, exist_ok=True)
    atomic_write(
        spot_dir / "heartbeat.txt",
        encode_message(
            {
                "protocol": SPOT_PROTOCOL,
                "caps": "loop_src,multitrack",
                "epoch": int(time.time()),
                "project": "Demo.rpp",
                "track_name": "Design",
                "cursor": 2.0,
            }
        ),
    )
    received_cmds: list[dict[str, str]] = []
    stop_bridge = threading.Event()

    def _bridge_loop() -> None:
        while not stop_bridge.is_set():
            for cf in sorted((spot_dir / "inbox").glob("*.cmd")):
                msg = decode_message(cf.read_bytes())
                if not msg:
                    continue
                cf.unlink(missing_ok=True)
                received_cmds.append(msg)
                rid = msg["request_id"]
                atomic_write(
                    spot_dir / "outbox" / f"{rid}.rcpt",
                    encode_message(
                        {
                            "protocol": SPOT_PROTOCOL,
                            "request_id": rid,
                            "ok": True,
                            "message": "ok",
                            "track_name": "[Mix] Demo",
                            "position": 2.0,
                            "length": 1.5,
                        }
                    ),
                )
            time.sleep(0.01)

    bridge_th = threading.Thread(target=_bridge_loop, daemon=True)
    bridge_th.start()

    win = BrowserWindow(
        db_path,
        audition=_StubAudition(),
        spot_client=ReaperSpotClient(spot_dir, heartbeat_ttl=120.0),
    )
    win.resize(1360, 840)
    win.show()
    try:
        assert _pump_until(lambda: win.table_model.rowCount() >= 2)

        # 1. Lazy 0-overhead check before opening Sound Lab
        assert win._sound_lab is None
        assert win.inspector.isVisible()
        assert win.h_splitter.count() == 3
        orig_insp_w = win.h_splitter.sizes()[2]

        # Select first file in table
        idx0 = win.table_model.index(0, 0)
        win.table_view.setCurrentIndex(idx0)
        win._on_audition_row(0)
        assert _pump_until(lambda: win._current_file is not None)

        # 2. Click single top-bar "✦ 声音设计台" button to open drawer, then switch to Sustain
        assert not hasattr(win, "sustain_lab_btn")
        assert not hasattr(win, "pad_lab_btn")
        assert not win.sound_lab_btn.isChecked()
        win.sound_lab_btn.click()
        QApplication.processEvents()
        assert win._sound_lab is not None
        assert win._lab_docked_open is True
        assert not win.inspector.isVisible()
        assert win.sound_lab_btn.isChecked()
        win._open_sound_lab_tab(TAB_SUSTAIN)
        assert win.sound_lab_btn.isChecked()
        win._sound_lab._custom_export_dir = str(tmp_path / "exports")

        sus_tab = win._sound_lab.sustain_tab
        assert _pump_until(lambda: sus_tab._latest_result is not None)
        # Steady recommendation automatically highlighted a range on the main bottom waveform!
        assert win.waveform.selection is not None

        # Spot seamless loop to REAPER -> verifies loop_src == "1"
        sus_tab.spot_to_reaper()
        assert len(received_cmds) == 1
        assert received_cmds[0]["command"] == "spot"
        assert received_cmds[0]["loop_src"] == "1"

        # 3. Pipe generated seamless texture directly into XY Pad Layer 1 in memory
        res = sus_tab._latest_result
        assert res is not None
        sus_tab.sendBufferToPadRequested.emit(
            0, res.audio, res.sample_rate, "fire_loop", win._current_file.id
        )
        assert win._sound_lab.current_tab == TAB_PAD
        assert win.sound_lab_btn.isChecked()
        pad_tab = win._sound_lab.pad_tab
        assert pad_tab._mixer.layers[0].clip is not None
        assert pad_tab._mixer.layers[0].clip.from_sustain is True

        # 4. Tear-off Pop-out -> wide 3-column mode while main window restores Inspector!
        win._toggle_sound_lab_popout()
        QApplication.processEvents()
        assert win._lab_floating_open is True
        assert win._lab_docked_open is False
        assert win._sound_lab_window is not None and win._sound_lab_window.isVisible()
        assert win.inspector.isVisible()
        assert pad_tab._is_wide is True

        # Re-dock seamlessly without losing Layer 1
        win._toggle_sound_lab_popout()
        QApplication.processEvents()
        assert win._lab_docked_open is True
        assert win._lab_floating_open is False
        assert pad_tab._mixer.layers[0].clip is not None

        # 5. Load second file into Layer 2 via Alt+2 handler, load trajectory, bounce & Spot
        win._on_audition_row(1)
        win._on_send_current_to_pad_slot(1)
        assert _pump_until(lambda: pad_tab._mixer.layers[1].clip is not None)

        pad_tab._mixer.looper.load_points(
            [
                TrajectoryPoint(0.0, 0.2, 0.3, 0.5, True),
                TrajectoryPoint(0.3, 0.8, 0.9, 0.7, True),
                TrajectoryPoint(0.5, 0.5, 0.5, 0.5, False),
            ]
        )
        pad_tab.export_stems_cb.setChecked(True)
        pad_tab.spot_or_bounce_to_reaper()
        assert _pump_until(lambda: len(received_cmds) >= 2)

        mt_cmd = received_cmds[-1]
        assert mt_cmd["command"] == "spot_multitrack"
        assert mt_cmd["stem_count"] == "2"
        assert mt_cmd["mute_stems"] == "1"
        assert Path(mt_cmd["master_path"]).exists()
        assert Path(mt_cmd["stem_path_1"]).exists()
        assert Path(mt_cmd["stem_path_2"]).exists()

        # 6. Click "✦ 声音设计台" again -> closes Sound Lab & restores Inspector width/visibility
        win.sound_lab_btn.click()
        QApplication.processEvents()
        assert not win.sound_lab_btn.isChecked()
        assert win.inspector.isVisible()
        assert win.inspector_btn.isChecked()
        assert abs(win.h_splitter.sizes()[2] - orig_insp_w) <= 60
    finally:
        stop_bridge.set()
        win.close()
        bridge_th.join(timeout=0.5)


def test_popout_workbench_waveforms_sliders_and_inline_manual_input(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify Mute glyph space, 3-col QSplitter widths, mini waveforms, and inline manual entry."""
    monkeypatch.setenv("AUDIOSEARCH_DATA_DIR", str(tmp_path / "data"))
    create_app()

    lib_dir = tmp_path / "sfx_ui"
    lib_dir.mkdir()
    sr = 24000
    t = np.arange(int(1.2 * sr)) / sr
    sf.write(
        str(lib_dir / "wind_steady.wav"),
        (0.45 * np.sin(2.0 * math.pi * 240.0 * t)).astype(np.float32),
        sr,
    )
    sf.write(
        str(lib_dir / "bubble_pop.wav"),
        (0.55 * np.sin(2.0 * math.pi * 620.0 * t)).astype(np.float32),
        sr,
    )

    db_path = tmp_path / "data" / "library.sqlite3"
    store = LibraryStore(db_path)
    root_rec = store.add_root(lib_dir)
    scanner = LibraryScanner(db_path)
    scanner.scan_root(root_rec.id)
    store.close()

    spot_calls: list[object] = []
    win = BrowserWindow(
        db_path,
        audition=_StubAudition(),
        spot_client=ReaperSpotClient(tmp_path / "spot_offline"),
    )
    win.resize(1360, 840)
    win.show()
    try:
        assert _pump_until(lambda: win.table_model.rowCount() >= 2)
        win._on_audition_row(0)
        assert _pump_until(lambda: win._current_file is not None)

        # Open XY Pad and tear off into 1240x760 wide pop-out workbench
        win._activate_or_toggle_sound_lab(TAB_PAD)
        assert win._sound_lab is not None
        pad_tab = win._sound_lab.pad_tab
        sus_tab = win._sound_lab.sustain_tab
        pad_tab.spotBundleRequested.connect(spot_calls.append)

        win._toggle_sound_lab_popout()
        QApplication.processEvents()
        assert win._sound_lab_window is not None and win._sound_lab_window.isVisible()
        assert pad_tab._is_wide is True
        assert pad_tab._wide_splitter.count() == 3
        # Narrow tabs & splitter must be strictly hidden in pop-out mode (no floating black box!)
        assert not pad_tab._narrow_tabs.isVisible()
        assert not pad_tab._narrow_splitter.isVisible()
        assert pad_tab.left_seg.isVisible()

        # 1. Empty slots are compact 1-line; loading Layer 1 reveals unclipped M/S/REV & waveform
        card0 = pad_tab.layer_cards[0]
        card1 = pad_tab.layer_cards[1]
        assert not card1.mute_btn.isVisible()
        assert not card1.wave_strip.isVisible()

        win._on_send_current_to_pad_slot(0)
        assert _pump_until(lambda: pad_tab._mixer.layers[0].clip is not None)
        QApplication.processEvents()

        assert card0.mute_btn.isVisible()
        assert card0.wave_strip.isVisible()
        assert card0.wave_strip._peaks_max is not None and card0.wave_strip._peaks_max.size >= 24

        # Zero-padding Mute button width must comfortably exceed "M" glyph advance (no clipping)
        m_glyph_w = card0.mute_btn.fontMetrics().horizontalAdvance("M")
        assert card0.mute_btn.width() >= m_glyph_w + 10
        rev_glyph_w = card0.rev_btn.fontMetrics().horizontalAdvance("REV")
        assert card0.rev_btn.width() >= rev_glyph_w + 6

        # Toggling REV mirrors mini waveform state
        card0.rev_btn.setChecked(True)
        QApplication.processEvents()
        assert card0.wave_strip._reversed is True
        card0.rev_btn.setChecked(False)

        # 2. Wide 3-column ergonomics: horizontal rotary knob rows & unclipped combos
        col_sizes = pad_tab._wide_splitter.sizes()
        assert col_sizes[0] >= 340
        assert col_sizes[2] >= 350
        assert card0.gain_bar.width() >= 95
        assert card0.pitch_bar.width() >= 95
        fx0 = pad_tab.fx_cards[0]
        assert fx0.wet_bar.width() >= 88
        cut_knob = fx0._param_bars["cutoff"]
        res_knob = fx0._param_bars["resonance"]
        assert cut_knob.width() >= 95 and res_knob.width() >= 95
        # FX knobs sit side-by-side on a single compact row instead of stacked bars
        assert abs(cut_knob.y() - res_knob.y()) <= 2
        assert fx0._mod_controls[0][2].width() >= 90

        # Vertical rotary drag (-dy) smoothly turns knob without opening text editor
        QApplication.sendEvent(
            card0.gain_bar,
            QMouseEvent(
                QEvent.Type.MouseButtonPress,
                QPointF(20, 20),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        QApplication.sendEvent(
            card0.gain_bar,
            QMouseEvent(
                QEvent.Type.MouseMove,
                QPointF(20, -10),
                Qt.MouseButton.NoButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        QApplication.sendEvent(
            card0.gain_bar,
            QMouseEvent(
                QEvent.Type.MouseButtonRelease,
                QPointF(20, -10),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        assert card0.gain_bar.value() > 3.0
        assert card0.gain_bar.is_editing() is False
        card0.gain_bar.reset()

        # Every ComboBox must comfortably fit its longest option text + chevron without truncation
        for cb in (card0.engine_combo, fx0._mod_controls[0][0], fx0._mod_controls[0][1]):
            max_opt_px = max(
                cb.fontMetrics().horizontalAdvance(cb.itemText(i)) for i in range(cb.count())
            )
            assert cb.width() >= max_opt_px + 24

        # Stationary hover wheel directly turns Pad knobs (matching Main Window!),
        # while comboboxes stay scroll-safe and active page scroll momentum yields cleanly.
        prev_gain = card0.gain_bar.value()
        prev_eng_idx = card0.engine_combo.currentIndex()
        plain_wheel = QWheelEvent(
            QPointF(10, 10),
            QPointF(10, 10),
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(card0.gain_bar, plain_wheel)
        QApplication.sendEvent(card0.engine_combo, plain_wheel)
        assert abs(card0.gain_bar.value() - (prev_gain + 0.5)) < 1e-4
        assert card0.engine_combo.currentIndex() == prev_eng_idx

        # Shift+wheel performs 0.1x fine step
        shift_wheel = QWheelEvent(
            QPointF(10, 10),
            QPointF(10, 10),
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.ShiftModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(card0.gain_bar, shift_wheel)
        assert abs(card0.gain_bar.value() - (prev_gain + 0.5 + 0.05)) < 0.11
        card0.gain_bar.reset()

        # Main window transport knobs ALSO support single-click inline edit AND double-click reset!
        QTest.mouseClick(
            win.volume_knob,
            Qt.MouseButton.LeftButton,
            pos=QPoint(win.volume_knob.width() // 2, win.volume_knob.height() // 2),
        )
        QApplication.processEvents()
        assert win.volume_knob.is_editing() is True
        win.volume_knob._editor.setText("-4.5")
        QTest.keyClick(win.volume_knob._editor, Qt.Key.Key_Return)
        QApplication.processEvents()
        assert win.volume_knob.is_editing() is False
        assert abs(win.volume_knob.value() - (-4.5)) < 1e-4
        QTest.mouseDClick(
            win.volume_knob,
            Qt.MouseButton.LeftButton,
            pos=QPoint(win.volume_knob.width() // 2, win.volume_knob.height() // 2),
        )
        QApplication.processEvents()
        assert win.volume_knob.value() == 0.0

        # Smart FX folding & bypassed dormancy: disabled FX dims sliders, ON activates color
        fx1 = pad_tab.fx_cards[1]
        assert fx0.body_widget.isVisible()
        assert fx0.wet_bar._muted_visual is False
        assert not fx1.body_widget.isVisible()
        assert fx1.wet_bar._muted_visual is True
        assert fx1._param_bars["rate"]._muted_visual is True
        fx1.enable_cb.setChecked(True)
        QApplication.processEvents()
        assert fx1.body_widget.isVisible()
        assert fx1.wet_bar._muted_visual is False
        assert fx1._param_bars["rate"]._muted_visual is False

        # 3. Click-to-type inline manual entry + physical units + Enter/Esc shortcut isolation
        QTest.mouseClick(
            card0.gain_bar,
            Qt.MouseButton.LeftButton,
            pos=QPoint(card0.gain_bar.width() // 2, card0.gain_bar.height() // 2),
        )
        QApplication.processEvents()
        assert card0.gain_bar.is_editing() is True

        card0.gain_bar._editor.setText("-6.5dB")
        QTest.keyClick(card0.gain_bar._editor, Qt.Key.Key_Return)
        QApplication.processEvents()
        assert card0.gain_bar.is_editing() is False
        assert abs(pad_tab._mixer.layers[0].gain_db - (-6.5)) < 1e-4
        # Pressing Enter inside inline editor must NOT misfire REAPER Spot
        assert len(spot_calls) == 0

        # Escape inside inline editor cancels edit without changing value or closing lab
        card0.gain_bar.start_inline_edit()
        QApplication.processEvents()
        card0.gain_bar._editor.setText("9.5")
        QTest.keyClick(card0.gain_bar._editor, Qt.Key.Key_Escape)
        QApplication.processEvents()
        assert card0.gain_bar.is_editing() is False
        assert abs(pad_tab._mixer.layers[0].gain_db - (-6.5)) < 1e-4
        assert win._lab_floating_open is True

        # Cutoff physical unit input ("1.2k" -> 1.2 kHz)
        cutoff_bar = fx0._param_bars["cutoff"]
        cutoff_bar.start_inline_edit()
        cutoff_bar._editor.setText("1.2k")
        QTest.keyClick(cutoff_bar._editor, Qt.Key.Key_Return)
        QApplication.processEvents()
        u_cut = pad_tab._mixer.fx_rack.slots[0].params["cutoff"]
        assert format_fx_param_value("filter", "cutoff", u_cut) == "1.2 kHz"

        # 4. Live playhead telemetry updates Layer 1 mini waveform during performance
        pad_tab._mixer.kinematics.update_pointer(0.65, 0.5, pressed=True, timestamp_sec=1.0)
        pad_tab._mixer.pull_audio(512)
        layer_vis, pool_pos, last_idx, trig_seq = pad_tab._mixer.visual_telemetry()
        pad_tab._on_pad_visual_state(layer_vis, pool_pos, last_idx, trig_seq)
        assert card0.wave_strip._playhead_norm is not None

        # 5. Single Random Pool renders per-item mini waveforms and supports single-item removal
        fids = [
            win.table_model.record_at(0).id,  # type: ignore[union-attr]
            win.table_model.record_at(1).id,  # type: ignore[union-attr]
        ]
        win._on_send_files_to_pad(fids, -2)
        assert _pump_until(lambda: len(pad_tab._pool_rows) == 2)
        assert pad_tab._pool_rows[0].wave_strip._peaks_max is not None
        pad_tab._pool_rows[0].rm_btn.click()
        QApplication.processEvents()
        assert len(pad_tab._pool_rows) == 1

        # 6. Sustain tab inline manual parameter & seed input
        win._sound_lab.set_active_tab(TAB_SUSTAIN)
        QApplication.processEvents()
        sus_tab.dur_knob.start_inline_edit()
        sus_tab.dur_knob._editor.setText("7.5s")
        QTest.keyClick(sus_tab.dur_knob._editor, Qt.Key.Key_Return)
        sus_tab.seed_edit.setText("654321")
        sus_tab._on_seed_edited()
        assert abs(sus_tab.current_params().target_seconds - 7.5) < 1e-4
        assert sus_tab.current_params().seed == 654321
    finally:
        win.close()


def test_sustain_loop_dual_mode_layout_and_interactive_source_trim(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify Sustain/Loop narrow vs wide dual-scope layout, matrix alignment & handle trim."""
    monkeypatch.setenv("AUDIOSEARCH_DATA_DIR", str(tmp_path / "data"))
    create_app()

    lib_dir = tmp_path / "sfx_loop"
    _write_textured_wav(lib_dir / "reactor_hum.wav", 180.0, dur_sec=1.8)

    db_path = tmp_path / "data" / "library.sqlite3"
    store = LibraryStore(db_path)
    root_rec = store.add_root(lib_dir)
    store.close()
    LibraryScanner(db_path).scan_root(root_rec.id)

    win = BrowserWindow(
        db_path,
        audition=_StubAudition(),
        spot_client=ReaperSpotClient(tmp_path / "spot_offline"),
    )
    win.resize(1360, 840)
    win.show()
    try:
        assert _pump_until(lambda: win.table_model.rowCount() >= 1)
        win._on_audition_row(0)
        assert _pump_until(lambda: win._current_file is not None)

        # 1. Docked Narrow Console (< 820px)
        win._activate_or_toggle_sound_lab(TAB_SUSTAIN)
        assert win._sound_lab is not None
        win._sound_lab._custom_export_dir = str(tmp_path / "exports")
        sus_tab = win._sound_lab.sustain_tab
        assert _pump_until(lambda: sus_tab._latest_result is not None)
        QApplication.processEvents()

        assert sus_tab._is_wide is False
        assert not sus_tab._wide_hbox_host.isVisible()
        assert sus_tab.source_wave.isVisible()
        assert sus_tab.source_wave._peaks_max is not None
        assert sus_tab.source_wave._rms_curve is not None
        assert sus_tab.mode_card.isVisible()
        assert 52 <= sus_tab.mode_card.height() <= 72
        assert "#5CB887" in sus_tab.mode_card.styleSheet()
        assert "消除周期感" in sus_tab.mode_desc_lbl.text()
        # Full-width row 2 range summary spans across src_card without clipping against buttons
        assert sus_tab.range_info_lbl.width() >= sus_tab.src_card.width() - 30
        # Trim knobs align side-by-side in a 2-column row
        assert abs(sus_tab.in_knob.y() - sus_tab.out_knob.y()) <= 2
        assert abs(sus_tab.in_knob.width() - sus_tab.out_knob.width()) <= 3
        # Default Granular Loop mode forms a clean 2x2 matrix flush-aligned with in_knob/out_knob
        in_x = sus_tab.in_knob.mapTo(sus_tab.param_card, QPoint(0, 0)).x()
        out_x = sus_tab.out_knob.mapTo(sus_tab.param_card, QPoint(0, 0)).x()
        assert in_x <= 14  # Flush with param_card left margin (no floating centered island!)
        assert abs(sus_tab.dur_knob.mapTo(sus_tab.param_card, QPoint(0, 0)).x() - in_x) <= 2
        assert abs(sus_tab.xf_knob.mapTo(sus_tab.param_card, QPoint(0, 0)).x() - out_x) <= 2
        assert abs(sus_tab.level_knob.mapTo(sus_tab.param_card, QPoint(0, 0)).x() - in_x) <= 2
        assert abs(sus_tab.grain_knob.mapTo(sus_tab.param_card, QPoint(0, 0)).x() - out_x) <= 2

        # Steady mode -> Warm Terracotta (#DF7F57); Slice mode -> Cyan-Teal (#56A8C8);
        # Granular Texture mode -> Mint Emerald (#5CB887).
        # Untouched default knobs (including auto-recommended In/Out) must NOT glow by default;
        # ONLY modified parameters light up in the active mode's color!
        assert all((not k._theme_tint) and k._accent_hex == "#5CB887" for k in sus_tab._all_knobs())
        assert all(not k._is_modified() for k in sus_tab._all_knobs())
        sus_tab.dur_knob.setValue(6.5)
        assert sus_tab.dur_knob._is_modified() is True
        assert sus_tab.xf_knob._is_modified() is False
        sus_tab.dur_knob.reset()
        assert sus_tab.dur_knob._is_modified() is False
        assert sus_tab.result_wave._wave_col.name().upper() == "#60B185"

        sus_tab.btn_mode_steady.click()
        QApplication.processEvents()
        assert "border: 1.5px solid #A46043" in sus_tab.mode_card.styleSheet()
        assert all(k._accent_hex == "#DF7F57" for k in sus_tab._all_knobs())
        assert sus_tab.result_wave._wave_col.name().upper() == "#CE8659"
        assert abs(sus_tab.dur_knob.width() - sus_tab.rel_knob.width()) <= 4

        sus_tab.btn_mode_slice.click()
        QApplication.processEvents()
        assert "border: 1.5px solid #4788A3" in sus_tab.mode_card.styleSheet()
        assert all(k._accent_hex == "#56A8C8" for k in sus_tab._all_knobs())
        assert sus_tab.result_wave._wave_col.name().upper() == "#55A4C4"

        sus_tab.btn_mode_texture.click()
        assert _pump_until(
            lambda: sus_tab._latest_result is not None and sus_tab._latest_result.is_loopable
        )
        assert all(k._accent_hex == "#5CB887" for k in sus_tab._all_knobs())

        # 2. Pop-out Wide Dual-Scope Studio (1240x760)
        win._toggle_sound_lab_popout()
        QApplication.processEvents()
        assert sus_tab._is_wide is True
        assert sus_tab._wide_hbox_host.isVisible()
        # Hero Mode Card sits at #1 top-left of the Left Control Rack right above param_card
        assert sus_tab.mode_card.parentWidget() is sus_tab._wide_left_rack
        assert sus_tab.mode_card.y() < sus_tab.param_card.y()
        assert sus_tab.mode_card.width() >= 310
        # Dual-stage right scopes get generous full studio width & seam continuity trace
        assert sus_tab.source_wave.width() >= 760
        assert sus_tab.result_wave.width() >= 760
        assert sus_tab.source_wave.height() >= 120
        assert sus_tab.result_wave.height() >= 170
        assert sus_tab.result_wave._seam_trace is not None
        assert sus_tab._ab_meter_row.isVisible()
        assert abs(sus_tab.play_src_btn.width() - sus_tab.play_res_btn.width()) <= 4

        # 3. Interactive SourceSteadyWaveform drag handle trims selection & syncs knobs + main wave
        sus_tab.in_knob.setValue(0.20)
        sus_tab.out_knob.setValue(1.20)
        QApplication.processEvents()
        s0, s1 = sus_tab.source_wave.selection()
        assert abs(s0 - 0.20) < 0.02 and abs(s1 - 1.20) < 0.02
        assert win.waveform.selection is not None
        assert abs(win.waveform.selection[0] - 0.20) < 0.02

        # Drag right handle inward on SourceSteadyWaveform
        rx = sus_tab.source_wave._sec_to_x(1.20)
        target_x = sus_tab.source_wave._sec_to_x(0.95)
        mid_y = sus_tab.source_wave.height() * 0.5
        QApplication.sendEvent(
            sus_tab.source_wave,
            QMouseEvent(
                QEvent.Type.MouseButtonPress,
                QPointF(rx, mid_y),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        QApplication.sendEvent(
            sus_tab.source_wave,
            QMouseEvent(
                QEvent.Type.MouseMove,
                QPointF(target_x, mid_y),
                Qt.MouseButton.NoButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        QApplication.sendEvent(
            sus_tab.source_wave,
            QMouseEvent(
                QEvent.Type.MouseButtonRelease,
                QPointF(target_x, mid_y),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        QApplication.processEvents()
        new_s0, new_s1 = sus_tab.source_wave.selection()
        assert abs(new_s0 - 0.20) < 0.03
        assert abs(new_s1 - 0.95) < 0.04
        assert abs(sus_tab.out_knob.value() - new_s1) < 0.03
        assert win.waveform.selection is not None
        assert abs(win.waveform.selection[1] - new_s1) < 0.04

        # 4. Segmented batch variant pill (3 variants) exports 3 distinct WAVs
        btn_3 = sus_tab.batch_group.button(3)
        assert btn_3 is not None
        btn_3.click()
        QApplication.processEvents()
        assert sus_tab.current_batch_count() == 3
        exported = sus_tab.ensure_exported_files()
        assert len(exported) == 3
        assert all(p.exists() for p in exported)
    finally:
        win.close()
