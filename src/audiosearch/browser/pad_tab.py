"""XY Pad multi-layer gesture workbench with tactile groove+cap faders, waveforms & stem bounce."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6.QtCore import QMimeData, QObject, Qt, Signal, Slot
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QResizeEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from audiosearch.audition.sustain import (
    MODE_SEAMLESS_TEXTURE,
    SustainParams,
    recommend_steady_range,
    synthesize_sustain,
)
from audiosearch.browser.file_drag import FILE_IDS_MIME, start_files_drag
from audiosearch.browser.lab_widgets import (
    ACCENT_AUDIO,
    ACCENT_FX,
    ACCENT_MOD,
    ACCENT_PERFORM,
    MiniClipWaveform,
    MomentumSafeScrollArea,
    ParamBarSlider,
    ScrollSafeComboBox,
    make_mini_btn,
)
from audiosearch.browser.pad_canvas import XyPadCanvas
from audiosearch.browser.pad_controller import SoundLabAudioController
from audiosearch.browser.sustain_tab import _DraggableResultPill
from audiosearch.browser.theme import mono_font
from audiosearch.pad import (
    ENGINE_GRANULAR,
    ENGINE_LABELS,
    ENGINE_PURE_ONESHOT,
    ENGINE_SCRUB,
    ENGINE_VARISPEED_LOOP,
    ENGINE_VARISPEED_SINGLE,
    FX_PARAM_SPECS,
    FX_SLOT_TITLES,
    GLOBAL_ENGINES,
    LAYER_ENGINES,
    LAYER_MODE_POOL,
    LAYER_MODE_STACK,
    MAX_PAD_LAYERS,
    MOD_NONE,
    MOD_SOURCES,
    TRIGGER_GATE,
    TRIGGER_HOVER,
    TRIGGER_LATCH,
    ModRoute,
    PadExportBundle,
    PadSampleClip,
    bounce_trajectory_raw,
    format_fx_param_edit,
    format_fx_param_value,
    load_pad_clip_from_file,
    make_pad_clip_from_buffer,
    parse_fx_param_input,
    write_pad_export_bundle,
)

PREVIEW_TAG_PAD_TAKE = "pad_take_preview"
PREVIEW_TAG_PAD_CLIP = "pad_clip_preview"
WIDE_BREAKPOINT_PX = 820

# Concise 2~4 char Chinese labels so modulation dropdowns never truncate at any UI scale
_MOD_SOURCE_SHORT: dict[str, str] = {
    "none": "调制关",
    "x": "X 轴",
    "y": "Y 轴",
    "z": "Z 滚轮",
    "speed": "手势速度",
}

_MOD_TARGET_SHORT: dict[str, str] = {
    "cutoff": "截止频率",
    "resonance": "滤波共振",
    "rate": "颤音速率",
    "depth": "颤音深度",
    "stereo": "立体相位",
    "drive": "削波驱动",
    "hardness": "削波硬度",
    "output": "输出增益",
    "room": "房间大小",
    "damping": "高频阻尼",
    "delay": "延迟混合",
    "wet": "干湿比例",
}


class _PadWorkerSignals(QObject):
    clipsLoaded = Signal(
        int, object, bool
    )  # (start_slot_or_-2_pool, list[PadSampleClip], replace_pool)
    layerProcessed = Signal(int, object, str)  # (slot_idx, PadSampleClip, status_msg)
    bounced = Signal(object, bool)  # (PadExportBundle, auto_spot_after)
    failed = Signal(str)


def _extract_dropped_payload(
    mime: QMimeData,
) -> tuple[list[int], list[Path]]:
    fids: list[int] = []
    if mime.hasFormat(FILE_IDS_MIME):
        try:
            raw = bytes(mime.data(FILE_IDS_MIME)).decode("utf-8")
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                fids = [int(x) for x in parsed]
        except Exception:
            fids = []
    paths: list[Path] = []
    if mime.hasUrls():
        for u in mime.urls():
            if u.isLocalFile():
                p = Path(u.toLocalFile())
                if p.is_file():
                    paths.append(p)
    return fids, paths


def _fmt_db(val: float) -> str:
    return "0.0 dB" if abs(val) < 0.05 else f"{val:+.1f} dB"


def _fmt_pitch_st(val: float) -> str:
    if abs(val) < 0.05:
        return "0 st"
    if abs(val - round(val)) < 0.05:
        return f"{int(round(val)):+d} st"
    return f"{val:+.1f} st"


class _LayerSlotCard(QFrame):
    """Droppable layer card: single-line compact when empty, 3-row waveform+faders when loaded."""

    filesDropped = Signal(int, object, object)  # (slot_idx, list[int], list[Path])
    pickCurrentRequested = Signal(int)
    steadyProcessRequested = Signal(int, str)  # (slot_idx, "trim" | "seamless_4s")
    previewClipRequested = Signal(object)  # PadSampleClip
    changed = Signal()

    def __init__(self, slot_idx: int, mixer, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.slot_idx = int(slot_idx)
        self._mixer = mixer
        self._bound_clip_id: int | None = None
        self.setAcceptDrops(True)
        self._updating = False
        self.setObjectName("layerCard")
        self.setProperty("loaded", False)
        self.setStyleSheet(
            "QFrame#layerCard { background: #191816; border: 1px solid #2A2824;"
            " border-radius: 6px; }"
            "QFrame#layerCard:hover { border-color: #3E3B35; }"
            "QFrame#layerCard[loaded='true'] { background: #22201C;"
            " border: 1px solid #3A362F; border-left: 3px solid #D89B60; }"
        )

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 5, 8, 5)
        lay.setSpacing(5)

        # Row 1: Slot index badge + Title + Micro action buttons
        row1 = QHBoxLayout()
        row1.setContentsMargins(0, 0, 0, 0)
        row1.setSpacing(4)

        self.badge_lbl = QLabel(f"L{slot_idx + 1}")
        self.badge_lbl.setFont(mono_font(8))
        self.badge_lbl.setFixedWidth(22)
        self.badge_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.badge_lbl.setStyleSheet(
            "background: #252320; color: #78736A; border-radius: 4px; padding: 1px 0px;"
        )

        self.title_lbl = QLabel(f"拖入音效 / Alt+{slot_idx + 1} 装填")
        self.title_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.title_lbl.setStyleSheet("color: #706B62; font-weight: 500; background: transparent;")

        self.load_cur_btn = make_mini_btn(
            "+",
            width=24,
            height=22,
            tooltip=f"装入主列表当前选中音效及波形选区 (Alt+{slot_idx + 1})",
            parent=self,
        )
        self.steady_btn = make_mini_btn(
            "⚡稳态",
            width=48,
            height=22,
            tooltip="自动剥离头尾瞬态保留稳态核，或一键颗粒无缝延展为 4s 纯净纹理层",
            parent=self,
        )
        self.solo_btn = make_mini_btn(
            "S",
            width=24,
            height=22,
            checkable=True,
            role="solo",
            tooltip="独奏本层 (Solo)",
            parent=self,
        )
        self.mute_btn = make_mini_btn(
            "M",
            width=24,
            height=22,
            checkable=True,
            role="mute",
            tooltip="静音本层 (Mute)",
            parent=self,
        )
        self.rev_btn = make_mini_btn(
            "REV",
            width=36,
            height=22,
            checkable=True,
            tooltip="倒放该层采样（波形同步镜像翻转）",
            parent=self,
        )
        self.clear_btn = make_mini_btn(
            "×",
            width=22,
            height=22,
            role="ghost",
            tooltip="清空本层",
            parent=self,
        )

        row1.addWidget(self.badge_lbl)
        row1.addWidget(self.title_lbl, 1)
        row1.addWidget(self.load_cur_btn)
        row1.addWidget(self.steady_btn)
        row1.addWidget(self.solo_btn)
        row1.addWidget(self.mute_btn)
        row1.addWidget(self.rev_btn)
        row1.addWidget(self.clear_btn)
        lay.addLayout(row1)

        # Row 2: Embedded Mini Waveform + Real-time Playhead
        self.wave_strip = MiniClipWaveform(height=28, parent=self)
        self.wave_strip.setToolTip("点击单独试听本层采样切片")
        lay.addWidget(self.wave_strip)
        self.wave_strip.setVisible(False)

        # Row 3: ScrollSafe Engine Combo + Equal-width Tactile Gain & Pitch Faders
        self.detail_widget = QWidget(self)
        self.detail_widget.setStyleSheet("background: transparent;")
        row3 = QHBoxLayout(self.detail_widget)
        row3.setContentsMargins(0, 0, 0, 0)
        row3.setSpacing(5)

        self.engine_combo = ScrollSafeComboBox(self.detail_widget)
        for em in LAYER_ENGINES:
            short_lbl = ENGINE_LABELS[em].split(" (")[0]
            self.engine_combo.addItem(short_lbl, em)
        self.engine_combo.setToolTip(
            "本层独立发声引擎（例如单层设为原声单次铺打击头，其余层跑变速循环或搓盘）"
        )

        self.gain_bar = ParamBarSlider(
            "音量",
            minimum=-24.0,
            maximum=12.0,
            default=0.0,
            bipolar_origin=0.0,
            decimals=1,
            wheel_step=0.5,
            drag_range_px=150.0,
            accent_color=ACCENT_AUDIO,
            value_format=_fmt_db,
            edit_format=lambda v: f"{v:.1f}",
            parent=self.detail_widget,
        )
        self.pitch_bar = ParamBarSlider(
            "音高",
            minimum=-24.0,
            maximum=24.0,
            default=0.0,
            bipolar_origin=0.0,
            decimals=1,
            wheel_step=1.0,
            drag_range_px=150.0,
            accent_color=ACCENT_AUDIO,
            value_format=_fmt_pitch_st,
            edit_format=lambda v: f"{v:.1f}" if abs(v - round(v)) >= 0.05 else f"{int(round(v))}",
            parent=self.detail_widget,
        )

        row3.addWidget(self.engine_combo, 0)
        row3.addWidget(self.gain_bar, 1)
        row3.addWidget(self.pitch_bar, 1)
        lay.addWidget(self.detail_widget)
        self.detail_widget.setVisible(False)

        self._set_loaded_controls_visible(False)

        self.load_cur_btn.clicked.connect(lambda: self.pickCurrentRequested.emit(self.slot_idx))
        self.steady_btn.clicked.connect(self._open_steady_menu)
        self.clear_btn.clicked.connect(self._on_clear)
        self.wave_strip.clicked.connect(self._on_wave_clicked)
        self.solo_btn.toggled.connect(self._sync_to_mixer)
        self.mute_btn.toggled.connect(self._sync_to_mixer)
        self.rev_btn.toggled.connect(self._sync_to_mixer)
        self.engine_combo.currentIndexChanged.connect(self._sync_to_mixer)
        self.gain_bar.valueChanged.connect(lambda _v: self._sync_to_mixer())
        self.pitch_bar.valueChanged.connect(lambda _v: self._sync_to_mixer())

    def _set_loaded_controls_visible(self, loaded: bool) -> None:
        self.steady_btn.setVisible(loaded)
        self.solo_btn.setVisible(loaded)
        self.mute_btn.setVisible(loaded)
        self.rev_btn.setVisible(loaded)
        self.clear_btn.setVisible(loaded)
        self.wave_strip.setVisible(loaded)
        self.detail_widget.setVisible(loaded)

    def apply_ui_scale(self, scale_key: str) -> None:
        self.gain_bar.apply_ui_scale(scale_key)
        self.pitch_bar.apply_ui_scale(scale_key)
        self.engine_combo.updateGeometry()

    def _effective_muted(self) -> bool:
        slot = self._mixer.layers[self.slot_idx]
        any_solo = any(s.solo and s.clip is not None for s in self._mixer.layers)
        if any_solo:
            return not slot.solo
        return bool(slot.muted)

    def update_mute_visual_only(self) -> None:
        slot = self._mixer.layers[self.slot_idx]
        if slot.clip is not None:
            eff_mute = self._effective_muted()
            self.wave_strip.set_state_flags(
                reversed_flag=slot.reverse,
                muted=eff_mute,
            )
            self.gain_bar.set_muted_visual(eff_mute)
            self.pitch_bar.set_muted_visual(eff_mute)

    def refresh_from_mixer(self) -> None:
        self._updating = True
        try:
            slot = self._mixer.layers[self.slot_idx]
            clip = slot.clip
            has_clip = clip is not None
            self.setProperty("loaded", has_clip)
            st = self.style()
            if st is not None:
                st.unpolish(self)
                st.polish(self)

            self._set_loaded_controls_visible(has_clip)
            if clip is not None:
                self.badge_lbl.setStyleSheet(
                    "background: #3B2D1E; color: #F5C78E; border-radius: 4px;"
                    " font-weight: 700; padding: 1px 0px;"
                )
                range_txt = (
                    "无缝纹理"
                    if clip.from_sustain
                    else f"{clip.start_sec:.2f}s - {clip.end_sec:.2f}s"
                )
                self.title_lbl.setText(clip.name)
                self.title_lbl.setToolTip(f"L{self.slot_idx + 1}：{clip.name} ({range_txt})")
                self.title_lbl.setStyleSheet(
                    "color: #ECE9E2; font-weight: 600; background: transparent;"
                )
                eff_mute = self._effective_muted()
                clip_ident = id(clip.audio)
                if clip_ident != self._bound_clip_id:
                    self._bound_clip_id = clip_ident
                    self.wave_strip.set_clip_audio(
                        clip.audio,
                        clip.sample_rate,
                        from_sustain=clip.from_sustain,
                        reversed_flag=slot.reverse,
                        muted=eff_mute,
                    )
                else:
                    self.wave_strip.set_state_flags(
                        reversed_flag=slot.reverse,
                        muted=eff_mute,
                    )
                self.gain_bar.set_muted_visual(eff_mute)
                self.pitch_bar.set_muted_visual(eff_mute)
            else:
                self._bound_clip_id = None
                self.wave_strip.clear_clip()
                self.badge_lbl.setStyleSheet(
                    "background: #252320; color: #78736A; border-radius: 4px; padding: 1px 0px;"
                )
                self.title_lbl.setText(f"拖入音效 / Alt+{self.slot_idx + 1} 装填")
                self.title_lbl.setToolTip("")
                self.title_lbl.setStyleSheet(
                    "color: #706B62; font-weight: 500; background: transparent;"
                )

            self.solo_btn.setChecked(slot.solo)
            self.mute_btn.setChecked(slot.muted)
            self.rev_btn.setChecked(slot.reverse)
            e_idx = self.engine_combo.findData(slot.engine_mode)
            if e_idx >= 0:
                self.engine_combo.setCurrentIndex(e_idx)
            self.gain_bar.setValue(slot.gain_db)
            self.pitch_bar.setValue(slot.pitch_semitones)
        finally:
            self._updating = False

    def _sync_to_mixer(self) -> None:
        if self._updating:
            return
        with self._mixer.lock:
            slot = self._mixer.layers[self.slot_idx]
            slot.solo = self.solo_btn.isChecked()
            slot.muted = self.mute_btn.isChecked()
            slot.reverse = self.rev_btn.isChecked()
            slot.engine_mode = str(self.engine_combo.currentData() or "follow")
            slot.gain_db = float(self.gain_bar.value())
            slot.pitch_semitones = float(self.pitch_bar.value())
        self.update_mute_visual_only()
        self.changed.emit()

    def _on_clear(self) -> None:
        self._mixer.set_layer_clip(self.slot_idx, None)
        self.refresh_from_mixer()
        self.changed.emit()

    def _on_wave_clicked(self) -> None:
        clip = self._mixer.layers[self.slot_idx].clip
        if clip is not None:
            self.previewClipRequested.emit(clip)

    def _open_steady_menu(self) -> None:
        menu = QMenu(self)
        act_trim = menu.addAction("✂ 自动剥离起音/尾音（仅留稳态核）")
        act_loop = menu.addAction("∞ 颗粒无缝延展至 4.0s 并回填本层")
        chosen = menu.exec(self.steady_btn.mapToGlobal(self.steady_btn.rect().bottomLeft()))
        if chosen is act_trim:
            self.steadyProcessRequested.emit(self.slot_idx, "trim")
        elif chosen is act_loop:
            self.steadyProcessRequested.emit(self.slot_idx, "seamless_4s")

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        fids, paths = _extract_dropped_payload(event.mimeData())
        if fids or paths:
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        fids, paths = _extract_dropped_payload(event.mimeData())
        if fids or paths:
            self.filesDropped.emit(self.slot_idx, fids, paths)
            event.acceptProposedAction()
            return
        super().dropEvent(event)


class _PoolClipRow(QFrame):
    """Visual card for one sample inside the Single Random Pool (with mini waveform & preview)."""

    previewRequested = Signal(object)  # PadSampleClip
    removeRequested = Signal(int)

    def __init__(
        self,
        index: int,
        clip: PadSampleClip,
        *,
        reversed_flag: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.pool_index = int(index)
        self.clip = clip
        self.setObjectName("poolClipRow")
        self.setStyleSheet(
            "QFrame#poolClipRow { background: #22201C; border: 1px solid #35322C;"
            " border-left: 3px solid #D89B60; border-radius: 5px; }"
            "QFrame#poolClipRow:hover { border-color: #4D4840; border-left: 3px solid #E5AF78; }"
        )

        lay = QVBoxLayout(self)
        lay.setContentsMargins(7, 5, 7, 5)
        lay.setSpacing(4)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(5)

        self.idx_lbl = QLabel(f"#{index + 1:02d}")
        self.idx_lbl.setFont(mono_font(8))
        self.idx_lbl.setFixedWidth(28)
        self.idx_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.idx_lbl.setStyleSheet(
            "background: #2C2925; color: #9C968C; border-radius: 3px; padding: 1px 0px;"
        )

        self.name_lbl = QLabel(clip.name)
        self.name_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.name_lbl.setToolTip(f"{clip.name} ({clip.duration_sec:.2f}s)")
        self.name_lbl.setStyleSheet("color: #ECE9E2; font-weight: 600; background: transparent;")

        self.play_btn = make_mini_btn(
            "▶",
            width=22,
            height=20,
            tooltip="试听该条随机池采样",
            parent=self,
        )
        self.rm_btn = make_mini_btn(
            "×",
            width=20,
            height=20,
            role="ghost",
            tooltip="从随机池移除此条采样",
            parent=self,
        )

        top.addWidget(self.idx_lbl)
        top.addWidget(self.name_lbl, 1)
        top.addWidget(self.play_btn)
        top.addWidget(self.rm_btn)
        lay.addLayout(top)

        self.wave_strip = MiniClipWaveform(height=24, parent=self)
        self.wave_strip.set_clip_audio(
            clip.audio,
            clip.sample_rate,
            from_sustain=clip.from_sustain,
            reversed_flag=reversed_flag,
        )
        lay.addWidget(self.wave_strip)

        self.play_btn.clicked.connect(lambda: self.previewRequested.emit(self.clip))
        self.wave_strip.clicked.connect(lambda: self.previewRequested.emit(self.clip))
        self.rm_btn.clicked.connect(lambda: self.removeRequested.emit(self.pool_index))

    def set_reversed(self, rev: bool) -> None:
        self.wave_strip.set_state_flags(reversed_flag=rev, muted=False)

    def set_trigger_telemetry(self, norm_pos: float | None, *, flash: float = 0.0) -> None:
        self.wave_strip.set_live_telemetry(norm_pos, flash=flash)
        if flash > 0.25 or norm_pos is not None:
            self.idx_lbl.setStyleSheet(
                "background: #5C4022; color: #FFE3B8; border-radius: 3px;"
                " font-weight: 700; padding: 1px 0px;"
            )
        else:
            self.idx_lbl.setStyleSheet(
                "background: #2C2925; color: #9C968C; border-radius: 3px; padding: 1px 0px;"
            )


class _FxSlotCard(QFrame):
    """Collapsible FX module with studio cyan static faders, gold mod tray & dormant bypass look."""

    def __init__(self, slot_idx: int, mixer, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._idx = int(slot_idx)
        self._mixer = mixer
        self._updating = False
        slot = self._mixer.fx_rack.slots[self._idx]
        self._kind = slot.kind
        self._expanded = bool(slot.enabled)

        self.setObjectName("fxCard")
        self.setProperty("activeFx", bool(slot.enabled))
        self.setStyleSheet(
            "QFrame#fxCard { background: #1B1A18; border: 1px solid #2C2A26; border-radius: 6px; }"
            "QFrame#fxCard[activeFx='true'] { background: #202224;"
            " border: 1px solid #35474F; border-left: 3px solid #64ACC0; }"
        )

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(5)

        # Header Row: Collapse toggle + FX Enable Checkbox + Wide Wet/Dry Fader
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(5)

        self.fold_btn = make_mini_btn(
            "▾" if self._expanded else "▸",
            width=18,
            height=20,
            role="ghost",
            tooltip="展开 / 折叠参数与调制映射",
            parent=self,
        )
        self.enable_cb = QCheckBox(FX_SLOT_TITLES.get(self._kind, self._kind))
        self.enable_cb.setChecked(slot.enabled)

        self.wet_bar = ParamBarSlider(
            "干湿",
            minimum=0.0,
            maximum=100.0,
            default=round(slot.wet * 100.0),
            decimals=0,
            wheel_step=2.0,
            drag_range_px=130.0,
            accent_color=ACCENT_FX,
            value_format=lambda v: f"{int(round(v))}%",
            edit_format=lambda v: f"{int(round(v))}",
            parent=self,
        )
        self.wet_bar.setValue(slot.wet * 100.0)
        self.wet_bar.setMinimumWidth(88)
        self.wet_bar.setMaximumWidth(104)

        head.addWidget(self.fold_btn)
        head.addWidget(self.enable_cb, 1)
        head.addWidget(self.wet_bar)
        lay.addLayout(head)

        # Collapsible Body
        self.body_widget = QWidget(self)
        self.body_widget.setStyleSheet("background: transparent;")
        body_lay = QVBoxLayout(self.body_widget)
        body_lay.setContentsMargins(0, 2, 0, 0)
        body_lay.setSpacing(5)

        self.filter_mode_group: QButtonGroup | None = None
        if self._kind == "filter":
            f_row = QHBoxLayout()
            f_row.setContentsMargins(0, 0, 0, 0)
            f_row.setSpacing(4)
            f_lbl = QLabel("类型:")
            f_lbl.setStyleSheet("color: #8F8A80; font-size: 11px; background: transparent;")
            f_row.addWidget(f_lbl)
            self.filter_mode_group = QButtonGroup(self)
            self.filter_mode_group.setExclusive(True)
            cur_mode = int(round(float(slot.params.get("mode", 0.0))))
            for m_id, m_txt in ((0, "LPF 低通"), (1, "HPF 高通"), (2, "BPF 带通")):
                mb = QPushButton(m_txt)
                mb.setCheckable(True)
                mb.setProperty("variant", "chip")
                mb.setProperty("compact", True)
                mb.setChecked(m_id == cur_mode)
                self.filter_mode_group.addButton(mb, m_id)
                f_row.addWidget(mb, 1)
            self.filter_mode_group.idClicked.connect(lambda _i: self._sync())
            body_lay.addLayout(f_row)

        # Single compact horizontal row of 2~3 rotary knobs (eliminates stacked full-width bars!)
        knobs_row = QHBoxLayout()
        knobs_row.setContentsMargins(0, 0, 0, 0)
        knobs_row.setSpacing(5)
        self._param_bars: dict[str, ParamBarSlider] = {}
        for spec in FX_PARAM_SPECS.get(self._kind, ()):
            cur_u = float(slot.params.get(spec.key, spec.default_norm))
            kind_k = self._kind
            param_k = spec.key
            short_name = _MOD_TARGET_SHORT.get(param_k, spec.label)
            bipolar_orig = 0.5 if (kind_k == "clipper" and param_k == "output") else None
            bar = ParamBarSlider(
                short_name,
                minimum=0.0,
                maximum=1.0,
                default=spec.default_norm,
                bipolar_origin=bipolar_orig,
                decimals=4,
                wheel_step=0.02,
                drag_range_px=155.0,
                allow_kilo_suffix=(param_k == "cutoff"),
                accent_color=ACCENT_FX,
                value_format=lambda u, kk=kind_k, pk=param_k: format_fx_param_value(kk, pk, u),
                edit_format=lambda u, kk=kind_k, pk=param_k: format_fx_param_edit(kk, pk, u),
                parse_input=lambda txt, kk=kind_k, pk=param_k: parse_fx_param_input(kk, pk, txt),
                parent=self.body_widget,
            )
            bar.setValue(cur_u)
            bar.valueChanged.connect(lambda _v: self._sync())
            self._param_bars[spec.key] = bar
            knobs_row.addWidget(bar, 1)
        body_lay.addLayout(knobs_row)

        # Distinct Recessed Gesture Modulation Sub-Tray (separates static FX params from mod matrix)
        mod_tray = QFrame(self.body_widget)
        mod_tray.setObjectName("fxModTray")
        mod_tray.setStyleSheet(
            "QFrame#fxModTray { background: #161513; border: 1px solid #2A2823;"
            " border-radius: 5px; }"
        )
        mt_lay = QVBoxLayout(mod_tray)
        mt_lay.setContentsMargins(6, 5, 6, 5)
        mt_lay.setSpacing(4)

        self._mod_controls: list[tuple[ScrollSafeComboBox, ScrollSafeComboBox, ParamBarSlider]] = []
        for m_idx, route in enumerate((slot.mod1, slot.mod2), start=1):
            m_row = QHBoxLayout()
            m_row.setContentsMargins(0, 0, 0, 0)
            m_row.setSpacing(4)

            src_cb = ScrollSafeComboBox(mod_tray)
            src_cb.setToolTip(f"手势调制槽 {m_idx} 信号源")
            for ms in MOD_SOURCES:
                src_cb.addItem(_MOD_SOURCE_SHORT.get(ms, ms), ms)
            s_i = src_cb.findData(route.source)
            if s_i >= 0:
                src_cb.setCurrentIndex(s_i)

            tgt_cb = ScrollSafeComboBox(mod_tray)
            tgt_cb.setToolTip(f"手势调制槽 {m_idx} 受控目标参数")
            for spec in FX_PARAM_SPECS.get(self._kind, ()):
                tgt_cb.addItem(_MOD_TARGET_SHORT.get(spec.key, spec.label), spec.key)
            tgt_cb.addItem(_MOD_TARGET_SHORT["wet"], "wet")
            t_i = tgt_cb.findData(route.param_key)
            if t_i >= 0:
                tgt_cb.setCurrentIndex(t_i)

            d_bar = ParamBarSlider(
                "深度",
                minimum=-100.0,
                maximum=100.0,
                default=0.0,
                bipolar_origin=0.0,
                decimals=0,
                wheel_step=5.0,
                drag_range_px=140.0,
                accent_color=ACCENT_MOD,
                value_format=lambda v: f"{int(round(v)):+d}%",
                edit_format=lambda v: f"{int(round(v))}",
                parent=mod_tray,
            )
            d_bar.setValue(route.depth * 100.0)

            src_cb.currentIndexChanged.connect(self._sync)
            tgt_cb.currentIndexChanged.connect(self._sync)
            d_bar.valueChanged.connect(lambda _v: self._sync())
            self._mod_controls.append((src_cb, tgt_cb, d_bar))

            m_row.addWidget(src_cb, 0)
            m_row.addWidget(tgt_cb, 0)
            m_row.addWidget(d_bar, 1)
            mt_lay.addLayout(m_row)

        body_lay.addWidget(mod_tray)
        lay.addWidget(self.body_widget)
        self.body_widget.setVisible(self._expanded)
        self._refresh_bypass_visuals(slot.enabled)

        self.fold_btn.clicked.connect(self._toggle_expanded)
        self.enable_cb.toggled.connect(self._on_enable_toggled)
        self.wet_bar.valueChanged.connect(lambda _v: self._sync())

    def _refresh_bypass_visuals(self, fx_on: bool) -> None:
        self.enable_cb.setStyleSheet(
            f"font-weight: 600; color: {'#ECE9E2' if fx_on else '#8A857C'};"
            " background: transparent;"
        )
        self.wet_bar.set_muted_visual(not fx_on)
        for bar in self._param_bars.values():
            bar.set_muted_visual(not fx_on)
        for src_cb, tgt_cb, d_bar in self._mod_controls:
            src_off = str(src_cb.currentData() or MOD_NONE) == MOD_NONE
            tgt_cb.setEnabled(not src_off)
            d_bar.set_muted_visual((not fx_on) or src_off)

    def apply_ui_scale(self, scale_key: str) -> None:
        self.wet_bar.apply_ui_scale(scale_key)
        for bar in self._param_bars.values():
            bar.apply_ui_scale(scale_key)
        for src_cb, tgt_cb, d_bar in self._mod_controls:
            src_cb.updateGeometry()
            tgt_cb.updateGeometry()
            d_bar.apply_ui_scale(scale_key)

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        self.body_widget.setVisible(self._expanded)
        self.fold_btn.setText("▾" if self._expanded else "▸")

    @Slot()
    def _toggle_expanded(self) -> None:
        self.set_expanded(not self._expanded)

    @Slot(bool)
    def _on_enable_toggled(self, checked: bool) -> None:
        self.setProperty("activeFx", bool(checked))
        st = self.style()
        if st is not None:
            st.unpolish(self)
            st.polish(self)
        if checked and not self._expanded:
            self.set_expanded(True)
        elif not checked and self._expanded:
            self.set_expanded(False)
        self._sync()

    def _sync(self) -> None:
        if self._updating:
            return
        fx_on = self.enable_cb.isChecked()
        with self._mixer.lock:
            slot = self._mixer.fx_rack.slots[self._idx]
            slot.enabled = fx_on
            slot.wet = float(self.wet_bar.value()) / 100.0
            if self.filter_mode_group is not None:
                m_id = self.filter_mode_group.checkedId()
                if m_id >= 0:
                    slot.params["mode"] = float(m_id)
            for key, bar in self._param_bars.items():
                slot.params[key] = float(bar.value())
            routes: list[ModRoute] = []
            for src_cb, tgt_cb, d_bar in self._mod_controls:
                src = str(src_cb.currentData() or MOD_NONE)
                tgt = str(tgt_cb.currentData() or "")
                depth = float(d_bar.value()) / 100.0
                routes.append(ModRoute(src, tgt, depth))
            slot.mod1 = routes[0]
            slot.mod2 = routes[1]
        self._refresh_bypass_visuals(fx_on)


class PadTabWidget(QWidget):
    """Complete XY Pad Lab tab with 3-column QSplitter pop-out workbench and stem export."""

    spotBundleRequested = Signal(object)  # PadExportBundle
    filesExported = Signal(object)  # list[Path]
    statusMessage = Signal(str)

    def __init__(
        self,
        audio_ctrl: SoundLabAudioController,
        *,
        export_dir_provider: Callable[[], Path],
        resolve_file_ids_cb: Callable[
            [list[int]], list[tuple[int | None, Path, tuple[float, float] | None]]
        ],
        current_selection_cb: Callable[
            [], tuple[int | None, Path | None, tuple[float, float] | None]
        ],
        export_stems_default: bool = True,
        auto_trim_default: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._audio = audio_ctrl
        self._mixer = audio_ctrl.mixer
        self._export_dir_provider = export_dir_provider
        self._resolve_file_ids_cb = resolve_file_ids_cb
        self._current_selection_cb = current_selection_cb

        self._latest_bundle: PadExportBundle | None = None
        self._active_threads: list[threading.Thread] = []
        self._closing = False
        self._is_wide = False
        self._syncing_tabs = False
        self._saved_wide_sizes: list[int] = [380, 465, 395]

        self._pool_rows: list[_PoolClipRow] = []
        self._last_pool_trig_seq: int = 0
        self._pool_flash_map: dict[int, float] = {}

        self.setAcceptDrops(True)

        self._signals = _PadWorkerSignals(self)
        self._signals.clipsLoaded.connect(self._on_clips_loaded)
        self._signals.layerProcessed.connect(self._on_layer_processed)
        self._signals.bounced.connect(self._on_bounced)
        self._signals.failed.connect(self._on_worker_failed)

        self._build_ui(export_stems_default, auto_trim_default)
        self._wire_signals()
        self._refresh_engine_macro_visibility()
        self._refresh_counts_ui()

    def _build_ui(self, export_stems_default: bool, auto_trim_default: bool) -> None:
        self._root_layout = QVBoxLayout(self)
        self._root_layout.setContentsMargins(8, 6, 8, 6)
        self._root_layout.setSpacing(6)

        # ==================== 1. Center XY Pad + Engine Macro Pane ====================
        self.center_pad_pane = QWidget(self)
        cp_lay = QVBoxLayout(self.center_pad_pane)
        cp_lay.setContentsMargins(0, 0, 0, 0)
        cp_lay.setSpacing(5)

        row_engine = QHBoxLayout()
        row_engine.setSpacing(5)
        eng_lbl = QLabel("引擎:")
        eng_lbl.setProperty("role", "muted")
        self.global_engine_combo = ScrollSafeComboBox(self.center_pad_pane)
        self.global_engine_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        for em in GLOBAL_ENGINES:
            self.global_engine_combo.addItem(ENGINE_LABELS[em], em)

        # Kept hidden as programmatic state toggle so single-level tabs own the visual switch
        self.layer_mode_btn = QPushButton("八层混音", self.center_pad_pane)
        self.layer_mode_btn.setCheckable(True)
        self.layer_mode_btn.setVisible(False)

        self.mono_btn = QPushButton("Mono")
        self.mono_btn.setCheckable(True)
        self.mono_btn.setProperty("variant", "chip")
        self.mono_btn.setProperty("compact", True)
        self.mono_btn.setToolTip("母线合并为单声道输出（勾选后导出的总轨 WAV 为原生单声道）")

        row_engine.addWidget(eng_lbl)
        row_engine.addWidget(self.global_engine_combo, 1)
        row_engine.addWidget(self.mono_btn)
        cp_lay.addLayout(row_engine)

        # Trigger & Trajectory Looper bar
        row_traj = QHBoxLayout()
        row_traj.setSpacing(4)
        self.trig_group = QButtonGroup(self)
        self.trig_group.setExclusive(True)
        self.btn_trig_gate = QPushButton("按下")
        self.btn_trig_hover = QPushButton("悬停")
        self.btn_trig_latch = QPushButton("保持")
        for idx, (b, tip) in enumerate(
            (
                (self.btn_trig_gate, "按下鼠标左键发声，松手淡出停止"),
                (self.btn_trig_hover, "光标划过画板即实时发声"),
                (self.btn_trig_latch, "松手后维持最后坐标持续发声，方便腾出手调效果器"),
            )
        ):
            b.setCheckable(True)
            b.setProperty("variant", "chip")
            b.setProperty("compact", True)
            b.setToolTip(tip)
            self.trig_group.addButton(b, idx)
            row_traj.addWidget(b)
        self.btn_trig_gate.setChecked(True)

        row_traj.addStretch(1)

        self.rec_traj_btn = QPushButton("● 录轨迹")
        self.rec_traj_btn.setCheckable(True)
        self.rec_traj_btn.setProperty("variant", "chip")
        self.rec_traj_btn.setProperty("compact", True)
        self.rec_traj_btn.setToolTip("录制鼠标在画板上的手势轨迹（锁死手法后可随时换素材层或调效果）")

        self.play_traj_btn = QPushButton("▶ 轨迹循环")
        self.play_traj_btn.setCheckable(True)
        self.play_traj_btn.setProperty("variant", "chip")
        self.play_traj_btn.setProperty("compact", True)
        self.play_traj_btn.setEnabled(False)
        self.play_traj_btn.setToolTip("循环回放已录制的手势轨迹 (Space)")

        self.clear_traj_btn = QPushButton("清空")
        self.clear_traj_btn.setProperty("variant", "ghost")
        self.clear_traj_btn.setProperty("compact", True)
        self.clear_traj_btn.setToolTip("清除已录制的手势轨迹与静音保持状态")

        row_traj.addWidget(self.rec_traj_btn)
        row_traj.addWidget(self.play_traj_btn)
        row_traj.addWidget(self.clear_traj_btn)
        cp_lay.addLayout(row_traj)

        self.canvas = XyPadCanvas(self.center_pad_pane)
        cp_lay.addWidget(self.canvas, 1)

        # Active Engine Feel Macro Bar
        self.macro_bar = QFrame(self.center_pad_pane)
        self.macro_bar.setObjectName("engineMacroBar")
        self.macro_bar.setStyleSheet(
            "QFrame#engineMacroBar { background: #1E1D1A; border: 1px solid #2F2D28;"
            " border-radius: 6px; }"
        )
        mb_lay = QHBoxLayout(self.macro_bar)
        mb_lay.setContentsMargins(7, 4, 7, 4)
        mb_lay.setSpacing(6)

        self.macro_pitch_range = ParamBarSlider(
            "X 音高跨度",
            minimum=1.0,
            maximum=36.0,
            default=self._mixer.pitch_range_st,
            decimals=1,
            wheel_step=1.0,
            accent_color=ACCENT_PERFORM,
            value_format=lambda v: (
                f"±{v:.1f}st" if abs(v - round(v)) >= 0.05 else f"±{int(round(v))}st"
            ),
            edit_format=lambda v: f"{v:.1f}",
            parent=self.macro_bar,
        )
        self.macro_scrub_inertia = ParamBarSlider(
            "搓盘惯性阻尼",
            minimum=0.0,
            maximum=100.0,
            default=round(self._mixer.scrub_inertia * 100.0),
            decimals=0,
            wheel_step=5.0,
            accent_color=ACCENT_PERFORM,
            value_format=lambda v: f"{int(round(v))}%",
            edit_format=lambda v: f"{int(round(v))}",
            parent=self.macro_bar,
        )
        self.macro_grain_density = ParamBarSlider(
            "颗粒密度",
            minimum=4.0,
            maximum=80.0,
            default=self._mixer.grain_density,
            decimals=0,
            wheel_step=2.0,
            accent_color=ACCENT_PERFORM,
            value_format=lambda v: f"{int(round(v))}/s",
            edit_format=lambda v: f"{int(round(v))}",
            parent=self.macro_bar,
        )
        self.macro_grain_size = ParamBarSlider(
            "粒径",
            minimum=20.0,
            maximum=350.0,
            default=self._mixer.grain_size_ms,
            decimals=0,
            wheel_step=10.0,
            accent_color=ACCENT_PERFORM,
            value_format=lambda v: f"{int(round(v))}ms",
            edit_format=lambda v: f"{int(round(v))}",
            parent=self.macro_bar,
        )
        self.macro_grain_spray = ParamBarSlider(
            "散布",
            minimum=0.0,
            maximum=50.0,
            default=round(self._mixer.grain_spray * 100.0),
            decimals=0,
            wheel_step=2.0,
            accent_color=ACCENT_PERFORM,
            value_format=lambda v: f"{int(round(v))}%",
            edit_format=lambda v: f"{int(round(v))}",
            parent=self.macro_bar,
        )
        self.macro_pitch_range.setMaximumWidth(160)
        self.macro_scrub_inertia.setMaximumWidth(160)
        self.macro_oneshot_hint = QLabel("原声单次触发 · X/Y/速度可驱动右侧滤波与空间调制")
        self.macro_oneshot_hint.setStyleSheet(
            "color: #8F8A80; font-size: 11px; background: transparent;"
        )

        mb_lay.addWidget(self.macro_pitch_range, 0)
        mb_lay.addWidget(self.macro_scrub_inertia, 0)
        mb_lay.addWidget(self.macro_grain_density, 1)
        mb_lay.addWidget(self.macro_grain_size, 1)
        mb_lay.addWidget(self.macro_grain_spray, 1)
        mb_lay.addWidget(self.macro_oneshot_hint, 1)
        mb_lay.addStretch(1)
        cp_lay.addWidget(self.macro_bar)

        # ==================== 2. Left Layers / Random Pool Pane ====================
        self.layers_pane = QWidget(self)
        lp_lay = QVBoxLayout(self.layers_pane)
        lp_lay.setContentsMargins(0, 0, 0, 0)
        lp_lay.setSpacing(5)

        # Wide-mode left-pane segmented switcher (hidden in Narrow Docked mode to avoid double tabs)
        self.left_seg = QFrame(self.layers_pane)
        self.left_seg.setObjectName("segTrack")
        ls_lay = QHBoxLayout(self.left_seg)
        ls_lay.setContentsMargins(2, 2, 2, 2)
        ls_lay.setSpacing(2)
        self._left_mode_group = QButtonGroup(self)
        self._left_mode_group.setExclusive(True)
        self.btn_mode_stack = QPushButton("八层混音 (0/8)")
        self.btn_mode_stack.setCheckable(True)
        self.btn_mode_stack.setProperty("variant", "seg")
        self.btn_mode_pool = QPushButton("单素材随机池 (0)")
        self.btn_mode_pool.setCheckable(True)
        self.btn_mode_pool.setProperty("variant", "seg")
        self._left_mode_group.addButton(self.btn_mode_stack, 0)
        self._left_mode_group.addButton(self.btn_mode_pool, 1)
        self.btn_mode_stack.setChecked(True)
        ls_lay.addWidget(self.btn_mode_stack, 1)
        ls_lay.addWidget(self.btn_mode_pool, 1)
        lp_lay.addWidget(self.left_seg)

        self.layers_stack = QStackedWidget(self.layers_pane)

        # Page 0: 8-Layer scroll list
        self.layers_scroll = MomentumSafeScrollArea()
        self.layers_scroll.setWidgetResizable(True)
        self.layers_scroll.setFrameShape(QFrame.Shape.NoFrame)
        layers_host = QWidget()
        layers_vbox = QVBoxLayout(layers_host)
        layers_vbox.setContentsMargins(0, 1, 4, 2)
        layers_vbox.setSpacing(5)
        self.layer_cards: list[_LayerSlotCard] = []
        for i in range(MAX_PAD_LAYERS):
            card = _LayerSlotCard(i, self._mixer, layers_host)
            self.layer_cards.append(card)
            layers_vbox.addWidget(card)
        layers_vbox.addStretch(1)
        self.layers_scroll.setWidget(layers_host)

        # Page 1: Visual Random Pool with per-item mini waveforms
        self.pool_page = QFrame()
        self.pool_page.setObjectName("poolPane")
        self.pool_page.setStyleSheet(
            "QFrame#poolPane { background: #1B1A18; border: 1px solid #2E2C27;"
            " border-radius: 6px; }"
        )
        pool_lay = QVBoxLayout(self.pool_page)
        pool_lay.setContentsMargins(7, 6, 7, 6)
        pool_lay.setSpacing(5)

        pool_bar1 = QHBoxLayout()
        pool_bar1.setSpacing(5)
        self.pool_add_cur_btn = QPushButton("+ 添加选中")
        self.pool_add_cur_btn.setProperty("variant", "secondary")
        self.pool_add_cur_btn.setProperty("compact", True)
        self.pool_add_cur_btn.setToolTip("将主列表当前选中音效装入随机触发池")

        self.pool_rev_btn = make_mini_btn(
            "⇄ 倒放池",
            width=60,
            height=24,
            checkable=True,
            tooltip="随机池内全部采样镜像倒放触发",
            parent=self.pool_page,
        )

        self.pool_clear_btn = QPushButton("清空")
        self.pool_clear_btn.setProperty("variant", "ghost")
        self.pool_clear_btn.setProperty("compact", True)

        pool_bar1.addWidget(self.pool_add_cur_btn)
        pool_bar1.addWidget(self.pool_rev_btn)
        pool_bar1.addStretch(1)
        pool_bar1.addWidget(self.pool_clear_btn)
        pool_lay.addLayout(pool_bar1)

        pool_bar2 = QHBoxLayout()
        pool_bar2.setSpacing(5)
        self.pool_stride_bar = ParamBarSlider(
            "触发步距",
            minimum=4.0,
            maximum=35.0,
            default=round(self._mixer._pool_engine.stride_distance * 100.0),
            decimals=0,
            wheel_step=1.0,
            accent_color=ACCENT_AUDIO,
            value_format=lambda v: f"{int(round(v))}%",
            edit_format=lambda v: f"{int(round(v))}",
            parent=self.pool_page,
        )
        self.pool_stride_bar.setToolTip(
            "光标每划过多少画板距离自动触发下一颗不重复采样（越小粒子越密集）"
        )

        self.pool_poly_bar = ParamBarSlider(
            "最大复音",
            minimum=1.0,
            maximum=16.0,
            default=float(self._mixer.pool_polyphony),
            decimals=0,
            wheel_step=1.0,
            accent_color=ACCENT_AUDIO,
            value_format=lambda v: f"{int(round(v))}声部",
            edit_format=lambda v: f"{int(round(v))}",
            parent=self.pool_page,
        )
        pool_bar2.addWidget(self.pool_stride_bar, 1)
        pool_bar2.addWidget(self.pool_poly_bar, 1)
        pool_lay.addLayout(pool_bar2)

        self.pool_empty_lbl = QLabel(
            "从左侧主列表多选同类短促单音（气泡 / 金币 / 脚步 / 撞击）直接拖入此处\n"
            "• 16 复音防连续重样 (Round-Robin)\n"
            "• 每条独立展示波形与实时触发读头"
        )
        self.pool_empty_lbl.setWordWrap(True)
        self.pool_empty_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pool_empty_lbl.setStyleSheet(
            "color: #7D786F; font-size: 11px; padding: 18px 8px; background: transparent;"
        )

        self.pool_scroll = MomentumSafeScrollArea(self.pool_page)
        self.pool_scroll.setWidgetResizable(True)
        self.pool_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.pool_rows_host = QWidget()
        self.pool_rows_vbox = QVBoxLayout(self.pool_rows_host)
        self.pool_rows_vbox.setContentsMargins(0, 0, 3, 0)
        self.pool_rows_vbox.setSpacing(4)
        self.pool_rows_vbox.addWidget(self.pool_empty_lbl)
        self.pool_rows_vbox.addStretch(1)
        self.pool_scroll.setWidget(self.pool_rows_host)
        pool_lay.addWidget(self.pool_scroll, 1)

        self.layers_stack.addWidget(self.layers_scroll)
        self.layers_stack.addWidget(self.pool_page)
        lp_lay.addWidget(self.layers_stack, 1)

        # ==================== 3. Right FX Rack Pane ====================
        self.fx_pane = QWidget(self)
        fp_lay = QVBoxLayout(self.fx_pane)
        fp_lay.setContentsMargins(0, 0, 0, 0)
        fp_lay.setSpacing(4)

        self.fx_hdr_frame = QFrame(self.fx_pane)
        self.fx_hdr_frame.setObjectName("fxRackHeader")
        self.fx_hdr_frame.setStyleSheet(
            "QFrame#fxRackHeader { background: #1B1A18; border-bottom: 1px solid #2F2D28;"
            " padding: 2px 4px; }"
        )
        fx_hdr = QHBoxLayout(self.fx_hdr_frame)
        fx_hdr.setContentsMargins(4, 2, 4, 3)
        fx_title = QLabel("效果调制机架 (青色=效果参数 · 金色=手势调制)")
        fx_title.setStyleSheet(
            "color: #9C968C; font-size: 11px; font-weight: 600; background: transparent;"
        )
        self.fx_expand_all_btn = make_mini_btn(
            "全展",
            width=38,
            height=20,
            role="ghost",
            tooltip="展开或收起未启用效果器",
            parent=self.fx_hdr_frame,
        )
        fx_hdr.addWidget(fx_title, 1)
        fx_hdr.addWidget(self.fx_expand_all_btn)
        fp_lay.addWidget(self.fx_hdr_frame)

        fx_scroll = MomentumSafeScrollArea()
        fx_scroll.setWidgetResizable(True)
        fx_scroll.setFrameShape(QFrame.Shape.NoFrame)
        fx_host = QWidget()
        fx_vbox = QVBoxLayout(fx_host)
        fx_vbox.setContentsMargins(0, 2, 4, 4)
        fx_vbox.setSpacing(6)
        self.fx_cards: list[_FxSlotCard] = []
        for i in range(len(self._mixer.fx_rack.slots)):
            fcard = _FxSlotCard(i, self._mixer, fx_host)
            self.fx_cards.append(fcard)
            fx_vbox.addWidget(fcard)
        fx_vbox.addStretch(1)
        fx_scroll.setWidget(fx_host)
        fp_lay.addWidget(fx_scroll, 1)

        # ==================== 4. Responsive Body Host (Docked vs Pop-out QSplitter) ========
        self._body_host = QWidget(self)
        self._body_layout = QVBoxLayout(self._body_host)
        self._body_layout.setContentsMargins(0, 0, 0, 0)
        self._body_layout.setSpacing(0)

        self._wide_splitter = QSplitter(Qt.Orientation.Horizontal, self._body_host)
        self._wide_splitter.setChildrenCollapsible(False)
        self._wide_splitter.setHandleWidth(6)

        self._narrow_splitter = QSplitter(Qt.Orientation.Vertical, self._body_host)
        self._narrow_splitter.setChildrenCollapsible(False)
        self._narrow_splitter.setHandleWidth(5)
        self._narrow_tabs = QTabWidget(self._narrow_splitter)

        self._root_layout.addWidget(self._body_host, 1)

        # ==================== 5. Scoped Export & Multi-Track Spot Footer ===================
        foot = QFrame(self)
        foot.setObjectName("padFooter")
        foot.setStyleSheet(
            "QFrame#padFooter { background: #201F1C; border: 1px solid #34312C;"
            " border-radius: 7px; }"
        )
        foot_lay = QVBoxLayout(foot)
        foot_lay.setContentsMargins(9, 6, 9, 6)
        foot_lay.setSpacing(5)

        opt_row = QHBoxLayout()
        opt_row.setSpacing(8)
        pfx_lbl = QLabel("前缀:")
        pfx_lbl.setStyleSheet("color: #A5A096; background: transparent; border: none;")
        pfx_lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)

        self.prefix_edit = QLineEdit()
        self.prefix_edit.setPlaceholderText("自动取首层文件名")
        self.prefix_edit.setMinimumWidth(140)
        self.prefix_edit.setMaximumWidth(340)

        self.export_stems_cb = QCheckBox("同时导出分轨")
        self.export_stems_cb.setChecked(export_stems_default)
        self.export_stems_cb.setToolTip(
            "同步导出带效果调制的各活跃层对齐分轨"
            "（进 REAPER 合播与总轨 Mix 一致，默认静音备用方便单层微调）"
        )

        self.auto_trim_cb = QCheckBox("自动裁静音")
        self.auto_trim_cb.setChecked(auto_trim_default)
        self.auto_trim_cb.setToolTip(
            "按总轨与所有分轨的联合包络统一裁去首尾空白，确保总轨与分轨 100% 帧对齐"
        )

        opt_row.addWidget(pfx_lbl)
        opt_row.addWidget(self.prefix_edit, 1)
        opt_row.addStretch(1)
        opt_row.addWidget(self.export_stems_cb)
        opt_row.addWidget(self.auto_trim_cb)
        foot_lay.addLayout(opt_row)

        act_row = QHBoxLayout()
        act_row.setSpacing(6)
        self.live_rec_btn = QPushButton("● 实时内录")
        self.live_rec_btn.setCheckable(True)
        self.live_rec_btn.setProperty("variant", "secondary")
        self.live_rec_btn.setToolTip("边玩边录（无需先录轨迹），点停止立即封装总轨与分轨")

        self.bounce_btn = QPushButton("⚡ 烘培轨迹")
        self.bounce_btn.setProperty("variant", "secondary")
        self.bounce_btn.setToolTip("按已录制的手势轨迹后台离线精确烘培（< 0.2s 确定性渲染零爆音）")

        self.take_pill = _DraggableResultPill("▤ 尚无成品")
        self.take_pill.setProperty("variant", "chip")
        self.take_pill.setEnabled(False)
        self.take_pill.setToolTip("点击试听刚录好的成品；按住向外拖拽总轨（及分轨）至任意软件")

        self.spot_btn = QPushButton("Spot ↵")
        self.spot_btn.setProperty("variant", "primary")
        self.spot_btn.setToolTip(
            "将最新成品（若尚未烘培且已有轨迹则自动立即烘培）插入 REAPER 光标处"
        )

        act_row.addWidget(self.live_rec_btn)
        act_row.addWidget(self.bounce_btn)
        act_row.addWidget(self.take_pill, 1)
        act_row.addWidget(self.spot_btn)
        foot_lay.addLayout(act_row)

        self._root_layout.addWidget(foot)
        self._apply_responsive_layout(wide=False, force=True)

    def apply_ui_scale(self, scale_key: str) -> None:
        self.global_engine_combo.updateGeometry()
        for bar in (
            self.macro_pitch_range,
            self.macro_scrub_inertia,
            self.macro_grain_density,
            self.macro_grain_size,
            self.macro_grain_spray,
            self.pool_stride_bar,
            self.pool_poly_bar,
        ):
            bar.apply_ui_scale(scale_key)
        for card in self.layer_cards:
            card.apply_ui_scale(scale_key)
        for fcard in self.fx_cards:
            fcard.apply_ui_scale(scale_key)

    def _apply_responsive_layout(self, *, wide: bool, force: bool = False) -> None:
        if not force and wide == self._is_wide:
            return
        if self._is_wide and self._wide_splitter.count() == 3:
            cur_sz = self._wide_splitter.sizes()
            if sum(cur_sz) >= 800:
                self._saved_wide_sizes = list(cur_sz)
        self._is_wide = wide

        self._syncing_tabs = True
        try:
            while self._narrow_tabs.count() > 0:
                self._narrow_tabs.removeTab(0)

            # Detach ONLY the movable content panes; keep _narrow_tabs inside _narrow_splitter!
            for w in (
                self.layers_pane,
                self.center_pad_pane,
                self.fx_pane,
                self.layers_scroll,
                self.pool_page,
            ):
                w.setParent(self._body_host)

            self._body_layout.removeWidget(self._wide_splitter)
            self._body_layout.removeWidget(self._narrow_splitter)

            if wide:
                self._narrow_tabs.setVisible(False)
                self._narrow_splitter.setVisible(False)
                self.layers_pane.setVisible(True)
                self.left_seg.setVisible(True)

                self.layers_stack.addWidget(self.layers_scroll)
                self.layers_stack.addWidget(self.pool_page)
                self.layers_scroll.setVisible(True)
                self.pool_page.setVisible(True)
                self.layers_stack.setCurrentIndex(
                    1 if self._mixer.layer_mode == LAYER_MODE_POOL else 0
                )

                self.layers_pane.setMinimumWidth(345)
                self.layers_pane.setMaximumWidth(16777215)
                self.center_pad_pane.setMinimumWidth(330)
                self.center_pad_pane.setMaximumWidth(16777215)
                self.fx_pane.setMinimumWidth(350)
                self.fx_pane.setMaximumWidth(16777215)

                self._wide_splitter.addWidget(self.layers_pane)
                self._wide_splitter.addWidget(self.center_pad_pane)
                self._wide_splitter.addWidget(self.fx_pane)
                self._wide_splitter.setStretchFactor(0, 3)
                self._wide_splitter.setStretchFactor(1, 4)
                self._wide_splitter.setStretchFactor(2, 3)
                self.center_pad_pane.setVisible(True)
                self.fx_pane.setVisible(True)
                self._wide_splitter.setVisible(True)
                self._body_layout.addWidget(self._wide_splitter, 1)
                self._wide_splitter.setSizes(self._saved_wide_sizes)
            else:
                self._wide_splitter.setVisible(False)
                self.layers_pane.setVisible(False)
                self.left_seg.setVisible(False)

                self.center_pad_pane.setMinimumWidth(0)
                self.center_pad_pane.setMaximumWidth(16777215)
                self.fx_pane.setMinimumWidth(0)
                self.fx_pane.setMaximumWidth(16777215)

                # Single flat 3-tab bar in narrow docked drawer (no double-nested switcher!)
                cnt = sum(1 for s in self._mixer.layers if s.clip is not None)
                pool_cnt = len(self._mixer.pool_clips)
                fx_on = sum(1 for s in self._mixer.fx_rack.slots if s.enabled)
                fx_total = len(self._mixer.fx_rack.slots)
                self._narrow_tabs.addTab(
                    self.layers_scroll, f"八层混音 ({cnt}/{MAX_PAD_LAYERS})"
                )
                self._narrow_tabs.addTab(self.pool_page, f"随机池 ({pool_cnt})")
                self._narrow_tabs.addTab(self.fx_pane, f"效果机架 ({fx_on}/{fx_total})")
                self._narrow_tabs.setCurrentIndex(
                    1 if self._mixer.layer_mode == LAYER_MODE_POOL else 0
                )

                self._narrow_splitter.insertWidget(0, self.center_pad_pane)
                self._narrow_splitter.insertWidget(1, self._narrow_tabs)
                self._narrow_splitter.setStretchFactor(0, 5)
                self._narrow_splitter.setStretchFactor(1, 6)
                self.center_pad_pane.setVisible(True)
                self._narrow_tabs.setVisible(True)
                self._narrow_splitter.setVisible(True)
                self._body_layout.addWidget(self._narrow_splitter, 1)
        finally:
            self._syncing_tabs = False

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._apply_responsive_layout(wide=(self.width() >= WIDE_BREAKPOINT_PX))

    def _rebuild_pool_rows_ui(self) -> None:
        for row in self._pool_rows:
            self.pool_rows_vbox.removeWidget(row)
            row.deleteLater()
        self._pool_rows.clear()
        self._pool_flash_map.clear()

        clips = list(self._mixer.pool_clips)
        self.pool_empty_lbl.setVisible(len(clips) == 0)
        for idx, clip in enumerate(clips):
            row = _PoolClipRow(
                idx,
                clip,
                reversed_flag=self._mixer.pool_reverse,
                parent=self.pool_rows_host,
            )
            row.previewRequested.connect(self._preview_single_clip)
            row.removeRequested.connect(self._on_remove_pool_item)
            self._pool_rows.append(row)
            self.pool_rows_vbox.insertWidget(idx, row)

    def _refresh_counts_ui(self) -> None:
        cnt = sum(1 for s in self._mixer.layers if s.clip is not None)
        pool_cnt = len(self._mixer.pool_clips)
        fx_on = sum(1 for s in self._mixer.fx_rack.slots if s.enabled)
        fx_total = len(self._mixer.fx_rack.slots)
        self.btn_mode_stack.setText(f"八层混音 ({cnt}/{MAX_PAD_LAYERS})")
        self.btn_mode_pool.setText(f"单素材随机池 ({pool_cnt})")
        for card in self.layer_cards:
            card.update_mute_visual_only()
        if not self._is_wide and self._narrow_tabs.count() >= 3:
            self._narrow_tabs.setTabText(0, f"八层混音 ({cnt}/{MAX_PAD_LAYERS})")
            self._narrow_tabs.setTabText(1, f"随机池 ({pool_cnt})")
            self._narrow_tabs.setTabText(2, f"效果机架 ({fx_on}/{fx_total})")

    def _refresh_engine_macro_visibility(self) -> None:
        em = str(self.global_engine_combo.currentData() or ENGINE_VARISPEED_LOOP)
        is_pool = self._mixer.layer_mode == LAYER_MODE_POOL
        if is_pool:
            show_pitch = True
            show_scrub = False
            show_gran = False
            show_hint = True
            self.macro_oneshot_hint.setText("X 轴控制随机池触发音高 · 左栏可调触发步距与复音")
        else:
            show_pitch = em in (ENGINE_VARISPEED_LOOP, ENGINE_VARISPEED_SINGLE)
            show_scrub = em == ENGINE_SCRUB
            show_gran = em == ENGINE_GRANULAR
            show_hint = not show_gran
            if show_pitch:
                self.macro_oneshot_hint.setText("X 轴连续控制变速变调跨度")
            elif show_scrub:
                self.macro_oneshot_hint.setText("左右推拉光标双向搓盘 · 停手自动静默")
            elif em == ENGINE_PURE_ONESHOT:
                self.macro_oneshot_hint.setText("原声 1.0x 单次触发 · X/Y/速度可驱动右侧效果")

        self.macro_pitch_range.setVisible(show_pitch)
        self.macro_scrub_inertia.setVisible(show_scrub)
        self.macro_grain_density.setVisible(show_gran)
        self.macro_grain_size.setVisible(show_gran)
        self.macro_grain_spray.setVisible(show_gran)
        self.macro_oneshot_hint.setVisible(show_hint)

    def _wire_signals(self) -> None:
        self.global_engine_combo.currentIndexChanged.connect(self._on_global_engine_changed)
        self.layer_mode_btn.toggled.connect(self._on_layer_mode_toggled)
        self._left_mode_group.idClicked.connect(self._on_left_mode_seg_clicked)
        self._narrow_tabs.currentChanged.connect(self._on_narrow_tab_changed)
        self.mono_btn.toggled.connect(self._on_mono_toggled)
        self.trig_group.idClicked.connect(self._on_trigger_mode_changed)

        self.macro_pitch_range.valueChanged.connect(self._on_engine_macros_changed)
        self.macro_scrub_inertia.valueChanged.connect(self._on_engine_macros_changed)
        self.macro_grain_density.valueChanged.connect(self._on_engine_macros_changed)
        self.macro_grain_size.valueChanged.connect(self._on_engine_macros_changed)
        self.macro_grain_spray.valueChanged.connect(self._on_engine_macros_changed)

        self.rec_traj_btn.toggled.connect(self._on_rec_traj_toggled)
        self.play_traj_btn.toggled.connect(self._on_play_traj_toggled)
        self.clear_traj_btn.clicked.connect(self._on_clear_traj)

        self.canvas.pointerChanged.connect(self._on_canvas_pointer)
        self.canvas.wheelZChanged.connect(self._on_canvas_wheel_z)
        self._audio.padTelemetryUpdated.connect(self.canvas.update_telemetry)
        self._audio.padVisualStateUpdated.connect(self._on_pad_visual_state)

        for card in self.layer_cards:
            card.filesDropped.connect(self._on_card_files_dropped)
            card.pickCurrentRequested.connect(self.load_current_browser_selection_into_slot)
            card.steadyProcessRequested.connect(self._on_layer_steady_process)
            card.previewClipRequested.connect(self._preview_single_clip)
            card.changed.connect(self._refresh_counts_ui)

        self.pool_add_cur_btn.clicked.connect(
            lambda: self.load_current_browser_selection_into_slot(-2)
        )
        self.pool_rev_btn.toggled.connect(self._on_pool_rev_toggled)
        self.pool_stride_bar.valueChanged.connect(self._on_pool_params_changed)
        self.pool_poly_bar.valueChanged.connect(self._on_pool_params_changed)
        self.pool_clear_btn.clicked.connect(self._on_clear_pool)

        self.fx_expand_all_btn.clicked.connect(self._on_toggle_expand_all_fx)
        for fx_card in self.fx_cards:
            fx_card.enable_cb.toggled.connect(lambda _on=False: self._refresh_counts_ui())

        self.live_rec_btn.toggled.connect(self._on_live_rec_toggled)
        self.bounce_btn.clicked.connect(lambda: self.trigger_trajectory_bounce(auto_spot=False))
        self.take_pill.clicked.connect(self._toggle_take_preview)
        self.take_pill.dragRequested.connect(self._on_take_drag)
        self.spot_btn.clicked.connect(self.spot_or_bounce_to_reaper)

    def begin_shutdown(self) -> list[threading.Thread]:
        self._closing = True
        return [t for t in self._active_threads if t.is_alive()]

    # ----------------------------------------------------------------- Engine & Canvas events
    @Slot()
    def _on_global_engine_changed(self) -> None:
        em = str(self.global_engine_combo.currentData() or ENGINE_VARISPEED_LOOP)
        with self._mixer.lock:
            self._mixer.global_engine = em
        self.canvas.set_granular_visual(em == ENGINE_GRANULAR)
        self._refresh_engine_macro_visibility()

    @Slot()
    def _on_engine_macros_changed(self) -> None:
        with self._mixer.lock:
            self._mixer.pitch_range_st = float(self.macro_pitch_range.value())
            self._mixer.scrub_inertia = float(self.macro_scrub_inertia.value()) / 100.0
            self._mixer.grain_density = float(self.macro_grain_density.value())
            self._mixer.grain_size_ms = float(self.macro_grain_size.value())
            self._mixer.grain_spray = float(self.macro_grain_spray.value()) / 100.0
        self.canvas.set_pitch_range_st(self._mixer.pitch_range_st)

    @Slot(int)
    def _on_left_mode_seg_clicked(self, idx: int) -> None:
        self.layer_mode_btn.setChecked(idx == 1)

    @Slot(int)
    def _on_narrow_tab_changed(self, tab_idx: int) -> None:
        if self._syncing_tabs or self._is_wide:
            return
        if tab_idx == 0 and self.layer_mode_btn.isChecked():
            self.layer_mode_btn.setChecked(False)
        elif tab_idx == 1 and not self.layer_mode_btn.isChecked():
            self.layer_mode_btn.setChecked(True)

    @Slot(bool)
    def _on_layer_mode_toggled(self, pool_mode: bool) -> None:
        with self._mixer.lock:
            self._mixer.layer_mode = LAYER_MODE_POOL if pool_mode else LAYER_MODE_STACK
        self.layer_mode_btn.setText("单素材随机池" if pool_mode else "八层混音")
        b1 = self.btn_mode_stack.blockSignals(True)
        b2 = self.btn_mode_pool.blockSignals(True)
        self.btn_mode_stack.setChecked(not pool_mode)
        self.btn_mode_pool.setChecked(pool_mode)
        self.btn_mode_stack.blockSignals(b1)
        self.btn_mode_pool.blockSignals(b2)
        if self._is_wide:
            self.layers_stack.setCurrentIndex(1 if pool_mode else 0)
        elif not self._syncing_tabs and self._narrow_tabs.count() >= 2:
            cur_tab = self._narrow_tabs.currentIndex()
            if pool_mode and cur_tab != 1:
                self._syncing_tabs = True
                self._narrow_tabs.setCurrentIndex(1)
                self._syncing_tabs = False
            elif not pool_mode and cur_tab == 1:
                self._syncing_tabs = True
                self._narrow_tabs.setCurrentIndex(0)
                self._syncing_tabs = False
        self._refresh_engine_macro_visibility()
        self._refresh_counts_ui()

    @Slot(bool)
    def _on_pool_rev_toggled(self, checked: bool) -> None:
        with self._mixer.lock:
            self._mixer.pool_reverse = bool(checked)
        for row in self._pool_rows:
            row.set_reversed(checked)

    @Slot()
    def _on_pool_params_changed(self) -> None:
        with self._mixer.lock:
            self._mixer._pool_engine.stride_distance = float(self.pool_stride_bar.value()) / 100.0
            self._mixer.pool_polyphony = int(round(self.pool_poly_bar.value()))

    @Slot()
    def _on_toggle_expand_all_fx(self) -> None:
        any_closed = any(not c._expanded for c in self.fx_cards)
        for c in self.fx_cards:
            c.set_expanded(any_closed)
        self.fx_expand_all_btn.setText("收起" if any_closed else "全展")

    @Slot(bool)
    def _on_mono_toggled(self, mono: bool) -> None:
        with self._mixer.lock:
            self._mixer.fx_rack.mono_fold = bool(mono)

    @Slot(int)
    def _on_trigger_mode_changed(self, idx: int) -> None:
        mode = (TRIGGER_GATE, TRIGGER_HOVER, TRIGGER_LATCH)[max(0, min(2, idx))]
        with self._mixer.lock:
            self._mixer.kinematics.set_trigger_mode(mode)
        if mode != TRIGGER_GATE and self._mixer.has_loaded_audio():
            self._audio.activate_pad_stream()

    @Slot(object, object, int, int)
    def _on_pad_visual_state(
        self,
        layer_vis_obj: object,
        pool_pos_obj: object,
        last_pool_idx: int,
        trig_seq: int,
    ) -> None:
        layer_vis = list(layer_vis_obj) if isinstance(layer_vis_obj, list) else []
        for idx, card in enumerate(self.layer_cards):
            if idx < len(layer_vis):
                ph, grains = layer_vis[idx]
                card.wave_strip.set_live_telemetry(
                    ph if ph >= 0.0 else None,
                    grains,
                )
            else:
                card.wave_strip.set_live_telemetry(None, ())

        pool_pos = dict(pool_pos_obj) if isinstance(pool_pos_obj, dict) else {}
        if trig_seq != self._last_pool_trig_seq and last_pool_idx >= 0:
            self._last_pool_trig_seq = trig_seq
            self._pool_flash_map[last_pool_idx] = 1.0

        for idx, row in enumerate(self._pool_rows):
            fl = self._pool_flash_map.get(idx, 0.0) * 0.82
            if fl < 0.04:
                self._pool_flash_map.pop(idx, None)
                fl = 0.0
            else:
                self._pool_flash_map[idx] = fl
            row.set_trigger_telemetry(pool_pos.get(idx), flash=fl)

    @Slot(float, float, object, bool)
    def _on_canvas_pointer(self, nx: float, ny: float, pressed_obj: object, hover: bool) -> None:
        pressed: bool | None = pressed_obj if isinstance(pressed_obj, bool) else None
        now_sec = time.monotonic()

        if pressed is True and self._mixer.looper.is_playing:
            self.play_traj_btn.blockSignals(True)
            self.play_traj_btn.setChecked(False)
            self.play_traj_btn.blockSignals(False)
            with self._mixer.lock:
                self._mixer.looper.set_playing(False)

        with self._mixer.lock:
            self._mixer.kinematics.update_pointer(
                nx,
                ny,
                pressed=pressed,
                hover_inside=hover,
                timestamp_sec=now_sec,
            )
            gate_now = self._mixer.kinematics.effective_gate
            z_now = self._mixer.kinematics.current_readout[2]
            if self._mixer.looper.is_recording:
                self._mixer.looper.record_point(now_sec, nx, ny, z_now, gate=gate_now)
                pts = self._mixer.looper.points
            else:
                pts = []

        if pts:
            self.canvas.set_recorded_trajectory(pts, recording=True, playing=False)

        if (pressed is True or gate_now) and self._mixer.has_loaded_audio():
            self._audio.activate_pad_stream()

    @Slot(float)
    def _on_canvas_wheel_z(self, z_val: float) -> None:
        now_sec = time.monotonic()
        with self._mixer.lock:
            self._mixer.kinematics.set_z(z_val)
            x, y, z, _s, gate = self._mixer.kinematics.current_readout
            if self._mixer.looper.is_recording:
                self._mixer.looper.record_point(now_sec, x, y, z, gate=gate)

    # ----------------------------------------------------------------- Trajectory Controls
    @Slot(bool)
    def _on_rec_traj_toggled(self, recording: bool) -> None:
        if recording:
            self.play_traj_btn.blockSignals(True)
            self.play_traj_btn.setChecked(False)
            self.play_traj_btn.blockSignals(False)
            with self._mixer.lock:
                self._mixer.looper.start_recording(None)
            self.canvas.set_recorded_trajectory([], recording=True, playing=False)
            self.rec_traj_btn.setText("■ 停录轨迹")
            if self._mixer.has_loaded_audio():
                self._audio.activate_pad_stream()
        else:
            self.rec_traj_btn.setText("● 录轨迹")
            with self._mixer.lock:
                has_traj = self._mixer.looper.stop_recording(auto_play=True)
                pts = self._mixer.looper.points
            self.play_traj_btn.setEnabled(has_traj)
            self.play_traj_btn.blockSignals(True)
            self.play_traj_btn.setChecked(has_traj)
            self.play_traj_btn.blockSignals(False)
            self.canvas.set_recorded_trajectory(pts, recording=False, playing=has_traj)
            if has_traj and self._mixer.has_loaded_audio():
                self._audio.activate_pad_stream()

    @Slot(bool)
    def _on_play_traj_toggled(self, playing: bool) -> None:
        with self._mixer.lock:
            self._mixer.looper.set_playing(playing)
            if not playing:
                self._mixer.kinematics.release_latch()
            pts = self._mixer.looper.points
        self.canvas.set_recorded_trajectory(pts, recording=False, playing=playing)
        if playing and self._mixer.has_loaded_audio():
            self._audio.activate_pad_stream()

    def toggle_trajectory_playback(self) -> None:
        if self._mixer.looper.has_trajectory:
            self.play_traj_btn.setChecked(not self.play_traj_btn.isChecked())

    @Slot()
    def _on_clear_traj(self) -> None:
        self.rec_traj_btn.blockSignals(True)
        self.rec_traj_btn.setChecked(False)
        self.rec_traj_btn.setText("● 录轨迹")
        self.rec_traj_btn.blockSignals(False)
        self.play_traj_btn.blockSignals(True)
        self.play_traj_btn.setChecked(False)
        self.play_traj_btn.setEnabled(False)
        self.play_traj_btn.blockSignals(False)
        with self._mixer.lock:
            self._mixer.looper.clear()
            self._mixer.kinematics.release_latch()
        self.canvas.set_recorded_trajectory([], recording=False, playing=False)
        self.canvas.clear_trail()

    # ----------------------------------------------------------------- Clip Loading & Sustain Pipe
    @Slot(object)
    def _preview_single_clip(self, clip_obj: object) -> None:
        if not isinstance(clip_obj, PadSampleClip):
            return
        buf = clip_obj.audio[::-1] if self._mixer.pool_reverse else clip_obj.audio
        self._audio.play_buffer_preview(
            PREVIEW_TAG_PAD_CLIP,
            buf,
            clip_obj.sample_rate,
            loop=bool(clip_obj.from_sustain),
        )

    def receive_sustain_buffer(
        self,
        target_slot: int,
        audio: np.ndarray,
        src_rate: int,
        name: str,
        file_id: int | None = None,
    ) -> None:
        """Zero-disk in-memory injection from the Sustain/Seamless Loop tab."""
        clip = make_pad_clip_from_buffer(
            audio,
            src_rate,
            self._audio.sample_rate,
            name=name,
            file_id=file_id,
            from_sustain=True,
        )
        if target_slot == -2:
            self.layer_mode_btn.setChecked(True)
            self._mixer.add_pool_clips([clip], replace_all=False)
            self._rebuild_pool_rows_ui()
            self._refresh_counts_ui()
            self.statusMessage.emit(f"已将无缝纹理「{name}」加入单素材随机池")
            return

        slot_idx = target_slot
        if slot_idx < 0:
            slot_idx = next(
                (i for i, s in enumerate(self._mixer.layers) if s.clip is None),
                0,
            )
        slot_idx = max(0, min(MAX_PAD_LAYERS - 1, slot_idx))
        if self.layer_mode_btn.isChecked():
            self.layer_mode_btn.setChecked(False)
        self._mixer.set_layer_clip(slot_idx, clip)
        self.layer_cards[slot_idx].refresh_from_mixer()
        self._auto_fill_prefix_if_empty(clip.name)
        self._refresh_counts_ui()
        self.statusMessage.emit(f"已将无缝纹理「{name}」装入画板 L{slot_idx + 1}")

    def load_current_browser_selection_into_slot(self, slot_idx: int) -> None:
        """Load the currently selected browser row (+ waveform selection) into ``slot_idx``."""
        fid, path, sel = self._current_selection_cb()
        if path is None or not path.exists():
            self.statusMessage.emit("请先在左侧列表点选一条有效本地音效")
            return
        specs = [(fid, path, sel)]
        self.load_file_specs(slot_idx, specs)

    def load_file_specs(
        self,
        target_slot: int,
        specs: list[tuple[int | None, Path, tuple[float, float] | None]],
        *,
        replace_pool: bool = False,
    ) -> None:
        if not specs or self._closing:
            return
        target_sr = self._audio.sample_rate

        def _worker() -> None:
            loaded: list[PadSampleClip] = []
            errors: list[str] = []
            for fid, path, sel in specs:
                try:
                    s0 = sel[0] if sel is not None else 0.0
                    s1 = sel[1] if sel is not None else None
                    clip = load_pad_clip_from_file(
                        path,
                        target_sr,
                        start_sec=s0,
                        end_sec=s1,
                        file_id=fid,
                    )
                    loaded.append(clip)
                except Exception as exc:
                    errors.append(f"{path.name}: {exc}")
            if self._closing:
                return
            if loaded:
                self._signals.clipsLoaded.emit(target_slot, loaded, replace_pool)
            elif errors:
                self._signals.failed.emit(f"装入素材失败：{errors[0]}")

        th = threading.Thread(target=_worker, name="WhistlePadLoad", daemon=True)
        self._active_threads = [t for t in self._active_threads if t.is_alive()] + [th]
        th.start()

    @Slot(int, object, object)
    def _on_card_files_dropped(self, slot_idx: int, fids_obj: object, paths_obj: object) -> None:
        fids = list(fids_obj) if isinstance(fids_obj, list) else []
        paths = list(paths_obj) if isinstance(paths_obj, list) else []
        specs = self._resolve_drop_specs(fids, paths)
        target = -2 if self._mixer.layer_mode == LAYER_MODE_POOL else slot_idx
        self.load_file_specs(target, specs)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        fids, paths = _extract_dropped_payload(event.mimeData())
        if fids or paths:
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        fids, paths = _extract_dropped_payload(event.mimeData())
        if fids or paths:
            specs = self._resolve_drop_specs(fids, paths)
            if self._mixer.layer_mode == LAYER_MODE_POOL:
                target = -2
            else:
                target = next((i for i, s in enumerate(self._mixer.layers) if s.clip is None), 0)
            self.load_file_specs(target, specs)
            event.acceptProposedAction()
            return
        super().dropEvent(event)

    def _resolve_drop_specs(
        self, fids: list[int], paths: list[Path]
    ) -> list[tuple[int | None, Path, tuple[float, float] | None]]:
        if fids:
            resolved = self._resolve_file_ids_cb(fids)
            if resolved:
                return resolved
        cur_fid, cur_path, cur_sel = self._current_selection_cb()
        specs: list[tuple[int | None, Path, tuple[float, float] | None]] = []
        for p in paths:
            sel = cur_sel if (cur_path is not None and p == cur_path) else None
            fid = cur_fid if (cur_path is not None and p == cur_path) else None
            specs.append((fid, p, sel))
        return specs

    @Slot(int, object, bool)
    def _on_clips_loaded(self, start_slot: int, clips_obj: object, replace_pool: bool) -> None:
        if self._closing:
            return
        clips = list(clips_obj) if isinstance(clips_obj, list) else []
        if not clips:
            return
        if start_slot == -2 or self._mixer.layer_mode == LAYER_MODE_POOL:
            if not self.layer_mode_btn.isChecked():
                self.layer_mode_btn.setChecked(True)
            self._mixer.add_pool_clips(clips, replace_all=replace_pool)
            self._rebuild_pool_rows_ui()
            self._auto_fill_prefix_if_empty(clips[0].name)
            self._refresh_counts_ui()
            self.statusMessage.emit(f"已向单素材随机池添加 {len(clips)} 条音效")
            return

        filled = 0
        for offset, clip in enumerate(clips):
            idx = start_slot + offset
            if idx >= MAX_PAD_LAYERS:
                break
            self._mixer.set_layer_clip(idx, clip)
            self.layer_cards[idx].refresh_from_mixer()
            filled += 1
        self._auto_fill_prefix_if_empty(clips[0].name)
        self._refresh_counts_ui()
        self.statusMessage.emit(f"已装入 {filled} 层素材（从 L{start_slot + 1} 起）")

    @Slot(int)
    def _on_remove_pool_item(self, idx: int) -> None:
        self._mixer.remove_pool_clip(idx)
        self._rebuild_pool_rows_ui()
        self._refresh_counts_ui()

    @Slot()
    def _on_clear_pool(self) -> None:
        self._mixer.clear_pool_clips()
        self._rebuild_pool_rows_ui()
        self._refresh_counts_ui()

    def _auto_fill_prefix_if_empty(self, raw_name: str) -> None:
        if not self.prefix_edit.text().strip():
            self.prefix_edit.setText(Path(raw_name).stem[:32])

    @Slot(int, str)
    def _on_layer_steady_process(self, slot_idx: int, action: str) -> None:
        clip = self._mixer.layers[slot_idx].clip
        if clip is None or self._closing:
            return
        src_audio = clip.audio
        sr = clip.sample_rate
        base_name = Path(clip.name).stem
        fid = clip.file_id
        src_path = clip.source_path

        def _worker() -> None:
            try:
                rec = recommend_steady_range(src_audio, sr)
                f0 = max(0, int(round(rec.start_sec * sr)))
                f1 = min(src_audio.shape[0], max(f0 + 32, int(round(rec.end_sec * sr))))
                steady_slice = np.ascontiguousarray(src_audio[f0:f1], dtype=np.float32)
                if action == "seamless_4s":
                    res = synthesize_sustain(
                        steady_slice,
                        sr,
                        SustainParams(
                            mode=MODE_SEAMLESS_TEXTURE,
                            target_seconds=4.0,
                            grain_ms=160.0,
                            leveling=1.0,
                            crossfade_ms=120.0,
                        ),
                    )
                    new_clip = make_pad_clip_from_buffer(
                        res.audio,
                        sr,
                        sr,
                        name=f"{base_name}_loop4s",
                        source_path=src_path,
                        file_id=fid,
                        from_sustain=True,
                    )
                    msg = f"L{slot_idx + 1} 已完成稳态提取并延展为 4.0s 颗粒无缝层"
                else:
                    new_clip = make_pad_clip_from_buffer(
                        steady_slice,
                        sr,
                        sr,
                        name=base_name,
                        source_path=src_path,
                        file_id=fid,
                        start_sec=clip.start_sec + rec.start_sec,
                        end_sec=clip.start_sec + rec.end_sec,
                        from_sustain=False,
                    )
                    span_s = rec.end_sec - rec.start_sec
                    msg = f"L{slot_idx + 1} 已剥离起音与尾音（保留稳态核 {span_s:.2f}s）"
                if not self._closing:
                    self._signals.layerProcessed.emit(slot_idx, new_clip, msg)
            except Exception as exc:
                if not self._closing:
                    self._signals.failed.emit(f"稳态处理失败：{exc}")

        th = threading.Thread(target=_worker, name="WhistlePadSteady", daemon=True)
        self._active_threads = [t for t in self._active_threads if t.is_alive()] + [th]
        th.start()

    @Slot(int, object, str)
    def _on_layer_processed(self, slot_idx: int, clip_obj: object, msg: str) -> None:
        if self._closing or not isinstance(clip_obj, PadSampleClip):
            return
        self._mixer.set_layer_clip(slot_idx, clip_obj)
        self.layer_cards[slot_idx].refresh_from_mixer()
        self.statusMessage.emit(msg)

    # ----------------------------------------------------------------- Capture, Bounce & Spot
    def _effective_prefix(self) -> str:
        txt = self.prefix_edit.text().strip()
        if txt:
            return txt
        for s in self._mixer.layers:
            if s.clip is not None:
                return Path(s.clip.name).stem
        if self._mixer.pool_clips:
            return Path(self._mixer.pool_clips[0].name).stem
        return "pad_take"

    @Slot(bool)
    def _on_live_rec_toggled(self, capturing: bool) -> None:
        if capturing:
            if not self._mixer.has_loaded_audio():
                self.live_rec_btn.blockSignals(True)
                self.live_rec_btn.setChecked(False)
                self.live_rec_btn.blockSignals(False)
                self.statusMessage.emit("请先至少装入一层素材再开启实时内录")
                return
            self._audio.activate_pad_stream()
            self._mixer.start_live_capture(capture_stems=self.export_stems_cb.isChecked())
            self.live_rec_btn.setText("■ 停止内录")
            self.statusMessage.emit(
                "正在实时内录画板输出（在画板上挥动演奏，点「■ 停止内录」完成落盘）…"
            )
        else:
            self.live_rec_btn.setText("● 实时内录")
            raw = self._mixer.stop_live_capture()
            if raw is None:
                return
            try:
                bundle = write_pad_export_bundle(
                    raw,
                    export_root=self._export_dir_provider(),
                    prefix=self._effective_prefix(),
                    export_stems=self.export_stems_cb.isChecked(),
                    auto_trim=self.auto_trim_cb.isChecked(),
                )
            except Exception as exc:
                self.statusMessage.emit(f"内录写入失败：{exc}")
                return
            self._register_new_bundle(bundle, auto_spot=False)

    def trigger_trajectory_bounce(self, *, auto_spot: bool = False) -> None:
        if self._closing:
            return
        if not self._mixer.has_loaded_audio():
            self.statusMessage.emit("请先至少装入一层素材")
            return
        with self._mixer.lock:
            pts = self._mixer.looper.points
            has_traj = self._mixer.looper.has_trajectory
        if not has_traj:
            self.statusMessage.emit(
                "尚未录制手势轨迹：请先点「● 录轨迹」画一段轨迹，或使用「● 实时内录」"
            )
            return

        snap = self._mixer.snapshot_config()
        export_root = self._export_dir_provider()
        prefix = self._effective_prefix()
        do_stems = self.export_stems_cb.isChecked()
        do_trim = self.auto_trim_cb.isChecked()
        self.bounce_btn.setEnabled(False)

        def _worker() -> None:
            try:
                raw = bounce_trajectory_raw(snap, pts, loops=1, capture_stems=do_stems)
                bundle = write_pad_export_bundle(
                    raw,
                    export_root=export_root,
                    prefix=prefix,
                    export_stems=do_stems,
                    auto_trim=do_trim,
                )
                if not self._closing:
                    self._signals.bounced.emit(bundle, auto_spot)
            except Exception as exc:
                if not self._closing:
                    self._signals.failed.emit(f"轨迹烘培失败：{exc}")

        th = threading.Thread(target=_worker, name="WhistlePadBounce", daemon=True)
        self._active_threads = [t for t in self._active_threads if t.is_alive()] + [th]
        th.start()

    @Slot(object, bool)
    def _on_bounced(self, bundle_obj: object, auto_spot: bool) -> None:
        self.bounce_btn.setEnabled(True)
        if self._closing or not isinstance(bundle_obj, PadExportBundle):
            return
        self._register_new_bundle(bundle_obj, auto_spot=auto_spot)

    def _register_new_bundle(self, bundle: PadExportBundle, *, auto_spot: bool) -> None:
        self._latest_bundle = bundle
        stem_txt = f" +{len(bundle.stem_paths)}分轨" if bundle.stem_paths else ""
        self.take_pill.setEnabled(True)
        self.take_pill.setText(
            f"▤ {bundle.master_path.name} ({bundle.duration_sec:.2f}s{stem_txt})"
        )
        self.take_pill.setToolTip(
            f"{bundle.master_path}\n点击试听；按住向外拖拽总轨（及对齐分轨）"
        )
        self.filesExported.emit(bundle.all_paths)
        if auto_spot:
            self.spotBundleRequested.emit(bundle)
        else:
            self.statusMessage.emit(
                f"已生成：{bundle.master_path.name}{stem_txt}（可直接拖拽或按 Enter 插入 REAPER）"
            )

    @Slot(str)
    def _on_worker_failed(self, msg: str) -> None:
        self.bounce_btn.setEnabled(True)
        self.statusMessage.emit(msg)

    @Slot()
    def _toggle_take_preview(self) -> None:
        if self._audio.is_preview_playing(PREVIEW_TAG_PAD_TAKE):
            self._audio.stop_preview(PREVIEW_TAG_PAD_TAKE)
            return
        b = self._latest_bundle
        if b is None or b.master_preview is None:
            return
        self._audio.play_buffer_preview(
            PREVIEW_TAG_PAD_TAKE,
            b.master_preview,
            b.sample_rate,
            loop=False,
        )

    @Slot()
    def _on_take_drag(self) -> None:
        b = self._latest_bundle
        if b is None or not b.master_path.exists():
            return
        targets = b.all_paths if self.export_stems_cb.isChecked() else [b.master_path]
        start_files_drag(self.take_pill, targets)

    @Slot()
    def spot_or_bounce_to_reaper(self) -> None:
        if self.live_rec_btn.isChecked():
            self.live_rec_btn.setChecked(False)
            if self._latest_bundle is not None:
                self.spotBundleRequested.emit(self._latest_bundle)
            return
        if self._latest_bundle is not None and self._latest_bundle.master_path.exists():
            self.spotBundleRequested.emit(self._latest_bundle)
            return
        if self._mixer.looper.has_trajectory:
            self.trigger_trajectory_bounce(auto_spot=True)
            return
        self.statusMessage.emit("请先录制轨迹烘培或执行一次实时内录，再插入 REAPER")
