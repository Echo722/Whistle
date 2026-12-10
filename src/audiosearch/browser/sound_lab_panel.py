"""Unified Sound Lab panel hosting [⟳ 延展/Loop] and [✦ XY画板] in Docked or Tear-off mode."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6.QtCore import Signal, Slot
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QMenu,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from audiosearch.browser.pad_controller import SoundLabAudioController
from audiosearch.browser.pad_tab import PadTabWidget
from audiosearch.browser.runtime_paths import default_data_dir
from audiosearch.browser.sustain_tab import SustainTabWidget

TAB_SUSTAIN = "sustain"
TAB_PAD = "pad"


class SoundLabPanel(QFrame):
    """Unified container switching between Sustain/Seamless Loop and XY Pad Lab."""

    tabChanged = Signal(str)  # "sustain" | "pad"
    popoutToggleRequested = Signal()
    closePanelRequested = Signal()
    exportDirChanged = Signal(str)
    statusMessage = Signal(str)

    def __init__(
        self,
        audio_ctrl: SoundLabAudioController,
        *,
        initial_export_dir: str = "",
        export_stems_default: bool = True,
        auto_trim_default: bool = True,
        resolve_file_ids_cb: Callable[
            [list[int]], list[tuple[int | None, Path, tuple[float, float] | None]]
        ],
        current_selection_cb: Callable[
            [], tuple[int | None, Path | None, tuple[float, float] | None]
        ],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("soundLabPanel")
        self.setStyleSheet(
            "QFrame#soundLabPanel { background: #1F1E1B; border-left: 1px solid #34322E; }"
        )
        self._audio = audio_ctrl
        self._custom_export_dir = str(initial_export_dir or "").strip()
        self._floating = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Header Strip
        header = QFrame(self)
        header.setObjectName("soundLabHeader")
        header.setStyleSheet(
            "QFrame#soundLabHeader { background: #1B1A18; border-bottom: 1px solid #34322E; }"
        )
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(8, 6, 8, 6)
        h_lay.setSpacing(6)

        seg = QFrame(header)
        seg.setObjectName("segTrack")
        seg_lay = QHBoxLayout(seg)
        seg_lay.setContentsMargins(2, 2, 2, 2)
        seg_lay.setSpacing(2)

        self._tab_group = QButtonGroup(self)
        self._tab_group.setExclusive(True)
        self.btn_tab_sustain = QPushButton("⟳ 延展 / Loop")
        self.btn_tab_sustain.setCheckable(True)
        self.btn_tab_sustain.setProperty("variant", "seg")
        self.btn_tab_sustain.setToolTip("稳态纹理提取、定长延展与真·无缝循环生成 (F3)")

        self.btn_tab_pad = QPushButton("✦ XY 画板")
        self.btn_tab_pad.setCheckable(True)
        self.btn_tab_pad.setProperty("variant", "seg")
        self.btn_tab_pad.setToolTip("手势运动学多层演奏、轨迹循环与总轨+分轨烘培 (F4)")

        self._tab_group.addButton(self.btn_tab_sustain, 0)
        self._tab_group.addButton(self.btn_tab_pad, 1)
        self.btn_tab_pad.setChecked(True)
        seg_lay.addWidget(self.btn_tab_sustain)
        seg_lay.addWidget(self.btn_tab_pad)

        self.export_dir_btn = QPushButton("导出目录 ▾")
        self.export_dir_btn.setProperty("variant", "ghost")
        self.export_dir_btn.setProperty("compact", True)
        self._refresh_export_tooltip()

        self.popout_btn = QPushButton("↗ 弹出")
        self.popout_btn.setProperty("variant", "chip")
        self.popout_btn.setProperty("compact", True)
        self.popout_btn.setToolTip("弹出为独立副窗（可拖至副屏或拉宽展开三栏工作台，不断音）")

        self.close_btn = QPushButton("×")
        self.close_btn.setFixedWidth(26)
        self.close_btn.setProperty("variant", "ghost")
        self.close_btn.setProperty("compact", True)
        self.close_btn.setToolTip("收起声音设计台")

        h_lay.addWidget(seg)
        h_lay.addStretch(1)
        h_lay.addWidget(self.export_dir_btn)
        h_lay.addWidget(self.popout_btn)
        h_lay.addWidget(self.close_btn)
        root.addWidget(header)

        # Body Stack
        self.stack = QStackedWidget(self)
        self.sustain_tab = SustainTabWidget(
            self._audio,
            self.resolve_export_root,
            self.stack,
        )
        self.pad_tab = PadTabWidget(
            self._audio,
            export_dir_provider=self.resolve_export_root,
            resolve_file_ids_cb=resolve_file_ids_cb,
            current_selection_cb=current_selection_cb,
            export_stems_default=export_stems_default,
            auto_trim_default=auto_trim_default,
            parent=self.stack,
        )
        self.stack.addWidget(self.sustain_tab)
        self.stack.addWidget(self.pad_tab)
        self.stack.setCurrentWidget(self.pad_tab)
        root.addWidget(self.stack, 1)

        # Wire header & internal Sustain -> Pad pipe
        self._tab_group.idClicked.connect(self._on_tab_clicked)
        self.export_dir_btn.clicked.connect(self._open_export_dir_menu)
        self.popout_btn.clicked.connect(self.popoutToggleRequested.emit)
        self.close_btn.clicked.connect(self.closePanelRequested.emit)

        self.sustain_tab.sendBufferToPadRequested.connect(self._on_sustain_buffer_to_pad)
        self.sustain_tab.statusMessage.connect(self.statusMessage.emit)
        self.pad_tab.statusMessage.connect(self.statusMessage.emit)

    @property
    def current_tab(self) -> str:
        return TAB_SUSTAIN if self.stack.currentWidget() is self.sustain_tab else TAB_PAD

    @property
    def custom_export_dir(self) -> str:
        return self._custom_export_dir

    @property
    def is_floating(self) -> bool:
        return self._floating

    def set_floating_mode(self, floating: bool) -> None:
        self._floating = bool(floating)
        if self._floating:
            self.popout_btn.setText("↙ 收回停靠")
            self.popout_btn.setToolTip("收回停靠到主界面右侧抽屉（不断音）")
        else:
            self.popout_btn.setText("↗ 弹出")
            self.popout_btn.setToolTip("弹出为独立副窗（可拖至副屏或拉宽展开三栏工作台，不断音）")

    def set_active_tab(self, tab_key: str) -> None:
        is_sus = tab_key == TAB_SUSTAIN
        self.btn_tab_sustain.setChecked(is_sus)
        self.btn_tab_pad.setChecked(not is_sus)
        target = self.sustain_tab if is_sus else self.pad_tab
        if self.stack.currentWidget() is not target:
            self.stack.setCurrentWidget(target)
            self.tabChanged.emit(self.current_tab)

    @Slot(int)
    def _on_tab_clicked(self, idx: int) -> None:
        self.set_active_tab(TAB_SUSTAIN if idx == 0 else TAB_PAD)

    @Slot(int, object, int, str, object)
    def _on_sustain_buffer_to_pad(
        self,
        target_slot: int,
        audio_obj: object,
        sr: int,
        name: str,
        file_id_obj: object,
    ) -> None:
        if not isinstance(audio_obj, np.ndarray):
            return
        fid = int(file_id_obj) if isinstance(file_id_obj, int) else None
        self.pad_tab.receive_sustain_buffer(target_slot, audio_obj, sr, name, file_id=fid)
        self.set_active_tab(TAB_PAD)

    def resolve_export_root(self) -> Path:
        if self._custom_export_dir:
            p = Path(self._custom_export_dir).expanduser().resolve()
            try:
                p.mkdir(parents=True, exist_ok=True)
                return p
            except OSError:
                pass
        default_dir = (default_data_dir() / "exports").expanduser().resolve()
        default_dir.mkdir(parents=True, exist_ok=True)
        return default_dir

    def _refresh_export_tooltip(self) -> None:
        cur = (
            str(Path(self._custom_export_dir).expanduser().resolve())
            if self._custom_export_dir
            else str((default_data_dir() / "exports").expanduser().resolve())
        )
        self.export_dir_btn.setToolTip(f"成品持久化导出目录（不参与临时选区清理）：\n{cur}")

    @Slot()
    def _open_export_dir_menu(self) -> None:
        menu = QMenu(self)
        cur_root = self.resolve_export_root()
        act_open = menu.addAction(f"在资源管理器打开 ({cur_root})")
        act_choose = menu.addAction("更改导出根目录…")
        act_reset = menu.addAction("恢复默认目录 (data/exports)")
        act_reset.setEnabled(bool(self._custom_export_dir))

        chosen = menu.exec(
            self.export_dir_btn.mapToGlobal(self.export_dir_btn.rect().bottomRight())
        )
        if chosen is act_open:
            self._reveal_directory(cur_root)
        elif chosen is act_choose:
            picked = QFileDialog.getExistingDirectory(
                self, "选择声音设计台成品导出根目录", str(cur_root)
            )
            if picked:
                self._custom_export_dir = str(Path(picked))
                self._refresh_export_tooltip()
                self.exportDirChanged.emit(self._custom_export_dir)
                self.statusMessage.emit(f"声音设计台导出目录已设为：{self._custom_export_dir}")
        elif chosen is act_reset:
            self._custom_export_dir = ""
            self._refresh_export_tooltip()
            self.exportDirChanged.emit("")
            self.statusMessage.emit("已恢复默认声音设计台导出目录")

    @staticmethod
    def _reveal_directory(folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(str(folder))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(folder)])
            else:
                subprocess.Popen(["xdg-open", str(folder)])
        except Exception:
            pass

    # ----------------------------------------------------------------- Keyboard Shortcuts
    def handle_space_key(self) -> bool:
        if self.current_tab == TAB_SUSTAIN:
            self.sustain_tab.toggle_preview_result()
            return True
        self.pad_tab.toggle_trajectory_playback()
        return True

    def handle_enter_key(self) -> bool:
        if self.current_tab == TAB_SUSTAIN:
            self.sustain_tab.spot_to_reaper()
            return True
        self.pad_tab.spot_or_bounce_to_reaper()
        return True

    def handle_a_key(self) -> bool:
        if self.current_tab == TAB_SUSTAIN:
            self.sustain_tab.toggle_preview_source()
            return True
        return False

    def apply_ui_scale(self, scale_key: str) -> None:
        self.sustain_tab.apply_ui_scale(scale_key)
        self.pad_tab.apply_ui_scale(scale_key)

    def begin_shutdown(self) -> list[threading.Thread]:
        return [*self.sustain_tab.begin_shutdown(), *self.pad_tab.begin_shutdown()]
