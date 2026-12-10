"""Tear-off non-modal floating window hosting the live SoundLabPanel instance."""

from __future__ import annotations

from PySide6.QtCore import QByteArray, Qt, Signal
from PySide6.QtGui import QCloseEvent, QIcon
from PySide6.QtWidgets import QVBoxLayout, QWidget

from audiosearch.browser.sound_lab_panel import SoundLabPanel


class SoundLabWindow(QWidget):
    """Independent wide-screen window allowing multi-monitor XY Pad & Sustain operation."""

    userClosedWindow = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        app_icon: QIcon | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Whistle · 声音设计台 (延展 Loop & XY 画板)")
        if app_icon is not None and not app_icon.isNull():
            self.setWindowIcon(app_icon)
        self.resize(1240, 760)
        self.setMinimumSize(560, 500)

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)
        self._saved_geometry: QByteArray | None = None
        self._ignore_close_signal = False

    def mount_panel(self, panel: SoundLabPanel) -> None:
        panel.set_floating_mode(True)
        self._layout.addWidget(panel)
        panel.setVisible(True)
        if self._saved_geometry is not None:
            self.restoreGeometry(self._saved_geometry)
        self.show()
        self.raise_()
        self.activateWindow()

    def unmount_panel(self, panel: SoundLabPanel) -> None:
        self._saved_geometry = self.saveGeometry()
        self._layout.removeWidget(panel)
        panel.set_floating_mode(False)
        self._ignore_close_signal = True
        try:
            self.hide()
        finally:
            self._ignore_close_signal = False

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._saved_geometry = self.saveGeometry()
        if not self._ignore_close_signal:
            event.ignore()
            self.userClosedWindow.emit()
            return
        super().closeEvent(event)
