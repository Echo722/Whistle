"""Sound Lab controls built on unified DragValueControl, MomentumSafeScrollArea & MiniWaveform."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QComboBox,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QWidget,
)

from audiosearch.browser.drag_knob import DragValueControl, parse_physical_number
from audiosearch.browser.theme import mono_font

# Semantic accent palette (applied delicately when modified from default, matching main transport)
ACCENT_AUDIO = "#D97757"  # Identical Whistle terracotta on audio layers (matches main transport!)
ACCENT_PERFORM = "#D97757"  # Whistle terracotta for XY Pad engine macros & primary CTA
ACCENT_FX = "#64ACC0"  # Calm studio cyan-teal for modified FX static parameters
ACCENT_MOD = "#DFAC5A"  # Warm gold for active gesture modulation depth
ACCENT_LOOP = "#73B892"  # Mint jade for seamless loop / crossfade controls


class LabRotaryKnob(DragValueControl):
    """Sound Lab rotary knob sharing 100% of DragValueControl's visual & interaction engine."""

    def __init__(
        self,
        label: str,
        *,
        minimum: float,
        maximum: float,
        default: float,
        value_format: Callable[[float], str],
        edit_format: Callable[[float], str] | None = None,
        parse_input: Callable[[str], float | None] | None = None,
        bipolar_origin: float | None = None,
        drag_range_px: float = 150.0,
        wheel_step: float = 1.0,
        decimals: int = 2,
        allow_kilo_suffix: bool = False,
        accent_color: str = ACCENT_PERFORM,
        theme_tint: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            label,
            minimum=minimum,
            maximum=maximum,
            default=default,
            value_format=value_format,
            edit_format=edit_format,
            parse_input=parse_input,
            bipolar_origin=bipolar_origin,
            drag_range_px=drag_range_px,
            wheel_step=wheel_step,
            decimals=decimals,
            allow_kilo_suffix=allow_kilo_suffix,
            accent_color=accent_color,
            flexible_width=True,
            theme_tint=theme_tint,
            parent=parent,
        )


ParamBarSlider = LabRotaryKnob


class MomentumSafeScrollArea(QScrollArea):
    """ScrollArea tracking active scroll momentum so passing knobs don't hijack mid-scroll wheel."""

    MOMENTUM_WINDOW_SEC = 0.42

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._last_scroll_ts: float = 0.0
        self.verticalScrollBar().valueChanged.connect(self._mark_scrolled)

    def _mark_scrolled(self, _val: int = 0) -> None:
        self._last_scroll_ts = time.monotonic()

    def is_actively_scrolling(self) -> bool:
        vbar = self.verticalScrollBar()
        if vbar is None or vbar.maximum() <= 0:
            return False
        return (time.monotonic() - self._last_scroll_ts) < self.MOMENTUM_WINDOW_SEC

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        vbar = self.verticalScrollBar()
        if vbar is not None and vbar.maximum() > 0:
            self._last_scroll_ts = time.monotonic()
        super().wheelEvent(event)


def make_mini_btn(
    text: str,
    *,
    width: int = 26,
    height: int = 22,
    checkable: bool = False,
    role: str = "neutral",
    tooltip: str = "",
    parent: QWidget | None = None,
) -> QPushButton:
    """Create a compact micro button that auto-expands with font metrics and never clips glyphs."""
    btn = QPushButton(text, parent)
    btn.setCheckable(checkable)
    btn.setMinimumWidth(width)
    btn.setFixedHeight(height)
    btn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    if tooltip:
        btn.setToolTip(tooltip)

    if role == "solo":
        checked_qss = (
            "QPushButton:checked { background: #4A3B18; border: 1px solid #D4A23A;"
            " color: #FFE08A; }"
        )
    elif role == "mute":
        checked_qss = (
            "QPushButton:checked { background: #4C2020; border: 1px solid #C85252;"
            " color: #FFA0A0; }"
        )
    elif role == "ghost":
        checked_qss = (
            "QPushButton:checked { background: #382822; border: 1px solid #9E553D;"
            " color: #F0A387; }"
        )
    else:
        checked_qss = (
            "QPushButton:checked { background: #3D2921; border: 1px solid #C46545;"
            " color: #F4AD93; }"
        )

    base_bg = "transparent" if role == "ghost" else "#262420"
    base_bd = "transparent" if role == "ghost" else "#3D3A34"
    pad_h = 3 if len(text) <= 1 else 5
    btn.setStyleSheet(
        f"QPushButton {{ background: {base_bg}; border: 1px solid {base_bd};"
        f" border-radius: 4px; padding: 0px {pad_h}px; margin: 0px;"
        " color: #B5AFA4; font-size: 11px; font-weight: 700; }"
        "QPushButton:hover { background: #33302B; border-color: #59544C; color: #F2EFE9; }"
        "QPushButton:disabled { background: #1D1C19; border-color: #2B2925; color: #55514B; }"
        + checked_qss
    )
    return btn


class ScrollSafeComboBox(QComboBox):
    """ComboBox that fits its longest option text, draws a clear chevron, and ignores wheel."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.setStyleSheet(
            "QComboBox { background: #262420; border: 1px solid #3B3832; border-radius: 6px;"
            " padding: 2px 19px 2px 7px; color: #E6E2DA; }"
            "QComboBox:hover { background: #302E29; border-color: #565149; }"
            "QComboBox:disabled { background: #1B1A18; border-color: #2B2925; color: #5E5A53; }"
            "QComboBox::drop-down { border: none; width: 16px; }"
        )

    def sizeHint(self) -> QSize:
        sh = super().sizeHint()
        fm = self.fontMetrics()
        max_txt = 0
        for i in range(self.count()):
            max_txt = max(max_txt, fm.horizontalAdvance(self.itemText(i)))
        needed_w = max(sh.width(), max_txt + 30)
        return QSize(needed_w, max(26, sh.height()))

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if self.view().isVisible():
            super().wheelEvent(event)
            return
        event.ignore()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx = float(self.width()) - 10.0
        cy = float(self.height()) * 0.52
        col = QColor("#9C968C") if self.isEnabled() else QColor("#55514B")
        path = QPainterPath()
        path.moveTo(cx - 3.2, cy - 1.6)
        path.lineTo(cx, cy + 1.8)
        path.lineTo(cx + 3.2, cy - 1.6)
        p.setPen(QPen(col, 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        p.end()


class MiniClipWaveform(QWidget):
    """Zero-I/O embedded waveform strip showing clip contour, reverse mirror, and live playhead."""

    clicked = Signal()

    def __init__(self, *, height: int = 28, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(height)
        self.setMinimumWidth(60)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAcceptDrops(False)

        self._peaks_min: np.ndarray | None = None
        self._peaks_max: np.ndarray | None = None
        self._duration_sec: float = 0.0
        self._from_sustain: bool = False
        self._reversed: bool = False
        self._muted: bool = False
        self._playhead_norm: float | None = None
        self._grain_norms: tuple[float, ...] = ()
        self._flash_strength: float = 0.0

    def clear_clip(self) -> None:
        self._peaks_min = None
        self._peaks_max = None
        self._duration_sec = 0.0
        self._from_sustain = False
        self._playhead_norm = None
        self._grain_norms = ()
        self._flash_strength = 0.0
        self.update()

    def set_clip_audio(
        self,
        audio: np.ndarray | None,
        sample_rate: int,
        *,
        from_sustain: bool = False,
        reversed_flag: bool = False,
        muted: bool = False,
    ) -> None:
        if audio is None or audio.size == 0 or sample_rate <= 0:
            self.clear_clip()
            return
        n = int(audio.shape[0])
        self._duration_sec = n / float(sample_rate)
        self._from_sustain = bool(from_sustain)
        self._reversed = bool(reversed_flag)
        self._muted = bool(muted)

        max_samples = 24000
        stride = max(1, n // max_samples)
        sub = audio[::stride]
        mono_min = np.min(sub, axis=1) if sub.ndim == 2 else sub
        mono_max = np.max(sub, axis=1) if sub.ndim == 2 else sub

        buckets = min(140, max(24, int(mono_max.shape[0])))
        splits_min = np.array_split(mono_min, buckets)
        splits_max = np.array_split(mono_max, buckets)
        p_min = np.array(
            [float(np.min(b)) if b.size else 0.0 for b in splits_min], dtype=np.float32
        )
        p_max = np.array(
            [float(np.max(b)) if b.size else 0.0 for b in splits_max], dtype=np.float32
        )

        peak_abs = max(float(np.max(np.abs(p_min))), float(np.max(np.abs(p_max))), 1e-4)
        vis_gain = min(2.8, 0.92 / peak_abs) if peak_abs < 0.35 else (0.95 / max(1.0, peak_abs))
        self._peaks_min = np.clip(p_min * vis_gain, -1.0, 1.0)
        self._peaks_max = np.clip(p_max * vis_gain, -1.0, 1.0)
        self.update()

    def set_state_flags(self, *, reversed_flag: bool, muted: bool) -> None:
        r_flag = bool(reversed_flag)
        m_flag = bool(muted)
        if r_flag != self._reversed or m_flag != self._muted:
            self._reversed = r_flag
            self._muted = m_flag
            self.update()

    def set_live_telemetry(
        self,
        playhead_norm: float | None,
        grain_norms: Sequence[float] = (),
        *,
        flash: float = 0.0,
    ) -> None:
        ph = (
            max(0.0, min(1.0, float(playhead_norm)))
            if (playhead_norm is not None and playhead_norm >= 0.0)
            else None
        )
        gr = tuple(max(0.0, min(1.0, float(g))) for g in grain_norms if g >= 0.0)
        fl = max(0.0, min(1.0, float(flash)))
        if (
            ph == self._playhead_norm
            and gr == self._grain_norms
            and abs(fl - self._flash_strength) < 0.03
        ):
            return
        self._playhead_norm = ph
        self._grain_norms = gr
        self._flash_strength = fl
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        h = float(self.height())
        r = QRectF(0.5, 0.5, max(8.0, w - 1.0), max(8.0, h - 1.0))

        bg = QColor("#151412")
        bd = QColor("#2F2D28")
        if self._flash_strength > 0.05 and not self._muted:
            bd = QColor(
                int(47 + 168 * self._flash_strength),
                int(45 + 110 * self._flash_strength),
                int(40 + 56 * self._flash_strength),
            )
        p.setPen(QPen(bd, 1.0))
        p.setBrush(bg)
        p.drawRoundedRect(r, 4.5, 4.5)

        if self._peaks_max is None or self._peaks_min is None or self._peaks_max.size == 0:
            p.end()
            return

        inner = r.adjusted(3.0, 2.5, -3.0, -2.5)
        mid_y = inner.center().y()
        half_h = inner.height() * 0.47

        p.setPen(QPen(QColor("#262420"), 1.0))
        p.drawLine(QPointF(inner.left(), mid_y), QPointF(inner.right(), mid_y))

        p_min = self._peaks_min[::-1] if self._reversed else self._peaks_min
        p_max = self._peaks_max[::-1] if self._reversed else self._peaks_max
        cnt = int(p_max.size)
        step_x = inner.width() / max(1, cnt)
        bar_w = max(1.0, min(2.3, step_x * 0.76))

        if self._muted:
            wave_col = QColor("#4C4942")
        elif self._from_sustain:
            wave_col = QColor(ACCENT_LOOP)
        else:
            wave_col = QColor("#D89B60")
        p.setPen(QPen(wave_col, bar_w))

        for i in range(cnt):
            x_px = inner.left() + (i + 0.5) * step_x
            y_top = mid_y - float(p_max[i]) * half_h
            y_bot = mid_y - float(p_min[i]) * half_h
            if abs(y_bot - y_top) < 1.2:
                y_top = mid_y - 0.6
                y_bot = mid_y + 0.6
            p.drawLine(QPointF(x_px, y_top), QPointF(x_px, y_bot))

        if self._grain_norms and not self._muted:
            p.setPen(QPen(QColor(255, 206, 148, 195), 1.3))
            for g_u in self._grain_norms:
                gx = inner.left() + g_u * inner.width()
                p.drawLine(QPointF(gx, inner.top() + 1.0), QPointF(gx, inner.bottom() - 1.0))

        if self._playhead_norm is not None and not self._muted:
            px = inner.left() + self._playhead_norm * inner.width()
            p.setPen(QPen(QColor("#FFF0DC"), 1.7))
            p.drawLine(QPointF(px, inner.top()), QPointF(px, inner.bottom()))

        p.setFont(mono_font(7))
        if self._reversed:
            p.setPen(QColor("#D89B60"))
            p.drawText(
                inner.adjusted(2.0, 0.0, -2.0, 0.0),
                Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
                "⇄",
            )
        tag_txt = (
            f"∞ {self._duration_sec:.1f}s"
            if self._from_sustain
            else f"{self._duration_sec:.2f}s"
        )
        p.setPen(QColor(ACCENT_LOOP) if self._from_sustain else QColor("#9C968C"))
        p.drawText(
            inner.adjusted(2.0, 0.0, -2.0, 0.0),
            Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight,
            tag_txt,
        )
        p.end()


def is_lab_inline_editor_active(root: QObject | None) -> bool:
    """Return True if any QLineEdit inside ``root`` currently holds keyboard focus."""
    from PySide6.QtWidgets import QApplication

    fw = QApplication.focusWidget()
    if not isinstance(fw, QLineEdit):
        return False
    if root is None:
        return True
    cur: QObject | None = fw
    while cur is not None:
        if cur is root:
            return True
        cur = cur.parent()
    return False


__all__ = [
    "ACCENT_AUDIO",
    "ACCENT_FX",
    "ACCENT_LOOP",
    "ACCENT_MOD",
    "ACCENT_PERFORM",
    "LabRotaryKnob",
    "MiniClipWaveform",
    "MomentumSafeScrollArea",
    "ParamBarSlider",
    "ScrollSafeComboBox",
    "is_lab_inline_editor_active",
    "make_mini_btn",
    "parse_physical_number",
]
