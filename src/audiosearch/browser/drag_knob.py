"""Unified Whistle rotary knob control with drag, wheel, double-click reset & click-to-type."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QLineEdit,
    QMenu,
    QSizePolicy,
    QWidget,
)

from audiosearch.browser import theme

_NUM_RE = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*([a-zA-Z%°]*)\s*$")


def parse_physical_number(
    text: str,
    *,
    allow_kilo_suffix: bool = False,
) -> float | None:
    """Parse user-typed numeric input with optional unit suffix (e.g. ``-6.5dB``, ``3.2k``)."""
    s = str(text or "").strip()
    if not s:
        return None
    m = _NUM_RE.match(s)
    if not m:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    unit = m.group(2).lower()
    if allow_kilo_suffix and unit in ("k", "khz"):
        val *= 1000.0
    return val


def _blend_hex(base_hex: str, accent: QColor, ratio: float) -> QColor:
    b = QColor(base_hex)
    u = max(0.0, min(1.0, float(ratio)))
    return QColor(
        int(round(b.red() * (1.0 - u) + accent.red() * u)),
        int(round(b.green() * (1.0 - u) + accent.green() * u)),
        int(round(b.blue() * (1.0 - u) + accent.blue() * u)),
    )


class _InlineKnobEdit(QLineEdit):
    """Embedded numeric input inside DragValueControl (Enter commits, Esc cancels, 2x resets)."""

    committed = Signal(str)
    cancelled = Signal()
    doubleClickReset = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("inlineParamEditor")
        self._done = False
        self._opened_at = 0.0
        self._user_typed = False
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet(
            "QLineEdit { background: #181715; border: 1px solid #D97757; border-radius: 7px;"
            " padding: 0px 5px; margin: 0px; color: #FFFFFF;"
            " selection-background-color: #C46545; selection-color: #FFFFFF; }"
        )
        self.textEdited.connect(self._on_text_edited)

    def _on_text_edited(self, _txt: str) -> None:
        self._user_typed = True

    def begin(self, initial_text: str, mono_pt: int) -> None:
        self._done = False
        self._user_typed = False
        self._opened_at = time.monotonic()
        font = QFont("Consolas", mono_pt)
        if not font.exactMatch():
            font.setStyleHint(QFont.StyleHint.Monospace)
        self.setFont(font)
        pw = self.parentWidget()
        if pw is not None:
            self.setGeometry(0, 0, pw.width(), pw.height())
        self.setText(initial_text)
        self.show()
        self.raise_()
        top_win = self.window()
        if top_win is not None and not top_win.isActiveWindow():
            top_win.activateWindow()
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.selectAll()

    def cancel_silently(self) -> None:
        self._done = True
        self.hide()

    def _is_rapid_second_click(self) -> bool:
        if self._user_typed:
            return False
        app = QApplication.instance()
        dbl_sec = (app.doubleClickInterval() / 1000.0) if app is not None else 0.4
        return (time.monotonic() - self._opened_at) <= max(0.35, dbl_sec)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._is_rapid_second_click():
            self._done = True
            self.hide()
            self.doubleClickReset.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and not self._user_typed:
            self._done = True
            self.hide()
            self.doubleClickReset.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        key = event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._finish_commit()
            event.accept()
            return
        if key == Qt.Key.Key_Escape:
            self._done = True
            self.hide()
            self.cancelled.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: ANN001, N802
        super().focusOutEvent(event)
        if not self._done and self.isVisible():
            self._finish_commit()

    def _finish_commit(self) -> None:
        if self._done:
            return
        self._done = True
        txt = self.text()
        self.hide()
        self.committed.emit(txt)


class DragValueControl(QWidget):
    """Unified Whistle rotary knob + numeric readout used across Main Transport and Sound Lab.

    - Drag vertically or horizontally (>= 3 px): smooth relative turning (Shift/Ctrl for 0.1x fine).
    - Single-click (without drag): inline manual numeric input right inside the knob capsule.
    - Double-click / Alt+Click / Middle-Click / Right-Click -> Reset: reset to default value.
    - Mouse wheel: directly steps value (Shift/Ctrl for 0.1x fine); yields automatically if an
      enclosing ``MomentumSafeScrollArea`` is in the middle of an active page scroll.
    """

    valueChanged = Signal(float)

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
        accent_color: str = "#D97757",
        flexible_width: bool = False,
        theme_tint: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._label = str(label)
        self._minimum = float(minimum)
        self._maximum = float(maximum)
        self._default = max(self._minimum, min(float(default), self._maximum))
        self._value_format = value_format
        self._edit_format = edit_format
        self._parse_input = parse_input
        self._bipolar_origin = bipolar_origin
        self._drag_range_px = max(20.0, float(drag_range_px))
        self._wheel_step = float(wheel_step)
        self._decimals = max(0, int(decimals))
        self._allow_kilo = bool(allow_kilo_suffix)
        self._accent_hex = str(accent_color or "#D97757").upper()
        self._accent = QColor(self._accent_hex)
        self._flexible_width = bool(flexible_width)
        self._theme_tint = bool(theme_tint)
        self._muted_visual = False

        self._value = self._round_value(self._default)
        self._acc_value = self._value
        self._pressing = False
        self._dragging = False
        self._suppress_release_edit = False
        self._hovered = False
        self._press_x = 0.0
        self._press_y = 0.0
        self._last_x = 0.0
        self._last_y = 0.0

        spec = theme.ui_scale_spec()
        self._scale = spec.scale
        self._hint_size = QSize(spec.knob_w, spec.knob_h)
        self._mono_pt = spec.mono_pt

        self.setFocusPolicy(
            Qt.FocusPolicy.TabFocus if self._flexible_width else Qt.FocusPolicy.NoFocus
        )
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._apply_size_constraints(spec)
        self.setToolTip(
            f"{self._label}：拖动旋钮无极调节（Shift/Ctrl 微调），单击直接手输数值，"
            "滚轮微调，双击或 Alt+单击重置"
        )

        self._editor = _InlineKnobEdit(self)
        self._editor.hide()
        self._editor.committed.connect(self._on_inline_committed)
        self._editor.cancelled.connect(self._on_inline_cancelled)
        self._editor.doubleClickReset.connect(self._on_double_click_reset)

    def _apply_size_constraints(self, spec: theme.UiScaleSpec) -> None:
        self.setFixedHeight(spec.knob_h)
        if self._flexible_width:
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self.setMinimumWidth(max(88, spec.knob_w - 10))
            self.setMaximumWidth(int(round(spec.knob_w * 1.22)))
        else:
            self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            self.setMinimumSize(spec.knob_w - 6, spec.knob_h)
            self.setMaximumWidth(spec.knob_w + 10)

    def sizeHint(self) -> QSize:
        return QSize(self._hint_size)

    def minimumSizeHint(self) -> QSize:
        min_w = max(82, self._hint_size.width() - (22 if self._flexible_width else 8))
        return QSize(min_w, self._hint_size.height())

    def apply_ui_scale(self, scale_key: str) -> None:
        spec = theme.ui_scale_spec(scale_key)
        self._scale = spec.scale
        self._hint_size = QSize(spec.knob_w, spec.knob_h)
        self._mono_pt = spec.mono_pt
        self._apply_size_constraints(spec)
        if self._editor.isVisible():
            self._editor.setGeometry(0, 0, self.width(), self.height())
        self.updateGeometry()
        self.update()

    def set_accent_color(self, color_hex: str) -> None:
        self._accent_hex = str(color_hex or "#D97757").upper()
        self._accent = QColor(self._accent_hex)
        self.update()

    def set_default(self, default_val: float) -> None:
        self._default = max(self._minimum, min(float(default_val), self._maximum))
        self.setToolTip(
            f"{self._label}：拖动旋钮无极调节（Shift/Ctrl 微调），单击直接手输数值，"
            "滚轮微调，双击或 Alt+单击重置"
        )
        self.update()

    def set_theme_tint(self, enabled: bool) -> None:
        flag = bool(enabled)
        if flag != self._theme_tint:
            self._theme_tint = flag
            self.update()

    def set_label(self, label: str) -> None:
        self._label = str(label)
        self.update()

    def set_muted_visual(self, muted: bool) -> None:
        flag = bool(muted)
        if flag != self._muted_visual:
            self._muted_visual = flag
            self.update()

    def is_editing(self) -> bool:
        return self._editor.isVisible()

    def value(self) -> float:
        return self._value

    def setValue(self, val: float) -> None:  # noqa: N802
        self._set_value_internal(val, sync_acc=True)

    def set_value_and_emit(self, val: float) -> None:
        self._set_value_internal(val, sync_acc=True)

    def reset(self) -> None:
        self.setValue(self._default)

    def start_inline_edit(self) -> None:
        """Open inline numeric text box directly inside the rotary capsule."""
        if not self.isEnabled():
            return
        if self._edit_format is not None:
            init_txt = self._edit_format(self._value)
        else:
            fmt = f"{{:.{self._decimals}f}}" if self._decimals > 0 else "{:.0f}"
            init_txt = fmt.format(self._value)
        self._editor.begin(init_txt, self._mono_pt)
        self.update()

    def submit_text(self, raw_text: str) -> bool:
        """Parse and apply ``raw_text``; returns True if valid."""
        if self._parse_input is not None:
            parsed = self._parse_input(raw_text)
        else:
            parsed = parse_physical_number(raw_text, allow_kilo_suffix=self._allow_kilo)
        if parsed is None:
            self.update()
            return False
        self._set_value_internal(parsed, sync_acc=True)
        return True

    def _on_inline_committed(self, txt: str) -> None:
        self.submit_text(txt)
        self.update()

    def _on_inline_cancelled(self) -> None:
        self.update()

    def _on_double_click_reset(self) -> None:
        self._pressing = False
        self._dragging = False
        self._suppress_release_edit = True
        self.reset()
        self.update()

    def _round_value(self, val: float) -> float:
        clamped = max(self._minimum, min(float(val), self._maximum))
        rounded = round(clamped, self._decimals)
        return 0.0 if abs(rounded) < (10.0 ** (-self._decimals - 2)) else rounded

    def _set_value_internal(self, val: float, *, sync_acc: bool) -> None:
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return
        if not math.isfinite(fval):
            return
        clamped_raw = max(self._minimum, min(fval, self._maximum))
        if sync_acc:
            self._acc_value = clamped_raw
        rounded = self._round_value(clamped_raw)
        if abs(rounded - self._value) <= 1e-9:
            self.update()
            return
        self._value = rounded
        self.update()
        self.valueChanged.emit(self._value)

    def _is_modified(self) -> bool:
        return abs(self._value - self._default) > 1e-4

    def _enclosing_scroll_is_active(self) -> bool:
        cur = self.parentWidget()
        while cur is not None:
            checker = getattr(cur, "is_actively_scrolling", None)
            if callable(checker) and bool(checker()):
                return True
            cur = cur.parentWidget()
        return False

    def resizeEvent(self, event) -> None:  # noqa: ANN001, N802
        super().resizeEvent(event)
        if self._editor.isVisible():
            self._editor.setGeometry(0, 0, self.width(), self.height())

    def enterEvent(self, event) -> None:  # noqa: ANN001, N802
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: ANN001, N802
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_F2):
            self.start_inline_edit()
            event.accept()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if not self.isEnabled():
            super().mousePressEvent(event)
            return
        self._suppress_release_edit = False
        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton
            and bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
        ):
            self._pressing = False
            self._dragging = False
            self._editor.cancel_silently()
            self.reset()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressing = True
            self._dragging = False
            self._press_x = float(event.position().x())
            self._press_y = float(event.position().y())
            self._last_x = self._press_x
            self._last_y = self._press_y
            self._acc_value = self._value
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._pressing and bool(event.buttons() & Qt.MouseButton.LeftButton):
            cur_x = float(event.position().x())
            cur_y = float(event.position().y())
            if not self._dragging:
                if math.hypot(cur_x - self._press_x, cur_y - self._press_y) < 3.0:
                    event.accept()
                    return
                self._dragging = True
                self.setCursor(Qt.CursorShape.SizeVerCursor)
            dx = cur_x - self._last_x
            dy = self._last_y - cur_y
            self._last_x = cur_x
            self._last_y = cur_y
            delta_px = dy if abs(dy) >= abs(dx) else dx
            scale = (self._maximum - self._minimum) / self._drag_range_px
            if event.modifiers() & (
                Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier
            ):
                scale *= 0.1
            self._acc_value = max(
                self._minimum, min(self._acc_value + delta_px * scale, self._maximum)
            )
            self._set_value_internal(self._acc_value, sync_acc=False)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            if self._suppress_release_edit:
                self._suppress_release_edit = False
                self._pressing = False
                self._dragging = False
                self.setCursor(Qt.CursorShape.PointingHandCursor)
                self.update()
                event.accept()
                return
            if self._pressing:
                was_dragging = self._dragging
                self._pressing = False
                self._dragging = False
                self.setCursor(Qt.CursorShape.PointingHandCursor)
                self.update()
                if not was_dragging:
                    self.start_inline_edit()
                event.accept()
                return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressing = False
            self._dragging = False
            self._suppress_release_edit = True
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self._editor.cancel_silently()
            self.reset()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if not self.isEnabled():
            event.ignore()
            return
        mods = event.modifiers()
        has_mod = bool(
            mods & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier)
        )
        # Yield to ongoing page scroll momentum inside scrollable racks unless modifier is held
        if not has_mod and not self._dragging and self._enclosing_scroll_is_active():
            event.ignore()
            return
        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta == 0:
            event.ignore()
            return
        steps = delta / 120.0
        step = self._wheel_step
        if has_mod:
            step *= 0.1
        self._acc_value = max(
            self._minimum, min(self._acc_value + steps * step, self._maximum)
        )
        self._set_value_internal(self._acc_value, sync_acc=False)
        event.accept()

    def contextMenuEvent(self, event) -> None:  # noqa: ANN001, N802
        menu = QMenu(self)
        act_edit = menu.addAction("手动输入数值 (单击)")
        act_reset = menu.addAction(
            f"重置 {self._label} ({self._value_format(self._default)}) [双击 / Alt+单击]"
        )
        chosen = menu.exec(event.globalPos())
        if chosen is act_edit:
            self.start_inline_edit()
        elif chosen is act_reset:
            self.reset()

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(0.5, 0.5, max(12.0, self.width() - 1.0), max(12.0, self.height() - 1.0))
        enabled = self.isEnabled()
        dim = (not enabled) or self._muted_visual
        modified = self._is_modified()
        acc = self._accent
        is_terracotta = self._accent_hex == "#D97757"

        if dim:
            border = QColor("#2B2925")
            bg = QColor("#1D1C19")
        elif self._dragging:
            border = acc
            bg = QColor("#382822") if is_terracotta else _blend_hex("#272622", acc, 0.22)
        elif modified:
            border = QColor("#8A4C38") if is_terracotta else _blend_hex("#2B2A26", acc, 0.56)
            bg = QColor("#382822") if is_terracotta else _blend_hex("#272622", acc, 0.18)
        elif self._theme_tint:
            if self._hovered and enabled:
                border = _blend_hex("#47443D", acc, 0.48)
                bg = _blend_hex("#2E2C28", acc, 0.14)
            else:
                border = _blend_hex("#3A3731", acc, 0.36)
                bg = _blend_hex("#282723", acc, 0.10)
        elif self._hovered and enabled:
            border = QColor("#524E47")
            bg = QColor("#33312C")
        else:
            border = QColor("#3D3A34")
            bg = QColor("#2B2A26")

        painter.setPen(QPen(border, 1.0))
        painter.setBrush(bg)
        painter.drawRoundedRect(rect, 7.0, 7.0)

        # Rotary arc on left (270 deg sweep starting at 225 deg).
        knob_size = max(16.0, min(22.0, 18.0 * self._scale))
        kx = 5.0
        ky = (self.height() - knob_size) / 2.0
        arc_rect = QRectF(kx, ky, knob_size, knob_size)
        span = max(self._maximum - self._minimum, 1e-9)
        norm = max(0.0, min(1.0, (self._value - self._minimum) / span))

        painter.setBrush(Qt.BrushStyle.NoBrush)
        track_col = (
            QColor("#33312C")
            if dim
            else (_blend_hex("#3F3D37", acc, 0.16) if self._theme_tint else QColor("#45423B"))
        )
        painter.setPen(
            QPen(track_col, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        )
        painter.drawArc(arc_rect, 225 * 16, -270 * 16)

        if dim:
            arc_accent = QColor("#5A564E")
        elif modified or self._dragging:
            arc_accent = acc
        elif self._theme_tint:
            arc_accent = _blend_hex("#9E998F", acc, 0.85)
        else:
            arc_accent = QColor("#A5A096")

        # Only draw active colored arc when modified/dragging (or explicit theme_tint),
        # so default untouched knobs stay calm and clean like 变调 0.0 st / 变速 1.00x!
        if (modified or self._dragging or self._theme_tint) and not dim:
            origin_val = (
                self._bipolar_origin
                if self._bipolar_origin is not None
                else (None if self._theme_tint else self._default)
            )
            if origin_val is not None and self._minimum <= origin_val <= self._maximum:
                orig_norm = (origin_val - self._minimum) / span
                start_deg = 225.0 - orig_norm * 270.0
                span_deg = -(norm - orig_norm) * 270.0
                if abs(span_deg) >= 1.0:
                    painter.setPen(
                        QPen(arc_accent, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
                    )
                    painter.drawArc(
                        arc_rect, int(round(start_deg * 16)), int(round(span_deg * 16))
                    )
            else:
                span_deg = -norm * 270.0
                if self._theme_tint and abs(span_deg) < 8.0:
                    span_deg = -8.0
                if abs(span_deg) >= 1.0:
                    painter.setPen(
                        QPen(arc_accent, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
                    )
                    painter.drawArc(arc_rect, 225 * 16, int(round(span_deg * 16)))

        # Needle dot/line from knob center.
        angle_rad = math.radians(225.0 - norm * 270.0)
        cx, cy = arc_rect.center().x(), arc_rect.center().y()
        r_inner = 2.0
        r_outer = knob_size * 0.42
        needle_col = QColor("#6E6960") if dim else QColor("#ECE9E2")
        painter.setPen(
            QPen(needle_col, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        )
        painter.drawLine(
            QPointF(cx + r_inner * math.cos(angle_rad), cy - r_inner * math.sin(angle_rad)),
            QPointF(cx + r_outer * math.cos(angle_rad), cy - r_outer * math.sin(angle_rad)),
        )

        # Text readout on right (identical typography across Main Window and Sound Lab).
        h = float(self.height())
        top_h = max(10.0, h * 0.40)
        bot_y = max(10.0, h * 0.39)
        bot_h = max(12.0, h - bot_y - 1.0)
        text_x = int(kx + knob_size + 6)
        text_w = max(10, self.width() - text_x - 6)

        label_font = QFont(self.font())
        label_font.setPixelSize(max(9, min(12, int(round(10 * self._scale)))))
        painter.setFont(label_font)
        elided_lbl = QFontMetrics(label_font).elidedText(
            self._label, Qt.TextElideMode.ElideRight, text_w
        )
        painter.setPen(QColor("#5C5851") if dim else QColor("#736E66"))
        painter.drawText(
            QRectF(text_x, 1.5, text_w, top_h),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            elided_lbl,
        )

        val_font = QFont("Consolas", self._mono_pt)
        if not val_font.exactMatch():
            val_font = QFont(self.font())
            val_font.setPointSize(self._mono_pt)
        painter.setFont(val_font)
        if dim:
            val_col = QColor("#6E6960")
        elif modified or self._dragging:
            val_col = QColor("#F0A387") if is_terracotta else acc.lighter(135)
        else:
            val_col = QColor("#ECE9E2")
        painter.setPen(val_col)
        painter.drawText(
            QRectF(text_x, bot_y, text_w, bot_h),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            self._value_format(self._value),
        )
        painter.end()


__all__ = ["DragValueControl", "parse_physical_number"]
