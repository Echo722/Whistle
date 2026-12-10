"""Glowing gesture trajectory XY Pad widget with velocity halo and wheel Z control."""

from __future__ import annotations

import math
import time
from collections import deque

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QRadialGradient,
    QWheelEvent,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from audiosearch.browser.theme import mono_font
from audiosearch.pad.models import (
    ENGINE_GRANULAR,
    ENGINE_PURE_ONESHOT,
    ENGINE_SCRUB,
    TrajectoryPoint,
)


class XyPadCanvas(QWidget):
    """2D gesture performance surface emitting normalized ``(x, y, z)`` and pointer gate events."""

    pointerChanged = Signal(float, float, object, object, float)
    # (x_norm, y_norm, pressed_or_none, hover_or_none, monotonic_sec)
    wheelZChanged = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(240, 200)
        self.setCursor(Qt.CursorShape.CrossCursor)

        self._x = 0.5
        self._y = 0.5
        self._z = 0.5
        self._speed = 0.0
        self._peak = 0.0
        self._pressed = False
        self._engine_mode = "varispeed_loop"
        self._pitch_range_st = 12.0

        self._trail: deque[tuple[float, float, float]] = deque(maxlen=56)
        self._recorded_path: list[TrajectoryPoint] = []
        self._is_recording = False
        self._is_loop_playing = False

    def set_engine_display(self, engine_mode: str, pitch_range_st: float = 12.0) -> None:
        self._engine_mode = str(engine_mode)
        self._pitch_range_st = float(pitch_range_st)
        self.update()

    def set_recorded_trajectory(
        self,
        points: list[TrajectoryPoint],
        *,
        recording: bool = False,
        playing: bool = False,
    ) -> None:
        self._recorded_path = list(points)
        self._is_recording = bool(recording)
        self._is_loop_playing = bool(playing)
        self.update()

    def update_telemetry(self, x: float, y: float, z: float, speed: float, peak: float) -> None:
        self._x = max(0.0, min(float(x), 1.0))
        self._y = max(0.0, min(float(y), 1.0))
        self._z = max(0.0, min(float(z), 1.0))
        self._speed = max(0.0, min(float(speed), 1.0))
        self._peak = max(0.0, min(float(peak), 1.5))
        now = time.monotonic()
        if self._pressed or self._is_loop_playing or self._speed > 0.015:
            if (
                not self._trail
                or math.hypot(self._x - self._trail[-1][0], self._y - self._trail[-1][1]) > 0.004
            ):
                self._trail.append((self._x, self._y, now))
        # Expire trail points older than 0.9s
        while self._trail and (now - self._trail[0][2]) > 0.90:
            self._trail.popleft()
        self.update()

    def clear_trail(self) -> None:
        self._trail.clear()
        self.update()

    def _pad_rect(self) -> QRectF:
        return QRectF(1.0, 1.0, max(10.0, self.width() - 2.0), max(10.0, self.height() - 2.0))

    def _pos_to_norm(self, px: float, py: float) -> tuple[float, float]:
        r = self._pad_rect()
        nx = max(0.0, min(1.0, (px - r.left()) / max(1.0, r.width())))
        # Y=1.0 is top (bright filter), Y=0.0 is bottom (low/dark filter).
        ny = max(0.0, min(1.0, 1.0 - (py - r.top()) / max(1.0, r.height())))
        return nx, ny

    def _norm_to_point(self, nx: float, ny: float, r: QRectF) -> QPointF:
        return QPointF(r.left() + nx * r.width(), r.top() + (1.0 - ny) * r.height())

    # ----------------------------------------------------------------- Input Events
    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self._pressed = True
            nx, ny = self._pos_to_norm(float(event.position().x()), float(event.position().y()))
            self._x, self._y = nx, ny
            now = time.monotonic()
            self._trail.append((nx, ny, now))
            self.pointerChanged.emit(nx, ny, True, True, now)
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        nx, ny = self._pos_to_norm(float(event.position().x()), float(event.position().y()))
        now = time.monotonic()
        if self._pressed and (event.buttons() & Qt.MouseButton.LeftButton):
            self._x, self._y = nx, ny
            self._trail.append((nx, ny, now))
            self.pointerChanged.emit(nx, ny, True, True, now)
            self.update()
            event.accept()
            return
        self.pointerChanged.emit(nx, ny, None, True, now)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._pressed:
            self._pressed = False
            nx, ny = self._pos_to_norm(float(event.position().x()), float(event.position().y()))
            now = time.monotonic()
            self.pointerChanged.emit(nx, ny, False, True, now)
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: ANN001, N802
        if not self._pressed:
            self.pointerChanged.emit(self._x, self._y, None, False, time.monotonic())
        super().leaveEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta == 0:
            event.ignore()
            return
        step = 0.01 if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier) else 0.05
        self._z = max(0.0, min(1.0, self._z + (delta / 120.0) * step))
        self.wheelZChanged.emit(self._z)
        self.update()
        event.accept()

    # ----------------------------------------------------------------- Painting
    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = self._pad_rect()

        # Deep warm charcoal canvas with border highlight when active/recording.
        p.setBrush(QColor("#181715"))
        if self._is_recording:
            border_col = QColor("#E05A47")
        elif self._pressed or self._is_loop_playing:
            border_col = QColor("#D97757")
        else:
            border_col = QColor("#3D3A34")
        p.setPen(QPen(border_col, 1.2))
        p.drawRoundedRect(r, 8.0, 8.0)

        # 4x4 grid lines + center crosshair
        grid_pen = QPen(QColor("#262420"), 1.0)
        center_pen = QPen(QColor("#36332D"), 1.0, Qt.PenStyle.DashLine)
        for i in range(1, 4):
            u = i / 4.0
            gx = r.left() + u * r.width()
            gy = r.top() + u * r.height()
            p.setPen(center_pen if i == 2 else grid_pen)
            p.drawLine(QPointF(gx, r.top() + 2), QPointF(gx, r.bottom() - 2))
            p.drawLine(QPointF(r.left() + 2, gy), QPointF(r.right() - 2, gy))

        # Recorded trajectory ghost ribbon
        if len(self._recorded_path) >= 2:
            ghost_col = QColor(224, 90, 71, 130) if self._is_recording else QColor(217, 119, 87, 88)
            p.setPen(
                QPen(
                    ghost_col,
                    1.6,
                    Qt.PenStyle.SolidLine if self._is_recording else Qt.PenStyle.DotLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
            prev_pt = self._norm_to_point(self._recorded_path[0].x, self._recorded_path[0].y, r)
            stride = max(1, len(self._recorded_path) // 240)
            for pt_data in self._recorded_path[stride::stride]:
                cur_pt = self._norm_to_point(pt_data.x, pt_data.y, r)
                if pt_data.gate:
                    p.drawLine(prev_pt, cur_pt)
                prev_pt = cur_pt

        # Live glowing motion trail
        if len(self._trail) >= 2:
            now = time.monotonic()
            pts = list(self._trail)
            for idx in range(1, len(pts)):
                x0, y0, _t0 = pts[idx - 1]
                x1, y1, t1 = pts[idx]
                age = max(0.0, now - t1)
                fade = max(0.0, 1.0 - age / 0.90) * (idx / len(pts))
                if fade <= 0.02:
                    continue
                p0 = self._norm_to_point(x0, y0, r)
                p1 = self._norm_to_point(x1, y1, r)
                p.setPen(
                    QPen(
                        QColor(217, 119, 87, int(90 * fade)),
                        6.0 * fade + 1.5,
                        Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap,
                    )
                )
                p.drawLine(p0, p1)
                p.setPen(
                    QPen(
                        QColor(255, 168, 132, int(235 * fade)),
                        2.1,
                        Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap,
                    )
                )
                p.drawLine(p0, p1)

        # Active cursor puck + speed/level halo
        puck = self._norm_to_point(self._x, self._y, r)
        halo_radius = 16.0 + 28.0 * self._speed + 12.0 * min(1.0, self._peak)
        grad = QRadialGradient(puck, halo_radius)
        grad.setColorAt(
            0.0, QColor(217, 119, 87, 125 if (self._pressed or self._is_loop_playing) else 55)
        )
        grad.setColorAt(0.55, QColor(217, 119, 87, 35))
        grad.setColorAt(1.0, QColor(217, 119, 87, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawEllipse(puck, halo_radius, halo_radius)

        # Granular cloud orbit particles visualization
        if self._engine_mode == ENGINE_GRANULAR and (self._pressed or self._is_loop_playing):
            t_anim = time.monotonic() * 4.5
            p.setBrush(QColor(255, 180, 145, 165))
            spread = 10.0 + 26.0 * self._z
            for k in range(6):
                ang = t_anim + k * (math.pi / 3.0)
                rad = spread * (0.55 + 0.45 * math.sin(t_anim * 1.3 + k))
                gp = QPointF(puck.x() + math.cos(ang) * rad, puck.y() + math.sin(ang) * rad)
                p.drawEllipse(gp, 2.2, 2.2)

        p.setBrush(
            QColor("#FF9E7A") if (self._pressed or self._is_loop_playing) else QColor("#D97757")
        )
        p.setPen(QPen(QColor("#ECE9E2"), 1.5))
        p.drawEllipse(puck, 5.5, 5.5)

        # Corner HUD labels
        p.setFont(mono_font(8))
        p.setPen(QColor("#736E66"))
        p.drawText(
            QRectF(r.left() + 8, r.top() + 6, 170, 16),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "Y · 滤波 / 调制 (20kHz)",
        )
        p.drawText(
            QRectF(r.right() - 150, r.top() + 6, 142, 16),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            f"Z 滚轮: {self._z:.2f}",
        )

        if self._engine_mode == ENGINE_SCRUB:
            x_hint = f"X · 搓盘位置 {int(round(self._x * 100))}%"
        elif self._engine_mode == ENGINE_GRANULAR:
            x_hint = f"X · 颗粒中心 {int(round(self._x * 100))}%"
        elif self._engine_mode == ENGINE_PURE_ONESHOT:
            x_hint = "X · 原速定调 (1.00x)"
        else:
            rate = 2.0 ** (((2.0 * self._x - 1.0) * self._pitch_range_st) / 12.0)
            x_hint = f"X · 速率 {rate:.2f}x (±{int(self._pitch_range_st)}st)"

        p.setPen(QColor("#A5A096"))
        p.drawText(
            QRectF(r.left() + 8, r.bottom() - 21, r.width() * 0.56, 16),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            f"X {self._x:.2f}  Y {self._y:.2f}  速度 {int(round(self._speed * 100)):d}%",
        )
        p.drawText(
            QRectF(r.right() - 210, r.bottom() - 21, 202, 16),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            x_hint,
        )
        p.end()
