"""Studio-grade Sustain & Seamless Loop workbench with dual-scope waveforms and responsive rack."""

from __future__ import annotations

import math
import random
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal, Slot
from PySide6.QtGui import (
    QColor,
    QIntValidator,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from audiosearch.audition.sustain import (
    DEFAULT_SEED,
    MODE_SEAMLESS_SLICE,
    MODE_SEAMLESS_TEXTURE,
    MODE_STEADY,
    SteadyRecommendation,
    SustainParams,
    SustainResult,
    export_sustain_variants,
    load_source_segment,
    recommend_steady_range,
    synthesize_sustain,
)
from audiosearch.browser.file_drag import start_files_drag
from audiosearch.browser.lab_widgets import (
    ACCENT_AUDIO,
    ACCENT_LOOP,
    ParamBarSlider,
)
from audiosearch.browser.pad_controller import SoundLabAudioController
from audiosearch.browser.theme import mono_font

PREVIEW_TAG_SOURCE = "sustain_source"
PREVIEW_TAG_RESULT = "sustain_result"
WIDE_BREAKPOINT_PX = 820
MIN_SLICE_SEC = 0.06


class _SustainWorkerSignals(QObject):
    analyzed = Signal(int, object, object, int)  # (gen, full_audio, SteadyRecommendation, sr)
    synthesized = Signal(int, object, object)  # (gen, selected_slice, SustainResult)
    failed = Signal(int, str)


def _nice_time_step(duration_sec: float) -> float:
    if duration_sec <= 1.2:
        return 0.2
    if duration_sec <= 3.0:
        return 0.5
    if duration_sec <= 8.0:
        return 1.0
    if duration_sec <= 20.0:
        return 2.0
    if duration_sec <= 45.0:
        return 5.0
    return 10.0


class SourceSteadyWaveform(QWidget):
    """Interactive source waveform for trimming transient head/tail and sliding steady window."""

    selectionEdited = Signal(float, float)  # (start_sec, end_sec)

    _HANDLE_HIT_PX = 8.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(68)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

        self._peaks_min: np.ndarray | None = None
        self._peaks_max: np.ndarray | None = None
        self._rms_curve: np.ndarray | None = None
        self._duration_sec: float = 0.0
        self._sel_start: float = 0.0
        self._sel_end: float = 0.0
        self._playhead_sec: float | None = None
        self._caption: str = "在左侧主列表点选音效，自动识别最平稳的中间纹理核"

        self._drag_mode: str = ""  # "" | "left" | "right" | "slide" | "new"
        self._drag_anchor_x: float = 0.0
        self._drag_orig_sel: tuple[float, float] = (0.0, 0.0)
        self._hover_zone: str = ""
        self._accent_col = QColor("#5CB887")

    def set_accent_color(self, color_hex: str) -> None:
        self._accent_col = QColor(color_hex)
        self.update()

    def clear(self, caption: str = "请在主列表点选一条音效") -> None:
        self._peaks_min = None
        self._peaks_max = None
        self._rms_curve = None
        self._duration_sec = 0.0
        self._sel_start = 0.0
        self._sel_end = 0.0
        self._playhead_sec = None
        self._caption = caption
        self.update()

    def set_source_audio(
        self,
        audio: np.ndarray,
        sample_rate: int,
        selection: tuple[float, float] | None = None,
    ) -> None:
        n = int(audio.shape[0])
        if n <= 0 or sample_rate <= 0:
            self.clear()
            return
        self._duration_sec = n / float(sample_rate)

        max_samples = 48000
        stride = max(1, n // max_samples)
        sub = audio[::stride]
        mono_min = np.min(sub, axis=1) if sub.ndim == 2 else sub
        mono_max = np.max(sub, axis=1) if sub.ndim == 2 else sub
        mono_sq = np.mean(sub * sub, axis=1) if sub.ndim == 2 else (sub * sub)

        buckets = min(360, max(48, int(mono_max.shape[0])))
        s_min = np.array_split(mono_min, buckets)
        s_max = np.array_split(mono_max, buckets)
        s_sq = np.array_split(mono_sq, buckets)

        p_min = np.array([float(np.min(b)) if b.size else 0.0 for b in s_min], dtype=np.float32)
        p_max = np.array([float(np.max(b)) if b.size else 0.0 for b in s_max], dtype=np.float32)
        rms = np.array(
            [math.sqrt(float(np.mean(b))) if b.size else 0.0 for b in s_sq], dtype=np.float32
        )

        peak = max(float(np.max(np.abs(p_min))), float(np.max(np.abs(p_max))), 1e-4)
        gain = min(2.4, 0.94 / peak) if peak < 0.35 else (0.96 / max(1.0, peak))
        self._peaks_min = np.clip(p_min * gain, -1.0, 1.0)
        self._peaks_max = np.clip(p_max * gain, -1.0, 1.0)
        rms_peak = max(float(np.max(rms)), 1e-4)
        self._rms_curve = np.clip(rms / rms_peak, 0.0, 1.0)
        self._caption = ""

        if selection is not None:
            self.set_selection(selection[0], selection[1])
        else:
            self.set_selection(0.0, self._duration_sec)

    def set_selection(self, start_sec: float, end_sec: float) -> None:
        if self._duration_sec <= 0.0:
            self._sel_start = 0.0
            self._sel_end = 0.0
            self.update()
            return
        span_min = min(MIN_SLICE_SEC, self._duration_sec)
        s0 = max(0.0, min(float(start_sec), self._duration_sec - span_min))
        s1 = max(s0 + span_min, min(float(end_sec), self._duration_sec))
        self._sel_start = s0
        self._sel_end = s1
        self.update()

    def selection(self) -> tuple[float, float]:
        return self._sel_start, self._sel_end

    def set_playhead(self, seconds: float | None) -> None:
        self._playhead_sec = seconds
        self.update()

    def _inner_rect(self) -> QRectF:
        return QRectF(6.0, 18.0, max(20.0, self.width() - 12.0), max(16.0, self.height() - 24.0))

    def _x_to_sec(self, x_px: float) -> float:
        inner = self._inner_rect()
        u = max(0.0, min(1.0, (x_px - inner.left()) / max(1.0, inner.width())))
        return u * self._duration_sec

    def _sec_to_x(self, sec: float) -> float:
        inner = self._inner_rect()
        if self._duration_sec <= 0:
            return inner.left()
        u = max(0.0, min(1.0, sec / self._duration_sec))
        return inner.left() + u * inner.width()

    def _hit_test(self, x_px: float) -> str:
        if self._duration_sec <= 0:
            return ""
        lx = self._sec_to_x(self._sel_start)
        rx = self._sec_to_x(self._sel_end)
        if abs(x_px - lx) <= self._HANDLE_HIT_PX:
            return "left"
        if abs(x_px - rx) <= self._HANDLE_HIT_PX:
            return "right"
        if lx < x_px < rx:
            return "slide"
        return "new"

    def _sync_cursor(self, zone: str) -> None:
        if zone in ("left", "right"):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif zone == "slide":
            self.setCursor(
                Qt.CursorShape.ClosedHandCursor
                if self._drag_mode == "slide"
                else Qt.CursorShape.OpenHandCursor
            )
        elif zone == "new":
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.unsetCursor()

    def leaveEvent(self, event) -> None:  # noqa: ANN001, N802
        if not self._drag_mode and self._hover_zone:
            self._hover_zone = ""
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._duration_sec > 0:
            x_px = float(event.position().x())
            zone = self._hit_test(x_px)
            self._drag_mode = zone
            self._drag_anchor_x = x_px
            self._drag_orig_sel = (self._sel_start, self._sel_end)
            if zone == "new":
                anchor_s = self._x_to_sec(x_px)
                span_min = min(MIN_SLICE_SEC, self._duration_sec)
                s0 = max(0.0, min(anchor_s, self._duration_sec - span_min))
                self._sel_start = s0
                self._sel_end = min(self._duration_sec, s0 + span_min)
                self._drag_orig_sel = (anchor_s, anchor_s)
            self._sync_cursor(zone)
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        x_px = float(event.position().x())
        if self._drag_mode and (event.buttons() & Qt.MouseButton.LeftButton):
            dur = self._duration_sec
            span_min = min(MIN_SLICE_SEC, dur)
            orig_s0, orig_s1 = self._drag_orig_sel
            cur_s = self._x_to_sec(x_px)

            if self._drag_mode == "left":
                s0 = max(0.0, min(cur_s, orig_s1 - span_min))
                s1 = orig_s1
            elif self._drag_mode == "right":
                s0 = orig_s0
                s1 = max(orig_s0 + span_min, min(cur_s, dur))
            elif self._drag_mode == "slide":
                inner = self._inner_rect()
                dt = ((x_px - self._drag_anchor_x) / max(1.0, inner.width())) * dur
                win_len = orig_s1 - orig_s0
                s0 = max(0.0, min(orig_s0 + dt, dur - win_len))
                s1 = s0 + win_len
            else:
                anchor = orig_s0
                lo, hi = min(anchor, cur_s), max(anchor, cur_s)
                if hi - lo < span_min:
                    hi = min(dur, lo + span_min)
                    lo = max(0.0, hi - span_min)
                s0, s1 = lo, hi

            if abs(s0 - self._sel_start) > 1e-4 or abs(s1 - self._sel_end) > 1e-4:
                self._sel_start = s0
                self._sel_end = s1
                self.update()
                self.selectionEdited.emit(s0, s1)
            event.accept()
            return

        zone = self._hit_test(x_px)
        if zone != self._hover_zone:
            self._hover_zone = zone
            self._sync_cursor(zone)
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._drag_mode:
            mode = self._drag_mode
            self._drag_mode = ""
            zone = self._hit_test(float(event.position().x()))
            self._hover_zone = zone
            self._sync_cursor(zone)
            if mode == "new":
                self.selectionEdited.emit(self._sel_start, self._sel_end)
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(0.5, 0.5, max(10.0, self.width() - 1.0), max(10.0, self.height() - 1.0))

        p.setBrush(QColor("#161513"))
        p.setPen(QPen(QColor("#32302B"), 1.0))
        p.drawRoundedRect(r, 7.0, 7.0)

        if self._peaks_max is None or self._peaks_min is None or self._duration_sec <= 0:
            p.setPen(QColor("#736E66"))
            p.drawText(r.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignCenter, self._caption)
            p.end()
            return

        # Top caption bar inside scope (concise so left/right labels never collide in narrow drawer)
        hdr_rect = QRectF(8.0, 2.0, max(20.0, self.width() - 16.0), 15.0)
        p.setFont(mono_font(8))
        p.setPen(QColor("#8F8A80"))
        left_hint = (
            "源音频取材 (拖动左右把柄裁切 · 按住选区平移)"
            if self.width() >= 430
            else "源音频取材 · 拖把柄裁切 / 按住平移"
        )
        p.drawText(
            hdr_rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            left_hint,
        )
        span = max(0.0, self._sel_end - self._sel_start)
        acc = self._accent_col
        p.setPen(acc.lighter(128))
        p.drawText(
            hdr_rect,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            f"{self._sel_start:.2f}s — {self._sel_end:.2f}s ({span:.2f}s)",
        )

        inner = self._inner_rect()
        mid_y = inner.center().y()
        half_h = inner.height() * 0.45

        p.setPen(QPen(QColor("#262420"), 1.0))
        p.drawLine(QPointF(inner.left(), mid_y), QPointF(inner.right(), mid_y))

        lx = self._sec_to_x(self._sel_start)
        rx = self._sec_to_x(self._sel_end)

        # Active steady selection highlight backdrop
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(acc.red(), acc.green(), acc.blue(), 26))
        p.drawRect(QRectF(lx, inner.top(), max(1.5, rx - lx), inner.height()))

        # Waveform bars (mode-tinted inside selection, muted slate outside)
        cnt = int(self._peaks_max.size)
        step_x = inner.width() / max(1, cnt)
        bar_w = max(1.0, min(2.5, step_x * 0.82))
        pen_in = QPen(acc, bar_w)
        pen_out = QPen(QColor("#47443E"), bar_w)

        for i in range(cnt):
            x_px = inner.left() + (i + 0.5) * step_x
            y_top = mid_y - float(self._peaks_max[i]) * half_h
            y_bot = mid_y - float(self._peaks_min[i]) * half_h
            if abs(y_bot - y_top) < 1.2:
                y_top = mid_y - 0.6
                y_bot = mid_y + 0.6
            p.setPen(pen_in if (lx <= x_px <= rx) else pen_out)
            p.drawLine(QPointF(x_px, y_top), QPointF(x_px, y_bot))

        # Subtle RMS energy contour line helping eye spot steady regions
        if self._rms_curve is not None and self._rms_curve.size == cnt:
            rms_path = QPainterPath()
            for i in range(cnt):
                x_px = inner.left() + (i + 0.5) * step_x
                ry = inner.bottom() - 2.0 - float(self._rms_curve[i]) * (inner.height() * 0.34)
                if i == 0:
                    rms_path.moveTo(x_px, ry)
                else:
                    rms_path.lineTo(x_px, ry)
            hi_rms = acc.lighter(145)
            p.setPen(QPen(QColor(hi_rms.red(), hi_rms.green(), hi_rms.blue(), 95), 1.1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(rms_path)

        # Dimmed outside curtains
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(16, 15, 13, 110))
        if lx > inner.left() + 0.5:
            p.drawRect(QRectF(inner.left(), inner.top(), lx - inner.left(), inner.height()))
        if rx < inner.right() - 0.5:
            p.drawRect(QRectF(rx, inner.top(), inner.right() - rx, inner.height()))

        # Crisp In / Out bracket handles with grab tabs
        left_hot = self._drag_mode == "left" or self._hover_zone == "left"
        right_hot = self._drag_mode == "right" or self._hover_zone == "right"
        for hx, is_left, hot in ((lx, True, left_hot), (rx, False, right_hot)):
            h_col = acc.lighter(135) if hot else acc.lighter(112)
            p.setPen(QPen(h_col, 2.0 if hot else 1.5))
            p.drawLine(QPointF(hx, inner.top()), QPointF(hx, inner.bottom()))
            tab_w = 6.0
            tab_h = min(14.0, inner.height() * 0.36)
            tx = hx if is_left else (hx - tab_w)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(h_col)
            p.drawRoundedRect(
                QRectF(tx, inner.center().y() - tab_h * 0.5, tab_w, tab_h), 1.8, 1.8
            )

        if self._playhead_sec is not None and self._duration_sec > 0:
            px = self._sec_to_x(self._playhead_sec)
            p.setPen(QPen(QColor("#FFF2E0"), 1.6))
            p.drawLine(QPointF(px, inner.top()), QPointF(px, inner.bottom()))

        p.end()


class SustainPreviewWaveform(QWidget):
    """Studio result scope with -6dB grid, time ruler, crossfade seam zone & wrap-around loupe."""

    seekClicked = Signal(float)  # seconds

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(115)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._peaks_min: np.ndarray | None = None
        self._peaks_max: np.ndarray | None = None
        self._seam_trace: np.ndarray | None = None
        self._duration_sec: float = 0.0
        self._seam_ratio: float = 0.0
        self._attack_ratio: float = 0.0
        self._release_ratio: float = 0.0
        self._is_loopable: bool = False
        self._playhead_sec: float | None = None
        self._caption: str = "尚未生成延展 / Loop 预览"
        self._wave_col = QColor("#60B185")
        self._play_col = QColor("#A6EAC4")
        self._loupe_col = QColor("#96E6B8")

    def set_accent_palette(self, wave_hex: str, play_hex: str, loupe_hex: str) -> None:
        self._wave_col = QColor(wave_hex)
        self._play_col = QColor(play_hex)
        self._loupe_col = QColor(loupe_hex)
        self.update()

    def clear(self, caption: str = "尚未生成延展 / Loop 预览") -> None:
        self._peaks_min = None
        self._peaks_max = None
        self._seam_trace = None
        self._duration_sec = 0.0
        self._playhead_sec = None
        self._caption = caption
        self.update()

    def set_result(
        self,
        res: SustainResult,
        *,
        attack_sec: float = 0.0,
        release_sec: float = 0.0,
    ) -> None:
        audio = res.audio
        n = int(audio.shape[0])
        self._duration_sec = max(0.001, res.duration_sec)
        self._is_loopable = bool(res.is_loopable)
        if res.is_loopable and n > 0:
            self._seam_ratio = min(0.5, res.seam_frame / n)
            self._attack_ratio = 0.0
            self._release_ratio = 0.0
            # Extract +-10ms wrap-around trace across [N-win .. N-1 | 0 .. win-1] for Seam Loupe
            half_win = min(max(32, int(round(0.010 * res.sample_rate))), max(32, n // 4))
            mono = np.mean(audio, axis=1) if audio.ndim == 2 else audio
            tail_seg = mono[-half_win:]
            head_seg = mono[:half_win]
            joined = np.concatenate([tail_seg, head_seg])
            # Downsample trace to 96 points for crisp anti-aliased polyline
            idx = np.linspace(0, joined.size - 1, 96).astype(np.int64)
            trace = joined[idx]
            pk = max(float(np.max(np.abs(trace))), 1e-3)
            self._seam_trace = np.clip(trace / max(0.35, pk), -1.0, 1.0).astype(np.float32)
        else:
            self._seam_ratio = 0.0
            self._seam_trace = None
            self._attack_ratio = min(1.0, max(0.0, attack_sec / self._duration_sec))
            self._release_ratio = min(1.0, max(0.0, release_sec / self._duration_sec))

        points = min(540, max(40, n))
        mono_min = np.min(audio, axis=1) if audio.ndim == 2 else audio
        mono_max = np.max(audio, axis=1) if audio.ndim == 2 else audio
        buckets_min = np.array_split(mono_min, points)
        buckets_max = np.array_split(mono_max, points)
        self._peaks_min = np.array(
            [float(np.min(b)) if b.size else 0.0 for b in buckets_min], dtype=np.float32
        )
        self._peaks_max = np.array(
            [float(np.max(b)) if b.size else 0.0 for b in buckets_max], dtype=np.float32
        )
        self._caption = ""
        self.update()

    def set_playhead(self, seconds: float | None) -> None:
        self._playhead_sec = seconds
        self.update()

    def _wave_rect(self) -> QRectF:
        return QRectF(
            6.0,
            20.0,
            max(20.0, self.width() - 12.0),
            max(24.0, self.height() - 38.0),
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._duration_sec > 0:
            wr = self._wave_rect()
            u = max(0.0, min(1.0, (event.position().x() - wr.left()) / max(1.0, wr.width())))
            self.seekClicked.emit(u * self._duration_sec)
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(0.5, 0.5, max(10.0, self.width() - 1.0), max(10.0, self.height() - 1.0))

        p.setBrush(QColor("#151412"))
        p.setPen(QPen(QColor("#34322D"), 1.0))
        p.drawRoundedRect(r, 7.0, 7.0)

        if self._peaks_max is None or self._peaks_min is None or self._peaks_max.size == 0:
            p.setPen(QColor("#736E66"))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, self._caption)
            p.end()
            return

        # Top header bar inside scope
        hdr_rect = QRectF(8.0, 2.5, max(20.0, self.width() - 16.0), 16.0)
        p.setFont(mono_font(8))
        p.setPen(QColor("#8F8A80"))
        title_txt = (
            "合成循环示波器 (点击任意位置跳播)"
            if self._is_loopable
            else "定长延展示波器 (点击跳播)"
        )
        p.drawText(hdr_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title_txt)

        badge = "∞ 首尾折返无缝闭合" if self._is_loopable else "定长包络淡入淡出"
        wc = self._wave_col
        lc = self._loupe_col
        p.setPen(lc)
        p.drawText(
            hdr_rect,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            f"{badge} · {self._duration_sec:.2f}s",
        )

        inner = self._wave_rect()
        mid_y = inner.center().y()
        half_h = inner.height() * 0.46

        # Subtle -6 dB (+-0.5) horizontal reference lines & zero axis
        p.setPen(QPen(QColor("#22211E"), 1.0, Qt.PenStyle.DotLine))
        y_hi = mid_y - half_h * 0.5
        y_lo = mid_y + half_h * 0.5
        p.drawLine(QPointF(inner.left(), y_hi), QPointF(inner.right(), y_hi))
        p.drawLine(QPointF(inner.left(), y_lo), QPointF(inner.right(), y_lo))
        p.setPen(QPen(QColor("#2E2C27"), 1.0))
        p.drawLine(QPointF(inner.left(), mid_y), QPointF(inner.right(), mid_y))

        # Highlight crossfade seam zone or fade-in/out envelope curves
        if self._is_loopable and self._seam_ratio > 0:
            seam_w = inner.width() * self._seam_ratio
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(wc.red(), wc.green(), wc.blue(), 32))
            p.drawRect(QRectF(inner.left(), inner.top(), seam_w, inner.height()))
            p.setPen(QPen(QColor(lc.red(), lc.green(), lc.blue(), 150), 1.0, Qt.PenStyle.DashLine))
            p.drawLine(
                QPointF(inner.left() + seam_w, inner.top()),
                QPointF(inner.left() + seam_w, inner.bottom()),
            )
        else:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(wc.red(), wc.green(), wc.blue(), 24))
            if self._attack_ratio > 0:
                aw = inner.width() * self._attack_ratio
                p.drawRect(QRectF(inner.left(), inner.top(), aw, inner.height()))
            if self._release_ratio > 0:
                rw = inner.width() * self._release_ratio
                p.drawRect(QRectF(inner.right() - rw, inner.top(), rw, inner.height()))

        # Waveform bars synced to active mode's tri-color palette
        cnt = int(self._peaks_max.size)
        step_x = inner.width() / max(1, cnt)
        bar_w = max(1.0, min(2.4, step_x * 0.85))
        played_ratio = (
            (self._playhead_sec / self._duration_sec)
            if (self._playhead_sec is not None and self._duration_sec > 0)
            else -1.0
        )
        pen_normal = QPen(wc, bar_w)
        pen_played = QPen(self._play_col, bar_w)

        for i in range(cnt):
            u = i / cnt
            x_px = inner.left() + (i + 0.5) * step_x
            y_top = mid_y - float(self._peaks_max[i]) * half_h
            y_bot = mid_y - float(self._peaks_min[i]) * half_h
            if abs(y_bot - y_top) < 1.0:
                y_bot = y_top + 1.0
            p.setPen(pen_played if u <= played_ratio else pen_normal)
            p.drawLine(QPointF(x_px, y_top), QPointF(x_px, y_bot))

        if self._playhead_sec is not None and self._duration_sec > 0:
            px = inner.left() + max(0.0, min(1.0, played_ratio)) * inner.width()
            p.setPen(QPen(QColor("#FFF4E6"), 1.7))
            p.drawLine(QPointF(px, inner.top()), QPointF(px, inner.bottom()))

        # Bottom Time Ruler
        t_step = _nice_time_step(self._duration_sec)
        p.setFont(mono_font(7))
        t_cur = 0.0
        ruler_y = inner.bottom() + 2.0
        while t_cur <= self._duration_sec + 1e-6:
            tx = inner.left() + (t_cur / self._duration_sec) * inner.width()
            p.setPen(QPen(QColor("#3E3B35"), 1.0))
            p.drawLine(QPointF(tx, inner.bottom()), QPointF(tx, inner.bottom() + 3.0))
            lbl = f"{t_cur:.1f}s" if t_step < 1.0 else f"{int(round(t_cur))}s"
            lx = max(inner.left(), min(inner.right() - 26.0, tx - 10.0))
            p.setPen(QColor("#78736A"))
            p.drawText(
                QRectF(lx, ruler_y, 32.0, 13.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                lbl,
            )
            t_cur += t_step

        # Top-Right Inset: Loop Seam Continuity Loupe (Tail -> 0.00s -> Head waveform trace)
        if (
            self._is_loopable
            and self._seam_trace is not None
            and inner.width() >= 290.0
            and inner.height() >= 74.0
        ):
            lw = min(172.0, max(108.0, inner.width() * 0.24))
            lh = min(54.0, max(38.0, inner.height() * 0.36))
            lrect = QRectF(inner.right() - lw - 6.0, inner.top() + 5.0, lw, lh)
            p.setPen(QPen(QColor(wc.red(), wc.green(), wc.blue(), 135), 1.0))
            p.setBrush(QColor(17, 19, 19, 218))
            p.drawRoundedRect(lrect, 5.0, 5.0)

            lmid_x = lrect.center().x()
            lmid_y = lrect.center().y() + 2.0
            p.setPen(QPen(QColor(lc.red(), lc.green(), lc.blue(), 135), 1.0, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(lmid_x, lrect.top() + 2.0), QPointF(lmid_x, lrect.bottom() - 2.0))

            path = QPainterPath()
            tn = int(self._seam_trace.size)
            for i in range(tn):
                px = lrect.left() + 4.0 + (i / max(1, tn - 1)) * (lrect.width() - 8.0)
                py = lmid_y - float(self._seam_trace[i]) * (lrect.height() * 0.34)
                if i == 0:
                    path.moveTo(px, py)
                else:
                    path.lineTo(px, py)
            p.setPen(QPen(lc, 1.25))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)

            p.setFont(mono_font(7))
            p.setPen(lc)
            p.drawText(
                lrect.adjusted(4.0, 1.0, -4.0, 0.0),
                Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
                "尾→首接缝",
            )

        p.end()


class _DraggableResultPill(QPushButton):
    """Pill button supporting left-drag CF_HDROP export as well as click-to-preview."""

    dragRequested = Signal()

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self._press_pt = None

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_pt = event.position().toPoint()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if (
            self._press_pt is not None
            and (event.buttons() & Qt.MouseButton.LeftButton)
            and (event.position().toPoint() - self._press_pt).manhattanLength() >= 6
        ):
            self._press_pt = None
            self.setDown(False)
            self.dragRequested.emit()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._press_pt = None
        super().mouseReleaseEvent(event)


class SustainTabWidget(QWidget):
    """Responsive Sustain & Seamless Loop studio (Docked vertical console <-> Wide dual-column)."""

    selectSteadyRangeOnMainWaveform = Signal(int, float, float)  # (file_id, start_sec, end_sec)
    sendBufferToPadRequested = Signal(int, object, int, str, object)
    # (target_layer_or_-1_auto_or_-2_pool, audio_ndarray, sample_rate, name, file_id)
    spotResultRequested = Signal(object, bool, str)  # (list[Path], is_loopable, label)
    filesExported = Signal(object)  # list[Path]
    statusMessage = Signal(str)

    def __init__(
        self,
        audio_ctrl: SoundLabAudioController,
        export_dir_provider: Callable[[], Path],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._audio = audio_ctrl
        self._export_dir_provider = export_dir_provider

        self._file_id: int | None = None
        self._source_path: Path | None = None
        self._full_audio: np.ndarray | None = None
        self._source_sr: int = 48000
        self._selection: tuple[float, float] | None = None
        self._selected_slice: np.ndarray | None = None
        self._latest_result: SustainResult | None = None
        self._cached_export_paths: list[Path] = []
        self._seed: int = DEFAULT_SEED
        self._suppress_main_sel_sync = False
        self._syncing_trim_knobs = False
        self._is_wide = False

        self._gen = 0
        self._closing = False
        self._active_threads: list[threading.Thread] = []

        self._signals = _SustainWorkerSignals(self)
        self._signals.analyzed.connect(self._on_analyzed)
        self._signals.synthesized.connect(self._on_synthesized)
        self._signals.failed.connect(self._on_worker_failed)

        self._resynth_timer = QTimer(self)
        self._resynth_timer.setSingleShot(True)
        self._resynth_timer.setInterval(75)
        self._resynth_timer.timeout.connect(self._trigger_synthesize)

        self._build_ui()
        self._wire_signals()
        self._refresh_mode_visibility()

    def _build_ui(self) -> None:
        self._root_layout = QVBoxLayout(self)
        self._root_layout.setContentsMargins(10, 8, 10, 8)
        self._root_layout.setSpacing(7)

        # ---- Scoped Card Stylesheet helper (eliminates dark #1B1A18 QLabel box artifacts
        #      without touching QPushButton / QProgressBar / #segTrack themed backgrounds!) ----
        card_qss_tpl = (
            "QFrame#{cid} {{ background: #21201D; border: 1px solid #35322C; border-radius: 7px; }}"
            "QFrame#{cid} QLabel, QFrame#{cid} QWidget[role='transparentHost']"
            " {{ background: transparent; }}"
        )

        # ==================== A. Top Source Header Card ====================
        self.src_card = QFrame(self)
        self.src_card.setObjectName("sustainSourceCard")
        self.src_card.setStyleSheet(card_qss_tpl.format(cid="sustainSourceCard"))
        self._src_card_lay = QVBoxLayout(self.src_card)
        self._src_card_lay.setContentsMargins(10, 7, 10, 7)
        self._src_card_lay.setSpacing(3)

        self._hdr_top_row = QHBoxLayout()
        self._hdr_top_row.setContentsMargins(0, 0, 0, 0)
        self._hdr_top_row.setSpacing(6)

        self.src_name_lbl = QLabel("未选择音效（在左侧列表点选素材）")
        self.src_name_lbl.setStyleSheet("font-weight: 600; color: #ECE9E2;")
        self.src_name_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        self.lock_src_btn = QPushButton("🔒 锁定源")
        self.lock_src_btn.setCheckable(True)
        self.lock_src_btn.setProperty("variant", "chip")
        self.lock_src_btn.setProperty("compact", True)
        self.lock_src_btn.setToolTip("开启后，在主列表翻找其他音效时不会替换当前正在调的延展源")

        self.auto_recommend_btn = QPushButton("⚡ 自动选稳态")
        self.auto_recommend_btn.setProperty("variant", "secondary")
        self.auto_recommend_btn.setProperty("compact", True)
        self.auto_recommend_btn.setToolTip("自动避开起音瞬态和静音尾，框出最平稳的中间纹理核")

        self._hdr_top_row.addWidget(self.src_name_lbl, 1)
        self._hdr_top_row.addWidget(self.lock_src_btn)
        self._hdr_top_row.addWidget(self.auto_recommend_btn)
        self._src_card_lay.addLayout(self._hdr_top_row)

        # Full-width row 2 so sample-rate / duration / steady-range readout never clips!
        self.range_info_lbl = QLabel("取材范围：等待载入")
        self.range_info_lbl.setFont(mono_font(8))
        self.range_info_lbl.setStyleSheet("color: #9C968C;")
        self._src_card_lay.addWidget(self.range_info_lbl)

        self.warn_lbl = QLabel("")
        self.warn_lbl.setWordWrap(True)
        self.warn_lbl.setStyleSheet("color: #F0B879; font-size: 11px;")
        self.warn_lbl.setVisible(False)
        self._src_card_lay.addWidget(self.warn_lbl)

        # ==================== A2. Hero Mode Selector Card (Visual Anchor) ====================
        self.mode_card = QFrame(self)
        self.mode_card.setObjectName("sustainModeHero")
        self.mode_frame = self.mode_card  # backward-compatible attribute alias
        mode_card_lay = QVBoxLayout(self.mode_card)
        mode_card_lay.setContentsMargins(7, 6, 7, 6)
        mode_card_lay.setSpacing(4)

        mode_btn_row = QHBoxLayout()
        mode_btn_row.setContentsMargins(0, 0, 0, 0)
        mode_btn_row.setSpacing(5)

        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.btn_mode_steady = QPushButton("━ 平稳延展")
        self.btn_mode_steady.setObjectName("btnModeSteady")
        self.btn_mode_texture = QPushButton("∞ 颗粒无缝")
        self.btn_mode_texture.setObjectName("btnModeTexture")
        self.btn_mode_slice = QPushButton("⟳ 切片无缝")
        self.btn_mode_slice.setObjectName("btnModeSlice")
        for idx, (btn, tip) in enumerate(
            (
                (self.btn_mode_steady, "定长带起止淡化铺底（过场、UI长按、定长蓄力）"),
                (
                    self.btn_mode_texture,
                    "8 声部等功率颗粒重组 + 尾部折返闭合（零周期感，FMOD/Wwise 无限循环直用）",
                ),
                (
                    self.btn_mode_slice,
                    "不打碎颗粒，NCC 互相关相位过零对齐折返（引擎轰鸣、Drone 有调无限循环）",
                ),
            )
        ):
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setMinimumHeight(30)
            btn.setToolTip(tip)
            self.mode_group.addButton(btn, idx)
            mode_btn_row.addWidget(btn, 1)
        self.btn_mode_texture.setChecked(True)
        mode_card_lay.addLayout(mode_btn_row)

        self.mode_desc_lbl = QLabel("✦ 8 声部颗粒重组 + 首尾折返闭合 · 消除周期感无限 Loop")
        self.mode_desc_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mode_card_lay.addWidget(self.mode_desc_lbl)

        # ==================== B. Interactive Waveforms ====================
        self.source_wave = SourceSteadyWaveform(self)
        self.result_wave = SustainPreviewWaveform(self)

        # ==================== C. Structured Parameter & Seed Rack Card ====================
        self.param_card = QFrame(self)
        self.param_card.setObjectName("sustainParamCard")
        self.param_card.setStyleSheet(
            card_qss_tpl.format(cid="sustainParamCard")
            + "QFrame#sustainParamCard QLineEdit { background: #161513;"
            " border: 1px solid #3D3A34; border-radius: 5px; padding: 2px 6px; }"
            "QFrame#sustainParamCard QLineEdit:focus { border: 1px solid #D97757; }"
        )
        pc_lay = QVBoxLayout(self.param_card)
        pc_lay.setContentsMargins(10, 8, 10, 8)
        pc_lay.setSpacing(7)

        # 1. Trim In / Out Precision Knobs (aligned 2-column matrix)
        self.trim_hdr = QLabel("取材区间微调")
        self.trim_hdr.setStyleSheet("color: #8F8A80; font-size: 11px; font-weight: 600;")
        pc_lay.addWidget(self.trim_hdr)

        trim_row = QHBoxLayout()
        trim_row.setContentsMargins(0, 0, 0, 0)
        trim_row.setSpacing(6)
        self.in_knob = ParamBarSlider(
            "起点 In",
            minimum=0.0,
            maximum=90.0,
            default=0.0,
            value_format=lambda v: f"{v:.2f} s",
            edit_format=lambda v: f"{v:.2f}",
            wheel_step=0.05,
            decimals=2,
            accent_color=ACCENT_AUDIO,
            parent=self.param_card,
        )
        self.out_knob = ParamBarSlider(
            "终点 Out",
            minimum=0.06,
            maximum=90.0,
            default=1.0,
            value_format=lambda v: f"{v:.2f} s",
            edit_format=lambda v: f"{v:.2f}",
            wheel_step=0.05,
            decimals=2,
            accent_color=ACCENT_AUDIO,
            parent=self.param_card,
        )
        trim_row.addWidget(self.in_knob, 1)
        trim_row.addWidget(self.out_knob, 1)
        pc_lay.addLayout(trim_row)

        div1 = QFrame(self.param_card)
        div1.setFixedHeight(1)
        div1.setStyleSheet("background: #2E2C27; border: none;")
        pc_lay.addWidget(div1)

        # 2. Dynamic Synthesis Knobs Grid (auto-reflows into strict columns, zero orphan islands!)
        self.synth_hdr = QLabel("合成算法参数")
        self.synth_hdr.setStyleSheet("color: #8F8A80; font-size: 11px; font-weight: 600;")
        pc_lay.addWidget(self.synth_hdr)

        self._knob_grid_host = QWidget(self.param_card)
        self._knob_grid_host.setProperty("role", "transparentHost")
        self._knob_grid_vbox = QVBoxLayout(self._knob_grid_host)
        self._knob_grid_vbox.setContentsMargins(0, 0, 0, 0)
        self._knob_grid_vbox.setSpacing(6)
        pc_lay.addWidget(self._knob_grid_host)

        self.dur_knob = ParamBarSlider(
            "目标时长",
            minimum=0.3,
            maximum=60.0,
            default=4.0,
            value_format=lambda v: f"{v:.1f} s",
            edit_format=lambda v: f"{v:.1f}",
            wheel_step=0.2,
            decimals=1,
            accent_color=ACCENT_AUDIO,
            parent=self._knob_grid_host,
        )
        self.xf_knob = ParamBarSlider(
            "折返交叠",
            minimum=20.0,
            maximum=450.0,
            default=120.0,
            value_format=lambda v: f"{int(round(v))} ms",
            edit_format=lambda v: f"{int(round(v))}",
            wheel_step=10.0,
            decimals=0,
            accent_color=ACCENT_LOOP,
            parent=self._knob_grid_host,
        )
        self.level_knob = ParamBarSlider(
            "平整度",
            minimum=0.0,
            maximum=100.0,
            default=100.0,
            value_format=lambda v: f"{int(round(v))}%",
            edit_format=lambda v: f"{int(round(v))}",
            wheel_step=5.0,
            decimals=0,
            accent_color=ACCENT_LOOP,
            parent=self._knob_grid_host,
        )
        self.grain_knob = ParamBarSlider(
            "颗粒尺寸",
            minimum=40.0,
            maximum=500.0,
            default=180.0,
            value_format=lambda v: f"{int(round(v))} ms",
            edit_format=lambda v: f"{int(round(v))}",
            wheel_step=10.0,
            decimals=0,
            accent_color=ACCENT_LOOP,
            parent=self._knob_grid_host,
        )
        self.atk_knob = ParamBarSlider(
            "起音淡入",
            minimum=0.0,
            maximum=3.0,
            default=0.04,
            value_format=lambda v: f"{v:.2f} s",
            edit_format=lambda v: f"{v:.2f}",
            wheel_step=0.02,
            decimals=2,
            accent_color=ACCENT_AUDIO,
            parent=self._knob_grid_host,
        )
        self.rel_knob = ParamBarSlider(
            "尾音淡出",
            minimum=0.0,
            maximum=4.0,
            default=0.25,
            value_format=lambda v: f"{v:.2f} s",
            edit_format=lambda v: f"{v:.2f}",
            wheel_step=0.05,
            decimals=2,
            accent_color=ACCENT_AUDIO,
            parent=self._knob_grid_host,
        )

        # Allow 2-column matrix knobs to expand evenly across card width without dead right gutter
        self._sync_knob_max_widths()

        # Phase correlation visual indicator (shown in Slice Loop mode)
        self.corr_row_widget = QWidget(self.param_card)
        self.corr_row_widget.setProperty("role", "transparentHost")
        cr_lay = QHBoxLayout(self.corr_row_widget)
        cr_lay.setContentsMargins(0, 2, 0, 0)
        cr_lay.setSpacing(6)
        corr_tag = QLabel("接缝相位相关:")
        corr_tag.setStyleSheet("color: #9C968C; font-size: 11px;")
        self.corr_bar = QProgressBar(self.corr_row_widget)
        self.corr_bar.setRange(0, 100)
        self.corr_bar.setValue(0)
        self.corr_bar.setFixedHeight(14)
        self.corr_bar.setFormat("%p%")
        self.corr_bar.setStyleSheet(
            "QProgressBar { background: #161513; border: 1px solid #32302B;"
            " border-radius: 4px; text-align: center; color: #ECE9E2; font-size: 10px; }"
            "QProgressBar::chunk { background: #5EA67F; border-radius: 3px; }"
        )
        cr_lay.addWidget(corr_tag)
        cr_lay.addWidget(self.corr_bar, 1)
        pc_lay.addWidget(self.corr_row_widget)

        # 3. Single-Row Seed & Segmented Batch Variants Bar (compact & balanced!)
        self.seed_div = QFrame(self.param_card)
        self.seed_div.setFixedHeight(1)
        self.seed_div.setStyleSheet("background: #2E2C27; border: none;")
        pc_lay.addWidget(self.seed_div)

        self.seed_section = QWidget(self.param_card)
        self.seed_section.setProperty("role", "transparentHost")
        self.seed_section.setMinimumHeight(26)
        seed_row = QHBoxLayout(self.seed_section)
        seed_row.setContentsMargins(0, 0, 0, 0)
        seed_row.setSpacing(4)

        self.seed_lbl = QLabel("种子")
        self.seed_lbl.setStyleSheet("color: #9C968C; font-size: 11px;")

        self.seed_edit = QLineEdit(str(self._seed), self.seed_section)
        self.seed_edit.setFont(mono_font(8))
        self.seed_edit.setFixedWidth(64)
        self.seed_edit.setValidator(QIntValidator(1, 99999999, self))
        self.seed_edit.setToolTip("可直接手输整数随机种子回车复现指定纹理")

        self.reroll_seed_btn = QPushButton("🎲", self.seed_section)
        self.reroll_seed_btn.setProperty("variant", "chip")
        self.reroll_seed_btn.setProperty("compact", True)
        self.reroll_seed_btn.setFixedWidth(28)
        self.reroll_seed_btn.setStyleSheet("padding: 2px 4px;")
        self.reroll_seed_btn.setToolTip("随机更换颗粒抽取排列并立即刷新预览")

        seed_row.addWidget(self.seed_lbl)
        seed_row.addWidget(self.seed_edit)
        seed_row.addWidget(self.reroll_seed_btn)
        seed_row.addStretch(1)

        batch_lbl = QLabel("变体")
        batch_lbl.setStyleSheet("color: #9C968C; font-size: 11px;")
        seed_row.addWidget(batch_lbl)

        self.batch_group = QButtonGroup(self)
        self.batch_group.setExclusive(True)
        for cnt in (1, 3, 5):
            bb = QPushButton(f"{cnt}", self.seed_section)
            bb.setObjectName("batchBtnDefault" if cnt == 1 else f"batchBtn{cnt}")
            bb.setCheckable(True)
            bb.setProperty("variant", "chip")
            bb.setProperty("compact", True)
            bb.setMinimumWidth(26)
            bb.setStyleSheet("padding: 2px 6px;")
            bb.setToolTip(f"导出 / Spot 时一次用不同随机种子连出 {cnt} 条同质感变体")
            if cnt == 1:
                bb.setChecked(True)
            self.batch_group.addButton(bb, cnt)
            seed_row.addWidget(bb)
        pc_lay.addWidget(self.seed_section)

        # ==================== D. A/B Audition & Level Card ====================
        self.ab_card = QFrame(self)
        self.ab_card.setObjectName("sustainAbCard")
        self.ab_card.setStyleSheet(card_qss_tpl.format(cid="sustainAbCard"))
        self._ab_vbox = QVBoxLayout(self.ab_card)
        self._ab_vbox.setContentsMargins(9, 6, 9, 6)
        self._ab_vbox.setSpacing(5)

        self._ab_top_row = QHBoxLayout()
        self._ab_top_row.setContentsMargins(0, 0, 0, 0)
        self._ab_top_row.setSpacing(6)

        self.play_src_btn = QPushButton("▶ 原选区 (A)")
        self.play_src_btn.setProperty("variant", "secondary")
        self.play_src_btn.setProperty("compact", True)

        self.play_res_btn = QPushButton("▶ 循环听结果")
        self.play_res_btn.setProperty("variant", "primary")
        self.play_res_btn.setProperty("compact", True)

        self.metrics_title_lbl = QLabel("输出电平")
        self.metrics_title_lbl.setStyleSheet("color: #8F8A80; font-size: 11px;")

        self.metrics_lbl = QLabel("峰值 — dBFS")
        self.metrics_lbl.setFont(mono_font(8))
        self.metrics_lbl.setStyleSheet("color: #A5A096;")

        self._ab_meter_row = QWidget(self.ab_card)
        self._ab_meter_row.setProperty("role", "transparentHost")
        self._ab_meter_lay = QHBoxLayout(self._ab_meter_row)
        self._ab_meter_lay.setContentsMargins(0, 0, 0, 0)
        self._ab_meter_lay.setSpacing(6)

        self._ab_vbox.addLayout(self._ab_top_row)
        self._ab_vbox.addWidget(self._ab_meter_row)

        # ==================== E. Responsive Body Containers ====================
        self._body_host = QWidget(self)
        self._body_vbox = QVBoxLayout(self._body_host)
        self._body_vbox.setContentsMargins(0, 0, 0, 0)
        self._body_vbox.setSpacing(7)

        self._wide_hbox_host = QWidget(self._body_host)
        self._wide_hbox = QHBoxLayout(self._wide_hbox_host)
        self._wide_hbox.setContentsMargins(0, 0, 0, 0)
        self._wide_hbox.setSpacing(10)

        self._wide_left_rack = QWidget(self._wide_hbox_host)
        self._wide_left_rack.setFixedWidth(326)
        self._wide_left_vbox = QVBoxLayout(self._wide_left_rack)
        self._wide_left_vbox.setContentsMargins(0, 0, 0, 0)
        self._wide_left_vbox.setSpacing(8)

        self._wide_right_scopes = QWidget(self._wide_hbox_host)
        self._wide_right_vbox = QVBoxLayout(self._wide_right_scopes)
        self._wide_right_vbox.setContentsMargins(0, 0, 0, 0)
        self._wide_right_vbox.setSpacing(8)

        self._wide_hbox.addWidget(self._wide_left_rack, 0)
        self._wide_hbox.addWidget(self._wide_right_scopes, 1)

        self._root_layout.addWidget(self.src_card)
        self._root_layout.addWidget(self._body_host, 1)

        # ==================== F. Delivery Footer ====================
        self.foot = QFrame(self)
        self.foot.setObjectName("sustainFooter")
        self.foot.setStyleSheet(card_qss_tpl.format(cid="sustainFooter"))
        foot_lay = QHBoxLayout(self.foot)
        foot_lay.setContentsMargins(9, 6, 9, 6)
        foot_lay.setSpacing(6)

        self.send_pad_btn = QPushButton("✦ 送入画板层 ▾")
        self.send_pad_btn.setProperty("variant", "secondary")
        self.send_pad_btn.setToolTip("将生成的无缝纹理零落盘直接装入 XY 画板层槽手势演奏")

        self.drag_pill = _DraggableResultPill("▤ 按住拖出 WAV")
        self.drag_pill.setProperty("variant", "chip")
        self.drag_pill.setToolTip("按住向外拖拽至任意 DAW / FMOD / Wwise / 文件夹（点击可试听）")

        self.spot_btn = QPushButton("Spot ↵")
        self.spot_btn.setProperty("variant", "primary")
        self.spot_btn.setToolTip(
            "一键插入 REAPER 编辑光标处（无缝 Loop 模式自动开启 REAPER 循环源 B_LOOPSRC=1）"
        )

        foot_lay.addWidget(self.send_pad_btn)
        foot_lay.addWidget(self.drag_pill, 1)
        foot_lay.addWidget(self.spot_btn)
        self._root_layout.addWidget(self.foot)

        self._apply_responsive_layout(wide=False, force=True)

    def _apply_responsive_layout(self, *, wide: bool, force: bool = False) -> None:
        if not force and wide == self._is_wide:
            return
        self._is_wide = wide

        # Detach movable cards cleanly before re-mounting into Narrow vs Wide studio layout
        for lay in (self._body_vbox, self._wide_left_vbox, self._wide_right_vbox):
            while lay.count() > 0:
                lay.takeAt(0)

        for w in (
            self.mode_card,
            self.source_wave,
            self.param_card,
            self.result_wave,
            self.ab_card,
        ):
            w.setParent(self._body_host)

        if wide:
            # Wide Pop-out Studio: Hero Mode Card sits prominently at #1 top-left of Control Rack;
            # Right column gives full visual stage to Dual-Stage Source + Result Scopes!
            self.trim_hdr.setVisible(True)
            self.synth_hdr.setVisible(True)

            self.source_wave.setMinimumHeight(120)
            self.source_wave.setMaximumHeight(16777215)
            self.result_wave.setMinimumHeight(170)

            self._wide_left_vbox.addWidget(self.mode_card)
            self._wide_left_vbox.addWidget(self.param_card)
            self._wide_left_vbox.addWidget(self.ab_card)
            self._wide_left_vbox.addStretch(1)

            self._wide_right_vbox.addWidget(self.source_wave, 2)
            self._wide_right_vbox.addWidget(self.result_wave, 3)

            self._wide_hbox_host.setVisible(True)
            self._body_vbox.addWidget(self._wide_hbox_host, 1)
        else:
            # Narrow Docked Console: Hero Mode Card sits front-and-center above parameters
            self._wide_hbox_host.setVisible(False)
            self.trim_hdr.setVisible(False)
            self.synth_hdr.setVisible(False)

            self.source_wave.setMinimumHeight(68)
            self.source_wave.setMaximumHeight(86)
            self.result_wave.setMinimumHeight(115)

            self._body_vbox.addWidget(self.source_wave, 0)
            self._body_vbox.addWidget(self.mode_card, 0)
            self._body_vbox.addWidget(self.param_card, 0)
            self._body_vbox.addWidget(self.result_wave, 1)
            self._body_vbox.addWidget(self.ab_card, 0)

        for w in (
            self.mode_card,
            self.source_wave,
            self.param_card,
            self.result_wave,
            self.ab_card,
        ):
            w.setVisible(True)
        self._rebuild_ab_layout()
        self._rebuild_param_grid()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._apply_responsive_layout(wide=(self.width() >= WIDE_BREAKPOINT_PX))

    def _active_mode_knobs(self) -> list[ParamBarSlider]:
        mode = self.current_mode()
        if mode == MODE_SEAMLESS_SLICE:
            return [self.dur_knob, self.xf_knob]
        if mode == MODE_STEADY:
            return [
                self.dur_knob,
                self.level_knob,
                self.atk_knob,
                self.rel_knob,
                self.grain_knob,
            ]
        return [self.dur_knob, self.xf_knob, self.level_knob, self.grain_knob]

    def _all_knobs(self) -> tuple[ParamBarSlider, ...]:
        return (
            self.in_knob,
            self.out_knob,
            self.dur_knob,
            self.xf_knob,
            self.level_knob,
            self.grain_knob,
            self.atk_knob,
            self.rel_knob,
        )

    def _sync_knob_max_widths(self) -> None:
        for k in self._all_knobs():
            k.set_theme_tint(False)
            k.setMaximumWidth(420)

    def _rebuild_ab_layout(self) -> None:
        while self._ab_top_row.count() > 0:
            self._ab_top_row.takeAt(0)
        while self._ab_meter_lay.count() > 0:
            self._ab_meter_lay.takeAt(0)

        if self._is_wide:
            self._ab_top_row.addWidget(self.play_src_btn, 1)
            self._ab_top_row.addWidget(self.play_res_btn, 1)
            self._ab_meter_lay.addWidget(self.metrics_title_lbl)
            self._ab_meter_lay.addStretch(1)
            self._ab_meter_lay.addWidget(self.metrics_lbl)
            self.metrics_title_lbl.setVisible(True)
            self._ab_meter_row.setVisible(True)
        else:
            self._ab_top_row.addWidget(self.play_src_btn, 0)
            self._ab_top_row.addWidget(self.play_res_btn, 0)
            self._ab_top_row.addStretch(1)
            self._ab_top_row.addWidget(self.metrics_lbl, 0)
            self.metrics_title_lbl.setVisible(False)
            self._ab_meter_row.setVisible(False)

    def _rebuild_param_grid(self) -> None:
        all_knobs = (
            self.dur_knob,
            self.xf_knob,
            self.level_knob,
            self.grain_knob,
            self.atk_knob,
            self.rel_knob,
        )
        while self._knob_grid_vbox.count() > 0:
            item = self._knob_grid_vbox.takeAt(0)
            sub_lay = item.layout()
            if sub_lay is not None:
                while sub_lay.count() > 0:
                    sub_item = sub_lay.takeAt(0)
                    w = sub_item.widget()
                    if w is not None and w not in all_knobs:
                        w.deleteLater()

        active = self._active_mode_knobs()
        active_set = set(active)
        for k in all_knobs:
            k.setVisible(k in active_set)

        # 2 columns whenever wide or 2/4 knobs (symmetrical 1x2 / 2x2 matrix);
        # 3 columns in narrow mode for 5-knob Steady Sustain to save 1 vertical row.
        cols = 2 if (self._is_wide or len(active) in (2, 4)) else 3
        for start_i in range(0, len(active), cols):
            row_lay = QHBoxLayout()
            row_lay.setContentsMargins(0, 0, 0, 0)
            row_lay.setSpacing(6)
            chunk = active[start_i : start_i + cols]
            for k in chunk:
                row_lay.addWidget(k, 1)
            for _ in range(cols - len(chunk)):
                spacer_w = QWidget(self._knob_grid_host)
                spacer_w.setProperty("role", "transparentHost")
                spacer_w.setSizePolicy(
                    QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
                )
                row_lay.addWidget(spacer_w, 1)
            self._knob_grid_vbox.addLayout(row_lay)

    def _wire_signals(self) -> None:
        self.auto_recommend_btn.clicked.connect(self._on_auto_recommend_clicked)
        self.mode_group.idClicked.connect(self._on_mode_changed)
        self.source_wave.selectionEdited.connect(self._on_source_wave_edited)
        self.in_knob.valueChanged.connect(self._on_in_knob_changed)
        self.out_knob.valueChanged.connect(self._on_out_knob_changed)

        for knob in (
            self.dur_knob,
            self.level_knob,
            self.grain_knob,
            self.xf_knob,
            self.atk_knob,
            self.rel_knob,
        ):
            knob.valueChanged.connect(lambda _v=0.0: self._schedule_resynth())

        self.batch_group.idClicked.connect(lambda _i=1: self._invalidate_export_cache())
        self.reroll_seed_btn.clicked.connect(self._on_reroll_seed)
        self.seed_edit.editingFinished.connect(self._on_seed_edited)

        self.play_src_btn.clicked.connect(self.toggle_preview_source)
        self.play_res_btn.clicked.connect(self.toggle_preview_result)
        self.result_wave.seekClicked.connect(self._on_result_wave_seek)

        self.send_pad_btn.clicked.connect(self._open_send_to_pad_menu)
        self.drag_pill.clicked.connect(self.toggle_preview_result)
        self.drag_pill.dragRequested.connect(self._on_drag_out)
        self.spot_btn.clicked.connect(self.spot_to_reaper)

        self._audio.previewPositionChanged.connect(self._on_preview_pos_changed)

    def apply_ui_scale(self, scale_key: str) -> None:
        for knob in self._all_knobs():
            knob.apply_ui_scale(scale_key)
        self._sync_knob_max_widths()

    def begin_shutdown(self) -> list[threading.Thread]:
        self._closing = True
        self._resynth_timer.stop()
        self._gen += 1
        return [t for t in self._active_threads if t.is_alive()]

    # ----------------------------------------------------------------- Mode & Parameters
    def current_mode(self) -> str:
        idx = self.mode_group.checkedId()
        if idx == 0:
            return MODE_STEADY
        if idx == 2:
            return MODE_SEAMLESS_SLICE
        return MODE_SEAMLESS_TEXTURE

    def current_batch_count(self) -> int:
        if self.current_mode() == MODE_SEAMLESS_SLICE:
            return 1
        cid = self.batch_group.checkedId()
        return cid if cid in (1, 3, 5) else 1

    def current_params(self) -> SustainParams:
        return SustainParams(
            mode=self.current_mode(),
            target_seconds=float(self.dur_knob.value()),
            grain_ms=float(self.grain_knob.value()),
            leveling=float(self.level_knob.value()) / 100.0,
            crossfade_ms=float(self.xf_knob.value()),
            attack_sec=float(self.atk_knob.value()),
            release_sec=float(self.rel_knob.value()),
            seed=self._seed,
        )

    def _apply_mode_hero_style(self, mode: str) -> None:
        # Three distinct studio color channels:
        # 1) MODE_STEADY           -> Warm Terracotta Amber (#DF7F57)
        # 2) MODE_SEAMLESS_TEXTURE -> Mint Emerald Jade     (#5CB887)
        # 3) MODE_SEAMLESS_SLICE   -> Glacier Cyan-Teal     (#56A8C8)
        if mode == MODE_STEADY:
            accent = "#DF7F57"
            frame_bg, frame_bd = "#1E1815", "#A46043"
            hint_fg = "#ECA980"
            chip_bg, chip_bd, chip_fg = "#38261E", "#A46043", "#F5B295"
            wave_base, wave_play, wave_loupe = "#CE8659", "#F6C295", "#F2B585"
            desc = "✦ 定长铺底包络 + 自动起止淡化 · 适合过场 / 蓄力 / UI 长按"
        elif mode == MODE_SEAMLESS_SLICE:
            accent = "#56A8C8"
            frame_bg, frame_bd = "#151B1E", "#4788A3"
            hint_fg = "#8CCEE8"
            chip_bg, chip_bd, chip_fg = "#1A2B33", "#4788A3", "#A3E3FA"
            wave_base, wave_play, wave_loupe = "#55A4C4", "#A5E4FC", "#9BE0FA"
            desc = "✦ 原波形相位过零对齐折返 · 适合引擎轰鸣 / 有调 Drone"
        else:
            accent = "#5CB887"
            frame_bg, frame_bd = "#161C19", "#4E9270"
            hint_fg = "#8FD4AE"
            chip_bg, chip_bd, chip_fg = "#1C2E24", "#4E9270", "#9EE8BF"
            wave_base, wave_play, wave_loupe = "#60B185", "#A6EAC4", "#96E6B8"
            desc = "✦ 8 声部颗粒重组 + 首尾折返闭合 · 消除周期感无限 Loop"

        self.mode_desc_lbl.setText(desc)

        # Each mode button carries its own signature left color stripe when unselected,
        # and illuminates in its full vivid signature color when active!
        self.mode_card.setStyleSheet(
            f"QFrame#sustainModeHero {{"
            f" background: {frame_bg}; border: 1.5px solid {frame_bd}; border-radius: 8px; }}"
            f"QFrame#sustainModeHero QLabel {{"
            f" background: transparent; color: {hint_fg}; font-size: 11px; }}"
            f"QFrame#sustainModeHero QPushButton {{"
            f" background: #242320; border: 1px solid #3B3831; border-radius: 6px;"
            f" padding: 4px 6px; color: #C9C3B8; font-weight: 600; }}"
            f"QFrame#sustainModeHero QPushButton#btnModeSteady {{"
            f" border-left: 3px solid #A46043; }}"
            f"QFrame#sustainModeHero QPushButton#btnModeSteady:hover {{"
            f" background: #2E2723; border-color: #C27350; color: #F7D4C2; }}"
            f"QFrame#sustainModeHero QPushButton#btnModeSteady:checked {{"
            f" background: #DF7F57; border: 1px solid #F5B295;"
            f" color: #1A1310; font-weight: 700; }}"
            f"QFrame#sustainModeHero QPushButton#btnModeSteady:checked:hover {{"
            f" background: #E88E68; }}"
            f"QFrame#sustainModeHero QPushButton#btnModeTexture {{"
            f" border-left: 3px solid #4E9270; }}"
            f"QFrame#sustainModeHero QPushButton#btnModeTexture:hover {{"
            f" background: #222C26; border-color: #62B58B; color: #CCF0DC; }}"
            f"QFrame#sustainModeHero QPushButton#btnModeTexture:checked {{"
            f" background: #5CB887; border: 1px solid #9AE8BC;"
            f" color: #0E1712; font-weight: 700; }}"
            f"QFrame#sustainModeHero QPushButton#btnModeTexture:checked:hover {{"
            f" background: #6AC695; }}"
            f"QFrame#sustainModeHero QPushButton#btnModeSlice {{"
            f" border-left: 3px solid #4788A3; }}"
            f"QFrame#sustainModeHero QPushButton#btnModeSlice:hover {{"
            f" background: #202A2E; border-color: #5BA5C4; color: #C8EBF9; }}"
            f"QFrame#sustainModeHero QPushButton#btnModeSlice:checked {{"
            f" background: #56A8C8; border: 1px solid #9BE0FA;"
            f" color: #0D161A; font-weight: 700; }}"
            f"QFrame#sustainModeHero QPushButton#btnModeSlice:checked:hover {{"
            f" background: #66B6D6; }}"
        )

        # Synchronize knob accent colors (only highlighted when modified away from default!),
        # parameter card non-default batch chips, and both waveform scopes!
        for k in self._all_knobs():
            k.set_theme_tint(False)
            k.set_accent_color(accent)

        self.param_card.setStyleSheet(
            "QFrame#sustainParamCard { background: #21201D; border: 1px solid #35322C;"
            " border-radius: 7px; }"
            "QFrame#sustainParamCard QLabel,"
            " QFrame#sustainParamCard QWidget[role='transparentHost']"
            " { background: transparent; }"
            "QFrame#sustainParamCard QLineEdit { background: #161513;"
            " border: 1px solid #3D3A34; border-radius: 5px; padding: 2px 6px; }"
            f"QFrame#sustainParamCard QLineEdit:focus {{ border: 1px solid {accent}; }}"
            "QFrame#sustainParamCard QPushButton#batchBtnDefault:checked {"
            " background: #2E2C28; border: 1px solid #4A463F; color: #ECE9E2; }"
            f"QFrame#sustainParamCard QPushButton#batchBtn3:checked,"
            f" QFrame#sustainParamCard QPushButton#batchBtn5:checked {{"
            f" background: {chip_bg}; border: 1px solid {chip_bd}; color: {chip_fg}; }}"
        )
        self.corr_bar.setStyleSheet(
            "QProgressBar { background: #161513; border: 1px solid #32302B;"
            " border-radius: 4px; text-align: center; color: #ECE9E2; font-size: 10px; }"
            f"QProgressBar::chunk {{ background: {accent}; border-radius: 3px; }}"
        )
        self.source_wave.set_accent_color(accent)
        self.result_wave.set_accent_palette(wave_base, wave_play, wave_loupe)

    def _refresh_mode_visibility(self) -> None:
        mode = self.current_mode()
        is_granular = mode in (MODE_STEADY, MODE_SEAMLESS_TEXTURE)
        is_slice = mode == MODE_SEAMLESS_SLICE
        self._apply_mode_hero_style(mode)
        self.seed_div.setVisible(is_granular)
        self.seed_section.setVisible(is_granular)
        self.corr_row_widget.setVisible(is_slice)
        self._rebuild_param_grid()
        self._update_play_buttons()

    @Slot(int)
    def _on_mode_changed(self, _idx: int) -> None:
        self._refresh_mode_visibility()
        self._schedule_resynth()

    def _invalidate_export_cache(self) -> None:
        self._cached_export_paths.clear()

    def _schedule_resynth(self) -> None:
        self._invalidate_export_cache()
        if self._full_audio is not None and not self._closing:
            self._resynth_timer.start()

    @Slot()
    def _on_reroll_seed(self) -> None:
        self._seed = random.randint(10000, 999999)
        self.seed_edit.setText(str(self._seed))
        self._schedule_resynth()

    @Slot()
    def _on_seed_edited(self) -> None:
        txt = self.seed_edit.text().strip()
        if not txt:
            self.seed_edit.setText(str(self._seed))
            return
        try:
            new_seed = max(1, int(txt))
        except ValueError:
            self.seed_edit.setText(str(self._seed))
            return
        if new_seed != self._seed:
            self._seed = new_seed
            self._schedule_resynth()

    # ------------------------------------------------------- Trim Sync (Wave <-> Knobs <-> Main)
    def _sync_trim_knobs_from_selection(
        self,
        s0: float,
        s1: float,
        total_dur: float,
        *,
        baseline: tuple[float, float] | None = None,
    ) -> None:
        self._syncing_trim_knobs = True
        try:
            self.in_knob._maximum = max(0.06, total_dur - MIN_SLICE_SEC)
            self.out_knob._maximum = max(0.06, total_dur)
            if baseline is not None:
                self.in_knob.set_default(baseline[0])
                self.out_knob.set_default(baseline[1])
            self.in_knob.setValue(s0)
            self.out_knob.setValue(s1)
        finally:
            self._syncing_trim_knobs = False

    def _push_selection_to_main_waveform(self, s0: float, s1: float) -> None:
        if self._file_id is None:
            return
        self._suppress_main_sel_sync = True
        try:
            self.selectSteadyRangeOnMainWaveform.emit(int(self._file_id), s0, s1)
        finally:
            self._suppress_main_sel_sync = False

    @Slot(float, float)
    def _on_source_wave_edited(self, s0: float, s1: float) -> None:
        if self._full_audio is None:
            return
        total_dur = self._full_audio.shape[0] / max(1, self._source_sr)
        self._selection = (s0, s1)
        self._sync_trim_knobs_from_selection(s0, s1, total_dur)
        self._update_range_label(s0, s1)
        self._push_selection_to_main_waveform(s0, s1)
        self._schedule_resynth()

    @Slot(float)
    def _on_in_knob_changed(self, val: float) -> None:
        if self._syncing_trim_knobs or self._full_audio is None:
            return
        total_dur = self._full_audio.shape[0] / max(1, self._source_sr)
        cur_s1 = self._selection[1] if self._selection is not None else total_dur
        span_min = min(MIN_SLICE_SEC, total_dur)
        s0 = max(0.0, min(float(val), cur_s1 - span_min))
        s1 = max(s0 + span_min, min(cur_s1, total_dur))
        self._selection = (s0, s1)
        self.source_wave.set_selection(s0, s1)
        self._sync_trim_knobs_from_selection(s0, s1, total_dur)
        self._update_range_label(s0, s1)
        self._push_selection_to_main_waveform(s0, s1)
        self._schedule_resynth()

    @Slot(float)
    def _on_out_knob_changed(self, val: float) -> None:
        if self._syncing_trim_knobs or self._full_audio is None:
            return
        total_dur = self._full_audio.shape[0] / max(1, self._source_sr)
        cur_s0 = self._selection[0] if self._selection is not None else 0.0
        span_min = min(MIN_SLICE_SEC, total_dur)
        s1 = max(cur_s0 + span_min, min(float(val), total_dur))
        self._selection = (cur_s0, s1)
        self.source_wave.set_selection(cur_s0, s1)
        self._sync_trim_knobs_from_selection(cur_s0, s1, total_dur)
        self._update_range_label(cur_s0, s1)
        self._push_selection_to_main_waveform(cur_s0, s1)
        self._schedule_resynth()

    # ----------------------------------------------------------------- Source binding
    @property
    def is_source_locked(self) -> bool:
        return self.lock_src_btn.isChecked()

    @property
    def bound_file_id(self) -> int | None:
        return self._file_id

    def bind_source_file(
        self,
        file_id: int | None,
        path: Path | None,
        selection: tuple[float, float] | None = None,
        *,
        force: bool = False,
    ) -> None:
        """Bind a library file (respecting ``🔒 锁定源`` unless ``force=True``)."""
        if self._closing:
            return
        if not force and self.is_source_locked and self._source_path is not None:
            return
        if path is None or not path.exists():
            self._file_id = None
            self._source_path = None
            self._full_audio = None
            self._selected_slice = None
            self._latest_result = None
            self._invalidate_export_cache()
            self.src_name_lbl.setText("未选择有效本地音频")
            self.range_info_lbl.setText("取材范围：—")
            self.warn_lbl.setVisible(False)
            self.source_wave.clear("请在主列表点选一条音效")
            self.result_wave.clear("等待生成延展 / Loop 预览")
            return

        same_file = self._source_path == path and self._full_audio is not None
        self._file_id = file_id
        self._source_path = path
        self._selection = selection
        self.src_name_lbl.setText(path.name)
        self._invalidate_export_cache()

        if same_file and self._full_audio is not None:
            total_dur = self._full_audio.shape[0] / max(1, self._source_sr)
            if selection is not None:
                self.source_wave.set_selection(selection[0], selection[1])
                self._sync_trim_knobs_from_selection(selection[0], selection[1], total_dur)
                self._update_range_label(selection[0], selection[1])
                self._schedule_resynth()
            else:
                self._on_auto_recommend_clicked()
            return

        self._audio.stop_preview()
        self._gen += 1
        cur_gen = self._gen
        self.source_wave.clear("正在解码并扫描稳态核心段…")
        self.result_wave.clear("正在合成预览…")

        def _worker() -> None:
            try:
                audio, sr, _s0, _s1 = load_source_segment(path, start_sec=0.0, max_seconds=90.0)
                rec = recommend_steady_range(audio, sr, offset_sec=0.0)
                if not self._closing:
                    self._signals.analyzed.emit(cur_gen, audio, rec, sr)
            except Exception as exc:
                if not self._closing:
                    self._signals.failed.emit(cur_gen, str(exc))

        th = threading.Thread(target=_worker, name="WhistleSustainAnalyze", daemon=True)
        self._active_threads = [t for t in self._active_threads if t.is_alive()] + [th]
        th.start()

    def on_main_waveform_selection_changed(
        self, file_id: int | None, selection: tuple[float, float] | None
    ) -> None:
        """Sync user manual selection drags from the main bottom waveform."""
        if self._suppress_main_sel_sync or self._full_audio is None:
            return
        if file_id is None or file_id != self._file_id or selection is None:
            return
        s0, s1 = float(selection[0]), float(selection[1])
        if s1 - s0 < 0.05:
            return
        total_dur = self._full_audio.shape[0] / max(1, self._source_sr)
        self._selection = (s0, s1)
        self.source_wave.set_selection(s0, s1)
        self._sync_trim_knobs_from_selection(s0, s1, total_dur)
        self._update_range_label(s0, s1)
        self._schedule_resynth()

    @Slot()
    def _on_auto_recommend_clicked(self) -> None:
        if self._full_audio is None:
            return
        rec = recommend_steady_range(self._full_audio, self._source_sr, offset_sec=0.0)
        self._apply_recommendation(rec, push_to_main_wave=True)
        self._trigger_synthesize()

    def _apply_recommendation(self, rec: SteadyRecommendation, *, push_to_main_wave: bool) -> None:
        self._selection = (rec.start_sec, rec.end_sec)
        if self._full_audio is not None:
            total_dur = self._full_audio.shape[0] / max(1, self._source_sr)
            self.source_wave.set_selection(rec.start_sec, rec.end_sec)
            self._sync_trim_knobs_from_selection(
                rec.start_sec,
                rec.end_sec,
                total_dur,
                baseline=(rec.start_sec, rec.end_sec),
            )
        self._update_range_label(rec.start_sec, rec.end_sec, score=rec.score)
        if rec.warning:
            self.warn_lbl.setText(rec.warning)
            self.warn_lbl.setVisible(True)
        else:
            self.warn_lbl.setVisible(False)

        if push_to_main_wave:
            self._push_selection_to_main_waveform(rec.start_sec, rec.end_sec)

    def _update_range_label(self, s0: float, s1: float, *, score: float | None = None) -> None:
        span = max(0.0, s1 - s0)
        sr_khz = self._source_sr / 1000.0
        total_dur = (
            (self._full_audio.shape[0] / max(1, self._source_sr))
            if self._full_audio is not None
            else 0.0
        )
        score_txt = f" · 波动 {score:.1f}dB" if score is not None else ""
        self.range_info_lbl.setText(
            f"{sr_khz:g}kHz · 总长 {total_dur:.2f}s  →  取材 {s0:.2f}s ~ {s1:.2f}s"
            f" (截取 {span:.2f}s{score_txt})"
        )

    # ----------------------------------------------------------------- Worker callbacks
    @Slot(int, object, object, int)
    def _on_analyzed(self, gen: int, full_audio: object, rec_obj: object, sr: int) -> None:
        if self._closing or gen != self._gen:
            return
        assert isinstance(full_audio, np.ndarray)
        assert isinstance(rec_obj, SteadyRecommendation)
        self._full_audio = full_audio
        self._source_sr = int(sr)
        self.source_wave.set_source_audio(full_audio, sr)

        if self._selection is not None and (self._selection[1] - self._selection[0]) >= 0.05:
            max_dur = full_audio.shape[0] / sr
            s0 = max(0.0, min(self._selection[0], max_dur - 0.05))
            s1 = max(s0 + 0.05, min(self._selection[1], max_dur))
            self._selection = (s0, s1)
            self.source_wave.set_selection(s0, s1)
            self._sync_trim_knobs_from_selection(
                s0,
                s1,
                max_dur,
                baseline=(rec_obj.start_sec, rec_obj.end_sec),
            )
            self._update_range_label(s0, s1)
            self.warn_lbl.setVisible(False)
        else:
            self._apply_recommendation(rec_obj, push_to_main_wave=True)

        self._trigger_synthesize()

    def _trigger_synthesize(self) -> None:
        if self._closing or self._full_audio is None:
            return
        full = self._full_audio
        sr = self._source_sr
        total_dur = full.shape[0] / max(1, sr)
        s0, s1 = self._selection if self._selection is not None else (0.0, total_dur)
        f0 = max(0, min(int(round(s0 * sr)), full.shape[0] - 32))
        f1 = max(f0 + 32, min(int(round(s1 * sr)), full.shape[0]))
        sliced = np.ascontiguousarray(full[f0:f1], dtype=np.float32)

        params = self.current_params()
        if (
            params.mode == MODE_STEADY
            and (params.attack_sec + params.release_sec) > params.target_seconds
        ):
            scale = (params.target_seconds * 0.9) / max(
                1e-6, params.attack_sec + params.release_sec
            )
            params = SustainParams(
                mode=params.mode,
                target_seconds=params.target_seconds,
                grain_ms=params.grain_ms,
                leveling=params.leveling,
                crossfade_ms=params.crossfade_ms,
                attack_sec=params.attack_sec * scale,
                release_sec=params.release_sec * scale,
                seed=params.seed,
            )

        self._gen += 1
        cur_gen = self._gen

        def _worker() -> None:
            try:
                res = synthesize_sustain(sliced, sr, params)
                if not self._closing:
                    self._signals.synthesized.emit(cur_gen, sliced, res)
            except Exception as exc:
                if not self._closing:
                    self._signals.failed.emit(cur_gen, str(exc))

        th = threading.Thread(target=_worker, name="WhistleSustainSynth", daemon=True)
        self._active_threads = [t for t in self._active_threads if t.is_alive()] + [th]
        th.start()

    @Slot(int, object, object)
    def _on_synthesized(self, gen: int, sliced_obj: object, res_obj: object) -> None:
        if self._closing or gen != self._gen:
            return
        assert isinstance(sliced_obj, np.ndarray)
        assert isinstance(res_obj, SustainResult)
        self._selected_slice = sliced_obj
        self._latest_result = res_obj
        self._invalidate_export_cache()

        p = self.current_params()
        self.result_wave.set_result(res_obj, attack_sec=p.attack_sec, release_sec=p.release_sec)
        peak_db = -96.0 if res_obj.peak_linear <= 1e-5 else 20.0 * math.log10(res_obj.peak_linear)
        if res_obj.mode == MODE_SEAMLESS_SLICE:
            corr_pct = int(round(max(0.0, res_obj.correlation) * 100))
            self.corr_bar.setValue(corr_pct)
            self.metrics_lbl.setText(f"峰值 {peak_db:.1f} dBFS · 相关 {corr_pct}%")
        else:
            self.metrics_lbl.setText(f"峰值 {peak_db:.1f} dBFS")
        self.drag_pill.setText(
            f"▤ 拖出 {'Loop' if res_obj.is_loopable else '延展'} ({res_obj.duration_sec:.2f}s)"
        )

        if self._audio.is_preview_playing(PREVIEW_TAG_RESULT):
            self._audio.play_buffer_preview(
                PREVIEW_TAG_RESULT,
                res_obj.audio,
                res_obj.sample_rate,
                loop=res_obj.is_loopable,
            )

    @Slot(int, str)
    def _on_worker_failed(self, gen: int, message: str) -> None:
        if self._closing or gen != self._gen:
            return
        self.warn_lbl.setText(message)
        self.warn_lbl.setVisible(True)
        self.result_wave.clear(message)

    # ----------------------------------------------------------------- Preview & Delivery
    def _update_play_buttons(self) -> None:
        playing_src = self._audio.is_preview_playing(PREVIEW_TAG_SOURCE)
        playing_res = self._audio.is_preview_playing(PREVIEW_TAG_RESULT)
        is_loop = self.current_mode() != MODE_STEADY
        self.play_src_btn.setText("■ 停原选区 (A)" if playing_src else "▶ 原选区 (A)")
        if playing_res:
            self.play_res_btn.setText("■ 停止试听")
        else:
            self.play_res_btn.setText("▶ 循环听结果" if is_loop else "▶ 听延展结果")

    @Slot()
    def toggle_preview_source(self) -> None:
        if self._audio.is_preview_playing(PREVIEW_TAG_SOURCE):
            self._audio.stop_preview(PREVIEW_TAG_SOURCE)
            self.source_wave.set_playhead(None)
            self._update_play_buttons()
            return
        if self._selected_slice is None:
            return
        raw = self._selected_slice.copy()
        edge = min(max(4, int(0.005 * self._source_sr)), raw.shape[0] // 4)
        if edge > 1:
            r = np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, np.newaxis]
            raw[:edge] *= r
            raw[-edge:] *= r[::-1]
        self._audio.play_buffer_preview(
            PREVIEW_TAG_SOURCE,
            raw,
            self._source_sr,
            loop=(self.current_mode() != MODE_STEADY),
        )
        self._update_play_buttons()

    @Slot()
    def toggle_preview_result(self) -> None:
        if self._audio.is_preview_playing(PREVIEW_TAG_RESULT):
            self._audio.stop_preview(PREVIEW_TAG_RESULT)
            self.result_wave.set_playhead(None)
            self._update_play_buttons()
            return
        res = self._latest_result
        if res is None:
            return
        self._audio.play_buffer_preview(
            PREVIEW_TAG_RESULT,
            res.audio,
            res.sample_rate,
            loop=res.is_loopable,
        )
        self._update_play_buttons()

    @Slot(float)
    def _on_result_wave_seek(self, sec: float) -> None:
        res = self._latest_result
        if res is None:
            return
        self._audio.play_buffer_preview(
            PREVIEW_TAG_RESULT,
            res.audio,
            res.sample_rate,
            loop=res.is_loopable,
            start_sec=sec,
        )
        self._update_play_buttons()

    @Slot(str, float, bool)
    def _on_preview_pos_changed(self, tag: str, pos_sec: float, is_playing: bool) -> None:
        if tag == PREVIEW_TAG_RESULT:
            self.result_wave.set_playhead(pos_sec if is_playing else None)
            self.source_wave.set_playhead(None)
        elif tag == PREVIEW_TAG_SOURCE:
            s0 = self._selection[0] if self._selection is not None else 0.0
            self.source_wave.set_playhead((s0 + pos_sec) if is_playing else None)
            self.result_wave.set_playhead(None)
        elif not is_playing:
            self.source_wave.set_playhead(None)
            self.result_wave.set_playhead(None)
        self._update_play_buttons()

    def ensure_exported_files(self) -> list[Path]:
        if self._cached_export_paths and all(p.exists() for p in self._cached_export_paths):
            return list(self._cached_export_paths)
        if self._selected_slice is None or self._source_path is None:
            self.statusMessage.emit("尚未载入可导出的延展素材")
            return []
        count = self.current_batch_count()
        try:
            items = export_sustain_variants(
                self._selected_slice,
                self._source_sr,
                self.current_params(),
                export_root=self._export_dir_provider(),
                source_stem=self._source_path.stem,
                variant_count=count,
            )
        except Exception as exc:
            self.statusMessage.emit(f"导出延展音频失败：{exc}")
            return []
        paths = [p for p, _ in items]
        self._cached_export_paths = paths
        self.filesExported.emit(paths)
        return list(paths)

    @Slot()
    def _on_drag_out(self) -> None:
        paths = self.ensure_exported_files()
        if paths:
            start_files_drag(self.drag_pill, paths)

    @Slot()
    def spot_to_reaper(self) -> None:
        res = self._latest_result
        if res is None:
            return
        paths = self.ensure_exported_files()
        if paths:
            self.spotResultRequested.emit(paths, bool(res.is_loopable), paths[0].name)

    @Slot()
    def _open_send_to_pad_menu(self) -> None:
        res = self._latest_result
        if res is None:
            self.statusMessage.emit("请先载入一条音效生成纹理后再送入画板")
            return
        menu = QMenu(self)
        act_auto = menu.addAction("装入首个空层槽（推荐）")
        menu.addSeparator()
        layer_acts = [menu.addAction(f"装入第 {i + 1} 层 (L{i + 1})") for i in range(8)]
        menu.addSeparator()
        act_pool = menu.addAction("追加到单素材随机池")

        chosen = menu.exec(self.send_pad_btn.mapToGlobal(self.send_pad_btn.rect().bottomLeft()))
        if chosen is None:
            return
        stem = self._source_path.stem if self._source_path is not None else "texture"
        tag = "loop" if res.is_loopable else "steady"
        clip_name = f"{stem}_{tag}_{res.duration_sec:.1f}s"

        if chosen is act_auto:
            self.sendBufferToPadRequested.emit(
                -1, res.audio, res.sample_rate, clip_name, self._file_id
            )
        elif chosen is act_pool:
            self.sendBufferToPadRequested.emit(
                -2, res.audio, res.sample_rate, clip_name, self._file_id
            )
        elif chosen in layer_acts:
            idx = layer_acts.index(chosen)
            self.sendBufferToPadRequested.emit(
                idx, res.audio, res.sample_rate, clip_name, self._file_id
            )
