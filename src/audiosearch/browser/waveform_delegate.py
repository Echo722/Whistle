"""Waveform table cell delegate (QPixmap cached) and viewport-driven thumbnail loader."""

from __future__ import annotations

import math
import sqlite3
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path

import numpy as np
from PySide6.QtCore import QModelIndex, QObject, QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QStyle, QStyledItemDelegate, QStyleOptionViewItem, QTableView, QWidget

from audiosearch.browser import theme
from audiosearch.browser.theme import spectral_color_luts
from audiosearch.library.peaks import (
    compute_thumbnail_with_spectral,
    decode_thumbnail_spectral,
    resample_spectral_columns,
    shape_thumbnail_envelope,
    thumbnail_width_fraction,
)
from audiosearch.library.store import LibraryStore, safe_path_exists

PAD_X = 6
PAD_Y = 3

ZERO_LINE = QColor("#34322E")
ZERO_LINE_SELECTED = QColor("#594238")
COLUMN_DIVIDER = QColor("#2B2926")
COLUMN_DIVIDER_SELECTED = QColor("#5A3E33")
END_CAP = QColor("#45423B")
PEAK_NORMAL = QColor("#878177")
PEAK_SELECTED = QColor("#D5CEC2")
PEAK_OFFLINE = QColor("#4F4B45")
PEAK_PLAYED = QColor("#D97757")
PLAYHEAD = QColor("#E38566")
HOVER_LINE = QColor(217, 119, 87, 165)


def _first_visible_visual_col(table: QTableView) -> int:
    header = table.horizontalHeader()
    count = header.count()
    first = count
    for logical in range(count):
        if not table.isColumnHidden(logical):
            vis = header.visualIndex(logical)
            if 0 <= vis < first:
                first = vis
    return first


def paint_selection_chrome(
    painter: QPainter, opt: QStyleOptionViewItem, index: QModelIndex
) -> None:
    """Paint subtle vertical column dividers plus top/bottom selection borders and left accent bar."""
    r = opt.rect
    if not r.isValid():
        return
    is_selected = bool(opt.state & QStyle.StateFlag.State_Selected)

    painter.save()
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        # Clip and fill inside exact cell bounds so non-cosmetic strokes cannot bleed
        # into neighboring rows/columns during HiDPI partial repaints.
        painter.setClipRect(r, Qt.ClipOperation.IntersectClip)
        if not is_selected:
            painter.fillRect(r.right(), r.top(), 1, r.height(), COLUMN_DIVIDER)
            return

        is_active = bool(opt.state & QStyle.StateFlag.State_Active)
        border_color = theme.SELECT_BORDER if is_active else theme.SELECT_BORDER_INACTIVE
        mark_color = theme.SELECT_MARK if is_active else theme.SELECT_MARK_INACTIVE

        if r.height() >= 3:
            painter.fillRect(r.right(), r.top() + 1, 1, r.height() - 2, COLUMN_DIVIDER_SELECTED)
        painter.fillRect(r.left(), r.top(), r.width(), 1, border_color)
        painter.fillRect(r.left(), r.bottom(), r.width(), 1, border_color)

        if isinstance(opt.widget, QTableView):
            header = opt.widget.horizontalHeader()
            cached = getattr(opt.widget, "_first_visible_visual_col_cached", None)
            first_vis = int(cached) if cached is not None else _first_visible_visual_col(opt.widget)
            if header.visualIndex(index.column()) == first_vis:
                painter.fillRect(r.left(), r.top(), min(3, r.width()), r.height(), mark_color)
    finally:
        painter.restore()


class WaveformItemDelegate(QStyledItemDelegate):
    """Renders mono waveform thumbnails, live playhead, and hover seek guide."""

    def __init__(self, parent: QWidget | None = None, *, max_pixmaps: int = 512) -> None:
        super().__init__(parent)
        self._max_pixmaps = max_pixmaps
        self._pixmap_cache: OrderedDict[
            tuple[int, int, int, int, int, int, int, int, int, int], QPixmap
        ] = OrderedDict()
        self._playing_file_id: int | None = None
        self._playing_ratio: float | None = None
        self._hover_row: int = -1
        self._hover_ratio: float | None = None
        self._spectral_peaks: bool = False

    def set_spectral_peaks(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if self._spectral_peaks == enabled:
            return
        self._spectral_peaks = enabled
        self.clear_cache()

    @staticmethod
    def waveform_rect(cell_rect: QRect, duration_seconds: float) -> QRect:
        inner = cell_rect.adjusted(PAD_X, PAD_Y, -PAD_X, -PAD_Y)
        if inner.width() <= 2 or inner.height() <= 2:
            return QRect()
        frac = thumbnail_width_fraction(duration_seconds)
        if not math.isfinite(frac):
            frac = 1.0
        frac = max(0.0, min(1.0, frac))
        draw_w = min(
            inner.width(),
            max(4, int(round(inner.width() * frac))),
        )
        return QRect(inner.left(), inner.top(), draw_w, inner.height())

    @staticmethod
    def seek_ratio_for_x(
        cell_rect: QRect, x: float, duration_seconds: float = 0.0
    ) -> float | None:
        wrect = WaveformItemDelegate.waveform_rect(cell_rect, duration_seconds)
        if not wrect.isValid() or wrect.width() <= 0:
            return None
        if x > wrect.right() + 2:
            return None
        return max(0.0, min(1.0, float((x - wrect.left()) / max(1, wrect.width()))))

    def set_playing_state(self, file_id: int | None, ratio: float | None) -> None:
        self._playing_file_id = file_id
        if ratio is None or not math.isfinite(float(ratio)):
            self._playing_ratio = None
        else:
            self._playing_ratio = max(0.0, min(1.0, float(ratio)))

    def set_hover_state(self, row: int, ratio: float | None) -> None:
        self._hover_row = row
        if ratio is None or not math.isfinite(float(ratio)):
            self._hover_ratio = None
        else:
            self._hover_ratio = max(0.0, min(1.0, float(ratio)))

    def invalidate_file(self, file_id: int) -> None:
        stale = [k for k in self._pixmap_cache if k[0] == file_id]
        for k in stale:
            self._pixmap_cache.pop(k, None)

    def clear_cache(self) -> None:
        self._pixmap_cache.clear()

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.state &= ~QStyle.StateFlag.State_HasFocus
        opt.text = ""
        opt.icon = QIcon()
        style = opt.widget.style() if opt.widget is not None else None
        if style is not None:
            style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)

        inner = opt.rect.adjusted(PAD_X, PAD_Y, -PAD_X, -PAD_Y)
        if inner.width() <= 2 or inner.height() <= 2:
            paint_selection_chrome(painter, opt, index)
            return

        model = index.model()
        if hasattr(model, "peek_record_at"):
            rec = model.peek_record_at(index.row())
        elif hasattr(model, "record_at"):
            rec = model.record_at(index.row())
        else:
            rec = None
        if rec is None:
            paint_selection_chrome(painter, opt, index)
            return

        wrect = self.waveform_rect(opt.rect, rec.duration_sec)
        if not wrect.isValid():
            paint_selection_chrome(painter, opt, index)
            return
        draw_w = wrect.width()
        draw_h = wrect.height()
        has_end_cap = draw_w < inner.width()

        painter.save()
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

            is_selected = bool(opt.state & QStyle.StateFlag.State_Selected)
            thumb_blob = model.thumbnail_for(rec) if hasattr(model, "thumbnail_for") else rec.thumb_blob
            spectral_blob = (
                model.spectral_thumbnail_for(rec)
                if hasattr(model, "spectral_thumbnail_for")
                else rec.spectral_thumb_blob
            )
            is_playing = (
                self._playing_file_id is not None
                and rec.id == self._playing_file_id
                and self._playing_ratio is not None
            )

            if thumb_blob:
                dpr = float(opt.widget.devicePixelRatioF()) if opt.widget is not None else 1.0
                dpr = max(1.0, dpr)
                if is_playing:
                    self._paint_playing_cell(
                        painter,
                        rec.id,
                        rec.mtime_ns,
                        wrect,
                        thumb_blob,
                        self._playing_ratio or 0.0,
                        dpr=dpr,
                        is_selected=is_selected,
                        is_available=rec.is_available,
                        has_end_cap=has_end_cap,
                        spectral_blob=spectral_blob,
                    )
                else:
                    pixmap = self._get_or_render_pixmap(
                        rec.id,
                        rec.mtime_ns,
                        draw_w,
                        draw_h,
                        thumb_blob,
                        dpr=dpr,
                        is_selected=is_selected,
                        is_available=rec.is_available,
                        has_end_cap=has_end_cap,
                        spectral_blob=spectral_blob,
                        played=False,
                    )
                    painter.drawPixmap(wrect.topLeft(), pixmap)
            else:
                mid_y = wrect.top() + draw_h / 2.0
                zero_color = ZERO_LINE_SELECTED if is_selected else ZERO_LINE
                painter.setPen(QPen(zero_color, 1))
                painter.drawLine(QPointF(wrect.left(), mid_y), QPointF(wrect.right(), mid_y))
                if has_end_cap:
                    cap_x = float(wrect.right())
                    painter.setPen(QPen(END_CAP, 1))
                    painter.drawLine(
                        QPointF(cap_x, wrect.top() + 2.0),
                        QPointF(cap_x, max(wrect.top() + 2.0, float(wrect.bottom()) - 2.0)),
                    )
                if is_playing:
                    play_x = min(
                        float(wrect.right()),
                        wrect.left() + (self._playing_ratio or 0.0) * draw_w,
                    )
                    painter.setPen(QPen(PLAYHEAD, 1.5))
                    painter.drawLine(QPointF(play_x, wrect.top()), QPointF(play_x, wrect.bottom()))

            if index.row() == self._hover_row and self._hover_ratio is not None:
                hx = min(float(wrect.right()), wrect.left() + self._hover_ratio * draw_w)
                painter.setPen(QPen(HOVER_LINE, 1))
                painter.drawLine(QPointF(hx, wrect.top()), QPointF(hx, wrect.bottom()))
        finally:
            painter.restore()
        paint_selection_chrome(painter, opt, index)

    def _get_or_render_pixmap(
        self,
        file_id: int,
        mtime_ns: int,
        draw_w: int,
        draw_h: int,
        thumb_blob: bytes,
        *,
        dpr: float,
        is_selected: bool,
        is_available: bool,
        has_end_cap: bool,
        spectral_blob: bytes | None,
        played: bool,
    ) -> QPixmap:
        dpr_int = max(100, int(round(dpr * 100)))
        state_key = 2 if not is_available else (1 if is_selected else 0)
        has_spec_key = int(bool(spectral_blob)) if self._spectral_peaks else 0
        cache_key = (
            file_id,
            mtime_ns,
            draw_w,
            draw_h,
            state_key,
            dpr_int,
            int(has_end_cap),
            int(self._spectral_peaks),
            has_spec_key,
            int(played),
        )
        pixmap = self._pixmap_cache.get(cache_key)
        if pixmap is None:
            pixmap = self._render_static_pixmap(
                draw_w,
                draw_h,
                thumb_blob,
                dpr=dpr,
                is_selected=is_selected,
                is_available=is_available,
                has_end_cap=has_end_cap,
                spectral_blob=spectral_blob,
                played=played,
            )
            self._pixmap_cache[cache_key] = pixmap
            while len(self._pixmap_cache) > self._max_pixmaps:
                self._pixmap_cache.popitem(last=False)
        else:
            self._pixmap_cache.move_to_end(cache_key)
        return pixmap

    def _render_static_pixmap(
        self,
        width: int,
        height: int,
        thumb_blob: bytes,
        *,
        dpr: float,
        is_selected: bool,
        is_available: bool,
        has_end_cap: bool,
        spectral_blob: bytes | None = None,
        played: bool = False,
    ) -> QPixmap:
        px_w = max(1, int(round(width * dpr)))
        px_h = max(1, int(round(height * dpr)))
        pixmap = QPixmap(px_w, px_h)
        pixmap.setDevicePixelRatio(dpr)
        pixmap.fill(Qt.GlobalColor.transparent)

        p = QPainter()
        if p.begin(pixmap):
            try:
                p.setRenderHint(QPainter.RenderHint.Antialiasing, dpr > 1.05)
                pen_w = 1.0 / dpr
                mid_y = height / 2.0
                p.setPen(QPen(ZERO_LINE_SELECTED if is_selected else ZERO_LINE, pen_w))
                p.drawLine(QPointF(0.0, mid_y), QPointF(float(max(0, width - 1)), mid_y))

                envelope = shape_thumbnail_envelope(thumb_blob)
                spec_arr = (
                    decode_thumbnail_spectral(spectral_blob)
                    if (self._spectral_peaks and is_available and spectral_blob)
                    else np.zeros((0, 2), dtype=np.uint8)
                )
                use_spectral = envelope.shape[0] > 0 and spec_arr.shape[0] == envelope.shape[0]
                if use_spectral:
                    samples, col_spec = resample_spectral_columns(envelope, spec_arr, px_w)
                    if samples.size > 0:
                        amp = max(height / 2.0 - 1.5, 2.0)
                        normal_lut, played_lut = spectral_color_luts()
                        lut = played_lut if played else normal_lut
                        last_key: tuple[int, int] | None = None
                        for col in range(px_w):
                            half = float(samples[col]) * amp
                            if half >= 0.35:
                                key = (int(col_spec[col, 0]) >> 2, int(col_spec[col, 1]) >> 5)
                                if key != last_key:
                                    last_key = key
                                    p.setPen(QPen(lut[key[0]][key[1]], pen_w))
                                xf = (col + 0.5) / dpr
                                p.drawLine(QPointF(xf, mid_y - half), QPointF(xf, mid_y + half))
                else:
                    samples = _sample_columns(envelope, px_w)
                    if samples.size > 0:
                        amp = max(height / 2.0 - 1.5, 2.0)
                        color = (
                            PEAK_PLAYED
                            if played
                            else (
                                PEAK_OFFLINE
                                if not is_available
                                else (PEAK_SELECTED if is_selected else PEAK_NORMAL)
                            )
                        )
                        p.setPen(QPen(color, pen_w))
                        for col in range(px_w):
                            half = float(samples[col]) * amp
                            if half >= 0.35:
                                xf = (col + 0.5) / dpr
                                p.drawLine(QPointF(xf, mid_y - half), QPointF(xf, mid_y + half))

                if has_end_cap and width >= 4:
                    cap_x = float(width) - 0.5 / dpr
                    p.setPen(QPen(END_CAP, pen_w))
                    p.drawLine(
                        QPointF(cap_x, 2.0),
                        QPointF(cap_x, max(2.0, float(height) - 2.0)),
                    )
            finally:
                p.end()
        return pixmap

    def _paint_playing_cell(
        self,
        painter: QPainter,
        file_id: int,
        mtime_ns: int,
        wrect: QRect,
        thumb_blob: bytes,
        ratio: float,
        *,
        dpr: float,
        is_selected: bool,
        is_available: bool,
        has_end_cap: bool,
        spectral_blob: bytes | None = None,
    ) -> None:
        width = wrect.width()
        height = wrect.height()
        unplayed_pm = self._get_or_render_pixmap(
            file_id,
            mtime_ns,
            width,
            height,
            thumb_blob,
            dpr=dpr,
            is_selected=is_selected,
            is_available=is_available,
            has_end_cap=has_end_cap,
            spectral_blob=spectral_blob,
            played=False,
        )
        played_pm = self._get_or_render_pixmap(
            file_id,
            mtime_ns,
            width,
            height,
            thumb_blob,
            dpr=dpr,
            is_selected=is_selected,
            is_available=is_available,
            has_end_cap=has_end_cap,
            spectral_blob=spectral_blob,
            played=True,
        )
        play_x = min(
            float(wrect.right()),
            wrect.left() + max(0.0, min(1.0, ratio)) * width,
        )
        right_edge = float(wrect.left() + width)
        if play_x <= wrect.left():
            painter.drawPixmap(wrect.topLeft(), unplayed_pm)
        elif play_x >= right_edge:
            painter.drawPixmap(wrect.topLeft(), played_pm)
        else:
            split_w = max(0.0, play_x - wrect.left())
            painter.save()
            painter.setClipRect(QRectF(wrect.left(), wrect.top(), split_w, height))
            painter.drawPixmap(wrect.topLeft(), played_pm)
            painter.setClipRect(
                QRectF(play_x, wrect.top(), max(0.0, right_edge - play_x), height)
            )
            painter.drawPixmap(wrect.topLeft(), unplayed_pm)
            painter.restore()

        painter.setPen(QPen(PLAYHEAD, 1.5))
        painter.drawLine(QPointF(play_x, wrect.top()), QPointF(play_x, wrect.bottom()))


def _sample_columns(envelope: np.ndarray, cols: int) -> np.ndarray:
    """Resample 1D peak envelope into ``cols`` physical pixel columns (interp up, max down)."""
    n_pts = int(envelope.shape[0])
    if cols <= 0 or n_pts <= 0:
        return np.zeros(0, dtype=np.float32)
    if cols == n_pts:
        return envelope.astype(np.float32, copy=False)
    if cols > n_pts:
        xp = np.arange(n_pts, dtype=np.float32)
        x = np.linspace(0.0, float(n_pts - 1), cols, dtype=np.float32)
        return np.interp(x, xp, envelope).astype(np.float32, copy=False)
    out = np.empty(cols, dtype=np.float32)
    for col in range(cols):
        i0 = (col * n_pts) // cols
        i1 = ((col + 1) * n_pts) // cols
        if i1 <= i0:
            i1 = min(n_pts, i0 + 1)
        out[col] = float(envelope[i0:i1].max())
    return out


class ThumbnailManager(QObject):
    """Viewport-prioritized background waveform thumbnail decoder and batch writer."""

    thumbnailsReady = Signal()

    def __init__(
        self,
        store: LibraryStore,
        parent: QObject | None = None,
        *,
        max_threads: int = 4,
        mem_cache_size: int = 4096,
    ) -> None:
        super().__init__(parent)
        self._store = store
        self._max_threads = max(1, max_threads)
        self._mem_cache_size = max(64, mem_cache_size)

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._db_write_lock = threading.Lock()
        self._closed = False
        self._pending: deque[tuple[int, int, Path]] = deque()
        self._pending_keys: set[tuple[int, int]] = set()
        self._in_flight: dict[tuple[int, int], bool] = {}
        self._upgrade_spectral: dict[tuple[int, int], Path] = {}
        self._ready_ids: set[int] = set()
        self._threads: list[threading.Thread] = []
        self._mem_cache: OrderedDict[tuple[int, int], tuple[bytes, bytes | None]] = OrderedDict()
        self._failed_keys: OrderedDict[tuple[int, int], None] = OrderedDict()
        self._offline_non_spectral: OrderedDict[tuple[int, int], None] = OrderedDict()
        self._require_spectral = False

    def clear_failed(self) -> None:
        """Clear failed/offline markers so newly mounted or recovered files can retry."""
        with self._lock:
            self._failed_keys.clear()
            self._offline_non_spectral.clear()

    def get_cached(self, file_id: int, mtime_ns: int) -> bytes | None:
        key = (file_id, mtime_ns)
        with self._lock:
            val = self._mem_cache.get(key)
            if val is not None:
                self._mem_cache.move_to_end(key)
                return val[0]
            return None

    def get_cached_spectral(self, file_id: int, mtime_ns: int) -> bytes | None:
        key = (file_id, mtime_ns)
        with self._lock:
            val = self._mem_cache.get(key)
            if val is not None:
                self._mem_cache.move_to_end(key)
                return val[1]
            return None

    def drain_ready_ids(self) -> set[int]:
        with self._lock:
            if not self._ready_ids:
                return set()
            ids = set(self._ready_ids)
            self._ready_ids.clear()
            return ids

    def inject(
        self,
        file_id: int,
        mtime_ns: int,
        blob: bytes,
        spectral_blob: bytes | None = None,
    ) -> None:
        if not blob:
            return
        key = (file_id, mtime_ns)
        spec_clean = spectral_blob or None
        should_notify = False
        with self._lock:
            if self._closed:
                return
            existing = self._mem_cache.get(key)
            if spec_clean is None and existing is not None:
                spec_clean = existing[1]
            self._put_mem_cache_locked(key, (blob, spec_clean))
            self._failed_keys.pop(key, None)
            if spec_clean is not None:
                self._offline_non_spectral.pop(key, None)
            if file_id not in self._ready_ids:
                self._ready_ids.add(file_id)
                should_notify = len(self._ready_ids) == 1
        if should_notify:
            try:
                self.thumbnailsReady.emit()
            except RuntimeError:
                pass

    def request_visible(
        self, items: list[tuple[int, int, Path]], *, require_spectral: bool = False
    ) -> None:
        with self._cond:
            if self._closed:
                return
            self._require_spectral = bool(require_spectral)
            self._pending.clear()
            self._pending_keys.clear()
            for file_id, mtime_ns, path in items[:128]:
                key = (file_id, mtime_ns)
                cached = self._mem_cache.get(key)
                has_enough = cached is not None and (
                    not require_spectral
                    or cached[1] is not None
                    or key in self._offline_non_spectral
                )
                if key in self._in_flight:
                    if require_spectral and not self._in_flight[key]:
                        self._upgrade_spectral[key] = path
                    continue
                if has_enough or key in self._failed_keys or key in self._pending_keys:
                    continue
                self._pending.append((file_id, mtime_ns, path))
                self._pending_keys.add(key)

            if self._pending:
                while len(self._threads) < self._max_threads:
                    worker = threading.Thread(
                        target=self._worker_loop,
                        name=f"thumb-worker-{len(self._threads)}",
                        daemon=True,
                    )
                    self._threads.append(worker)
                    worker.start()
                self._cond.notify_all()

    def wait_for_files(
        self, file_ids: list[int] | None = None, timeout: float = 2.0
    ) -> bool:
        """Drop queued thumbnail jobs for ``file_ids`` (or all) and wait for in-flight handles."""
        target_set = {int(fid) for fid in file_ids} if file_ids else None
        deadline = time.monotonic() + max(0.05, float(timeout))
        with self._cond:
            if target_set is None:
                self._pending.clear()
                self._pending_keys.clear()
            else:
                kept = deque(item for item in self._pending if item[0] not in target_set)
                self._pending = kept
                self._pending_keys = {(fid, mtime) for fid, mtime, _p in kept}
            while not self._closed:
                busy = any(
                    target_set is None or fid in target_set for fid, _mtime in self._in_flight
                )
                if not busy:
                    return True
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False
                self._cond.wait(timeout=rem)
            return True

    def begin_shutdown(self) -> list[threading.Thread]:
        """Signal all thumbnail workers to stop immediately without blocking."""
        with self._cond:
            self._closed = True
            self._pending.clear()
            self._pending_keys.clear()
            self._ready_ids.clear()
            threads = list(self._threads)
            self._cond.notify_all()
        return threads

    def shutdown(self, timeout_ms: int = 1500) -> None:
        threads = self.begin_shutdown()
        deadline = time.monotonic() + max(0.0, timeout_ms / 1000.0)
        for worker in threads:
            rem = max(0.0, deadline - time.monotonic())
            worker.join(timeout=rem)

    def _put_mem_cache_locked(self, key: tuple[int, int], entry: tuple[bytes, bytes | None]) -> None:
        self._mem_cache[key] = entry
        self._mem_cache.move_to_end(key)
        while len(self._mem_cache) > self._mem_cache_size:
            self._mem_cache.popitem(last=False)

    def _mark_failed_locked(self, key: tuple[int, int]) -> None:
        self._failed_keys[key] = None
        self._failed_keys.move_to_end(key)
        while len(self._failed_keys) > self._mem_cache_size:
            self._failed_keys.popitem(last=False)

    def _mark_offline_non_spectral_locked(self, key: tuple[int, int]) -> None:
        self._offline_non_spectral[key] = None
        self._offline_non_spectral.move_to_end(key)
        while len(self._offline_non_spectral) > self._mem_cache_size:
            self._offline_non_spectral.popitem(last=False)

    @staticmethod
    def _is_transient_db_error(exc: Exception) -> bool:
        if isinstance(exc, sqlite3.OperationalError):
            msg = str(exc).lower()
            return "locked" in msg or "busy" in msg
        return False

    def _worker_loop(self) -> None:
        write_buffer: list[tuple[int, int, bytes, bytes | None]] = []
        try:
            while True:
                with self._cond:
                    while not self._closed and not self._pending:
                        if write_buffer:
                            batch = list(write_buffer)
                            write_buffer.clear()
                            self._cond.release()
                            try:
                                self._flush_batch(batch)
                            finally:
                                self._cond.acquire()
                            continue
                        self._cond.wait(timeout=1.0)
                    if self._closed:
                        break
                    file_id, mtime_ns, path = self._pending.popleft()
                    req_spectral = self._require_spectral
                    key = (file_id, mtime_ns)
                    self._pending_keys.discard(key)
                    self._in_flight[key] = req_spectral

                blob: bytes | None = None
                spec_blob: bytes | None = None
                from_db = False
                transient_failure = False
                offline_non_spectral = False
                try:
                    entry, needs_persist = (
                        self._store.get_cached_thumbnail_entry_with_status(
                            file_id, mtime_ns, persist=False
                        )
                    )
                    if entry is not None and (not req_spectral or entry[1] is not None):
                        blob, spec_blob = entry
                        from_db = not needs_persist
                    elif safe_path_exists(path):
                        blob, spec = compute_thumbnail_with_spectral(path)
                        if not blob:
                            blob = None
                        spec_blob = spec or None
                    elif entry is not None:
                        blob, spec_blob = entry
                        from_db = not needs_persist
                        if req_spectral and spec_blob is None:
                            offline_non_spectral = True
                    else:
                        transient_failure = True
                except Exception as exc:
                    blob = None
                    spec_blob = None
                    if self._is_transient_db_error(exc) or not safe_path_exists(path):
                        transient_failure = True

                should_notify = False
                with self._cond:
                    self._in_flight.pop(key, None)
                    upgrade_path = self._upgrade_spectral.pop(key, None)
                    closed = self._closed
                    if blob is None:
                        if not transient_failure:
                            self._mark_failed_locked(key)
                    else:
                        if offline_non_spectral:
                            self._mark_offline_non_spectral_locked(key)
                        elif spec_blob is not None:
                            self._offline_non_spectral.pop(key, None)
                        existing = self._mem_cache.get(key)
                        already_populated = existing is not None and (
                            existing[1] is not None or spec_blob is None
                        )
                        if not already_populated:
                            self._put_mem_cache_locked(key, (blob, spec_blob))
                            if not closed:
                                if not from_db:
                                    write_buffer.append((file_id, mtime_ns, blob, spec_blob))
                                if file_id not in self._ready_ids:
                                    self._ready_ids.add(file_id)
                                    should_notify = len(self._ready_ids) == 1
                        if (
                            not closed
                            and upgrade_path is not None
                            and spec_blob is None
                            and not offline_non_spectral
                            and key not in self._failed_keys
                            and key not in self._pending_keys
                        ):
                            self._pending.append((file_id, mtime_ns, upgrade_path))
                            self._pending_keys.add(key)
                    self._cond.notify_all()

                if should_notify:
                    try:
                        self.thumbnailsReady.emit()
                    except RuntimeError:
                        pass

                if len(write_buffer) >= 20:
                    batch = list(write_buffer)
                    write_buffer.clear()
                    self._flush_batch(batch)
        finally:
            if write_buffer and not self._closed:
                self._flush_batch(list(write_buffer))
            write_buffer.clear()
            self._store.close_current_thread()

    def _flush_batch(self, batch: list[tuple[int, int, bytes, bytes | None]]) -> None:
        if not batch:
            return
        with self._db_write_lock:
            try:
                self._store.save_cached_thumbnail_entries(batch)
            except Exception:
                pass
