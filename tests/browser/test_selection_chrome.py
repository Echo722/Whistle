"""Behavioral pixel regression tests for table row selection chrome at HiDPI scales."""

from __future__ import annotations

import os

import pytest
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QRect, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QStyle, QStyleOptionViewItem, QTableView

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from audiosearch.browser import theme
from audiosearch.browser.main_window import create_app
from audiosearch.browser.waveform_delegate import paint_selection_chrome


class _DummyTableModel(QAbstractTableModel):
    def __init__(self, rows: int = 10, cols: int = 4) -> None:
        super().__init__()
        self._rows = rows
        self._cols = cols

    def rowCount(self, parent: QModelIndex | None = None) -> int:  # noqa: N802
        if parent is not None and parent.isValid():
            return 0
        return self._rows

    def columnCount(self, parent: QModelIndex | None = None) -> int:  # noqa: N802
        if parent is not None and parent.isValid():
            return 0
        return self._cols

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        return None


def _make_table(*, reorder_mark_first: bool = True) -> QTableView:
    create_app([])
    tv = QTableView()
    tv.setObjectName("fileTable")
    tv.setAlternatingRowColors(True)
    tv.setShowGrid(False)
    tv.setModel(_DummyTableModel())
    if reorder_mark_first:
        header = tv.horizontalHeader()
        header.moveSection(header.visualIndex(3), 0)
    return tv


def _paint_cell(
    painter: QPainter,
    table: QTableView,
    row: int,
    logical_col: int,
    rect: QRect,
    *,
    selected: bool,
    active: bool = True,
) -> None:
    opt = QStyleOptionViewItem()
    opt.widget = table
    opt.rect = rect
    opt.state = QStyle.StateFlag.State_Enabled
    if active:
        opt.state |= QStyle.StateFlag.State_Active
    if selected:
        opt.state |= QStyle.StateFlag.State_Selected
    if row % 2:
        opt.features |= QStyleOptionViewItem.ViewItemFeature.Alternate
    style = table.style()
    if style is not None:
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, table)
    paint_selection_chrome(painter, opt, table.model().index(row, logical_col))


@pytest.mark.parametrize("dpr", [1.0, 1.25, 1.5, 1.75, 2.0, 2.5])
@pytest.mark.parametrize("row_h", [spec.table_row_h for spec in theme.UI_SCALE_PRESETS.values()])
def test_selection_chrome_no_bleed_on_hidpi_partial_repaints(dpr: float, row_h: int) -> None:
    """Stepping selection down/up with dirty-rect repaints leaves zero residual border pixels."""
    table = _make_table(reorder_mark_first=True)
    logical_order = (3, 0, 1, 2)
    col_widths = (33, 51, 45, 31)
    total_w = sum(col_widths)
    rows = 9
    bg = QColor(theme.CANVAS)

    try:
        for dx, dy in ((0, 0), (1, 1), (2, 117), (3, 118)):
            img_w = int(round((total_w + dx + 4) * dpr))
            img_h = int(round((rows * row_h + dy + 4) * dpr))
            img = QImage(img_w, img_h, QImage.Format.Format_ARGB32_Premultiplied)
            img.setDevicePixelRatio(dpr)
            img.fill(bg)

            def paint_row(p: QPainter, r_idx: int, *, selected: bool, active: bool = True) -> None:
                x = 0
                for lcol, cw in zip(logical_order, col_widths, strict=True):
                    _paint_cell(
                        p,
                        table,
                        r_idx,
                        lcol,
                        QRect(x, r_idx * row_h, cw, row_h),
                        selected=selected,
                        active=active,
                    )
                    x += cw

            p = QPainter(img)
            p.translate(dx, dy)
            for r_idx in range(rows):
                paint_row(p, r_idx, selected=False)
            p.end()

            # Walk selection down 0 -> 7 (reproduces the ↓ auditioning leak), then up 7 -> 2.
            prev: int | None = None
            for cur in [*range(8), *range(6, 1, -1)]:
                p = QPainter(img)
                p.translate(dx, dy)
                if prev is not None and abs(cur - prev) == 1:
                    dirty = QRect(0, min(prev, cur) * row_h, total_w, row_h * 2)
                    p.setClipRect(dirty)
                    p.fillRect(dirty, bg)
                    paint_row(p, prev, selected=False)
                    paint_row(p, cur, selected=True)
                else:
                    dirty = QRect(0, cur * row_h, total_w, row_h)
                    p.setClipRect(dirty)
                    p.fillRect(dirty, bg)
                    paint_row(p, cur, selected=True)
                p.end()

                # Simulate single-cell update (Mark dot / waveform playhead) on active row.
                for vis_idx in (0, 2):
                    cx = sum(col_widths[:vis_idx])
                    cr = QRect(cx, cur * row_h, col_widths[vis_idx], row_h)
                    p = QPainter(img)
                    p.translate(dx, dy)
                    p.setClipRect(cr)
                    p.fillRect(cr, bg)
                    _paint_cell(p, table, cur, logical_order[vis_idx], cr, selected=True)
                    p.end()
                prev = cur

            # Repaint final row inactive, then active again.
            for is_active in (False, True):
                p = QPainter(img)
                p.translate(dx, dy)
                dirty = QRect(0, 2 * row_h, total_w, row_h)
                p.setClipRect(dirty)
                p.fillRect(dirty, bg)
                paint_row(p, 2, selected=True, active=is_active)
                p.end()

            ref = QImage(img.size(), img.format())
            ref.setDevicePixelRatio(dpr)
            ref.fill(bg)
            p = QPainter(ref)
            p.translate(dx, dy)
            for r_idx in range(rows):
                paint_row(p, r_idx, selected=(r_idx == 2))
            p.end()

            assert img == ref, (
                f"Residual pixel mismatch at dpr={dpr}, row_h={row_h}, offset=({dx},{dy})"
            )
    finally:
        table.close()


@pytest.mark.parametrize("dpr", [1.0, 1.25, 1.5, 1.75, 2.0])
@pytest.mark.parametrize("row_h", [spec.table_row_h for spec in theme.UI_SCALE_PRESETS.values()])
def test_selection_chrome_borders_flush_and_accent_only_on_first_visual_col(
    dpr: float, row_h: int
) -> None:
    """Top/bottom borders stay flush inside the cell; left accent paints only in visual col 0."""
    table = _make_table(reorder_mark_first=True)
    bg = QColor("#000000")
    w, h = 120, row_h * 6
    try:
        for row in range(1, 5):
            r = QRect(10, row * row_h, 60, row_h)
            probe = QImage(
                int(round(w * dpr)), int(round(h * dpr)), QImage.Format.Format_ARGB32_Premultiplied
            )
            probe.setDevicePixelRatio(dpr)
            probe.fill(bg)
            p = QPainter(probe)
            p.fillRect(r, theme.SELECT)
            p.end()
            probe_y = int((row + 0.5) * row_h * dpr)
            xs = [
                px
                for px in range(probe.width())
                if probe.pixelColor(px, probe_y) == theme.SELECT
            ]
            mid_probe_x = xs[len(xs) // 2]
            ys = [
                py
                for py in range(probe.height())
                if probe.pixelColor(mid_probe_x, py) == theme.SELECT
            ]
            rx0, rx1 = xs[0], xs[-1]
            ry0, ry1 = ys[0], ys[-1]

            # Logical col 3 is moved to visual col 0 -> should have left accent bar.
            img_first = QImage(probe.size(), probe.format())
            img_first.setDevicePixelRatio(dpr)
            img_first.fill(bg)
            p = QPainter(img_first)
            _paint_cell(p, table, row, 3, r, selected=True)
            p.end()

            mid_x = (rx0 + rx1) // 2
            assert img_first.pixelColor(mid_x, ry0) == theme.SELECT_BORDER
            assert img_first.pixelColor(mid_x, ry1) == theme.SELECT_BORDER
            assert img_first.pixelColor(mid_x, ry0 - 1) == bg
            assert img_first.pixelColor(mid_x, ry1 + 1) == bg
            assert img_first.pixelColor(rx0, (ry0 + ry1) // 2) == theme.SELECT_MARK
            assert img_first.pixelColor(rx0 - 1, (ry0 + ry1) // 2) == bg
            assert img_first.pixelColor(rx1 + 1, (ry0 + ry1) // 2) == bg

            # Logical col 0 is at visual col 1 -> must NOT paint left accent bar.
            img_other = QImage(probe.size(), probe.format())
            img_other.setDevicePixelRatio(dpr)
            img_other.fill(bg)
            p = QPainter(img_other)
            _paint_cell(p, table, row, 0, r, selected=True)
            p.end()
            assert img_other.pixelColor(rx0, (ry0 + ry1) // 2) == theme.SELECT
    finally:
        table.close()


def test_selection_chrome_handles_tiny_and_invalid_rects() -> None:
    """Narrow/short or invalid rects never raise or paint outside bounds."""
    table = _make_table(reorder_mark_first=True)
    bg = QColor("#000000")
    img = QImage(20, 20, QImage.Format.Format_ARGB32_Premultiplied)
    try:
        for rect in (QRect(), QRect(5, 5, 1, 1), QRect(5, 5, 2, 2), QRect(5, 5, 1, 6)):
            img.fill(bg)
            p = QPainter(img)
            _paint_cell(p, table, 0, 3, rect, selected=True)
            p.end()
            for px in range(img.width()):
                for py in range(img.height()):
                    inside = rect.isValid() and rect.contains(px, py)
                    if not inside:
                        assert img.pixelColor(px, py) == bg
    finally:
        table.close()
