"""Dialog for inspecting, filtering, exporting, ignoring, and targetedly retrying scan errors."""

from __future__ import annotations

import csv
import datetime as _dt
import threading
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QCloseEvent, QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from audiosearch.browser.file_table import reveal_in_explorer
from audiosearch.browser.formatting import format_size
from audiosearch.browser.theme import mono_font
from audiosearch.library.scanner import (
    SCAN_ERROR_CATEGORIES,
    LibraryScanner,
    RetryErrorsReport,
)
from audiosearch.library.store import LibraryStore, ScanErrorRecord


class _RetrySignals(QObject):
    progress = Signal(int, int, str)  # (done, total, filename)
    done = Signal(object)  # RetryErrorsReport
    failed = Signal(str)


def _format_ts(ts: float) -> str:
    if not ts or ts <= 0:
        return "—"
    try:
        return _dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
    except (OSError, OverflowError, ValueError):
        return "—"


class ScanErrorsDialog(QDialog):
    """Inspect persistent scan errors, filter by reason, reveal in Explorer, and retry in place."""

    DISPLAY_ROW_LIMIT = 2000

    def __init__(
        self,
        store: LibraryStore,
        *,
        initial_root_id: int | None = None,
        include_videos: bool = True,
        on_changed: Callable[[bool | int], None] | None = None,
        is_scan_busy: Callable[[], bool] | None = None,
        on_retry_lifecycle: Callable[[threading.Thread | None, LibraryScanner | None], None]
        | None = None,
        on_async_settled: Callable[[RetryErrorsReport], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("扫描异常管理")
        self.resize(980, 640)
        self._store = store
        self._include_videos = bool(include_videos)
        self._on_changed = on_changed
        self._is_scan_busy_cb = is_scan_busy
        self._on_retry_lifecycle = on_retry_lifecycle
        self._on_async_settled = on_async_settled
        self._active_filter_key: str = "__all__"  # '__all__' | '__ignored__' | error_code
        self._records: list[ScanErrorRecord] = []
        self._has_more_rows = False
        self._last_worker_report: RetryErrorsReport | None = None
        self._notified_report = False
        self._notify_lock = threading.Lock()
        self._dismiss_completed = False
        self._dismissed_once = False
        self._was_scan_busy = False
        self._chip_buttons: dict[str, QPushButton] = {}
        self._retry_scanner: LibraryScanner | None = None
        self._retry_thread: threading.Thread | None = None
        self._closing = False
        self._retry_signals = _RetrySignals(self)
        self._retry_signals.progress.connect(self._on_retry_progress)
        self._retry_signals.done.connect(self._on_retry_done)
        self._retry_signals.failed.connect(self._on_retry_failed)
        self._busy_poll_timer = QTimer(self)
        self._busy_poll_timer.setInterval(500)
        self._busy_poll_timer.timeout.connect(self._on_busy_poll_tick)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(16, 14, 16, 14)
        root_layout.setSpacing(10)

        # Header summary & controls
        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        root_lbl = QLabel("目录:")
        root_lbl.setProperty("role", "muted")
        self.root_combo = QComboBox()
        self.root_combo.setMinimumWidth(180)
        self._populate_roots(initial_root_id)
        self.root_combo.currentIndexChanged.connect(self._on_filter_changed)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("按文件名、路径或报错关键词筛选…")
        self.search_edit.setClearButtonEnabled(True)
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(160)
        self._search_timer.timeout.connect(self.reload)
        self.search_edit.textChanged.connect(lambda _t: self._search_timer.start())

        self.refresh_btn = QPushButton("刷新")
        self.refresh_btn.setProperty("variant", "ghost")
        self.refresh_btn.clicked.connect(self.reload)

        top_row.addWidget(root_lbl)
        top_row.addWidget(self.root_combo)
        top_row.addWidget(self.search_edit, 1)
        top_row.addWidget(self.refresh_btn)
        root_layout.addLayout(top_row)

        # Category filter chips
        self.chips_container = QWidget()
        self.chips_layout = QHBoxLayout(self.chips_container)
        self.chips_layout.setContentsMargins(0, 0, 0, 0)
        self.chips_layout.setSpacing(6)
        root_layout.addWidget(self.chips_container)

        self.limit_hint_label = QLabel("")
        self.limit_hint_label.setProperty("role", "muted")
        self.limit_hint_label.setWordWrap(True)
        self.limit_hint_label.setVisible(False)
        root_layout.addWidget(self.limit_hint_label)

        # Inline status banner (retry result / hints)
        self.banner_label = QLabel("")
        self.banner_label.setWordWrap(True)
        self.banner_label.setStyleSheet(
            "background: #2A2520; border: 1px solid #4A3828; border-radius: 6px; "
            "color: #F0B987; padding: 6px 10px;"
        )
        self.banner_label.setVisible(False)
        root_layout.addWidget(self.banner_label)

        # Progress bar (visible while targeted retry runs)
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedHeight(16)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setVisible(False)
        root_layout.addWidget(self.progress_bar)

        # Main error table
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["文件名", "原因分类", "中文说明", "大小", "相对路径", "重试", "最后发现"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(False)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(26)
        hdr = self.table.horizontalHeader()
        hdr.setStretchLastSection(False)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setColumnWidth(0, 210)
        self.table.setColumnWidth(4, 220)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        self.table.cellDoubleClicked.connect(self._on_row_double_clicked)
        root_layout.addWidget(self.table, 1)

        # Selected item diagnostics box
        detail_frame = QFrame()
        detail_frame.setObjectName("panel")
        detail_frame.setStyleSheet(
            "QFrame#panel { border: 1px solid #34322E; border-radius: 6px; }"
        )
        detail_layout = QVBoxLayout(detail_frame)
        detail_layout.setContentsMargins(10, 8, 10, 8)
        detail_layout.setSpacing(4)

        self.detail_path_label = QLabel(
            "选中上方条目可查看完整路径与原始底层报错；双击行可在资源管理器中定位"
        )
        self.detail_path_label.setProperty("role", "muted")
        self.detail_path_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.detail_path_label.setWordWrap(True)
        detail_layout.addWidget(self.detail_path_label)

        self.raw_error_view = QPlainTextEdit()
        self.raw_error_view.setReadOnly(True)
        self.raw_error_view.setFixedHeight(62)
        self.raw_error_view.setFont(mono_font(9))
        self.raw_error_view.setPlaceholderText("原始底层错误信息…")
        detail_layout.addWidget(self.raw_error_view)
        root_layout.addWidget(detail_frame)

        # Action bar
        actions = QHBoxLayout()
        actions.setSpacing(8)

        self.retry_all_btn = QPushButton("重试全部")
        self.retry_all_btn.setProperty("variant", "primary")
        self.retry_all_btn.clicked.connect(self._on_retry_all)

        self.retry_sel_btn = QPushButton("重试选中")
        self.retry_sel_btn.setProperty("variant", "secondary")
        self.retry_sel_btn.clicked.connect(self._on_retry_selected)

        self.reveal_btn = QPushButton("定位文件")
        self.reveal_btn.setProperty("variant", "secondary")
        self.reveal_btn.clicked.connect(self._on_reveal_selected)

        self.ignore_btn = QPushButton("忽略选中")
        self.ignore_btn.setProperty("variant", "ghost")
        self.ignore_btn.clicked.connect(self._on_toggle_ignore_selected)

        self.copy_path_btn = QPushButton("复制路径")
        self.copy_path_btn.setProperty("variant", "ghost")
        self.copy_path_btn.clicked.connect(self._on_copy_paths)

        self.export_csv_btn = QPushButton("导出 CSV…")
        self.export_csv_btn.setProperty("variant", "ghost")
        self.export_csv_btn.clicked.connect(self._on_export_csv)

        self.close_btn = QPushButton("关闭")
        self.close_btn.setProperty("variant", "ghost")
        self.close_btn.clicked.connect(self.close)

        actions.addWidget(self.retry_all_btn)
        actions.addWidget(self.retry_sel_btn)
        actions.addWidget(self.reveal_btn)
        actions.addWidget(self.ignore_btn)
        actions.addStretch(1)
        actions.addWidget(self.copy_path_btn)
        actions.addWidget(self.export_csv_btn)
        actions.addWidget(self.close_btn)
        root_layout.addLayout(actions)

        active_init, ignored_init = self._store.scan_error_category_counts(
            root_id=initial_root_id
        )
        if sum(active_init.values()) == 0 and ignored_init > 0:
            self._active_filter_key = "__ignored__"
        self.reload()

    def _populate_roots(self, initial_root_id: int | None) -> None:
        self.root_combo.blockSignals(True)
        self.root_combo.clear()
        self.root_combo.addItem("全部目录", None)
        select_idx = 0
        for root in self._store.list_roots():
            self.root_combo.addItem(root.label, root.id)
            if initial_root_id is not None and root.id == int(initial_root_id):
                select_idx = self.root_combo.count() - 1
        self.root_combo.setCurrentIndex(select_idx)
        self.root_combo.blockSignals(False)

    def _selected_root_id(self) -> int | None:
        data = self.root_combo.currentData()
        return None if data is None else int(data)

    def _rebuild_chips(self, active_by_code: dict[str, int], ignored_count: int) -> None:
        while self.chips_layout.count():
            item = self.chips_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._chip_buttons.clear()

        total_active = sum(active_by_code.values())
        chip_specs: list[tuple[str, str]] = [("__all__", f"全部 ({total_active:,})")]
        for code, label in SCAN_ERROR_CATEGORIES.items():
            cnt = active_by_code.get(code, 0)
            if cnt > 0 or self._active_filter_key == code:
                chip_specs.append((code, f"{label} ({cnt:,})"))
        for code, cnt in sorted(active_by_code.items()):
            if code not in SCAN_ERROR_CATEGORIES and cnt > 0:
                chip_specs.append((code, f"{code} ({cnt:,})"))
        if ignored_count > 0 or self._active_filter_key == "__ignored__":
            chip_specs.append(("__ignored__", f"已忽略 ({ignored_count:,})"))

        valid_keys = {k for k, _ in chip_specs}
        if self._active_filter_key not in valid_keys:
            self._active_filter_key = "__all__"

        for key, text in chip_specs:
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.setChecked(key == self._active_filter_key)
            btn.setProperty("variant", "chip")
            btn.clicked.connect(lambda _c=False, k=key: self._select_chip(k))
            self._chip_buttons[key] = btn
            self.chips_layout.addWidget(btn)
        self.chips_layout.addStretch(1)

    def _select_chip(self, key: str) -> None:
        self._active_filter_key = key
        for k, btn in self._chip_buttons.items():
            btn.setChecked(k == key)
        self.reload()

    @Slot()
    def _on_filter_changed(self) -> None:
        self.reload()

    def _external_scan_active(self) -> bool:
        return bool(self._is_scan_busy_cb and self._is_scan_busy_cb())

    def _query_filter_args(self) -> tuple[int | None, str | None, bool, str]:
        root_id = self._selected_root_id()
        ignored_only = self._active_filter_key == "__ignored__"
        err_code = (
            None
            if self._active_filter_key in ("__all__", "__ignored__")
            else self._active_filter_key
        )
        return root_id, err_code, ignored_only, self.search_edit.text()

    @Slot()
    def _on_busy_poll_tick(self) -> None:
        if self._closing:
            self._busy_poll_timer.stop()
            return
        if not self._external_scan_active():
            self._busy_poll_timer.stop()
            if self._was_scan_busy:
                self._was_scan_busy = False
                self._show_banner("")
                self.reload()

    def reload(self) -> None:
        root_id = self._selected_root_id()
        active_by_code, ignored_count = self._store.scan_error_category_counts(root_id=root_id)
        self._rebuild_chips(active_by_code, ignored_count)

        root_id, err_code, ignored_only, search_text = self._query_filter_args()
        rows = self._store.list_scan_errors(
            root_id=root_id,
            error_code=err_code,
            ignored_only=ignored_only,
            search=search_text,
            limit=self.DISPLAY_ROW_LIMIT + 1,
        )
        self._has_more_rows = len(rows) > self.DISPLAY_ROW_LIMIT
        self._records = rows[: self.DISPLAY_ROW_LIMIT]
        if self._has_more_rows:
            self.limit_hint_label.setText(
                f"列表仅展示前 {self.DISPLAY_ROW_LIMIT:,} 条记录"
                "（可输入关键词筛选；「重试全部」与「导出 CSV」仍作用于全部匹配项）。"
            )
            self.limit_hint_label.setVisible(True)
        else:
            self.limit_hint_label.setVisible(False)
        self._populate_table()
        if self._external_scan_active():
            self._was_scan_busy = True
            self._show_banner("后台正在扫描目录，请等待当前扫描完成或停止后再执行定向重试。")
            if not self._busy_poll_timer.isActive():
                self._busy_poll_timer.start()
        elif self._was_scan_busy:
            self._was_scan_busy = False
            self._busy_poll_timer.stop()
        self._update_button_states()

    def _populate_table(self) -> None:
        self.table.setRowCount(len(self._records))
        for row_idx, rec in enumerate(self._records):
            cat_label = SCAN_ERROR_CATEGORIES.get(rec.error_code, rec.error_code)
            prefix = "[目录] " if rec.entry_type == "dir" else ""
            name_item = QTableWidgetItem(f"{prefix}{rec.filename}")
            name_item.setData(Qt.ItemDataRole.UserRole, rec.id)
            cat_item = QTableWidgetItem(cat_label)
            msg_item = QTableWidgetItem(rec.error_message)
            size_item = QTableWidgetItem(
                "—" if rec.entry_type == "dir" else format_size(rec.size_bytes)
            )
            size_item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            rel_disp = rec.rel_path or "(根目录)"
            rel_item = QTableWidgetItem(rel_disp)
            retry_item = QTableWidgetItem(str(rec.retry_count))
            retry_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            time_item = QTableWidgetItem(_format_ts(rec.last_seen_at))

            self.table.setItem(row_idx, 0, name_item)
            self.table.setItem(row_idx, 1, cat_item)
            self.table.setItem(row_idx, 2, msg_item)
            self.table.setItem(row_idx, 3, size_item)
            self.table.setItem(row_idx, 4, rel_item)
            self.table.setItem(row_idx, 5, retry_item)
            self.table.setItem(row_idx, 6, time_item)

        if self._records:
            self.table.selectRow(0)
        else:
            self.detail_path_label.setText(
                "当前筛选条件下没有扫描异常记录。"
                if self._active_filter_key != "__ignored__"
                else "当前没有已忽略的异常记录。"
            )
            self.raw_error_view.clear()

    def _selected_records(self) -> list[ScanErrorRecord]:
        sel_rows = sorted({idx.row() for idx in self.table.selectionModel().selectedRows()})
        return [self._records[r] for r in sel_rows if 0 <= r < len(self._records)]

    def _is_retrying(self) -> bool:
        return self._retry_thread is not None and self._retry_thread.is_alive()

    def _update_button_states(self) -> None:
        scan_busy = self._external_scan_active()
        busy = self._is_retrying() or scan_busy
        selected = self._selected_records()
        has_rows = bool(self._records)
        in_ignored = self._active_filter_key == "__ignored__"

        self.retry_all_btn.setEnabled(not busy and has_rows)
        self.retry_sel_btn.setEnabled(not busy and bool(selected))
        self.reveal_btn.setEnabled(bool(selected))
        self.ignore_btn.setText("取消忽略" if in_ignored else "忽略选中")
        self.ignore_btn.setEnabled(not busy and bool(selected))
        self.copy_path_btn.setEnabled(bool(selected))
        self.export_csv_btn.setEnabled(has_rows)
        self.refresh_btn.setEnabled(not self._is_retrying())
        self.root_combo.setEnabled(not self._is_retrying())

    @Slot()
    def _on_selection_changed(self) -> None:
        selected = self._selected_records()
        if not selected:
            self._update_button_states()
            return
        rec = selected[0]
        extra = f"（已选 {len(selected)} 项）" if len(selected) > 1 else ""
        self.detail_path_label.setText(
            f"完整路径：{rec.full_path}   ·   阶段：{rec.stage}   ·   目录：{rec.root_label}{extra}"
        )
        self.raw_error_view.setPlainText(rec.raw_error or rec.error_message)
        self._update_button_states()

    @Slot(int, int)
    def _on_row_double_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._records):
            self._reveal_record(self._records[row])

    def _reveal_record(self, rec: ScanErrorRecord) -> None:
        ok, err_msg = reveal_in_explorer(rec.full_path)
        if not ok and err_msg:
            self._show_banner(err_msg)

    def _show_banner(self, text: str) -> None:
        self.banner_label.setText(text)
        self.banner_label.setVisible(bool(text))

    @Slot()
    def _on_reveal_selected(self) -> None:
        selected = self._selected_records()
        if selected:
            self._reveal_record(selected[0])

    @Slot()
    def _on_copy_paths(self) -> None:
        selected = self._selected_records()
        if not selected:
            return
        text = "\n".join(str(r.full_path) for r in selected)
        cb = QGuiApplication.clipboard()
        if cb is not None:
            cb.setText(text)
        self._show_banner(f"已复制 {len(selected)} 条路径到剪贴板。")

    @Slot()
    def _on_toggle_ignore_selected(self) -> None:
        selected = self._selected_records()
        if not selected:
            return
        target_ignored = self._active_filter_key != "__ignored__"
        ids = [r.id for r in selected]
        changed = self._store.set_scan_errors_ignored(ids, target_ignored)
        if changed > 0:
            action = "忽略" if target_ignored else "取消忽略"
            self._show_banner(
                f"已{action} {changed} 条异常记录"
                + ("（磁盘文件若被修改替换将自动重新检测）。" if target_ignored else "。")
            )
            self.reload()
            if self._on_changed is not None:
                self._on_changed(False)

    @staticmethod
    def _change_payload(report: RetryErrorsReport) -> bool | int:
        files_idx = int(getattr(report, "files_indexed", 0) or 0)
        if report.recovered == 0 and files_idx == 0:
            return False
        if bool(getattr(report, "analyzed", False)) or files_idx == 0:
            return True
        return files_idx

    @Slot()
    def _on_retry_all(self) -> None:
        if self._has_more_rows:
            f_args = self._query_filter_args()
            active_by_code, ignored_cnt = self._store.scan_error_category_counts(
                root_id=f_args[0]
            )
            if f_args[2]:
                approx = ignored_cnt
            elif f_args[1]:
                approx = active_by_code.get(f_args[1], len(self._records))
            else:
                approx = sum(active_by_code.values())
            approx = max(len(self._records), approx, 1)
            self._start_retry(None, filter_args=f_args, approx_total=approx)
        else:
            ids = [r.id for r in self._records]
            if ids:
                self._start_retry(ids)

    @Slot()
    def _on_retry_selected(self) -> None:
        ids = [r.id for r in self._selected_records()]
        if ids:
            self._start_retry(ids)

    def _start_retry(
        self,
        error_ids: list[int] | None = None,
        *,
        filter_args: tuple[int | None, str | None, bool, str] | None = None,
        approx_total: int = 0,
    ) -> None:
        if self._is_retrying():
            return
        if self._external_scan_active():
            self._was_scan_busy = True
            self._show_banner("后台正在扫描目录，请等待当前扫描完成或停止后再执行定向重试。")
            if not self._busy_poll_timer.isActive():
                self._busy_poll_timer.start()
            self._update_button_states()
            return
        with self._notify_lock:
            self._last_worker_report = None
            self._notified_report = False
        total_est = max(1, approx_total if filter_args is not None else len(error_ids or ()))
        scanner = LibraryScanner(self._store.db_path, include_videos=self._include_videos)
        self._retry_scanner = scanner
        self.progress_bar.setRange(0, total_est)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat(f"正在重试 0/{total_est}…")
        self.progress_bar.setVisible(True)
        self._show_banner("")

        def _worker() -> None:
            try:
                if filter_args is not None:
                    f_rid, f_code, f_ign_only, f_search = filter_args
                    report = scanner.retry_scan_errors(
                        root_id=f_rid,
                        error_code=f_code,
                        ignored_only=f_ign_only,
                        search=f_search,
                        on_progress=lambda d, t, name: self._emit_retry_progress(d, t, name),
                    )
                else:
                    report = scanner.retry_scan_errors(
                        error_ids=error_ids,
                        on_progress=lambda d, t, name: self._emit_retry_progress(d, t, name),
                    )
                with self._notify_lock:
                    self._last_worker_report = report
                    should_async_notify = (
                        self._dismiss_completed and not self._notified_report
                    )
                    if should_async_notify:
                        self._notified_report = True
                if should_async_notify:
                    if self._on_async_settled is not None:
                        try:
                            self._on_async_settled(report)
                        except Exception:
                            pass
                elif not self._closing:
                    try:
                        self._retry_signals.done.emit(report)
                    except RuntimeError:
                        pass
            except Exception as exc:
                if not self._closing:
                    try:
                        self._retry_signals.failed.emit(str(exc))
                    except RuntimeError:
                        pass
            finally:
                if self._on_retry_lifecycle is not None:
                    try:
                        self._on_retry_lifecycle(threading.current_thread(), None)
                    except Exception:
                        pass

        self._retry_thread = threading.Thread(target=_worker, daemon=True)
        if self._on_retry_lifecycle is not None:
            try:
                self._on_retry_lifecycle(self._retry_thread, scanner)
            except Exception:
                pass
        self._retry_thread.start()
        self._update_button_states()

    def _emit_retry_progress(self, done: int, total: int, filename: str) -> None:
        if self._closing:
            return
        try:
            self._retry_signals.progress.emit(done, total, filename)
        except RuntimeError:
            pass

    @Slot(int, int, str)
    def _on_retry_progress(self, done: int, total: int, filename: str) -> None:
        if self._closing:
            return
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(done)
        self.progress_bar.setFormat(f"正在重试 {done}/{total} · {filename}")

    @Slot(object)
    def _on_retry_done(self, report: RetryErrorsReport) -> None:
        if self._closing:
            return
        with self._notify_lock:
            if self._notified_report:
                return
            self._notified_report = True
        self._retry_scanner = None
        self.progress_bar.setVisible(False)
        self.reload()
        if not self._has_more_rows:
            remaining_cnt: int | None = len(self._records)
        else:
            f_rid, f_code, f_ign_only, f_search = self._query_filter_args()
            if not f_search.strip():
                active_by_code, ign_cnt = self._store.scan_error_category_counts(
                    root_id=f_rid
                )
                if f_ign_only:
                    remaining_cnt = ign_cnt
                elif f_code:
                    remaining_cnt = active_by_code.get(f_code, 0)
                else:
                    remaining_cnt = sum(active_by_code.values())
            else:
                remaining_cnt = None
        remaining_str = (
            f"{remaining_cnt:,}"
            if remaining_cnt is not None
            else f"{self.DISPLAY_ROW_LIMIT:,}+"
        )
        files_idx = int(getattr(report, "files_indexed", 0) or 0)
        parts = [f"成功入库 {files_idx:,} 个文件"]
        if report.recovered != files_idx:
            parts.append(f"恢复异常项 {report.recovered:,}")
        parts.append(f"已不存在并清理 {report.cleaned:,}")
        parts.append(f"本次仍失败 {report.still_failed:,}")
        parts.append(f"当前列表剩余 {remaining_str}")
        if report.skipped_offline > 0:
            parts.append(f"所在盘离线跳过 {report.skipped_offline:,}")
        self._show_banner("定向重试完成：" + " · ".join(parts))
        if self._on_changed is not None:
            self._on_changed(self._change_payload(report))

    @Slot(str)
    def _on_retry_failed(self, message: str) -> None:
        if self._closing:
            return
        self._retry_scanner = None
        self.progress_bar.setVisible(False)
        self._show_banner(f"定向重试失败：{message}")
        self._update_button_states()

    @Slot()
    def _on_export_csv(self) -> None:
        if not self._records:
            return
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出扫描异常清单 (CSV)",
            "whistle_scan_errors.csv",
            "CSV 文件 (*.csv)",
        )
        if not out_path:
            return
        try:
            if self._has_more_rows:
                root_id, err_code, ignored_only, search_text = self._query_filter_args()
                export_rows = self._store.list_scan_errors(
                    root_id=root_id,
                    error_code=err_code,
                    ignored_only=ignored_only,
                    search=search_text,
                    limit=None,
                )
            else:
                export_rows = self._records
            self.export_records_to_csv(Path(out_path), export_rows)
            self._show_banner(f"已导出 {len(export_rows):,} 条记录到：{out_path}")
        except OSError as exc:
            QMessageBox.warning(self, "导出失败", f"无法写入 CSV 文件：{exc}")

    @staticmethod
    def export_records_to_csv(target: Path, records: list[ScanErrorRecord]) -> None:
        with target.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "root_label",
                    "entry_type",
                    "filename",
                    "error_code",
                    "category",
                    "error_message",
                    "raw_error",
                    "size_bytes",
                    "retry_count",
                    "ignored",
                    "rel_path",
                    "full_path",
                    "last_seen_at",
                ]
            )
            for rec in records:
                writer.writerow(
                    [
                        rec.root_label,
                        rec.entry_type,
                        rec.filename,
                        rec.error_code,
                        SCAN_ERROR_CATEGORIES.get(rec.error_code, rec.error_code),
                        rec.error_message,
                        rec.raw_error,
                        rec.size_bytes,
                        rec.retry_count,
                        1 if rec.ignored else 0,
                        rec.rel_path,
                        str(rec.full_path),
                        _format_ts(rec.last_seen_at),
                    ]
                )

    def _finalize_before_dismiss(self) -> None:
        if self._dismissed_once:
            return
        self._dismissed_once = True
        self._closing = True
        self._search_timer.stop()
        self._busy_poll_timer.stop()
        if self._retry_scanner is not None:
            self._retry_scanner.cancel()
        if self._retry_thread is not None and self._retry_thread.is_alive():
            self._retry_thread.join(timeout=3.0)
        pending_rep: RetryErrorsReport | None = None
        with self._notify_lock:
            self._dismiss_completed = True
            if not self._notified_report and self._last_worker_report is not None:
                self._notified_report = True
                pending_rep = self._last_worker_report
        self._records = []
        if pending_rep is not None and self._on_changed is not None:
            self._on_changed(self._change_payload(pending_rep))

    def done(self, result: int) -> None:
        self._finalize_before_dismiss()
        super().done(result)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._finalize_before_dismiss()
        super().closeEvent(event)
