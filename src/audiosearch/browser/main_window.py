"""Standalone desktop audio browser window."""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import (
    QEvent,
    QObject,
    QPointF,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QColor,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDragMoveEvent,
    QDropEvent,
    QGuiApplication,
    QIcon,
    QKeyEvent,
    QPainter,
    QPixmap,
    QPolygonF,
    QResizeEvent,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from audiosearch.audioio.video import is_video_path
from audiosearch.audition.render import RENDER_DIR_NAME, prune_render_dir, render_range
from audiosearch.browser.audition_controller import AuditionController
from audiosearch.browser.collections_tree import (
    KIND_COLLECTION,
    KIND_COLLECTION_FOLDER,
    KIND_DUPLICATES,
    KIND_FAVORITES,
    KIND_RECENT,
    SidebarViewTarget,
)
from audiosearch.browser.drag_knob import DragValueControl
from audiosearch.browser.file_drag import FILE_IDS_MIME, start_file_drag
from audiosearch.browser.file_table import (
    AI_COL_KEYS,
    COLUMNS,
    DEFAULT_COLUMN_ORDER,
    MARK_COL_KEY,
    NON_SORTABLE_COL_KEYS,
    PAGE_SIZE,
    FileTableModel,
    FileTableView,
    MountedFolderNode,
    resolve_table_store_sort_column,
    reveal_in_explorer,
)
from audiosearch.browser.folder_tree import FolderTree, TreeLocation
from audiosearch.browser.inspector import InspectorPanel
from audiosearch.browser.metadata_dialogs import MetadataEditorDialog, WriteBackDialog
from audiosearch.browser.metadata_tools_dialogs import (
    AiEnrichDialog,
    BatchRenameDialog,
    CsvMetadataDialog,
)
from audiosearch.browser.reaper_dialog import ReaperSetupDialog
from audiosearch.browser.reaper_setup import (
    ReaperMediaCopyState,
    default_reaper_resource_dir,
    resolve_reaper_media_copy_state,
)
from audiosearch.browser.reaper_shortcuts import default_reaper_ini_path
from audiosearch.browser.reaper_shortcuts_dialog import ReaperShortcutsImportDialog
from audiosearch.browser.reaper_spot import ReaperSpotClient
from audiosearch.browser.runtime_paths import is_frozen
from audiosearch.browser.settings import (
    BrowserSettings,
    load_settings,
    save_settings,
    settings_path_for_db,
)
from audiosearch.browser.settings_dialog import SettingsDialog
from audiosearch.browser.startup_perf import STARTUP_LOG_FILENAME, StartupProfiler
from audiosearch.browser.theme import (
    apply_theme,
    mono_font,
    normalize_ui_scale,
    ui_scale_spec,
)
from audiosearch.browser.title_bar import (
    CustomTitleBar,
    apply_win32_frameless_style,
    handle_win32_native_event,
)
from audiosearch.browser.update_dialog import UpdateDialog
from audiosearch.browser.updater import (
    UpdateCheckResult,
    check_for_updates,
    effective_version,
    mark_patch_boot_healthy,
)
from audiosearch.browser.waveform_delegate import ThumbnailManager
from audiosearch.browser.waveform_widget import WaveformWidget
from audiosearch.library.duplicates import DuplicateProgress, DuplicateScanner, DuplicateScanReport
from audiosearch.library.peaks import (
    PeakCancelledError,
    PeakData,
    compute_file_peaks,
    peaks_to_thumbnail,
    peaks_to_thumbnail_spectral,
)
from audiosearch.library.scanner import (
    MEDIA_EXTENSIONS,
    LibraryScanner,
    ScanProgress,
    ScanReport,
)
from audiosearch.library.search_syntax import (
    extract_absolute_path_query,
    filter_records_by_me_query,
    has_positive_keyword_terms,
)
from audiosearch.library.store import (
    KEYWORD_RELEVANCE_SORT,
    FileRecord,
    LibraryStore,
    QueryFilter,
    safe_path_exists,
)
from audiosearch.library.ucs import parse_ucs_filename

OVERVIEW_POINTS = 2048
_EXTRA_REF_AUDIO_EXTS = frozenset({".m4a", ".aac", ".wma", ".caf"})
REFERENCE_MEDIA_EXTENSIONS = MEDIA_EXTENSIONS | _EXTRA_REF_AUDIO_EXTS
_DISK_WRITE_WAIT_TIMEOUT_SEC = 3.0


def is_supported_reference_media(path: Path) -> bool:
    """Return True if ``path`` has an audio or video extension accepted for external similarity."""
    return path.suffix.lower() in REFERENCE_MEDIA_EXTENSIONS


def _reference_file_dialog_filter() -> str:
    exts = " ".join(f"*{ext}" for ext in sorted(REFERENCE_MEDIA_EXTENSIONS))
    return f"音频 / 视频文件 ({exts});;所有文件 (*.*)"
_AI_INDEX_OPEN_TIMEOUT_MS = 200
_AI_INDEX_RETRY_COOLDOWN_SEC = 1.5
logger = logging.getLogger(__name__)


def _classify_ai_index_error(exc: BaseException) -> tuple[str, str]:
    """Classify AI vector index open/access failures without blaming missing deps."""
    if isinstance(exc, ImportError):
        return ("missing_deps", str(exc))
    if isinstance(exc, PermissionError):
        return ("readonly", str(exc))
    if isinstance(exc, sqlite3.OperationalError):
        code = getattr(exc, "sqlite_errorcode", None)
        msg = str(exc).lower()
        if (
            (code is not None and (code & 0xFF) in (5, 6))
            or "locked" in msg
            or "busy" in msg
        ):
            return ("locked", str(exc))
        if "readonly" in msg or "read-only" in msg:
            return ("readonly", str(exc))
        return ("unavailable", str(exc))
    if isinstance(exc, (TimeoutError, BlockingIOError)):
        return ("locked", str(exc))
    return ("unavailable", str(exc))


def _ai_index_status_text(err_kind: str | None) -> tuple[str, str]:
    if err_kind == "locked":
        return (
            "AI 索引: 暂时被占用",
            "AI 向量索引正被其他进程或连接独占，待释放后自动恢复。",
        )
    if err_kind == "readonly":
        return (
            "AI 索引: 只读",
            "AI 向量索引当前只读，暂无法写入或清理。",
        )
    if err_kind == "unavailable":
        return (
            "AI 索引: 暂时不可用",
            "AI 向量索引暂时无法打开或读写，请稍后重试。",
        )
    return ("AI 索引: 依赖未安装", "")


def _ai_index_cleanup_warning(
    err_kind: str | None, *, read_only: bool = False
) -> str | None:
    if read_only or err_kind == "readonly":
        return "已移除根目录；AI 向量索引当前只读，残留向量待恢复可写后清理"
    if err_kind == "locked":
        return "已移除根目录；AI 向量索引正被占用，残留向量待释放后清理"
    if err_kind == "unavailable":
        return "已移除根目录；AI 向量索引暂时不可用，残留向量待后续清理"
    return None


def _ai_index_idle_banner_unavailable(err_kind: str | None) -> str:
    if err_kind == "locked":
        return "AI 向量索引正被其他进程占用，待释放后可继续 AI 检索"
    if err_kind == "readonly":
        return "AI 向量索引当前只读，待恢复可写后可更新索引"
    if err_kind == "unavailable":
        return "AI 向量索引暂时不可用，请稍后重试"
    return "当前环境未启用 AI 检索依赖（ai extra）"


def _strip_one_shot_cli_args(argv: list[str]) -> list[str]:
    """Strip one-shot CLI arguments like ``--add-root`` / ``--similar`` before relaunching."""
    cleaned: list[str] = []
    skip_next = False
    value_flags = ("--add-root", "--similar", "--similar-start", "--similar-end")
    for arg in argv:
        if skip_next:
            skip_next = False
            continue
        if arg in value_flags:
            skip_next = True
            continue
        if arg == "--no-focus":
            continue
        if any(arg.startswith(f"{flag}=") for flag in value_flags):
            continue
        cleaned.append(arg)
    return cleaned


def _build_delayed_restart_command(
    pid: int, cmd: list[str]
) -> tuple[list[str], dict[str, Any]]:
    """Build a short-lived helper command that waits for ``pid`` before spawning ``cmd``."""
    popen_kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if not is_frozen():
        helper = (
            "import json, os, subprocess, sys, time; "
            f"pid = {int(pid)}; cmd = json.loads({json.dumps(json.dumps(cmd))}); "
            "deadline = time.monotonic() + 10.0; "
            "exec(\"if sys.platform == 'win32':\\n"
            " import ctypes\\n"
            " from ctypes import wintypes\\n"
            " k32 = ctypes.WinDLL('kernel32', use_last_error=True)\\n"
            " k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]\\n"
            " k32.OpenProcess.restype = wintypes.HANDLE\\n"
            " k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]\\n"
            " k32.WaitForSingleObject.restype = wintypes.DWORD\\n"
            " k32.CloseHandle.argtypes = [wintypes.HANDLE]\\n"
            " k32.CloseHandle.restype = wintypes.BOOL\\n"
            " h = k32.OpenProcess(0x00100000, False, pid)\\n"
            " if h:\\n"
            "  try:\\n"
            "   k32.WaitForSingleObject(h, 10000)\\n"
            "  finally:\\n"
            "   k32.CloseHandle(h)\\n"
            "else:\\n"
            " while time.monotonic() < deadline:\\n"
            "  try:\\n"
            "   os.kill(pid, 0)\\n"
            "  except OSError:\\n"
            "   break\\n"
            "  time.sleep(0.05)\\n\"); "
            "subprocess.Popen(cmd)"
        )
        return [sys.executable, "-c", helper], popen_kwargs
    if sys.platform == "win32":
        def _ps_quote(s: str) -> str:
            return "'" + s.replace("'", "''") + "'"

        exe_q = _ps_quote(cmd[0])
        if len(cmd) > 1:
            arg_str = _ps_quote(subprocess.list2cmdline(cmd[1:]))
            start_cmd = f"Start-Process -FilePath {exe_q} -ArgumentList {arg_str}"
        else:
            start_cmd = f"Start-Process -FilePath {exe_q}"
        ps_script = (
            f"try {{ $p = Get-Process -Id {int(pid)} -ErrorAction Stop; "
            "$p.WaitForExit(10000) | Out-Null } catch {}; "
            f"{start_cmd}"
        )
        encoded = base64.b64encode(ps_script.encode("utf-16-le")).decode("ascii")
        return (
            [
                "powershell.exe",
                "-NoProfile",
                "-WindowStyle",
                "Hidden",
                "-EncodedCommand",
                encoded,
            ],
            popen_kwargs,
        )
    sh_script = (
        'i=0; while kill -0 "$1" 2>/dev/null && [ "$i" -lt 200 ]; '
        'do sleep 0.05; i=$((i+1)); done; shift; exec "$@"'
    )
    return ["/bin/sh", "-c", sh_script, "_", str(int(pid)), *cmd], popen_kwargs


def _make_nav_icon(direction: str) -> QIcon:
    """Build crisp HiDPI vector triangle icon so back/forward/up match size identically."""
    logical = 20
    scale = 2
    px = logical * scale
    if direction == "left":
        pts = [QPointF(4.5, 10.0), QPointF(14.5, 4.0), QPointF(14.5, 16.0)]
    elif direction == "right":
        pts = [QPointF(15.5, 10.0), QPointF(5.5, 4.0), QPointF(5.5, 16.0)]
    else:
        pts = [QPointF(10.0, 4.5), QPointF(4.0, 14.5), QPointF(16.0, 14.5)]
    poly = QPolygonF(pts)

    icon = QIcon()
    for mode, color in (
        (QIcon.Mode.Normal, QColor("#C8C3B9")),
        (QIcon.Mode.Active, QColor("#ECE9E2")),
        (QIcon.Mode.Disabled, QColor("#5C5851")),
    ):
        pm = QPixmap(px, px)
        pm.fill(Qt.GlobalColor.transparent)
        pm.setDevicePixelRatio(float(scale))
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawPolygon(poly)
        p.end()
        icon.addPixmap(pm, mode)
    return icon


def _make_transport_icon(kind: str) -> QIcon:
    """Build crisp HiDPI vector transport icons (no Unicode Emoji fallback)."""
    logical = 14
    scale = 2
    px = logical * scale
    if kind == "play":
        modes = (
            (QIcon.Mode.Normal, QColor("#ECE9E2")),
            (QIcon.Mode.Active, QColor("#FFFFFF")),
            (QIcon.Mode.Disabled, QColor("#5C5851")),
        )
    elif kind == "pause":
        modes = (
            (QIcon.Mode.Normal, QColor("#F0A387")),
            (QIcon.Mode.Active, QColor("#FFB89E")),
            (QIcon.Mode.Disabled, QColor("#5C5851")),
        )
    else:
        modes = (
            (QIcon.Mode.Normal, QColor("#C8C3B9")),
            (QIcon.Mode.Active, QColor("#ECE9E2")),
            (QIcon.Mode.Disabled, QColor("#5C5851")),
        )

    icon = QIcon()
    for mode, color in modes:
        pm = QPixmap(px, px)
        pm.fill(Qt.GlobalColor.transparent)
        pm.setDevicePixelRatio(float(scale))
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        if kind == "play":
            poly = QPolygonF([QPointF(3.5, 2.0), QPointF(12.0, 7.0), QPointF(3.5, 12.0)])
            p.drawPolygon(poly)
        elif kind == "pause":
            p.drawRoundedRect(QRectF(3.0, 2.2, 2.6, 9.6), 0.9, 0.9)
            p.drawRoundedRect(QRectF(8.4, 2.2, 2.6, 9.6), 0.9, 0.9)
        else:
            p.drawRoundedRect(QRectF(2.5, 2.5, 9.0, 9.0), 1.4, 1.4)
        p.end()
        icon.addPixmap(pm, mode)
    return icon


def _make_audio_search_icon() -> QIcon:
    """Build crisp HiDPI 5-bar rounded waveform icon for external audio similarity search."""
    logical = 16
    scale = 2
    px = logical * scale
    bars = (
        (2.5, 4.2),
        (5.25, 8.6),
        (8.0, 12.4),
        (10.75, 8.0),
        (13.5, 4.6),
    )
    bar_w = 1.6
    radius = 0.8
    icon = QIcon()
    for mode, color in (
        (QIcon.Mode.Normal, QColor("#C8C3B9")),
        (QIcon.Mode.Active, QColor("#F0A387")),
        (QIcon.Mode.Disabled, QColor("#5C5851")),
    ):
        pm = QPixmap(px, px)
        pm.fill(Qt.GlobalColor.transparent)
        pm.setDevicePixelRatio(float(scale))
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        for cx, h in bars:
            p.drawRoundedRect(QRectF(cx - bar_w / 2.0, (logical - h) / 2.0, bar_w, h), radius, radius)
        p.end()
        icon.addPixmap(pm, mode)
    return icon


class _QuerySignals(QObject):
    finished = Signal(
        int, int, list, list, tuple, object
    )  # (gen, total, first_page, folders, params, reveal_payload)
    failed = Signal(int, str)


@dataclass(frozen=True, slots=True)
class _NavHistoryEntry:
    location: TreeLocation
    sidebar: SidebarViewTarget | None = None


@dataclass(frozen=True, slots=True)
class _SimilarSeedRequest:
    file_id: int | None = None
    external_path: Path | None = None
    seed_range: tuple[float, float] | None = None
    custom_label: str = ""


@dataclass(slots=True)
class _PreSimilarSnapshot:
    ai_mode: bool
    query_text: str
    seed_file_id: int | None
    scope_global: bool
    filters: QueryFilter
    was_ai_results: bool
    ai_records: list[FileRecord] | None = None
    ai_hits: dict[int, Any] | None = None
    ai_sort_column: str = "relevance"
    ai_sort_asc: bool = False
    ai_banner_text: str = ""
    ai_has_more: bool = False
    count_text: str = ""
    status_view_text: str = ""


class _QueryWorker:
    """Dedicated single-thread latest-wins query runner with SQLite interrupt cancellation."""

    def __init__(self, store: LibraryStore, signals: _QuerySignals) -> None:
        self._store = store
        self._signals = signals
        self._cond = threading.Condition()
        self._pending: tuple[int, tuple, int | None, bool] | None = None
        self._latest_gen = 0
        self._active_cancel: threading.Event | None = None
        self._active_tid: int | None = None
        self._stop = False
        self._thread: threading.Thread | None = None

    def _ensure_thread_locked(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._run, name="WhistleQueryWorker", daemon=True
            )
            self._thread.start()

    def submit(
        self,
        generation: int,
        params: tuple[str, int | None, int | None, str, bool, str, bool, QueryFilter],
        *,
        reveal_file_id: int | None = None,
        record_history: bool = False,
    ) -> None:
        tid_to_interrupt: int | None = None
        with self._cond:
            if self._stop or generation < self._latest_gen:
                return
            self._latest_gen = max(self._latest_gen, generation)
            if self._active_cancel is not None:
                self._active_cancel.set()
            tid_to_interrupt = self._active_tid
            self._pending = (generation, params, reveal_file_id, bool(record_history))
            self._ensure_thread_locked()
            self._cond.notify()
        if tid_to_interrupt is not None:
            self._store.interrupt_thread(tid_to_interrupt)

    def begin_shutdown(self) -> threading.Thread | None:
        tid_to_interrupt: int | None = None
        with self._cond:
            self._stop = True
            self._pending = None
            if self._active_cancel is not None:
                self._active_cancel.set()
            tid_to_interrupt = self._active_tid
            th = self._thread
            self._cond.notify_all()
        if tid_to_interrupt is not None:
            self._store.interrupt_thread(tid_to_interrupt)
        return th

    def _execute_query(
        self,
        params: tuple[str, int | None, int | None, str, bool, str, bool, QueryFilter],
        reveal_file_id: int | None,
        record_history: bool,
        cancel_ev: threading.Event,
    ) -> tuple[int, list[FileRecord], list[tuple[Any, str, bool]], Any] | None:
        query, root_id, folder_id, rel_path, include_sub, sort_col, sort_asc, filters = params
        store_sort_col = resolve_table_store_sort_column(sort_col)
        folders: list[tuple[Any, str, bool]] = []
        if not include_sub and root_id is not None:
            root_obj = self._store.get_root(root_id)
            root_path = root_obj.path if root_obj is not None else ""
            root_online = root_obj.is_online if root_obj is not None else False
            for f in self._store.list_folders(root_id, parent_id=folder_id):
                if cancel_ev.is_set():
                    return None
                full = str(Path(root_path) / Path(f.rel_path)) if root_path else f.rel_path
                is_on = root_online and safe_path_exists(full)
                if filters is not None and filters.online_only and not is_on:
                    continue
                folders.append((f, full, is_on))
            if sort_col in ("filename", "rel_path") and not sort_asc:
                folders.reverse()
        elif (
            not include_sub
            and filters is not None
            and filters.collection_id is not None
            and filters.collection_direct_only
        ):
            root_cache: dict[int, Any] = {}
            for cf in self._store.list_collection_folders(int(filters.collection_id)):
                if cancel_ev.is_set():
                    return None
                if cf.root_id not in root_cache:
                    root_cache[cf.root_id] = self._store.get_root(cf.root_id)
                root_obj = root_cache[cf.root_id]
                root_path = root_obj.path if root_obj is not None else cf.root_path
                root_online = (
                    root_obj.is_online if root_obj is not None else safe_path_exists(root_path)
                )
                full = (
                    str(Path(root_path) / Path(cf.folder_rel_path))
                    if cf.folder_rel_path and root_path
                    else (cf.folder_rel_path or root_path)
                )
                is_on = root_online and bool(full) and safe_path_exists(full)
                if filters.online_only and not is_on:
                    continue
                file_count = 0
                if cf.folder_id is not None:
                    f_obj = self._store.get_folder(cf.folder_id)
                    file_count = int(f_obj.file_count) if f_obj is not None else 0
                elif root_obj is not None:
                    file_count = int(root_obj.file_count)
                folders.append(
                    (
                        MountedFolderNode(
                            id=cf.folder_id,
                            root_id=cf.root_id,
                            parent_id=None,
                            rel_path=cf.folder_rel_path,
                            name=cf.label,
                            file_count=file_count,
                            collection_entry_id=cf.id,
                            collection_id=cf.collection_id,
                        ),
                        full,
                        is_on,
                    )
                )
            if sort_col in ("filename", "rel_path") and not sort_asc:
                folders.reverse()
        if cancel_ev.is_set():
            return None
        total = self._store.query_count(
            query=query,
            root_id=root_id,
            folder_id=folder_id,
            folder_rel_path=rel_path,
            include_subfolders=include_sub,
            filters=filters,
        )
        if cancel_ev.is_set():
            return None
        first_page = self._store.query_page(
            offset=0,
            limit=PAGE_SIZE,
            query=query,
            root_id=root_id,
            folder_id=folder_id,
            folder_rel_path=rel_path,
            include_subfolders=include_sub,
            sort_column=store_sort_col,
            sort_asc=sort_asc,
            filters=filters,
            total_count=total,
        )
        reveal_payload: tuple[int, int, dict[int, list[FileRecord]]] | None = None
        if reveal_file_id is not None and not cancel_ev.is_set():
            target_id = int(reveal_file_id)
            file_pos: int | None = None
            for idx, rec in enumerate(first_page):
                if rec.id == target_id:
                    file_pos = idx
                    break
            extra_pages: dict[int, list[FileRecord]] = {}
            if file_pos is None and not cancel_ev.is_set():
                file_pos = self._store.query_file_position(
                    target_id,
                    query=query,
                    root_id=root_id,
                    folder_id=folder_id,
                    folder_rel_path=rel_path,
                    include_subfolders=include_sub,
                    sort_column=store_sort_col,
                    sort_asc=sort_asc,
                    filters=filters,
                )
                if file_pos is not None and not cancel_ev.is_set():
                    page_idx = file_pos // PAGE_SIZE
                    if page_idx > 0:
                        target_page = self._store.query_page(
                            offset=page_idx * PAGE_SIZE,
                            limit=PAGE_SIZE,
                            query=query,
                            root_id=root_id,
                            folder_id=folder_id,
                            folder_rel_path=rel_path,
                            include_subfolders=include_sub,
                            sort_column=store_sort_col,
                            sort_asc=sort_asc,
                            filters=filters,
                            total_count=total,
                        )
                        extra_pages[page_idx] = target_page
            if file_pos is not None:
                reveal_payload = (target_id, file_pos, extra_pages)
        if record_history and query.strip() and not cancel_ev.is_set():
            self._store.record_search_history(
                query.strip(), mode="keyword", result_count=total
            )
        return total, first_page, folders, reveal_payload

    def _run(self) -> None:
        my_tid = threading.get_ident()
        try:
            self._store._conn()
            while True:
                with self._cond:
                    while self._pending is None and not self._stop:
                        self._cond.wait()
                    if self._stop:
                        return
                    gen, params, reveal_id, rec_hist = self._pending
                    self._pending = None
                    if gen < self._latest_gen:
                        continue
                    cancel_ev = threading.Event()
                    self._active_cancel = cancel_ev
                    self._active_tid = my_tid

                result = None
                err_msg: str | None = None
                for attempt in range(2):
                    try:
                        result = self._execute_query(params, reveal_id, rec_hist, cancel_ev)
                        err_msg = None
                        break
                    except sqlite3.OperationalError as exc:
                        is_interrupted = "interrupted" in str(exc).lower()
                        with self._cond:
                            stale = (
                                self._stop
                                or gen < self._latest_gen
                                or cancel_ev.is_set()
                            )
                        if stale:
                            err_msg = None
                            break
                        if is_interrupted and attempt == 0:
                            continue
                        err_msg = str(exc)
                        break
                    except Exception as exc:
                        err_msg = str(exc)
                        break

                with self._cond:
                    if self._active_cancel is cancel_ev:
                        self._active_cancel = None
                    self._active_tid = None
                    stale = self._stop or gen < self._latest_gen or cancel_ev.is_set()

                if stale:
                    continue
                if err_msg is not None:
                    try:
                        self._signals.failed.emit(gen, err_msg)
                    except RuntimeError:
                        return
                elif result is not None:
                    total, first_page, folders, reveal_payload = result
                    try:
                        self._signals.finished.emit(
                            gen, total, first_page, folders, params, reveal_payload
                        )
                    except RuntimeError:
                        return
        finally:
            with self._cond:
                self._active_cancel = None
                self._active_tid = None
            self._store.close_current_thread()


class _DupSignals(QObject):
    progress = Signal(object, int)  # (DuplicateProgress, run_token)
    done = Signal(object, int)  # (DuplicateScanReport, run_token)
    failed = Signal(str, int)  # (error_message, run_token)


class _OnlineSignals(QObject):
    finished = Signal(bool)  # periodic / startup root check changed
    manualFinished = Signal(bool, bool, str)  # (changed, cancelled, scope_label)


class _OnlineCheckWorker:
    """Persistent single-thread availability checker for periodic probes & manual refreshes."""

    def __init__(
        self,
        store: LibraryStore,
        signals: _OnlineSignals,
        closing_event: threading.Event,
        *,
        base_backoff_sec: float = 30.0,
        max_backoff_sec: float = 600.0,
    ) -> None:
        self._store = store
        self._signals = signals
        self._closing_event = closing_event
        self._base_backoff_sec = max(0.05, float(base_backoff_sec))
        self._max_backoff_sec = max(self._base_backoff_sec, float(max_backoff_sec))
        self._cond = threading.Condition()
        self._periodic_pending = False
        self._manual_queue: deque[tuple[int | None, str, str]] = deque()
        self._active_manual_key: tuple[int | None, str] | None = None
        self._sync_backoff: dict[int, tuple[int, float]] = {}
        self._running = False
        self._stop = False
        self._thread: threading.Thread | None = None

    def _ensure_thread_locked(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._run, name="WhistleOnlineCheck", daemon=True
            )
            self._thread.start()

    @staticmethod
    def _is_covered_by(
        req_key: tuple[int | None, str], active_key: tuple[int | None, str]
    ) -> bool:
        req_rid, req_rp = req_key
        act_rid, act_rp = active_key
        if act_rid is None:
            return True
        if req_rid != act_rid:
            return False
        if not act_rp:
            return True
        return req_rp == act_rp or req_rp.startswith(act_rp + "/")

    def _clear_backoff_locked(self, root_id: int | None) -> None:
        if root_id is None:
            self._sync_backoff.clear()
        else:
            self._sync_backoff.pop(int(root_id), None)

    def _record_sync_failure(self, root: Any, reason: str) -> float:
        rid = int(root.id)
        with self._cond:
            prev_fails, _ = self._sync_backoff.get(rid, (0, 0.0))
            fails = prev_fails + 1
            exp = min(fails - 1, 20)
            delay = min(self._max_backoff_sec, self._base_backoff_sec * (2**exp))
            self._sync_backoff[rid] = (fails, time.monotonic() + delay)
        self._log_sync_failure(root, reason, delay, fails)
        return delay

    def _log_sync_failure(self, root: Any, reason: str, delay_sec: float, fails: int) -> None:
        log_path = self._store.db_path.parent / "logs" / "online-sync.log"
        ts = datetime.now().isoformat(timespec="seconds")
        line = (
            f"[{ts}] root_id={root.id} path={root.path!r} "
            f"attempt={fails} retry_in={delay_sec:.1f}s reason={reason}\n"
        )
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            if log_path.exists() and log_path.stat().st_size > 256 * 1024:
                raw = log_path.read_bytes()[-128 * 1024 :]
                nl = raw.find(b"\n")
                if nl >= 0:
                    raw = raw[nl + 1 :]
                log_path.write_bytes(raw)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError:
            pass

    def trigger(self) -> None:
        with self._cond:
            if self._stop or self._running or self._manual_queue:
                return
            self._periodic_pending = True
            self._ensure_thread_locked()
            self._cond.notify()

    def submit_manual(
        self,
        root_id: int | None,
        rel_path: str = "",
        scope_label: str = "",
    ) -> bool:
        rid = None if root_id is None else int(root_id)
        rp = str(rel_path or "").strip("/")
        req_key = (rid, rp)
        with self._cond:
            if self._stop:
                return False
            if self._active_manual_key is not None and self._is_covered_by(
                req_key, self._active_manual_key
            ):
                return False
            for q_rid, q_rp, _ in self._manual_queue:
                if self._is_covered_by(req_key, (q_rid, q_rp)):
                    return False
            if not rp:
                self._clear_backoff_locked(rid)
            self._manual_queue.append((rid, rp, str(scope_label or "")))
            self._ensure_thread_locked()
            self._cond.notify()
            return True

    def begin_shutdown(self) -> threading.Thread | None:
        with self._cond:
            self._stop = True
            self._periodic_pending = False
            self._manual_queue.clear()
            th = self._thread
            self._cond.notify_all()
        return th

    def _emit_finished(self, changed: bool) -> bool:
        if self._closing_event.is_set() or self._stop:
            return False
        try:
            self._signals.finished.emit(changed)
            return True
        except RuntimeError:
            return False

    def _run(self) -> None:
        try:
            while True:
                manual_task: tuple[int | None, str, str] | None = None
                do_periodic = False
                with self._cond:
                    while (
                        not self._manual_queue
                        and not self._periodic_pending
                        and not self._stop
                    ):
                        self._cond.wait()
                    if self._stop:
                        return
                    if self._manual_queue:
                        manual_task = self._manual_queue.popleft()
                        self._active_manual_key = (manual_task[0], manual_task[1])
                    else:
                        self._periodic_pending = False
                        do_periodic = True
                    self._running = True

                if manual_task is not None:
                    rid, rp, label = manual_task
                    changed = False
                    try:
                        if not self._closing_event.is_set():
                            if rid is not None and rp:
                                changed = self._store.refresh_folder_online(
                                    rid, rp, cancel_event=self._closing_event
                                )
                            else:
                                changed = self._store.refresh_root_folders_online(
                                    rid, cancel_event=self._closing_event
                                )
                    except Exception:
                        changed = False
                    finally:
                        with self._cond:
                            self._active_manual_key = None
                            self._running = False
                    cancelled = self._closing_event.is_set() or self._stop
                    if cancelled:
                        return
                    try:
                        self._signals.manualFinished.emit(changed, False, label)
                    except RuntimeError:
                        return
                    continue

                if do_periodic:
                    changed = False
                    pending_sync: list[Any] = []
                    try:
                        if not self._closing_event.is_set():
                            before = {r.id: r.is_online for r in self._store.list_roots()}
                            after_roots = self._store.refresh_roots_online(
                                cancel_event=self._closing_event
                            )
                            if not self._closing_event.is_set():
                                after = {r.id: r.is_online for r in after_roots}
                                changed = before != after
                                pending_sync = [
                                    r
                                    for r in after_roots
                                    if r.is_online
                                    and (r.needs_availability_sync or before.get(r.id) is False)
                                ]
                    except Exception:
                        changed = False
                        pending_sync = []
                    if not self._emit_finished(changed):
                        with self._cond:
                            self._running = False
                        return

                    # Persisted availability sync with per-root exponential backoff on failure/abort
                    # so transient DB locks or flaky USB drives never spin into an 8s full-root loop.
                    repaired_any = False
                    if pending_sync and not self._closing_event.is_set() and not self._stop:
                        conn = self._store._conn()
                        for root in pending_sync:
                            if self._closing_event.is_set() or self._stop:
                                break
                            now_mono = time.monotonic()
                            with self._cond:
                                backoff_entry = self._sync_backoff.get(int(root.id))
                            if backoff_entry is not None and now_mono < backoff_entry[1]:
                                continue
                            try:
                                synced = self._store._sync_root_files_availability(
                                    conn,
                                    root,
                                    folder_prefix="",
                                    cancel_event=self._closing_event,
                                )
                                if synced:
                                    repaired_any = True
                            except Exception as exc:
                                if not self._closing_event.is_set() and not self._stop:
                                    self._record_sync_failure(
                                        root, f"{type(exc).__name__}: {exc}"
                                    )
                                continue
                            if self._closing_event.is_set() or self._stop:
                                break
                            fresh = self._store.get_root(root.id)
                            if fresh is not None and fresh.needs_availability_sync:
                                self._record_sync_failure(
                                    root, "root unavailable or sync incomplete"
                                )
                            else:
                                with self._cond:
                                    self._clear_backoff_locked(root.id)
                    with self._cond:
                        self._running = False
                    if repaired_any:
                        if not self._emit_finished(True):
                            return
        finally:
            with self._cond:
                self._running = False
                self._active_manual_key = None
            self._store.close_current_thread()


class _DbMaintenanceSignals(QObject):
    quickCountsReady = Signal(int, int, int, int)  # (total, fav, recent, dup_groups)
    offlineRefreshDone = Signal(bool)  # changed
    naturalSortIndexReady = Signal()
    aiCoverageReady = Signal(object, int)  # (IndexCoverage | None, total_files)


class _DbMaintenanceWorker:
    """Single background worker for async recent plays, history, quick counts, offline scan, coverage & ANALYZE."""

    def __init__(
        self,
        store: LibraryStore,
        signals: _DbMaintenanceSignals,
        closing_event: threading.Event,
    ) -> None:
        self._store = store
        self._signals = signals
        self._closing_event = closing_event
        self._cond = threading.Condition()
        self._recent_plays: deque[int] = deque()
        self._search_histories: deque[tuple[str, str, int]] = deque()
        self._offline_targets: deque[tuple[int | None, str | None]] = deque()
        self._need_quick_counts = False
        self._ai_cov_req: tuple[Any, int] | None = None
        self._last_ai_index: Any | None = None
        self._nat_backfill_pending = False
        self._analyze_pending = False
        self._analyze_force = False
        self._analyze_changed_rows = 0
        self._stop = False
        self._thread: threading.Thread | None = None

    def _ensure_thread_locked(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run, name="WhistleDbMaintWorker", daemon=True
            )
            self._thread.start()

    def enqueue_recent_play(self, file_id: int) -> None:
        fid = int(file_id)
        with self._cond:
            if self._stop:
                return
            try:
                self._recent_plays.remove(fid)
            except ValueError:
                pass
            self._recent_plays.append(fid)
            self._ensure_thread_locked()
            self._cond.notify()

    def enqueue_search_history(self, query: str, mode: str, result_count: int) -> None:
        q = str(query or "").strip()
        if not q:
            return
        with self._cond:
            if self._stop:
                return
            self._search_histories.append((q, str(mode), int(result_count)))
            self._ensure_thread_locked()
            self._cond.notify()

    def request_quick_counts(self) -> None:
        with self._cond:
            if self._stop:
                return
            self._need_quick_counts = True
            self._ensure_thread_locked()
            self._cond.notify()

    def request_ai_coverage(self, index_getter: Any, total_files: int) -> None:
        with self._cond:
            if self._stop:
                return
            self._ai_cov_req = (index_getter, int(total_files))
            self._ensure_thread_locked()
            self._cond.notify()

    def enqueue_offline_refresh(self, root_id: int | None, rel_dir: str | None) -> None:
        item = (None if root_id is None else int(root_id), rel_dir or None)
        with self._cond:
            if self._stop:
                return
            if item not in self._offline_targets:
                self._offline_targets.append(item)
            self._ensure_thread_locked()
            self._cond.notify()

    def enqueue_natural_sort_backfill(self) -> None:
        with self._cond:
            if self._stop:
                return
            self._nat_backfill_pending = True
            self._ensure_thread_locked()
            self._cond.notify()

    def enqueue_analyze(self, *, force: bool = False, changed_rows: int = 0) -> None:
        with self._cond:
            if self._stop:
                return
            self._analyze_pending = True
            if force:
                self._analyze_force = True
            if changed_rows > 0:
                self._analyze_changed_rows += int(changed_rows)
            self._ensure_thread_locked()
            self._cond.notify()

    def begin_shutdown(self) -> threading.Thread | None:
        with self._cond:
            self._stop = True
            self._need_quick_counts = False
            self._ai_cov_req = None
            self._offline_targets.clear()
            self._nat_backfill_pending = False
            self._analyze_pending = False
            self._analyze_force = False
            self._analyze_changed_rows = 0
            th = self._thread
            self._cond.notify_all()
        return th

    def _flush_light_writes(self) -> None:
        while True:
            fid: int | None = None
            hist: tuple[str, str, int] | None = None
            with self._cond:
                if self._recent_plays:
                    fid = self._recent_plays.popleft()
                elif self._search_histories:
                    hist = self._search_histories.popleft()
                else:
                    return
            if fid is not None:
                try:
                    self._store.record_recent_play(fid)
                except Exception:
                    pass
            elif hist is not None:
                q, mode, cnt = hist
                try:
                    self._store.record_search_history(q, mode=mode, result_count=cnt)
                except Exception:
                    pass

    def _run(self) -> None:
        try:
            while True:
                recent_id: int | None = None
                hist_item: tuple[str, str, int] | None = None
                offline_item: tuple[int | None, str | None] | None = None
                ai_cov_req: tuple[Any, int] | None = None
                do_counts = False
                do_nat_backfill = False
                do_analyze = False
                analyze_force = False
                analyze_changed = 0

                with self._cond:
                    while (
                        not self._stop
                        and not self._recent_plays
                        and not self._search_histories
                        and not self._offline_targets
                        and not self._need_quick_counts
                        and self._ai_cov_req is None
                        and not self._nat_backfill_pending
                        and not self._analyze_pending
                    ):
                        self._cond.wait()
                    if self._stop:
                        break
                    if self._recent_plays:
                        recent_id = self._recent_plays.popleft()
                        self._need_quick_counts = True
                    elif self._search_histories:
                        hist_item = self._search_histories.popleft()
                    elif self._ai_cov_req is not None:
                        ai_cov_req = self._ai_cov_req
                        self._ai_cov_req = None
                    elif self._offline_targets:
                        offline_item = self._offline_targets.popleft()
                    elif self._need_quick_counts:
                        self._need_quick_counts = False
                        do_counts = True
                    elif self._nat_backfill_pending:
                        self._nat_backfill_pending = False
                        do_nat_backfill = True
                    elif self._analyze_pending:
                        self._analyze_pending = False
                        analyze_force = self._analyze_force
                        self._analyze_force = False
                        analyze_changed = self._analyze_changed_rows
                        self._analyze_changed_rows = 0
                        do_analyze = True

                if recent_id is not None:
                    try:
                        self._store.record_recent_play(recent_id)
                    except Exception:
                        pass
                    continue

                if hist_item is not None:
                    q, mode, cnt = hist_item
                    try:
                        self._store.record_search_history(q, mode=mode, result_count=cnt)
                    except Exception:
                        pass
                    continue

                if ai_cov_req is not None:
                    getter, total = ai_cov_req
                    cov = None
                    try:
                        if not self._closing_event.is_set():
                            idx = getter()
                            if idx is not None:
                                self._last_ai_index = idx
                                cov = idx.coverage(total)
                    except Exception:
                        cov = None
                    if not self._stop and not self._closing_event.is_set():
                        try:
                            self._signals.aiCoverageReady.emit(cov, total)
                        except RuntimeError:
                            return
                    continue

                if offline_item is not None:
                    rid, rel_dir = offline_item
                    changed = False
                    try:
                        if rid is not None and rel_dir:
                            changed = self._store.refresh_folder_online(
                                rid, rel_dir, cancel_event=self._closing_event
                            )
                        else:
                            before = {r.id: r.is_online for r in self._store.list_roots()}
                            after_list = self._store.refresh_roots_online(
                                cancel_event=self._closing_event
                            )
                            after = {r.id: r.is_online for r in after_list}
                            changed = before != after
                    except Exception:
                        changed = False
                    if not self._stop and not self._closing_event.is_set():
                        try:
                            self._signals.offlineRefreshDone.emit(changed)
                        except RuntimeError:
                            return
                    continue

                if do_counts:
                    try:
                        total = self._store.total_file_count()
                        fav = self._store.favorite_count()
                        recent = self._store.recent_play_count()
                        dup_groups, _, _, _ = self._store.duplicate_summary()
                    except Exception:
                        continue
                    if not self._stop and not self._closing_event.is_set():
                        try:
                            self._signals.quickCountsReady.emit(
                                total, fav, recent, dup_groups
                            )
                        except RuntimeError:
                            return
                    continue

                if do_nat_backfill:
                    upgraded = False
                    try:
                        upgraded = self._store.ensure_natural_sort_index(
                            cancel_event=self._closing_event
                        )
                    except Exception:
                        upgraded = False
                    if upgraded and not self._stop and not self._closing_event.is_set():
                        try:
                            self._signals.naturalSortIndexReady.emit()
                        except RuntimeError:
                            return
                    continue

                if do_analyze:
                    try:
                        self._store.run_analyze_if_needed(
                            force=analyze_force,
                            changed_rows=analyze_changed or None,
                        )
                    except Exception:
                        pass
            self._flush_light_writes()
        finally:
            if self._last_ai_index is not None and hasattr(
                self._last_ai_index, "close_current_thread"
            ):
                try:
                    self._last_ai_index.close_current_thread()
                except Exception:
                    pass
            self._store.close_current_thread()


class _PeakSignals(QObject):
    loaded = Signal(int, int, object)  # (gen, file_id, PeakData)
    failed = Signal(int, int, str)


class _PeakWorker:
    """Dedicated single-thread latest-wins peak decoder with mid-decode cancellation."""

    def __init__(self, store: LibraryStore, signals: _PeakSignals) -> None:
        self._store = store
        self._signals = signals
        self._cond = threading.Condition()
        self._pending: tuple[int, int, Path, int, float, float | None, bool] | None = None
        self._latest_gen = 0
        self._active_cancel: threading.Event | None = None
        self._active_file_id: int | None = None
        self._stop = False
        self._thread: threading.Thread | None = None

    def _ensure_thread_locked(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run, name="WhistlePeakWorker", daemon=True
            )
            self._thread.start()

    def submit(
        self,
        generation: int,
        file_id: int,
        path: Path,
        mtime_ns: int,
        *,
        start_seconds: float = 0.0,
        end_seconds: float | None = None,
        require_spectral: bool = False,
    ) -> None:
        with self._cond:
            if self._stop or generation < self._latest_gen:
                return
            self._latest_gen = max(self._latest_gen, generation)
            if self._active_cancel is not None:
                self._active_cancel.set()
            self._pending = (
                generation,
                int(file_id),
                path,
                int(mtime_ns),
                float(start_seconds),
                end_seconds,
                bool(require_spectral),
            )
            self._ensure_thread_locked()
            self._cond.notify()

    def cancel_and_wait(
        self, file_ids: list[int] | None = None, timeout: float = 2.0
    ) -> bool:
        """Cancel queued/in-flight peak decoding for ``file_ids`` (or all) and wait for release."""
        target_set = {int(fid) for fid in file_ids} if file_ids else None
        deadline = time.monotonic() + max(0.05, float(timeout))
        with self._cond:
            if self._pending is not None:
                pend_fid = self._pending[1]
                if target_set is None or pend_fid in target_set:
                    self._pending = None
            if self._active_file_id is not None and (
                target_set is None or self._active_file_id in target_set
            ):
                if self._active_cancel is not None:
                    self._active_cancel.set()
            if self._thread is None or not self._thread.is_alive():
                return True
            while (
                self._active_file_id is not None
                and (target_set is None or self._active_file_id in target_set)
                and not self._stop
            ):
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False
                self._cond.wait(timeout=rem)
            return True

    def begin_shutdown(self) -> threading.Thread | None:
        with self._cond:
            self._stop = True
            self._pending = None
            if self._active_cancel is not None:
                self._active_cancel.set()
            th = self._thread
            self._cond.notify_all()
        return th

    def _run(self) -> None:
        try:
            while True:
                with self._cond:
                    while self._pending is None and not self._stop:
                        self._cond.wait()
                    if self._stop:
                        return
                    gen, file_id, path, mtime_ns, s0, s1, req_spec = self._pending
                    self._pending = None
                    if gen < self._latest_gen:
                        continue
                    cancel_ev = threading.Event()
                    self._active_cancel = cancel_ev
                    self._active_file_id = int(file_id)

                is_overview = s0 <= 1e-4 and s1 is None
                data: PeakData | None = None
                err_msg: str | None = None
                try:
                    if is_overview and file_id > 0:
                        cached = self._store.get_cached_peaks(
                            file_id, mtime_ns, OVERVIEW_POINTS
                        )
                        if not cancel_ev.is_set() and cached is not None and (
                            not req_spec or cached.spectral is not None
                        ):
                            data = cached
                    if data is None and not cancel_ev.is_set():
                        data = compute_file_peaks(
                            path,
                            points=OVERVIEW_POINTS,
                            mtime_ns=mtime_ns,
                            start_seconds=s0,
                            end_seconds=s1,
                            cancel_event=cancel_ev,
                        )
                        if is_overview and file_id > 0 and not cancel_ev.is_set():
                            self._store.save_cached_peaks(
                                file_id,
                                mtime_ns,
                                data,
                                requested_points=OVERVIEW_POINTS,
                            )
                except PeakCancelledError:
                    data = None
                    err_msg = None
                except Exception as exc:
                    data = None
                    err_msg = str(exc)

                with self._cond:
                    if self._active_cancel is cancel_ev:
                        self._active_cancel = None
                        self._active_file_id = None
                        self._cond.notify_all()
                    stale = self._stop or gen < self._latest_gen or cancel_ev.is_set()

                if stale:
                    continue
                if err_msg is not None:
                    try:
                        self._signals.failed.emit(gen, file_id, err_msg)
                    except RuntimeError:
                        return
                elif data is not None:
                    try:
                        self._signals.loaded.emit(gen, file_id, data)
                    except RuntimeError:
                        return
        finally:
            with self._cond:
                self._active_cancel = None
                self._active_file_id = None
                self._cond.notify_all()
            self._store.close_current_thread()


class _ScanSignals(QObject):
    progress = Signal(object, int)  # (ScanProgress, run_token)
    done = Signal(object, int)  # (ScanReport, run_token)
    failed = Signal(str, int)  # (error_message, run_token)
    retrySettled = Signal(object)  # RetryErrorsReport


class _AiSearchSignals(QObject):
    finished = Signal(int, object)  # (generation, AiSearchResponse)
    failed = Signal(int, str)
    customDone = Signal(object, object)  # (callback, result)
    customFailed = Signal(object, str)  # (callback, error_message)


class _AiSearchWorker:
    """Single persistent Python worker thread for PyTorch/CUDA AI searches & R5b enrichment.

    Windows PySide6 QThreadPool worker threads can deadlock inside CUDA/PyTorch
    transfers across separate threads; keeping all AI calls on one dedicated
    thread with latest-wins coalescing avoids both deadlocks and request pileups.
    """

    def __init__(self, signals: _AiSearchSignals) -> None:
        self._signals = signals
        self._cond = threading.Condition()
        self._pending: tuple[Any, int, str, dict[str, Any]] | None = None
        self._custom_queue: list[tuple[Any, Any, Any]] = []
        self._warmup: tuple[Any, dict[str, Any]] | None = None
        self._latest_gen = 0
        self._stop = False
        self._close_engine: Any | None = None
        self._thread: threading.Thread | None = None

    def _ensure_thread_locked(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run, name="AudioSearchAiWorker", daemon=True
            )
            self._thread.start()

    def submit(
        self,
        engine: Any,
        generation: int,
        kind: str,
        payload: dict[str, Any],
    ) -> None:
        with self._cond:
            if self._stop:
                return
            self._latest_gen = max(self._latest_gen, generation)
            self._pending = (engine, generation, kind, payload)
            self._ensure_thread_locked()
            self._cond.notify()

    def run_custom(
        self,
        fn: Any,
        on_done: Any,
        on_error: Any,
    ) -> None:
        with self._cond:
            if self._stop:
                return
            self._custom_queue.append((fn, on_done, on_error))
            self._ensure_thread_locked()
            self._cond.notify()

    def invalidate(self, generation: int) -> None:
        with self._cond:
            self._latest_gen = max(self._latest_gen, generation)
            self._pending = None

    def submit_warmup(
        self,
        engine: Any,
        *,
        include_text: bool = True,
        include_audio: bool = True,
        cancel_check: Any = None,
    ) -> None:
        with self._cond:
            if self._stop:
                return
            self._warmup = (
                engine,
                {
                    "include_text": bool(include_text),
                    "include_audio": bool(include_audio),
                    "cancel_check": cancel_check,
                },
            )
            self._ensure_thread_locked()
            self._cond.notify()

    def cancel_warmup(self) -> None:
        with self._cond:
            self._warmup = None

    def begin_shutdown(self, engine_to_close: Any | None = None) -> threading.Thread | None:
        thread: threading.Thread | None
        with self._cond:
            thread = self._thread
            self._pending = None
            self._custom_queue.clear()
            self._warmup = None
            self._close_engine = engine_to_close
            self._stop = True
            self._cond.notify()
        if thread is None:
            if engine_to_close is not None and hasattr(engine_to_close, "close"):
                try:
                    engine_to_close.close()
                except Exception:
                    pass
            return None
        return thread

    def shutdown(self, engine_to_close: Any | None = None, timeout: float = 2.0) -> None:
        thread = self.begin_shutdown(engine_to_close=engine_to_close)
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def _run(self) -> None:
        while True:
            with self._cond:
                while (
                    self._pending is None
                    and not self._custom_queue
                    and self._warmup is None
                    and not self._stop
                ):
                    self._cond.wait()
                if self._stop:
                    close_engine = self._close_engine
                    self._close_engine = None
                    break
                if self._custom_queue:
                    custom_job = self._custom_queue.pop(0)
                    job = None
                    warmup_job = None
                elif self._pending is not None:
                    custom_job = None
                    job = self._pending
                    self._pending = None
                    latest_gen = self._latest_gen
                    warmup_job = None
                else:
                    custom_job = None
                    job = None
                    warmup_job = self._warmup
                    self._warmup = None

            if custom_job is not None:
                fn, on_done, on_error = custom_job
                try:
                    result = fn()
                except Exception as exc:
                    try:
                        self._signals.customFailed.emit(on_error, str(exc))
                    except RuntimeError:
                        pass
                else:
                    try:
                        self._signals.customDone.emit(on_done, result)
                    except RuntimeError:
                        pass
                continue

            if warmup_job is not None:
                w_engine, w_kwargs = warmup_job
                cancel_cb = w_kwargs.get("cancel_check")
                if not (callable(cancel_cb) and cancel_cb()):
                    try:
                        w_engine.warmup(**w_kwargs)
                    except Exception:
                        pass
                continue

            assert job is not None
            engine, generation, kind, payload = job
            if generation < latest_gen:
                continue

            try:
                if kind == "semantic":
                    resp = engine.search_semantic(**payload)
                elif kind == "similar_semantic":
                    if hasattr(engine, "refine_similar_semantic"):
                        resp = engine.refine_similar_semantic(**payload)
                    else:
                        from audiosearch.ai.search_engine import fuse_similar_and_semantic

                        base_resp = payload["base_resp"]
                        allowed = {r.id for r in base_resp.records}
                        lim = max(1, len(base_resp.records))
                        try:
                            sem_resp = engine.search_semantic(
                                query=payload["query"],
                                allowed_file_ids=allowed,
                                limit=lim,
                            )
                        except TypeError:
                            sem_resp = engine.search_semantic(
                                query=payload["query"],
                                limit=lim,
                            )
                        resp = fuse_similar_and_semantic(base_resp, sem_resp)
                elif kind == "similar_external":
                    resp = engine.find_similar_external(**payload)
                elif kind == "similar_file":
                    resp = engine.find_similar_file(**payload)
                else:
                    resp = engine.find_similar_range(**payload)
            except Exception as exc:
                with self._cond:
                    stale = self._stop or generation < self._latest_gen
                if not stale:
                    try:
                        self._signals.failed.emit(generation, str(exc))
                    except RuntimeError:
                        pass
                continue

            with self._cond:
                stale = self._stop or generation < self._latest_gen
            if not stale:
                try:
                    self._signals.finished.emit(generation, resp)
                except RuntimeError:
                    pass

        if close_engine is not None and hasattr(close_engine, "close"):
            try:
                close_engine.close()
            except Exception:
                pass


class _AiIndexSignals(QObject):
    progress = Signal(object, int)  # (IndexProgress, run_token)
    done = Signal(object, int)  # (IndexReport, run_token)
    failed = Signal(str, int)  # (error_message, run_token)
    coverageChanged = Signal()


class _SilentUpdateSignals(QObject):
    finished = Signal(object)  # UpdateCheckResult


_WIN32_RAISE_LOCK = threading.Lock()
_WIN32_RAISE_USER32: Any | None = None
_WIN32_RAISE_KERNEL32: Any | None = None


def _win32_raise_dlls() -> tuple[Any, Any]:
    global _WIN32_RAISE_USER32, _WIN32_RAISE_KERNEL32
    if _WIN32_RAISE_USER32 is not None and _WIN32_RAISE_KERNEL32 is not None:
        return _WIN32_RAISE_USER32, _WIN32_RAISE_KERNEL32
    with _WIN32_RAISE_LOCK:
        if _WIN32_RAISE_USER32 is None or _WIN32_RAISE_KERNEL32 is None:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.WinDLL("user32", use_last_error=True)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            user32.IsIconic.argtypes = [wintypes.HWND]
            user32.IsIconic.restype = wintypes.BOOL
            user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
            user32.ShowWindow.restype = wintypes.BOOL
            user32.SetForegroundWindow.argtypes = [wintypes.HWND]
            user32.SetForegroundWindow.restype = wintypes.BOOL
            user32.BringWindowToTop.argtypes = [wintypes.HWND]
            user32.BringWindowToTop.restype = wintypes.BOOL
            user32.GetForegroundWindow.argtypes = []
            user32.GetForegroundWindow.restype = wintypes.HWND
            user32.GetWindowThreadProcessId.argtypes = [
                wintypes.HWND,
                ctypes.POINTER(wintypes.DWORD),
            ]
            user32.GetWindowThreadProcessId.restype = wintypes.DWORD
            user32.AttachThreadInput.argtypes = [
                wintypes.DWORD,
                wintypes.DWORD,
                wintypes.BOOL,
            ]
            user32.AttachThreadInput.restype = wintypes.BOOL
            kernel32.GetCurrentThreadId.argtypes = []
            kernel32.GetCurrentThreadId.restype = wintypes.DWORD
            _WIN32_RAISE_USER32 = user32
            _WIN32_RAISE_KERNEL32 = kernel32
        return _WIN32_RAISE_USER32, _WIN32_RAISE_KERNEL32


class BrowserWindow(QMainWindow):
    """Main standalone audio browser modeled on REAPER Media Explorer."""

    def __init__(
        self,
        db_path: str | Path = ".local/library.sqlite3",
        *,
        audition: AuditionController | None = None,
        spot_client: ReaperSpotClient | None = None,
        ai_engine: Any | None = None,
        ai_index: Any | None = None,
        enable_agent_ipc: bool | None = None,
        startup_profiler: StartupProfiler | None = None,
        on_before_restart: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_before_restart = on_before_restart
        self._startup_profiler = startup_profiler or StartupProfiler(
            log_path=Path(db_path).parent / "logs" / STARTUP_LOG_FILENAME,
            enabled=not bool(sys.modules.get("pytest")),
        )
        self._startup_profiler.mark("window_init_start")
        self.setWindowTitle("Whistle")
        app_inst = QApplication.instance()
        self._use_native_frameless = (
            sys.platform == "win32"
            and app_inst is not None
            and app_inst.platformName() != "offscreen"
        )
        self._win32_frame_applied = False
        if self._use_native_frameless:
            self.setWindowFlags(
                Qt.WindowType.Window
                | Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowMinMaxButtonsHint
                | Qt.WindowType.WindowSystemMenuHint
            )

        self.store = LibraryStore(db_path)
        self._startup_profiler.set_log_path(
            self.store.db_path.parent / "logs" / STARTUP_LOG_FILENAME
        )
        self._startup_profiler.mark("store_open")
        self._settings_path = settings_path_for_db(self.store.db_path)
        self._settings = load_settings(self._settings_path)
        self._ui_scale = normalize_ui_scale(self._settings.ui_scale)
        self._output_device_name = str(self._settings.output_device_name or "").strip()
        self._index_video_files = bool(self._settings.index_video_files)
        self._ai_warmup_on_startup = bool(self._settings.ai_warmup_on_startup)
        self._reaper_copy_tip_dismissed = bool(self._settings.reaper_copy_tip_dismissed)
        self._reaper_resource_dir = str(self._settings.reaper_resource_dir or "").strip()
        if app_inst is not None:
            apply_theme(app_inst, self._ui_scale)
        self._settings_ready = False
        self._remembered_col_widths: dict[str, int] = {key: width for key, _, width in COLUMNS}
        self._active_col_layout_mode: str = "keyword"
        self._col_layouts: dict[str, dict[str, Any]] = {}
        self._active_ai_limit: int = max(50, min(5000, int(self._settings.ai_result_limit)))
        self.resize(self._settings.window_width, self._settings.window_height)
        if self._settings.window_maximized:
            self.setWindowState(self.windowState() | Qt.WindowState.WindowMaximized)

        self._render_dir = self.store.db_path.parent / RENDER_DIR_NAME
        prune_render_dir(self._render_dir, max_files=50)

        self.audition = audition or AuditionController(
            device_name=self._output_device_name,
            parent=self,
        )
        self._startup_profiler.mark("audition_init")
        self._closing = False
        self._closing_event = threading.Event()
        self._has_lingering_workers = False
        self._ai_prune_thread: threading.Thread | None = None
        self._update_thread: threading.Thread | None = None
        self._external_worker_threads: list[threading.Thread] = []
        self._agent_ipc_server: Any | None = None
        self._last_reaper_status_key: tuple[str, str, str] | None = None
        self._last_device_status_key: tuple[str, str, str] | None = None

        self._spot_client = spot_client or ReaperSpotClient()
        self._enable_reaper_reverse_ipc = (
            spot_client is not None or not bool(sys.modules.get("pytest"))
        )
        from audiosearch.inference.coordinator import InferenceCoordinator

        self._ai_coordinator = InferenceCoordinator()
        self._ai_index = ai_index
        self._ai_engine = ai_engine
        self._ai_init_lock = threading.Lock()
        self._ai_index_error_kind: str | None = None
        self._ai_index_error_detail: str = ""
        self._ai_index_retry_after: float = 0.0
        self._pending_ai_deactivate_ids: set[int] = set()
        self._ai_prune_retry_after: float = 0.0
        self._ai_owns_index = ai_index is None
        self._ai_owns_engine = ai_engine is None
        self._ai_mode = False
        self._similar_request: _SimilarSeedRequest | None = None
        self._similar_seed_label: str = ""
        self._similar_base_resp: Any | None = None
        self._similar_subquery_submitted: str = ""
        self._pre_similar_snapshot: _PreSimilarSnapshot | None = None
        self._pending_preserve_similar_marks = False
        self._next_external_file_id: int = -1
        self._external_record_cache: OrderedDict[tuple[str, int], FileRecord] = OrderedDict()
        self._cached_drop_targets: tuple[Path | None, Path | None] = (None, None)
        self._last_presence_state: tuple[bool, bool, int] | None = None
        self._last_presence_ts: float = 0.0
        self._reaper_similar_no_focus: bool = False
        self._ai_search_gen = 0
        self._pending_ai_scroll_top = False
        self._ai_search_signals = _AiSearchSignals(self)
        self._ai_search_signals.finished.connect(self._on_ai_search_finished)
        self._ai_search_signals.failed.connect(self._on_ai_search_failed)
        self._ai_search_signals.customDone.connect(self._on_custom_ai_done)
        self._ai_search_signals.customFailed.connect(self._on_custom_ai_failed)
        self._ai_worker = _AiSearchWorker(self._ai_search_signals)
        self._ai_indexer: Any | None = None
        self._ai_index_thread: threading.Thread | None = None
        self._ai_index_run_token = 0
        self._ai_prune_running = False
        self._ai_auto_pruned = False
        self._ai_warmup_cancel = threading.Event()
        self._ai_warmup_started = False
        self._ai_warmup_pending = False
        self._last_ai_coverage: Any | None = None
        self._ai_index_signals = _AiIndexSignals(self)
        self._ai_index_signals.progress.connect(self._on_ai_index_progress)
        self._ai_index_signals.done.connect(self._on_ai_index_done)
        self._ai_index_signals.failed.connect(self._on_ai_index_failed)
        self._ai_index_signals.coverageChanged.connect(self._on_ai_coverage_reconciled)

        self._scanner: LibraryScanner | None = None
        self._scan_thread: threading.Thread | None = None
        self._error_retry_thread: threading.Thread | None = None
        self._error_retry_scanner: LibraryScanner | None = None
        self._scan_run_token = 0
        self._scan_root_id: int | None = None
        self._scan_started_at: float = 0.0
        self._scan_signals = _ScanSignals(self)
        self._scan_signals.progress.connect(self._on_scan_progress)
        self._scan_signals.done.connect(self._on_scan_done)
        self._scan_signals.failed.connect(self._on_scan_failed)
        self._scan_signals.retrySettled.connect(self._on_async_retry_settled)

        self.thumbnail_manager = ThumbnailManager(self.store, parent=self)
        self._query_gen = 0
        self._last_finished_query_gen = 0
        self._last_finished_query_text = ""
        self._last_finished_query_total = 0
        self._pending_keyword_history_query: str | None = None
        self._pending_query_scroll_top = False
        self._query_signals = _QuerySignals(self)
        self._query_signals.finished.connect(self._on_query_finished)
        self._query_signals.failed.connect(self._on_query_failed)
        self._query_worker = _QueryWorker(self.store, self._query_signals)

        self._peak_gen = 0
        self._peak_signals = _PeakSignals(self)
        self._peak_signals.loaded.connect(self._on_peaks_loaded)
        self._peak_signals.failed.connect(self._on_peaks_failed)
        self._peak_worker = _PeakWorker(self.store, self._peak_signals)

        self._db_signals = _DbMaintenanceSignals(self)
        self._db_signals.quickCountsReady.connect(self._on_quick_counts_ready)
        self._db_signals.offlineRefreshDone.connect(self._on_offline_refresh_done)
        self._db_signals.naturalSortIndexReady.connect(self._on_natural_sort_index_ready)
        self._db_signals.aiCoverageReady.connect(self._on_ai_coverage_ready)
        self._db_worker = _DbMaintenanceWorker(
            self.store, self._db_signals, self._closing_event
        )

        self._location = TreeLocation(None, None, "", "全部素材")
        self._history: list[_NavHistoryEntry] = [_NavHistoryEntry(self._location)]
        self._history_idx = 0
        self._current_file: FileRecord | None = None
        self._selection: tuple[float, float] | None = None
        self._pending_seek_sec: float = 0.0
        self._sort_column = self._settings.sort_column
        if self._sort_column == KEYWORD_RELEVANCE_SORT:
            self._sort_column = "filename"
        self._sort_asc = self._settings.sort_asc
        self._keyword_sort_override: bool = False
        self._saved_sort_before_recent: tuple[str, bool] | None = None
        self._active_sidebar: SidebarViewTarget | None = None
        self._dup_mode = False
        self._dup_scan_mode = "name_duration"
        self._dup_scanner: DuplicateScanner | None = None
        self._dup_thread: threading.Thread | None = None
        self._dup_run_token = 0
        self._dup_signals = _DupSignals(self)
        self._dup_signals.progress.connect(self._on_dup_scan_progress)
        self._dup_signals.done.connect(self._on_dup_scan_done)
        self._dup_signals.failed.connect(self._on_dup_scan_failed)
        self._online_signals = _OnlineSignals(self)
        self._online_signals.finished.connect(self._on_online_check_finished)
        self._online_signals.manualFinished.connect(self._on_manual_online_refresh_finished)
        self._online_worker = _OnlineCheckWorker(
            self.store, self._online_signals, self._closing_event
        )
        self._latest_update_result: UpdateCheckResult | None = None
        self._update_signals = _SilentUpdateSignals(self)
        self._update_signals.finished.connect(self._on_silent_update_checked)

        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(100)
        self._search_timer.timeout.connect(self._dispatch_query)

        self._history_record_timer = QTimer(self)
        self._history_record_timer.setSingleShot(True)
        self._history_record_timer.setInterval(900)
        self._history_record_timer.timeout.connect(self._record_keyword_history)

        self._pending_zoom: tuple[float, float] | None = None
        self._zoom_timer = QTimer(self)
        self._zoom_timer.setSingleShot(True)
        self._zoom_timer.setInterval(80)
        self._zoom_timer.timeout.connect(self._load_zoom_peaks)

        self._reaper_timer = QTimer(self)
        self._reaper_timer.setInterval(2000)
        self._reaper_timer.timeout.connect(self._refresh_reaper_status)

        self._reaper_req_timer = QTimer(self)
        self._reaper_req_timer.setInterval(200)
        self._reaper_req_timer.timeout.connect(self._poll_reaper_similar_requests)

        self._online_timer = QTimer(self)
        self._online_timer.setInterval(8000)
        self._online_timer.timeout.connect(self._schedule_online_check)

        self._analyze_timer = QTimer(self)
        self._analyze_timer.setSingleShot(True)
        self._analyze_timer.setInterval(3000)
        self._analyze_timer.timeout.connect(self._on_analyze_timer)

        self._save_settings_timer = QTimer(self)
        self._save_settings_timer.setSingleShot(True)
        self._save_settings_timer.setInterval(400)
        self._save_settings_timer.timeout.connect(self._flush_saved_settings)

        self._ai_warmup_timer = QTimer(self)
        self._ai_warmup_timer.setSingleShot(True)
        self._ai_warmup_timer.setInterval(1500)
        self._ai_warmup_timer.timeout.connect(self._on_ai_warmup_timer)

        self._silent_update_timer = QTimer(self)
        self._silent_update_timer.setSingleShot(True)
        self._silent_update_timer.setInterval(3500)
        self._silent_update_timer.timeout.connect(self._schedule_silent_update_check)

        self._silent_video_state: str = "empty"
        self._silent_video_pos: float = 0.0
        self._silent_video_rate: float = 1.0
        self._silent_video_anchor_mono: float = 0.0
        self._silent_video_anchor_pos: float = 0.0
        self._silent_video_start: float = 0.0
        self._silent_video_end: float | None = None
        self._silent_video_timer = QTimer(self)
        self._silent_video_timer.setInterval(33)
        self._silent_video_timer.timeout.connect(self._tick_silent_video)

        self._build_ui()
        self._startup_profiler.mark("build_ui")
        self._apply_saved_settings(self._settings)
        self._wire_signals()

        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

        self.folder_tree.reload(keep_location=self._location)
        self._startup_profiler.mark("folder_tree_reload")
        self._update_nav_buttons()
        self._update_device_status()
        self._refresh_reaper_status()
        self._ai_coverage_initialized = False
        if self._ai_index is not None:
            self._refresh_ai_coverage()
            self._ai_coverage_initialized = True
        else:
            self.status_ai.setText("AI 索引: 检测中…")
        self._refresh_dirty_status()
        self._refresh_scan_error_badge()
        self._reaper_timer.start()
        if self._enable_reaper_reverse_ipc:
            self._reaper_req_timer.start()
        self._online_timer.start()
        self._analyze_timer.start()
        self._update_transport_time(0.0)
        self._settings_ready = True
        mark_patch_boot_healthy()
        if is_frozen():
            self._silent_update_timer.start()
        self._dispatch_query()
        if not self.store.is_natural_sort_ready:
            self._db_worker.enqueue_natural_sort_backfill()
        if self._ai_warmup_on_startup:
            self._ai_warmup_timer.start()
        self._should_enable_ipc = (
            (not bool(sys.modules.get("pytest")))
            if enable_agent_ipc is None
            else bool(enable_agent_ipc)
        )
        self._post_show_started = False
        self._startup_first_query_logged = False
        self._startup_online_logged = False
        self._startup_ai_cov_logged = False
        self._startup_profiler.mark("window_init_done")
        QTimer.singleShot(0, self._run_post_show_init)

    @Slot()
    def _run_post_show_init(self) -> None:
        if self._closing or self._post_show_started:
            return
        self._post_show_started = True
        self._startup_profiler.mark("post_show_start")
        self._online_worker.trigger()
        if not self._ai_coverage_initialized:
            self._schedule_ai_coverage_refresh()
        if self._should_enable_ipc:
            self._start_agent_ipc_server()

    def _start_agent_ipc_server(self) -> None:
        try:
            from audiosearch.agent.ipc_worker import WhistleIpcServer, write_global_cli_config
            from audiosearch.agent.search_service import WhistleAgentService

            db_path = self.store.db_path
            ai_profile = self._settings.ai_profile
            svc = WhistleAgentService(
                db_path,
                profile=ai_profile,
                store=self.store,
                engine_getter=self._ensure_ai_engine,
                index_getter=self._ensure_ai_index,
                engine_peek=lambda: self._ai_engine,
                index_peek=lambda: self._ai_index,
                owner="desktop",
            )
            self._agent_ipc_server = WhistleIpcServer(svc)
            self._agent_ipc_server.start_background(
                wait_ready=False,
                pre_start=lambda: write_global_cli_config(
                    db_path=db_path, profile=ai_profile
                ),
            )
            self._startup_profiler.mark("ipc_spawned")
        except Exception:
            self._agent_ipc_server = None

    def _maybe_flush_startup_profile(self) -> None:
        if self._startup_first_query_logged and self._startup_online_logged and (
            self._ai_coverage_initialized or self._startup_ai_cov_logged
        ):
            self._startup_profiler.flush(extra={"frozen": int(is_frozen())})

    def bring_to_front(self) -> None:
        """Restore and raise an existing Whistle window (used by single-instance handoff)."""
        if self._closing:
            return
        if self.isMinimized():
            self.setWindowState(
                (self.windowState() & ~Qt.WindowState.WindowMinimized)
                | Qt.WindowState.WindowActive
            )
            self.showNormal()
        elif not self.isVisible():
            self.show()
        self.raise_()
        self.activateWindow()
        if sys.platform == "win32":
            try:
                from ctypes import wintypes

                hwnd = int(self.winId())
                if hwnd:
                    user32, kernel32 = _win32_raise_dlls()
                    w_hwnd = wintypes.HWND(hwnd)
                    SW_RESTORE = 9
                    if user32.IsIconic(w_hwnd):
                        user32.ShowWindow(w_hwnd, SW_RESTORE)
                    if not user32.SetForegroundWindow(w_hwnd):
                        fg_hwnd = user32.GetForegroundWindow()
                        fg_tid = (
                            user32.GetWindowThreadProcessId(fg_hwnd, None)
                            if fg_hwnd
                            else 0
                        )
                        cur_tid = kernel32.GetCurrentThreadId()
                        if fg_tid and cur_tid and fg_tid != cur_tid:
                            attached = bool(
                                user32.AttachThreadInput(cur_tid, fg_tid, True)
                            )
                            try:
                                user32.BringWindowToTop(w_hwnd)
                                user32.SetForegroundWindow(w_hwnd)
                            finally:
                                if attached:
                                    user32.AttachThreadInput(cur_tid, fg_tid, False)
                        else:
                            user32.BringWindowToTop(w_hwnd)
            except Exception:
                pass

    @property
    def has_lingering_workers(self) -> bool:
        return self._has_lingering_workers

    # -- UI construction ---------------------------------------------------
    def _build_ui(self) -> None:
        spec = ui_scale_spec(self._ui_scale)
        central = QWidget(self)
        self.setCentralWidget(central)
        self.setAcceptDrops(True)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.title_bar = CustomTitleBar(self, self)
        root_layout.addWidget(self.title_bar)

        top_bar = QFrame(self)
        top_bar.setObjectName("topBar")
        top_bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        top_layout = QGridLayout(top_bar)
        top_layout.setContentsMargins(10, 8, 10, 8)
        top_layout.setHorizontalSpacing(6)
        top_layout.setVerticalSpacing(6)
        top_layout.setColumnStretch(0, 0)
        top_layout.setColumnStretch(1, 1)

        # Row 0: Folder navigation (col 0 fills mode_track width) + path & actions (col 1)
        nav_group = QWidget(top_bar)
        nav_group.setStyleSheet("background: transparent;")
        nav_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        nav_group_layout = QHBoxLayout(nav_group)
        nav_group_layout.setContentsMargins(0, 0, 0, 0)
        nav_group_layout.setSpacing(4)

        self.back_btn = QPushButton("")
        self.back_btn.setIcon(_make_nav_icon("left"))
        self.back_btn.setIconSize(QSize(16, 16))
        self.back_btn.setFixedHeight(spec.btn_h)
        self.back_btn.setMinimumWidth(0)
        self.back_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.back_btn.setProperty("variant", "ghost")
        self.back_btn.setProperty("iconBtn", True)
        self.back_btn.setToolTip("后退 (Alt+←)")

        self.forward_btn = QPushButton("")
        self.forward_btn.setIcon(_make_nav_icon("right"))
        self.forward_btn.setIconSize(QSize(16, 16))
        self.forward_btn.setFixedHeight(spec.btn_h)
        self.forward_btn.setMinimumWidth(0)
        self.forward_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.forward_btn.setProperty("variant", "ghost")
        self.forward_btn.setProperty("iconBtn", True)
        self.forward_btn.setToolTip("前进 (Alt+→)")

        self.up_btn = QPushButton("")
        self.up_btn.setIcon(_make_nav_icon("up"))
        self.up_btn.setIconSize(QSize(16, 16))
        self.up_btn.setFixedHeight(spec.btn_h)
        self.up_btn.setMinimumWidth(0)
        self.up_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.up_btn.setProperty("variant", "ghost")
        self.up_btn.setProperty("iconBtn", True)
        self.up_btn.setToolTip("上级目录")

        nav_group_layout.addWidget(self.back_btn, 1)
        nav_group_layout.addWidget(self.forward_btn, 1)
        nav_group_layout.addWidget(self.up_btn, 1)

        nav_right = QHBoxLayout()
        nav_right.setContentsMargins(0, 0, 0, 0)
        nav_right.setSpacing(6)
        self.path_edit = QLineEdit("全部素材")
        self.path_edit.setObjectName("pathEdit")
        self.path_edit.setReadOnly(True)
        self.path_edit.setAcceptDrops(False)

        self.add_folder_btn = QPushButton("+ 添加文件夹")
        self.add_folder_btn.setProperty("variant", "secondary")
        self.scope_btn = QPushButton("范围：当前目录")
        self.scope_btn.setCheckable(True)
        self.scope_btn.setProperty("variant", "chip")
        self.scope_btn.setToolTip(
            "仅在搜索或 AI 找同类时生效：开启后搜全库，关闭则限定当前目录；搜索框为空时点左侧目录始终直接浏览"
        )
        self.inspector_btn = QPushButton("检查器")
        self.inspector_btn.setCheckable(True)
        self.inspector_btn.setChecked(True)
        self.inspector_btn.setProperty("variant", "ghost")

        self.scan_label = QLabel("")
        self.scan_label.setProperty("role", "muted")
        self.scan_error_btn = QPushButton("")
        self.scan_error_btn.setProperty("variant", "statusLink")
        self.scan_error_btn.setProperty("statusState", "error")
        self.scan_error_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.scan_error_btn.setToolTip("查看扫描异常明细、原因分类并定向重试")
        self.scan_error_btn.setVisible(False)
        self.scan_pause_btn = QPushButton("暂停扫描")
        self.scan_pause_btn.setProperty("variant", "ghost")
        self.scan_pause_btn.setProperty("compact", True)
        self.scan_pause_btn.setVisible(False)

        nav_right.addWidget(self.path_edit, 1)
        nav_right.addWidget(self.scope_btn)
        nav_right.addWidget(self.add_folder_btn)
        nav_right.addWidget(self.scan_label)
        nav_right.addWidget(self.scan_error_btn)
        nav_right.addWidget(self.scan_pause_btn)
        nav_right.addWidget(self.inspector_btn)

        top_layout.addWidget(nav_group, 0, 0)
        top_layout.addLayout(nav_right, 0, 1)

        # Row 1: Hero mode switch (col 0) + search box & actions (col 1)
        self.mode_track = QFrame(top_bar)
        self.mode_track.setObjectName("heroModeTrack")
        self.mode_track.setFixedHeight(spec.input_h)
        mode_box = QHBoxLayout(self.mode_track)
        mode_box.setContentsMargins(2, 2, 2, 2)
        mode_box.setSpacing(2)
        mode_btn_h = max(24, spec.input_h - 6)
        self.mode_keyword_btn = QPushButton("关键词")
        self.mode_keyword_btn.setCheckable(True)
        self.mode_keyword_btn.setChecked(True)
        self.mode_keyword_btn.setFixedHeight(mode_btn_h)
        self.mode_keyword_btn.setProperty("variant", "modeKw")
        self.mode_keyword_btn.setToolTip("即时关键词与 REAPER ME 语法检索（0 延迟）")

        self.mode_ai_btn = QPushButton("✦ AI 语义")
        self.mode_ai_btn.setCheckable(True)
        self.mode_ai_btn.setFixedHeight(mode_btn_h)
        self.mode_ai_btn.setProperty("variant", "modeAi")
        self.mode_ai_btn.setToolTip("中文自然语言语义 + 声波双塔融合检索（按 Enter 触发）")

        mode_box.addWidget(self.mode_keyword_btn)
        mode_box.addWidget(self.mode_ai_btn)

        search_right = QHBoxLayout()
        search_right.setContentsMargins(0, 0, 0, 0)
        search_right.setSpacing(6)
        self.search_input = QLineEdit()
        self.search_input.setObjectName("searchInput")
        self.search_input.setFixedHeight(spec.input_h)
        self.search_input.setAcceptDrops(False)
        self.search_input.setProperty("aiMode", False)
        self.search_input.setPlaceholderText(
            '搜索音效（即时过滤：空格AND / OR / NOT,-排除 / "精确短语" / *通配符）'
        )
        self.search_input.setClearButtonEnabled(True)

        self.ai_search_btn = QPushButton("检索")
        self.ai_search_btn.setFixedHeight(spec.input_h)
        self.ai_search_btn.setProperty("variant", "primary")
        self.ai_search_btn.setVisible(False)
        self.ai_search_btn.setToolTip("执行 AI 语义融合检索 (Enter)")

        self.external_similar_btn = QPushButton("")
        self.external_similar_btn.setIcon(_make_audio_search_icon())
        self.external_similar_btn.setIconSize(QSize(16, 16))
        self.external_similar_btn.setFixedSize(spec.input_h, spec.input_h)
        self.external_similar_btn.setProperty("variant", "ghost")
        self.external_similar_btn.setProperty("iconBtn", True)
        self.external_similar_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.external_similar_btn.setToolTip(
            "以音找音：选择电脑中的任意音频 / 视频找同类（无需入库；也可直接拖入主界面或 Ctrl+V 粘贴文件）"
        )

        self.history_btn = QPushButton("历史 ▾")
        self.history_btn.setProperty("variant", "ghost")
        self.history_btn.setToolTip("查看、置顶或复用最近搜索历史")

        self.filter_toggle_btn = QPushButton("筛选")
        self.filter_toggle_btn.setCheckable(True)
        self.filter_toggle_btn.setProperty("variant", "ghost")
        self.filter_toggle_btn.setToolTip("展开/收起格式、时长、收藏与离线快捷筛选栏")

        self.count_label = QLabel("0 条")
        self.count_label.setFont(mono_font(spec.mono_pt))
        self.count_label.setProperty("role", "muted")
        self.count_label.setStyleSheet("padding-right: 4px;")

        search_right.addWidget(self.search_input, 1)
        search_right.addWidget(self.ai_search_btn)
        search_right.addWidget(self.external_similar_btn)
        search_right.addWidget(self.history_btn)
        search_right.addWidget(self.filter_toggle_btn)
        search_right.addWidget(self.count_label)

        top_layout.addWidget(self.mode_track, 1, 0)
        top_layout.addLayout(search_right, 1, 1)
        root_layout.addWidget(top_bar)

        # Collapsible quick-filter strip (docked inside center_pane to avoid global reflow jitter)
        self.filter_bar = QFrame(self)
        self.filter_bar.setObjectName("filterBar")
        self.filter_bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        filter_layout = QHBoxLayout(self.filter_bar)
        filter_layout.setContentsMargins(10, 5, 10, 5)
        filter_layout.setSpacing(10)

        self.filter_ext_combo = QComboBox()
        for label, val in (
            ("全部格式", ""),
            ("仅音频", "__audio__"),
            ("仅视频", "__video__"),
            ("WAV", "wav"),
            ("OGG", "ogg"),
            ("MP3", "mp3"),
            ("FLAC", "flac"),
            ("AIF", "aif"),
            ("MP4", "mp4"),
            ("MOV", "mov"),
            ("MKV", "mkv"),
        ):
            self.filter_ext_combo.addItem(label, val)

        self.filter_dur_combo = QComboBox()
        for label, val in (
            ("全部时长", ""),
            ("< 1s 瞬态", "lt1"),
            ("1 - 5s 短效", "1_5"),
            ("5 - 15s 中段", "5_15"),
            ("> 15s 环境/循环", "gt15"),
        ):
            self.filter_dur_combo.addItem(label, val)

        self.filter_fav_cb = QCheckBox("★ 仅看收藏")
        self.filter_online_cb = QCheckBox("隐藏离线")
        self.filter_reset_btn = QPushButton("重置")
        self.filter_reset_btn.setProperty("variant", "ghost")
        self.filter_reset_btn.setProperty("compact", True)

        ext_lbl = QLabel("格式:")
        ext_lbl.setProperty("role", "muted")
        dur_lbl = QLabel("时长:")
        dur_lbl.setProperty("role", "muted")
        filter_layout.addWidget(ext_lbl)
        filter_layout.addWidget(self.filter_ext_combo)
        filter_layout.addWidget(dur_lbl)
        filter_layout.addWidget(self.filter_dur_combo)
        filter_layout.addWidget(self.filter_fav_cb)
        filter_layout.addWidget(self.filter_online_cb)
        filter_layout.addWidget(self.filter_reset_btn)
        filter_layout.addStretch(1)
        self.filter_bar.setVisible(False)

        # Bottom-docked AI status / Find-Similar strip (kept inside center_pane to avoid page jump)
        self.ai_banner = QWidget(self)
        self.ai_banner.setObjectName("aiBanner")
        ai_banner_layout = QHBoxLayout(self.ai_banner)
        ai_banner_layout.setContentsMargins(10, 5, 10, 5)
        ai_banner_layout.setSpacing(8)
        self.ai_banner_label = QLabel("")
        self.ai_banner_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.ai_banner_label.setMinimumWidth(0)
        self.ai_banner_label.setProperty("role", "muted")
        self.ai_limit_combo = QComboBox()
        for opt_val in (200, 500, 1000, 2000, 5000):
            self.ai_limit_combo.addItem(f"上限 {opt_val}", opt_val)
        self.ai_limit_combo.setCurrentIndex(1)
        self.ai_limit_combo.setToolTip("设置 AI 语义 / 找同类单次返回的结果条数上限")
        self.ai_load_more_btn = QPushButton("加载更多")
        self.ai_load_more_btn.setProperty("variant", "chip")
        self.ai_load_more_btn.setProperty("compact", True)
        self.ai_load_more_btn.setVisible(False)
        self.ai_load_more_btn.setToolTip("放宽返回上限并重新检索更多相关结果")
        self.ai_audition_seed_btn = QPushButton("试听参考")
        self.ai_audition_seed_btn.setIcon(_make_transport_icon("play"))
        self.ai_audition_seed_btn.setIconSize(QSize(11, 11))
        self.ai_audition_seed_btn.setMinimumHeight(22)
        self.ai_audition_seed_btn.setProperty("variant", "accentChip")
        self.ai_audition_seed_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.ai_audition_seed_btn.setVisible(False)
        self.ai_audition_seed_btn.setToolTip(
            "载入并播放当前找同类的参考音频/片段，方便与结果列表 A/B 对比或重新框选片段"
        )
        self.exclude_same_pkg_btn = QPushButton("排除同目录/同包")
        self.exclude_same_pkg_btn.setCheckable(True)
        self.exclude_same_pkg_btn.setProperty("variant", "chip")
        self.exclude_same_pkg_btn.setProperty("compact", True)
        self.exclude_same_pkg_btn.setVisible(False)
        self.ai_exit_similar_btn = QPushButton("返回列表")
        self.ai_exit_similar_btn.setProperty("variant", "ghost")
        self.ai_exit_similar_btn.setProperty("compact", True)
        self.ai_exit_similar_btn.setVisible(False)
        ai_banner_layout.addWidget(self.ai_audition_seed_btn)
        ai_banner_layout.addWidget(self.ai_banner_label, 1)
        ai_banner_layout.addWidget(self.ai_limit_combo)
        ai_banner_layout.addWidget(self.ai_load_more_btn)
        ai_banner_layout.addWidget(self.exclude_same_pkg_btn)
        ai_banner_layout.addWidget(self.ai_exit_similar_btn)
        self.ai_banner.setVisible(False)

        # Bottom-docked read-only duplicate finder bar (kept inside center_pane)
        self.dup_banner = QWidget(self)
        self.dup_banner.setObjectName("dupBanner")
        dup_layout = QHBoxLayout(self.dup_banner)
        dup_layout.setContentsMargins(10, 5, 10, 5)
        dup_layout.setSpacing(6)
        self.dup_banner_label = QLabel("安全查重（只读扫描，绝不删原文件）")
        self.dup_banner_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.dup_banner_label.setMinimumWidth(0)
        self.dup_banner_label.setProperty("role", "muted")

        dup_track = QFrame(self.dup_banner)
        dup_track.setObjectName("segTrack")
        dup_seg = QHBoxLayout(dup_track)
        dup_seg.setContentsMargins(2, 2, 2, 2)
        dup_seg.setSpacing(2)
        self.dup_mode_name_btn = QPushButton("同源多格式")
        self.dup_mode_name_btn.setCheckable(True)
        self.dup_mode_name_btn.setChecked(True)
        self.dup_mode_name_btn.setProperty("variant", "seg")
        self.dup_mode_name_btn.setProperty("compact", True)
        self.dup_mode_name_btn.setToolTip("按同名文件词干 + 时长(±0.15s) 识别 WAV/OGG/MP3 跨格式重复")
        self.dup_mode_exact_btn = QPushButton("完全字节重复")
        self.dup_mode_exact_btn.setCheckable(True)
        self.dup_mode_exact_btn.setProperty("variant", "seg")
        self.dup_mode_exact_btn.setProperty("compact", True)
        self.dup_mode_exact_btn.setToolTip("按字节大小 + SHA-256 哈希精确识别完全相同文件")
        dup_seg.addWidget(self.dup_mode_name_btn)
        dup_seg.addWidget(self.dup_mode_exact_btn)

        self.dup_scan_btn = QPushButton("开始查重")
        self.dup_scan_btn.setProperty("variant", "primary")
        self.dup_scan_btn.setProperty("compact", True)
        self.dup_hide_all_btn = QPushButton("隐藏非主版本")
        self.dup_hide_all_btn.setProperty("variant", "chip")
        self.dup_hide_all_btn.setProperty("compact", True)
        self.dup_hide_all_btn.setToolTip("仅在列表隐藏全部非主版本副本（磁盘原文件绝不改动）")
        self.dup_unhide_all_btn = QPushButton("恢复已隐藏")
        self.dup_unhide_all_btn.setProperty("variant", "chip")
        self.dup_unhide_all_btn.setProperty("compact", True)
        self.dup_exit_btn = QPushButton("返回列表")
        self.dup_exit_btn.setProperty("variant", "ghost")
        self.dup_exit_btn.setProperty("compact", True)

        dup_layout.addWidget(self.dup_banner_label, 1)
        dup_layout.addWidget(dup_track)
        dup_layout.addWidget(self.dup_scan_btn)
        dup_layout.addWidget(self.dup_hide_all_btn)
        dup_layout.addWidget(self.dup_unhide_all_btn)
        dup_layout.addWidget(self.dup_exit_btn)
        self.dup_banner.setVisible(False)

        # Non-blocking REAPER copy-imported-media reminder banner
        self.reaper_copy_banner = QWidget(self)
        self.reaper_copy_banner.setObjectName("reaperCopyBanner")
        reaper_copy_layout = QHBoxLayout(self.reaper_copy_banner)
        reaper_copy_layout.setContentsMargins(10, 6, 10, 6)
        reaper_copy_layout.setSpacing(8)
        self.reaper_copy_banner_label = QLabel("")
        self.reaper_copy_banner_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.reaper_copy_banner_label.setMinimumWidth(0)
        self.reaper_copy_banner_label.setWordWrap(True)
        self.reaper_copy_banner_label.setStyleSheet("color: #F0B879; background: transparent;")
        self.reaper_copy_open_setup_btn = QPushButton("检查 REAPER 设置")
        self.reaper_copy_open_setup_btn.setProperty("variant", "secondary")
        self.reaper_copy_open_setup_btn.clicked.connect(self._open_reaper_setup_dialog)
        self.reaper_copy_dismiss_btn = QPushButton("不再提示")
        self.reaper_copy_dismiss_btn.setProperty("variant", "chip")
        self.reaper_copy_dismiss_btn.clicked.connect(self._dismiss_reaper_copy_reminder)
        self.reaper_copy_close_btn = QPushButton("关闭")
        self.reaper_copy_close_btn.setProperty("variant", "chip")
        self.reaper_copy_close_btn.clicked.connect(
            lambda: self.reaper_copy_banner.setVisible(False)
        )
        reaper_copy_layout.addWidget(self.reaper_copy_banner_label, 1)
        reaper_copy_layout.addWidget(self.reaper_copy_open_setup_btn)
        reaper_copy_layout.addWidget(self.reaper_copy_dismiss_btn)
        reaper_copy_layout.addWidget(self.reaper_copy_close_btn)
        self.reaper_copy_banner.setVisible(False)

        # Main vertical splitter: top (sidebar | table+context bars | inspector) + bottom (transport + waveform)
        self.v_splitter = QSplitter(Qt.Orientation.Vertical)
        self.v_splitter.setHandleWidth(1)

        self.h_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.h_splitter.setHandleWidth(1)
        self.folder_tree = FolderTree(self.store)
        self.folder_tree.setMinimumWidth(160)

        self.table_model = FileTableModel(self.store, thumbnail_manager=self.thumbnail_manager)
        self.table_view = FileTableView(
            self.table_model, thumbnail_manager=self.thumbnail_manager
        )
        self.center_pane = QWidget(self)
        center_layout = QVBoxLayout(self.center_pane)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)
        center_layout.addWidget(self.filter_bar)
        center_layout.addWidget(self.table_view, 1)
        center_layout.addWidget(self.ai_banner)
        center_layout.addWidget(self.dup_banner)
        center_layout.addWidget(self.reaper_copy_banner)

        self.inspector = InspectorPanel()

        self.h_splitter.addWidget(self.folder_tree)
        self.h_splitter.addWidget(self.center_pane)
        self.h_splitter.addWidget(self.inspector)
        self.h_splitter.setStretchFactor(0, 0)
        self.h_splitter.setStretchFactor(1, 1)
        self.h_splitter.setStretchFactor(2, 0)

        bottom_pane = QFrame(self)
        bottom_pane.setObjectName("bottomDock")
        bottom_layout = QVBoxLayout(bottom_pane)
        bottom_layout.setContentsMargins(10, 6, 10, 8)
        bottom_layout.setSpacing(6)

        # Transport & audition controls bar
        transport = QHBoxLayout()
        transport.setContentsMargins(0, 0, 0, 0)
        transport.setSpacing(5)

        self._icon_play = _make_transport_icon("play")
        self._icon_pause = _make_transport_icon("pause")
        self._icon_stop = _make_transport_icon("stop")

        self.play_btn = QPushButton("")
        self.play_btn.setIcon(self._icon_play)
        self.play_btn.setIconSize(QSize(14, 14))
        self.play_btn.setFixedSize(int(round(36 * spec.scale)), spec.btn_h)
        self.play_btn.setProperty("variant", "transportPlay")
        self.play_btn.setProperty("playing", False)
        self.play_btn.setProperty("iconBtn", True)
        self.play_btn.setToolTip("播放 / 暂停 (Space)")
        self.stop_btn = QPushButton("")
        self.stop_btn.setIcon(self._icon_stop)
        self.stop_btn.setIconSize(QSize(12, 12))
        self.stop_btn.setFixedSize(int(round(30 * spec.scale)), spec.btn_h)
        self.stop_btn.setProperty("variant", "ghost")
        self.stop_btn.setProperty("iconBtn", True)
        self.stop_btn.setToolTip("停止 (Esc)")

        self.autoplay_btn = QPushButton("自动播放")
        self.autoplay_btn.setCheckable(True)
        self.autoplay_btn.setProperty("variant", "chip")
        self.autoplay_btn.setToolTip("开启后单击切换行或上下键切换行时自动从头播放")

        self.loop_btn = QPushButton("循环")
        self.loop_btn.setCheckable(True)
        self.loop_btn.setProperty("variant", "chip")
        self.loop_btn.setToolTip("循环播放整条音频或当前选区")

        self.volume_knob = DragValueControl(
            "音量",
            minimum=-48.0,
            maximum=6.0,
            default=0.0,
            value_format=lambda v: "静音" if v <= -48.0 else ("0.0 dB" if abs(v) < 0.05 else f"{v:+.1f} dB"),
            drag_range_px=150.0,
            wheel_step=1.0,
            decimals=1,
        )
        self.pitch_knob = DragValueControl(
            "变调",
            minimum=-24.0,
            maximum=24.0,
            default=0.0,
            value_format=lambda v: "0.0 st" if abs(v) < 0.05 else f"{v:+.1f} st",
            drag_range_px=160.0,
            wheel_step=1.0,
            decimals=1,
        )
        self.rate_knob = DragValueControl(
            "变速",
            minimum=0.25,
            maximum=4.0,
            default=1.0,
            value_format=lambda v: f"{v:.2f}x",
            drag_range_px=160.0,
            wheel_step=0.05,
            decimals=2,
        )

        self.preserve_pitch_btn = QPushButton("保留音高")
        self.preserve_pitch_btn.setCheckable(True)
        self.preserve_pitch_btn.setProperty("variant", "chip")
        self.preserve_pitch_btn.setToolTip("开启后变调与变速独立生效；关闭为传统 Varispeed 联动变调")

        self.reset_tone_btn = QPushButton("重置")
        self.reset_tone_btn.setProperty("variant", "ghost")
        self.reset_tone_btn.setToolTip("复位变调 0 st 与变速 1.00x")

        self.reset_switch_btn = QPushButton("切行重置")
        self.reset_switch_btn.setCheckable(True)
        self.reset_switch_btn.setChecked(True)
        self.reset_switch_btn.setProperty("variant", "chip")
        self.reset_switch_btn.setToolTip("切换文件试听时自动重置变调与变速")

        self.bake_drag_btn = QPushButton("应用调音")
        self.bake_drag_btn.setCheckable(True)
        self.bake_drag_btn.setChecked(True)
        self.bake_drag_btn.setProperty("variant", "chip")
        self.bake_drag_btn.setToolTip(
            "拖出到 DAW 或双击 / Enter 插入 REAPER 时应用当前变调 / 变速 / 保留音高"
        )

        self.spectral_peaks_btn = QPushButton("频谱波形")
        self.spectral_peaks_btn.setCheckable(True)
        self.spectral_peaks_btn.setProperty("variant", "chip")
        self.spectral_peaks_btn.setToolTip(
            "REAPER Spectral Peaks 风格频谱着色：\n"
            "红/橙=低频 · 黄/绿=中频 · 青/蓝/紫=高频 · 灰=宽频噪声/瞬态"
        )

        self.transport_time_label = QLabel("0:00.000 / 0:00.000")
        self.transport_time_label.setFont(mono_font(spec.mono_pt))
        self.transport_time_label.setProperty("role", "muted")

        transport.addWidget(self.play_btn)
        transport.addWidget(self.stop_btn)
        transport.addWidget(self.autoplay_btn)
        transport.addWidget(self.loop_btn)
        transport.addSpacing(2)
        transport.addWidget(self.volume_knob)
        transport.addWidget(self.pitch_knob)
        transport.addWidget(self.rate_knob)
        transport.addWidget(self.preserve_pitch_btn)
        transport.addWidget(self.reset_tone_btn)
        transport.addWidget(self.reset_switch_btn)
        transport.addWidget(self.bake_drag_btn)
        transport.addSpacing(4)
        transport.addWidget(self.spectral_peaks_btn)
        transport.addStretch(1)
        transport.addWidget(self.transport_time_label)

        self.waveform = WaveformWidget()
        wf_frame = QFrame(bottom_pane)
        wf_frame.setObjectName("waveformFrame")
        wf_layout = QVBoxLayout(wf_frame)
        wf_layout.setContentsMargins(0, 0, 0, 0)
        wf_layout.addWidget(self.waveform, 1)

        bottom_layout.addLayout(transport)
        bottom_layout.addWidget(wf_frame, 1)

        self.v_splitter.addWidget(self.h_splitter)
        self.v_splitter.addWidget(bottom_pane)
        self.v_splitter.setStretchFactor(0, 1)
        self.v_splitter.setStretchFactor(1, 0)

        root_layout.addWidget(self.v_splitter, 1)

        # Status bar (segments + background AI indexing status)
        bar = QStatusBar(self)
        self.setStatusBar(bar)
        self.status_total = QLabel("总库: 0 条")
        self.status_view = QLabel("当前: 0 条")
        self.status_audio = QPushButton("声卡: 检测中")
        self.status_audio.setFlat(True)
        self.status_audio.setProperty("variant", "statusLink")
        self.status_audio.setProperty("statusState", "idle")
        self.status_audio.setCursor(Qt.CursorShape.PointingHandCursor)
        self.status_audio.setToolTip("点击切换或刷新音频输出设备")
        self.status_audio.clicked.connect(lambda _c=False: self._open_settings_dialog("audio"))

        self.status_mode = QPushButton("REAPER 未连接")
        self.status_mode.setFlat(True)
        self.status_mode.setProperty("variant", "statusLink")
        self.status_mode.setProperty("statusState", "idle")
        self.status_mode.setCursor(Qt.CursorShape.PointingHandCursor)
        self.status_mode.clicked.connect(self._open_reaper_setup_dialog)
        self.status_ai = QLabel("AI 索引: 未建库")
        self.write_back_btn = QPushButton("待写回: 0")
        self.write_back_btn.setProperty("variant", "chip")
        self.write_back_btn.setProperty("compact", True)
        self.write_back_btn.setVisible(False)
        self.write_back_btn.setToolTip("预览待写回源文件的元数据修改、安全写盘或撤销历史批次")

        self.ai_index_btn = QPushButton("AI 建库")
        self.ai_index_btn.setProperty("variant", "chip")
        self.ai_index_btn.setProperty("compact", True)
        self.ai_index_btn.setToolTip("后台增量建立本地 Qwen3 + CLAP2 向量索引（不阻塞浏览与试听）")

        self.status_version = QPushButton(f"v{effective_version()}")
        self.status_version.setFlat(True)
        self.status_version.setProperty("variant", "statusLink")
        self.status_version.setProperty("statusState", "idle")
        self.status_version.setCursor(Qt.CursorShape.PointingHandCursor)
        self.status_version.setToolTip("当前版本 · 点击检查 Whistle 在线更新（增量热更新不改动本地曲库）")
        self.status_version.clicked.connect(self._open_update_dialog)

        for widget in (self.status_total, self.status_view):
            widget.setProperty("role", "muted")
            widget.setStyleSheet("padding: 0 10px;")
            bar.addWidget(widget)
        bar.addWidget(self.status_audio)
        bar.addWidget(self.status_mode)
        self.status_ai.setProperty("role", "muted")
        self.status_ai.setStyleSheet("padding: 0 10px;")
        bar.addWidget(self.status_ai)
        bar.addPermanentWidget(self.write_back_btn)
        bar.addPermanentWidget(self.ai_index_btn)
        bar.addPermanentWidget(self.status_version)

    def _apply_saved_settings(self, s: BrowserSettings) -> None:
        self.autoplay_btn.setChecked(s.autoplay)
        self.loop_btn.setChecked(s.loop)
        self.audition.set_loop(s.loop)

        vol_db = max(-48.0, min(6.0, float(s.volume_db)))
        self.volume_knob.setValue(vol_db)
        self._apply_volume_db(vol_db)

        self.preserve_pitch_btn.setChecked(s.preserve_pitch)
        self.audition.set_preserve_pitch(s.preserve_pitch)
        self.reset_switch_btn.setChecked(s.reset_on_switch)
        self.bake_drag_btn.setChecked(s.bake_on_drag)
        self.spectral_peaks_btn.setChecked(s.spectral_peaks)
        self.waveform.set_spectral_peaks(s.spectral_peaks)
        self.table_view.set_spectral_peaks(s.spectral_peaks)

        self.inspector_btn.setChecked(s.inspector_visible)
        self.inspector.setVisible(s.inspector_visible)

        self.filter_online_cb.setChecked(s.hide_offline)
        self.filter_toggle_btn.setChecked(s.filter_bar_visible)
        self.filter_bar.setVisible(s.filter_bar_visible)
        self.scope_btn.setChecked(s.global_scope)
        self.scope_btn.setText("范围：全局搜索" if s.global_scope else "范围：当前目录")
        self.folder_tree.set_local_roots_expanded(s.local_roots_expanded)
        self.folder_tree.set_collapsed_collection_ids(s.collapsed_collections)

        self.h_splitter.setSizes(s.h_splitter_sizes)
        self.v_splitter.setSizes(s.v_splitter_sizes)

        header = self.table_view.horizontalHeader()
        col_keys = [col[0] for col in COLUMNS]
        if s.sort_column in col_keys and s.sort_column not in NON_SORTABLE_COL_KEYS:
            sort_idx = col_keys.index(s.sort_column)
            header.setSortIndicator(
                sort_idx,
                Qt.SortOrder.AscendingOrder if s.sort_asc else Qt.SortOrder.DescendingOrder,
            )

        self._active_ai_limit = max(50, min(5000, int(s.ai_result_limit)))
        self._set_ai_limit_combo(self._active_ai_limit)
        self._init_column_layouts(s)
        self._apply_col_layout("keyword", snapshot_previous=False)
        self.exclude_same_pkg_btn.setChecked(s.exclude_same_package_similar)
        self.apply_ui_scale(s.ui_scale, persist=False)
        self._index_video_files = bool(s.index_video_files)
        self._ai_warmup_on_startup = bool(s.ai_warmup_on_startup)
        self._reaper_copy_tip_dismissed = bool(s.reaper_copy_tip_dismissed)
        self._reaper_resource_dir = str(s.reaper_resource_dir or "").strip()
        self._reaper_similar_no_focus = bool(s.reaper_similar_no_focus)

    @staticmethod
    def _merge_column_order(saved_order_raw: list[str]) -> list[str]:
        col_keys = [col[0] for col in COLUMNS]
        saved_order = [k for k in saved_order_raw if k in col_keys]
        seen_order: set[str] = set()
        merged_order: list[str] = []
        for k in saved_order:
            if k not in seen_order:
                seen_order.add(k)
                merged_order.append(k)
        if not merged_order:
            return list(DEFAULT_COLUMN_ORDER)
        for default_idx, key in enumerate(col_keys):
            if key not in seen_order:
                if key == MARK_COL_KEY and "filename" in merged_order:
                    insert_at = merged_order.index("filename")
                elif key == "waveform" and "filename" in merged_order:
                    insert_at = merged_order.index("filename") + 1
                else:
                    insert_at = min(default_idx, len(merged_order))
                merged_order.insert(insert_at, key)
                seen_order.add(key)
        return merged_order

    def _init_column_layouts(self, s: BrowserSettings) -> None:
        default_widths = {key: width for key, _, width in COLUMNS}
        kw_widths = {
            key: (
                s.column_widths[key]
                if s.column_widths.get(key, 0) >= 24
                else default_widths[key]
            )
            for key, _, _ in COLUMNS
        }
        kw_order = self._merge_column_order(s.column_order)
        kw_hidden = (set(s.hidden_columns) - {"filename"}) - set(AI_COL_KEYS)

        has_saved_ai = bool(s.ai_column_widths or s.ai_column_order or s.ai_hidden_columns)
        ai_widths = dict(kw_widths)
        for key in AI_COL_KEYS:
            ai_widths[key] = default_widths[key]
        if s.ai_column_widths:
            for key, default_w in default_widths.items():
                w = s.ai_column_widths.get(key, 0)
                if w >= 24:
                    ai_widths[key] = w
                elif key in AI_COL_KEYS:
                    ai_widths[key] = default_w
        ai_order = self._merge_column_order(s.ai_column_order or kw_order)
        ai_hidden = (set(s.ai_hidden_columns) - {"filename"}) if has_saved_ai else set(kw_hidden)

        self._col_layouts = {
            "keyword": {"widths": kw_widths, "order": kw_order, "hidden": kw_hidden},
            "ai": {"widths": ai_widths, "order": ai_order, "hidden": ai_hidden},
        }
        self._remembered_col_widths = dict(kw_widths)

    def _snapshot_current_col_layout(self, mode: str) -> None:
        if self._dup_mode or mode not in self._col_layouts:
            return
        header = self.table_view.horizontalHeader()
        col_keys = [col[0] for col in COLUMNS]
        default_widths = {key: width for key, _, width in COLUMNS}
        layout = self._col_layouts[mode]
        widths: dict[str, int] = dict(layout["widths"])
        for idx, key in enumerate(col_keys):
            w = self.table_view.columnWidth(idx)
            if not self.table_view.isColumnHidden(idx) and w >= 24:
                widths[key] = int(w)
            elif key not in widths or widths[key] < 24:
                widths[key] = default_widths[key]
        order = [col_keys[header.logicalIndex(vis)] for vis in range(len(col_keys))]
        hidden = {
            key
            for idx, key in enumerate(col_keys)
            if key != "filename"
            and self.table_view.isColumnHidden(idx)
            and (mode == "ai" or key not in AI_COL_KEYS)
        }
        layout["widths"] = widths
        layout["order"] = order
        layout["hidden"] = hidden
        self._remembered_col_widths = widths

    def _apply_col_layout(self, mode: str, *, snapshot_previous: bool = True) -> None:
        if mode not in self._col_layouts:
            return
        if snapshot_previous and self._settings_ready and not self._dup_mode:
            self._snapshot_current_col_layout(self._active_col_layout_mode)
        self._active_col_layout_mode = mode
        layout = self._col_layouts[mode]
        widths: dict[str, int] = layout["widths"]
        order: list[str] = self._merge_column_order(layout["order"])
        hidden_set: set[str] = set(layout["hidden"]) - {"filename"}
        if mode == "keyword":
            hidden_set |= set(AI_COL_KEYS)

        col_keys = [col[0] for col in COLUMNS]
        default_widths = {key: width for key, _, width in COLUMNS}
        header = self.table_view.horizontalHeader()
        self.table_view.setUpdatesEnabled(False)
        blocked = header.blockSignals(True)
        try:
            for target_visual, key in enumerate(order):
                logical = col_keys.index(key)
                current_visual = header.visualIndex(logical)
                if current_visual != target_visual:
                    header.moveSection(current_visual, target_visual)
            for logical_idx, key in enumerate(col_keys):
                target_w = int(widths.get(key, default_widths[key]))
                if target_w < 24:
                    target_w = default_widths[key]
                widths[key] = target_w
                self.table_view.setColumnHidden(logical_idx, key in hidden_set)
                self.table_view.setColumnWidth(logical_idx, target_w)
            self.table_view._refresh_first_visible_col()
            self._remembered_col_widths = widths
        finally:
            header.blockSignals(blocked)
            self.table_view.setUpdatesEnabled(True)
        self.table_view.viewport().update()

    @Slot(int, int, int)
    def _on_header_section_resized(self, logical_idx: int, _old_size: int, new_size: int) -> None:
        if (
            0 <= logical_idx < len(COLUMNS)
            and new_size >= 24
            and not self.table_view.isColumnHidden(logical_idx)
        ):
            key = COLUMNS[logical_idx][0]
            if not self._dup_mode and self._active_col_layout_mode in self._col_layouts:
                self._col_layouts[self._active_col_layout_mode]["widths"][key] = int(new_size)
            self._remembered_col_widths[key] = int(new_size)
            self._schedule_save_settings()

    @Slot()
    def _on_header_layout_mutated(self, *_args: object) -> None:
        if self._settings_ready and not self._dup_mode:
            self._snapshot_current_col_layout(self._active_col_layout_mode)
        self._schedule_save_settings()

    @Slot()
    def _schedule_save_settings(self) -> None:
        if self._settings_ready:
            self._save_settings_timer.start()

    @Slot()
    def _flush_saved_settings(self) -> None:
        if self._save_settings_timer.isActive():
            self._save_settings_timer.stop()
        self._settings = self._collect_settings()
        save_settings(self._settings_path, self._settings)

    def _collect_settings(self) -> BrowserSettings:
        if self._settings_ready and not self._dup_mode:
            self._snapshot_current_col_layout(self._active_col_layout_mode)
        kw = self._col_layouts.get("keyword", {})
        ai = self._col_layouts.get("ai", {})
        col_keys = [col[0] for col in COLUMNS]
        default_widths = {key: width for key, _, width in COLUMNS}
        kw_widths = {
            key: int(kw.get("widths", {}).get(key, default_widths[key]))
            for key in col_keys
        }
        ai_widths = {
            key: int(ai.get("widths", {}).get(key, default_widths[key]))
            for key in col_keys
        }
        kw_order = list(kw.get("order") or DEFAULT_COLUMN_ORDER)
        ai_order = list(ai.get("order") or kw_order)
        kw_hidden = sorted((set(kw.get("hidden", set())) - {"filename"}) - set(AI_COL_KEYS))
        ai_hidden = sorted(set(ai.get("hidden", set())) - {"filename"})
        saved_sort = (
            self._saved_sort_before_recent[0]
            if self._saved_sort_before_recent is not None
            else self._sort_column
        )
        saved_sort_asc = (
            self._saved_sort_before_recent[1]
            if self._saved_sort_before_recent is not None
            else self._sort_asc
        )
        if saved_sort in AI_COL_KEYS or saved_sort in ("played_at", KEYWORD_RELEVANCE_SORT):
            saved_sort = "filename"
        is_max = self.isMaximized()
        if is_max:
            ng = self.normalGeometry()
            win_w = ng.width() if ng.width() >= 640 else self._settings.window_width
            win_h = ng.height() if ng.height() >= 480 else self._settings.window_height
        else:
            win_w = max(640, self.width())
            win_h = max(480, self.height())
        return BrowserSettings(
            autoplay=self.autoplay_btn.isChecked(),
            loop=self.loop_btn.isChecked(),
            volume_db=float(self.volume_knob.value()),
            preserve_pitch=self.preserve_pitch_btn.isChecked(),
            reset_on_switch=self.reset_switch_btn.isChecked(),
            bake_on_drag=self.bake_drag_btn.isChecked(),
            inspector_visible=self.inspector_btn.isChecked(),
            sort_column=saved_sort,
            sort_asc=saved_sort_asc,
            window_width=win_w,
            window_height=win_h,
            window_maximized=is_max,
            h_splitter_sizes=self.h_splitter.sizes(),
            v_splitter_sizes=self.v_splitter.sizes(),
            column_widths=kw_widths,
            column_order=kw_order,
            hidden_columns=kw_hidden,
            ai_column_widths=ai_widths,
            ai_column_order=ai_order,
            ai_hidden_columns=ai_hidden,
            ai_result_limit=self._current_ai_limit(),
            ai_profile=self._settings.ai_profile,
            exclude_same_package_similar=self.exclude_same_pkg_btn.isChecked(),
            spectral_peaks=self.spectral_peaks_btn.isChecked(),
            hide_offline=self.filter_online_cb.isChecked(),
            filter_bar_visible=self.filter_toggle_btn.isChecked(),
            global_scope=self.scope_btn.isChecked(),
            local_roots_expanded=self.folder_tree.is_local_roots_expanded(),
            collapsed_collections=self.folder_tree.collapsed_collection_ids(),
            sidebar_splitter_sizes=self._settings.sidebar_splitter_sizes,
            ui_scale=self._ui_scale,
            output_device_name=self._output_device_name,
            index_video_files=self._index_video_files,
            ai_warmup_on_startup=self._ai_warmup_on_startup,
            reaper_copy_tip_dismissed=self._reaper_copy_tip_dismissed,
            reaper_resource_dir=self._reaper_resource_dir,
            reaper_similar_no_focus=self._reaper_similar_no_focus,
        )

    def _wire_signals(self) -> None:
        self.title_bar.settingsRequested.connect(
            lambda: self._open_settings_dialog("appearance")
        )
        self.back_btn.clicked.connect(self.go_back)
        self.forward_btn.clicked.connect(self.go_forward)
        self.up_btn.clicked.connect(self.go_up)
        self.add_folder_btn.clicked.connect(self._choose_and_add_root)
        self.scope_btn.toggled.connect(self._on_scope_toggled)
        self.inspector_btn.toggled.connect(self.inspector.setVisible)
        self.scan_pause_btn.clicked.connect(self._toggle_scan_pause)
        self.scan_error_btn.clicked.connect(lambda: self.open_scan_errors_dialog())

        self.play_btn.clicked.connect(self._on_play_button)
        self.stop_btn.clicked.connect(self._on_stop_clicked)
        self.loop_btn.toggled.connect(self.audition.set_loop)
        self.volume_knob.valueChanged.connect(self._apply_volume_db)
        self.pitch_knob.valueChanged.connect(self._on_pitch_rate_changed)
        self.rate_knob.valueChanged.connect(self._on_pitch_rate_changed)
        self.preserve_pitch_btn.toggled.connect(self.audition.set_preserve_pitch)
        self.reset_tone_btn.clicked.connect(self._reset_tone)
        self.spectral_peaks_btn.toggled.connect(self._on_spectral_peaks_toggled)

        self.table_view.drag_path_resolver = self._resolve_table_drag_path
        self.table_view.drag_paths_resolver = self._resolve_table_drag_paths
        self.table_view.collections_provider = (
            lambda: [(c.id, c.name) for c in self.store.list_collections()]
        )
        self.table_view.active_collection_id_provider = self._active_collection_id

        self.search_input.textChanged.connect(self._on_search_text_changed)
        self.search_input.returnPressed.connect(self._on_search_return_pressed)
        self.mode_keyword_btn.clicked.connect(lambda _c=False: self._set_search_mode(False))
        self.mode_ai_btn.clicked.connect(lambda _c=False: self._set_search_mode(True))
        self.ai_search_btn.clicked.connect(self._dispatch_ai_search)
        self.external_similar_btn.clicked.connect(self._choose_and_find_similar_external)
        self.history_btn.clicked.connect(self._show_history_menu)
        self.filter_toggle_btn.toggled.connect(self._on_filter_bar_toggled)
        self.filter_ext_combo.currentIndexChanged.connect(self._on_filter_changed)
        self.filter_dur_combo.currentIndexChanged.connect(self._on_filter_changed)
        self.filter_fav_cb.toggled.connect(self._on_filter_changed)
        self.filter_online_cb.toggled.connect(self._on_hide_offline_toggled)
        self.filter_reset_btn.clicked.connect(self._reset_filters)

        self.ai_limit_combo.currentIndexChanged.connect(self._on_ai_limit_changed)
        self.ai_load_more_btn.clicked.connect(self._on_ai_load_more)
        self.ai_audition_seed_btn.clicked.connect(self._on_audition_similar_seed)
        self.exclude_same_pkg_btn.toggled.connect(self._on_exclude_same_pkg_toggled)
        self.ai_exit_similar_btn.clicked.connect(self._exit_similar_mode)
        self.write_back_btn.clicked.connect(lambda _c=False: self._open_write_back_dialog(None))
        self.ai_index_btn.clicked.connect(self._toggle_ai_indexing)

        self.dup_mode_name_btn.clicked.connect(
            lambda _c=False: self._set_duplicate_mode("name_duration")
        )
        self.dup_mode_exact_btn.clicked.connect(lambda _c=False: self._set_duplicate_mode("exact"))
        self.dup_scan_btn.clicked.connect(self._toggle_duplicate_scan)
        self.dup_hide_all_btn.clicked.connect(self._on_hide_all_non_primary)
        self.dup_unhide_all_btn.clicked.connect(self._on_unhide_all_duplicates)
        self.dup_exit_btn.clicked.connect(self._exit_duplicate_mode)

        self.folder_tree.viewSelected.connect(self._on_sidebar_view_selected)
        self.folder_tree.createCollectionRequested.connect(self._on_create_collection)
        self.folder_tree.renameCollectionRequested.connect(self._on_rename_collection)
        self.folder_tree.deleteCollectionRequested.connect(self._on_delete_collection)
        self.folder_tree.removeCollectionFolderRequested.connect(
            self._on_remove_collection_folder
        )
        self.folder_tree.filesDroppedOnCollection.connect(self._on_files_dropped_on_collection)
        self.folder_tree.urlsDroppedOnCollection.connect(self._on_urls_dropped_on_collection)
        self.folder_tree.rootsReordered.connect(self._on_roots_reordered)
        self.folder_tree.collectionsReordered.connect(self._on_collections_reordered)
        self.folder_tree.collectionFolderMoved.connect(self._on_collection_folder_moved)
        self.folder_tree.importReaperShortcutsRequested.connect(
            lambda: self._on_import_reaper_shortcuts()
        )

        self.folder_tree.locationSelected.connect(self._on_tree_location_selected)
        self.folder_tree.rescanRootRequested.connect(self.start_scan_root)
        self.folder_tree.viewScanErrorsRequested.connect(
            lambda rid: self.open_scan_errors_dialog(root_id=rid)
        )
        self.folder_tree.removeRootRequested.connect(self._remove_root)
        self.folder_tree.relocateRootRequested.connect(self._on_relocate_root)
        self.folder_tree.relocateFolderRequested.connect(self._on_relocate_folder)
        self.folder_tree.refreshOnlineRequested.connect(self._refresh_online_now)
        self.folder_tree.addFolderToCollectionRequested.connect(
            self._on_add_folder_to_collection
        )

        self.table_model.sortChanged.connect(self._on_sort_changed)
        self.table_view.auditionRowRequested.connect(self._on_audition_row)
        self.table_view.waveformSeekRequested.connect(self._on_waveform_cell_seek)
        self.table_view.spotRowRequested.connect(self._on_spot_row)
        self.table_view.spotFilesRequested.connect(self._on_spot_files)
        self.table_view.findSimilarRowRequested.connect(self._on_find_similar_row)
        self.table_view.findSimilarFileRequested.connect(self._on_find_similar_file)
        self.table_view.toggleFavoriteRequested.connect(self._on_toggle_favorite)
        self.table_view.batchFavoriteRequested.connect(self._on_batch_favorite)
        self.table_view.setPlayedMarkRequested.connect(self._on_set_played_marks)
        self.table_view.clearPlayedMarksRequested.connect(self._on_clear_played_marks)
        self.table_view.addFilesToCollectionRequested.connect(self._on_files_dropped_on_collection)
        self.table_view.removeFilesFromCollectionRequested.connect(
            self._on_remove_files_from_active_collection
        )
        self.table_view.hideDuplicatesRequested.connect(self._on_hide_duplicates)
        self.table_view.setDuplicatePrimaryRequested.connect(self._on_set_duplicate_primary)
        self.table_view.folderActivated.connect(self._on_table_folder_activated)
        self.table_view.navigateUpRequested.connect(self.go_up)
        self.table_view.folderRelocateRequested.connect(self._on_relocate_folder)
        self.table_view.folderAddToCollectionRequested.connect(self._on_add_folder_to_collection)
        self.table_view.collectionFolderRemoveRequested.connect(self._on_remove_collection_folder)
        self.table_view.navigateToFileFolderRequested.connect(self._on_navigate_to_file_folder)
        self.table_model.inlineMetadataEdited.connect(self._on_inline_metadata_edited)
        self.table_view.editMetadataRequested.connect(self._on_edit_metadata_requested)
        self.table_view.parseUcsFilenameRequested.connect(self._on_parse_ucs_requested)
        self.table_view.aiEnrichMetadataRequested.connect(self._on_ai_enrich_requested)
        self.table_view.batchRenameRequested.connect(self._on_batch_rename_requested)
        self.table_view.csvMetadataRequested.connect(self._on_csv_metadata_requested)
        self.table_view.writeBackMetadataRequested.connect(self._on_write_back_requested)
        self.table_view.statusMessageRequested.connect(
            lambda msg: self.statusBar().showMessage(msg, 6000)
        )
        self.thumbnail_manager.thumbnailsReady.connect(self._on_thumbnails_ready)

        self.inspector.favoriteToggled.connect(self._on_inspector_favorite_toggled)
        self.inspector.noteChanged.connect(self._on_inspector_note_changed)
        self.inspector.editMetadataRequested.connect(
            lambda fid: self._on_edit_metadata_requested([fid])
        )
        self.inspector.navigateToFolderRequested.connect(self._on_navigate_to_file_folder)
        self.inspector.statusMessageRequested.connect(
            lambda msg: self.statusBar().showMessage(msg, 6000)
        )
        self.inspector.togglePlayRequested.connect(self._on_play_button)

        self.waveform.seekRequested.connect(self._on_waveform_seek)
        self.waveform.selectionChanged.connect(self._on_selection_changed)
        self.waveform.selectionCommitted.connect(self._on_selection_committed)
        self.waveform.selectionDragRequested.connect(self._on_selection_drag)
        self.waveform.zoomRangeRequested.connect(self._on_zoom_range_requested)
        self.waveform.findSimilarRangeRequested.connect(self._on_find_similar_waveform)
        self.waveform.spectralPeaksToggled.connect(self.spectral_peaks_btn.setChecked)

        self.audition.positionChanged.connect(self._on_audition_position)
        self.audition.stateChanged.connect(self._on_audition_state)
        self.audition.failed.connect(self._on_audition_failed)

        # Debounced auto-save for layout, column widths/order, sidebar state, and toggles
        header = self.table_view.horizontalHeader()
        header.sectionResized.connect(self._on_header_section_resized)
        header.sectionMoved.connect(self._on_header_layout_mutated)
        self.table_view.columnVisibilityChanged.connect(self._on_header_layout_mutated)
        self.table_model.sortChanged.connect(lambda *_args: self._schedule_save_settings())
        self.h_splitter.splitterMoved.connect(lambda *_args: self._schedule_save_settings())
        self.v_splitter.splitterMoved.connect(lambda *_args: self._schedule_save_settings())
        self.folder_tree.layoutStateChanged.connect(self._schedule_save_settings)
        for toggle_btn in (
            self.autoplay_btn,
            self.loop_btn,
            self.preserve_pitch_btn,
            self.reset_switch_btn,
            self.bake_drag_btn,
            self.spectral_peaks_btn,
            self.inspector_btn,
            self.scope_btn,
            self.filter_online_cb,
            self.filter_toggle_btn,
            self.exclude_same_pkg_btn,
        ):
            toggle_btn.toggled.connect(lambda _checked=False: self._schedule_save_settings())
        self.volume_knob.valueChanged.connect(lambda _v=0.0: self._schedule_save_settings())

    # -- Keyboard & Focus (global event filter) ----------------------------
    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
            if isinstance(watched, QWidget) and (watched is self or self.isAncestorOf(watched)):
                if self._handle_key_press(event, watched):
                    return True
        return super().eventFilter(watched, event)

    def _handle_key_press(self, event: QKeyEvent, watched: QWidget | None = None) -> bool:
        if QApplication.activePopupWidget() is not None:
            return False
        key = event.key()
        mods = event.modifiers()
        focus = self.focusWidget() or watched
        in_text_input = isinstance(
            focus, (QLineEdit, QAbstractSpinBox, QPlainTextEdit)
        ) or isinstance(watched, (QLineEdit, QAbstractSpinBox, QPlainTextEdit))
        in_interactive_ctrl = (
            isinstance(focus, (QAbstractButton, QComboBox, FolderTree))
            or isinstance(watched, (QAbstractButton, QComboBox, FolderTree))
            or (focus is not None and self.folder_tree.isAncestorOf(focus))
            or (watched is not None and self.folder_tree.isAncestorOf(watched))
        )

        if key == Qt.Key.Key_F and mods == Qt.KeyboardModifier.ControlModifier:
            self.search_input.setFocus(Qt.FocusReason.ShortcutFocusReason)
            self.search_input.selectAll()
            return True

        if key == Qt.Key.Key_V and mods == Qt.KeyboardModifier.ControlModifier:
            if not event.isAutoRepeat() and self._try_paste_reference_media(
                in_text_input=in_text_input
            ):
                return True

        if key == Qt.Key.Key_Comma and mods == Qt.KeyboardModifier.ControlModifier:
            self._open_settings_dialog("appearance")
            return True

        if key == Qt.Key.Key_Left and mods == Qt.KeyboardModifier.AltModifier:
            self.go_back()
            return True

        if key == Qt.Key.Key_Right and mods == Qt.KeyboardModifier.AltModifier:
            self.go_forward()
            return True

        if key == Qt.Key.Key_Escape:
            target_input = watched if isinstance(watched, QLineEdit) else focus
            if (
                in_text_input
                and target_input is not None
                and target_input.objectName() == "inlineParamEditor"
            ):
                return False
            if self.table_view.state() == QAbstractItemView.State.EditingState or (
                in_text_input
                and target_input is not None
                and self.table_view.viewport().isAncestorOf(target_input)
            ):
                return False
            if self._selection is not None:
                self._clear_selection()
            else:
                self._stop_playback()
            return True

        if key == Qt.Key.Key_Space and not in_text_input and not in_interactive_ctrl:
            if not event.isAutoRepeat():
                row = self.table_view.currentIndex().row()
                if self.focusWidget() is self.table_view and row >= 0:
                    row_rec = self.table_model.record_at(row)
                    is_playing = (
                        self.audition.state == "playing"
                        or getattr(self.audition, "is_loading", False)
                        or self._silent_video_state == "playing"
                    )
                    if (
                        row_rec is not None
                        and not is_playing
                        and (
                            self._current_file is None
                            or self._current_file.id != row_rec.id
                        )
                    ):
                        ai_hit = self.table_model.ai_hit_for(row_rec.id)
                        if self._prepare_file_selection(row_rec, ai_hit=ai_hit):
                            self._play_file(row_rec, 0.0)
                        return True
                self._on_play_button()
            return True

        if (
            key in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and not in_text_input
            and not in_interactive_ctrl
        ):
            if focus is not None and hasattr(focus, "start_inline_edit"):
                return False
            if not event.isAutoRepeat():
                row = self.table_view.currentIndex().row()
                if self.focusWidget() is self.table_view and row >= 0:
                    folder_entry = self.table_model.folder_at(row)
                    if folder_entry is not None:
                        self._on_table_folder_activated(folder_entry[0])
                        return True
                    selected_recs = self.table_view.selected_records()
                    if len(selected_recs) > 1:
                        self._spot_records(selected_recs)
                        return True
                    row_rec = self.table_model.record_at(row)
                    if row_rec is not None:
                        self._spot_record(row_rec)
                        return True
                rec = self._current_file
                if rec is None and row >= 0:
                    rec = self.table_model.record_at(row)
                if rec is not None:
                    self._spot_record(rec)
            return True

        return False

    # -- Navigation --------------------------------------------------------
    def _set_search_input_silently(self, text: str) -> None:
        self._search_timer.stop()
        self._history_record_timer.stop()
        self._pending_keyword_history_query = None
        blocked = self.search_input.blockSignals(True)
        try:
            if text:
                self.search_input.setText(text)
            else:
                self.search_input.clear()
        finally:
            self.search_input.blockSignals(blocked)

    def _format_similar_seed_label(
        self,
        file_id: int | None,
        seed_range: tuple[float, float] | None,
        *,
        external_path: Path | None = None,
        custom_label: str = "",
    ) -> str:
        if custom_label.strip():
            return custom_label.strip()
        if file_id is not None:
            rec = (
                self._current_file
                if (self._current_file is not None and self._current_file.id == file_id)
                else self.store.get_file(file_id)
            )
            base_name = rec.filename if rec is not None else f"#{file_id}"
        elif external_path is not None:
            base_name = external_path.name
        else:
            base_name = "当前参考音频"
        if seed_range is None:
            return base_name
        s0 = _fmt_short_clock(seed_range[0])
        s1 = _fmt_short_clock(seed_range[1])
        return f"{base_name} [{s0}-{s1}]"

    def _update_search_placeholder(self) -> None:
        if self._similar_request is not None:
            raw_lbl = self._similar_seed_label or "当前参考音频"
            lbl = (raw_lbl[:33] + "...") if len(raw_lbl) > 36 else raw_lbl
            if self._ai_mode:
                self.search_input.setPlaceholderText(
                    f"在「{lbl}」的同类结果中按 AI 语义精筛（如：清脆高频 -低沉），按 Enter 检索"
                )
            else:
                self.search_input.setPlaceholderText(
                    f'在「{lbl}」的同类结果中搜索（即时过滤：空格AND / OR / NOT,-排除 / "短语" / *）'
                )
        elif self._ai_mode:
            self.search_input.setPlaceholderText(
                "输入中文自然语言描述搜索（如：清脆金币奖励 / 怪物低吼 / 火焰呼啸 -爆炸），按 Enter 检索"
            )
        else:
            self.search_input.setPlaceholderText(
                '搜索音效（即时过滤：空格AND / OR / NOT,-排除 / "精确短语" / *通配符）'
            )

    def _sync_similar_base_meta(self, file_ids: Any) -> None:
        if self._similar_base_resp is None:
            return
        id_set = {int(x) for x in file_ids}
        if not id_set:
            return
        base_recs: tuple[FileRecord, ...] = self._similar_base_resp.records
        if not any(r.id in id_set for r in base_recs):
            return
        fresh = self.store.get_files_by_ids(list(id_set))
        if not fresh:
            return
        updated = tuple(fresh.get(r.id, r) for r in base_recs)
        self._similar_base_resp = replace(self._similar_base_resp, records=updated)

    def _leave_similar_for_navigation(self) -> bool:
        if self._similar_request is None:
            return False
        self._similar_request = None
        self._similar_base_resp = None
        self._similar_seed_label = ""
        self._similar_subquery_submitted = ""
        self._pre_similar_snapshot = None
        self._pending_preserve_similar_marks = False
        self._ai_search_gen += 1
        self._pending_ai_scroll_top = False
        self._ai_worker.invalidate(self._ai_search_gen)
        self._set_search_input_silently("")
        self.ai_audition_seed_btn.setVisible(False)
        self.exclude_same_pkg_btn.setVisible(False)
        self.ai_exit_similar_btn.setVisible(False)
        self._update_search_placeholder()
        if self._ai_mode:
            self._update_ai_banner_idle()
        else:
            self._apply_col_layout("keyword")
            self.ai_banner.setVisible(False)
            self.ai_load_more_btn.setVisible(False)
        return True

    def _clear_search_for_directory_browse(self) -> bool:
        if not self.scope_btn.isChecked():
            return False
        has_kw = (not self._ai_mode) and bool(self.search_input.text().strip())
        has_sim = self._similar_request is not None
        if not has_kw and not has_sim:
            return False
        self._search_timer.stop()
        self._history_record_timer.stop()
        if has_sim:
            self._leave_similar_for_navigation()
        elif has_kw:
            self._keyword_sort_override = False
            self._set_search_input_silently("")
        return True

    def _collection_name_by_id(self, collection_id: int) -> str:
        for coll in self.store.list_collections():
            if int(coll.id) == int(collection_id):
                return coll.name
        return "我的合集"

    def _physical_display_path(self, root_id: int | None, folder_rel_path: str) -> str:
        if root_id is None:
            return "全部素材"
        root = self.store.get_root(int(root_id))
        rel = str(folder_rel_path or "").strip("/")
        if root is None:
            return rel or "根目录"
        return str(Path(root.path) / Path(rel)) if rel else str(root.path)

    def _collection_covers_location(
        self, collection_id: int | None, root_id: int | None, folder_rel_path: str
    ) -> bool:
        if collection_id is None or root_id is None:
            return False
        target_cf = str(folder_rel_path or "").strip("/").casefold()
        for cf in self.store.list_collection_folders(int(collection_id)):
            if cf.root_id != root_id:
                continue
            cf_rel = str(cf.folder_rel_path or "").strip("/").casefold()
            if not cf_rel or target_cf == cf_rel or target_cf.startswith(cf_rel + "/"):
                return True
        return False

    def _push_nav_history(
        self,
        loc: TreeLocation,
        *,
        sidebar: SidebarViewTarget | None,
    ) -> None:
        entry = _NavHistoryEntry(loc, sidebar=sidebar)
        if 0 <= self._history_idx < len(self._history) and self._history[self._history_idx] == entry:
            return
        del self._history[self._history_idx + 1 :]
        self._history.append(entry)
        self._history_idx = len(self._history) - 1

    def _restore_nav_history_entry(self, entry: _NavHistoryEntry) -> None:
        self._leave_similar_for_navigation()
        prev_sig = (self._location, self._active_sidebar)
        next_sig = (entry.location, entry.sidebar)
        self._active_sidebar = entry.sidebar
        self._location = entry.location
        if entry.sidebar is not None:
            self.folder_tree.select_target(entry.sidebar)
        else:
            self.folder_tree.select_location(entry.location.root_id, entry.location.folder_id)
        if next_sig != prev_sig:
            self.table_model.clear_played_marks()
        self.path_edit.setText(entry.location.display_path)
        if entry.sidebar is not None and entry.sidebar.kind == KIND_RECENT:
            if self._saved_sort_before_recent is None:
                self._saved_sort_before_recent = (self._sort_column, self._sort_asc)
            self._sort_column = "played_at"
            self._sort_asc = False
        else:
            self._leave_recent_sort_if_needed()
        if entry.sidebar is not None and entry.sidebar.kind == KIND_DUPLICATES:
            self._update_nav_buttons()
            self._enter_duplicate_mode()
            return
        if self._dup_mode:
            self._dup_mode = False
            self.dup_banner.setVisible(False)
            self._apply_col_layout(
                "ai" if (self._ai_mode or self._similar_request is not None) else "keyword",
                snapshot_previous=False,
            )
        self._update_nav_buttons()
        self._refresh_active_view(from_navigation=True)

    def _set_location(
        self,
        loc: TreeLocation,
        *,
        record_history: bool,
        reveal_file_id: int | None = None,
    ) -> None:
        if loc == self._location:
            if reveal_file_id is not None:
                self.table_model.clear_played_marks()
                self.path_edit.setText(loc.display_path)
                self._update_nav_buttons()
                self._refresh_active_view(from_navigation=True, reveal_file_id=reveal_file_id)
            return
        self.table_model.clear_played_marks()
        self._location = loc
        self.path_edit.setText(loc.display_path)
        if record_history:
            self._push_nav_history(
                loc,
                sidebar=self._active_sidebar,
            )
        self._update_nav_buttons()
        self._refresh_active_view(from_navigation=True, reveal_file_id=reveal_file_id)

    def _refresh_active_view(
        self,
        *,
        from_navigation: bool = False,
        reveal_file_id: int | None = None,
        scroll_to_top: bool | None = None,
    ) -> None:
        reset_scroll = bool(from_navigation) if scroll_to_top is None else bool(scroll_to_top)
        if self._similar_request is not None:
            self._dispatch_active_similar_request(
                scroll_to_top=reset_scroll,
                preserve_subquery=True,
            )
        elif self._ai_mode:
            has_query = bool(self.search_input.text().strip())
            if not from_navigation and self.table_model.is_ai_mode and has_query:
                self._dispatch_ai_search(scroll_to_top=reset_scroll)
                return
            if has_query:
                msg = (
                    "已切换视图（保留搜索词）；按 Enter 或点击「检索」在当前范围执行 AI 语义搜索"
                    if from_navigation
                    else "已更新筛选条件；按 Enter 或点击「检索」在当前范围执行 AI 语义搜索"
                )
                self.ai_banner_label.setText(msg)
            else:
                self._update_ai_banner_idle()
            self._dispatch_query(reveal_file_id=reveal_file_id, scroll_to_top=reset_scroll)
        else:
            self._dispatch_query(reveal_file_id=reveal_file_id, scroll_to_top=reset_scroll)

    def _update_nav_buttons(self) -> None:
        self.back_btn.setEnabled(self._history_idx > 0)
        self.forward_btn.setEnabled(self._history_idx < len(self._history) - 1)
        at_top_sidebar = self._active_sidebar is not None and self._active_sidebar.kind in (
            KIND_COLLECTION,
            KIND_FAVORITES,
            KIND_RECENT,
            KIND_DUPLICATES,
        )
        self.up_btn.setEnabled(self._location.root_id is not None and not at_top_sidebar)

    @Slot()
    def go_back(self) -> None:
        if self._history_idx <= 0:
            return
        self._history_idx -= 1
        self._restore_nav_history_entry(self._history[self._history_idx])

    @Slot()
    def go_forward(self) -> None:
        if self._history_idx >= len(self._history) - 1:
            return
        self._history_idx += 1
        self._restore_nav_history_entry(self._history[self._history_idx])

    @Slot()
    def go_up(self) -> None:
        if self._active_sidebar is not None and self._active_sidebar.kind in (
            KIND_COLLECTION,
            KIND_FAVORITES,
            KIND_RECENT,
            KIND_DUPLICATES,
        ):
            return
        loc = self._location
        if loc.root_id is None:
            return
        if loc.folder_id is None:
            clean_rel = str(loc.folder_rel_path or "").strip("/")
            if clean_rel:
                parent_rel = Path(clean_rel).parent.as_posix()
                if parent_rel in ("", "."):
                    target = TreeLocation(
                        loc.root_id, None, "", self._physical_display_path(loc.root_id, "")
                    )
                else:
                    folder_map = self.store.list_all_folder_paths(loc.root_id)
                    hit = folder_map.get(parent_rel.casefold())
                    if hit is not None:
                        parent_fid, parent_exact_rel = hit
                        target = TreeLocation(
                            loc.root_id,
                            parent_fid,
                            parent_exact_rel,
                            self._physical_display_path(loc.root_id, parent_exact_rel),
                        )
                    else:
                        target = TreeLocation(
                            loc.root_id, None, "", self._physical_display_path(loc.root_id, "")
                        )
            else:
                target = TreeLocation(None, None, "", "全部素材")
        else:
            folder = self.store.get_folder(loc.folder_id)
            if folder is None or folder.parent_id is None:
                target = TreeLocation(
                    loc.root_id, None, "", self._physical_display_path(loc.root_id, "")
                )
            else:
                parent = self.store.get_folder(folder.parent_id)
                if parent is None:
                    target = TreeLocation(
                        loc.root_id, None, "", self._physical_display_path(loc.root_id, "")
                    )
                else:
                    target = TreeLocation(
                        loc.root_id,
                        parent.id,
                        parent.rel_path,
                        self._physical_display_path(loc.root_id, parent.rel_path),
                    )

        new_sidebar: SidebarViewTarget | None = None
        if (
            self._active_sidebar is not None
            and self._active_sidebar.kind == KIND_COLLECTION_FOLDER
            and self._collection_covers_location(
                self._active_sidebar.collection_id, target.root_id, target.folder_rel_path
            )
        ):
            new_sidebar = SidebarViewTarget(
                kind=KIND_COLLECTION_FOLDER,
                collection_id=self._active_sidebar.collection_id,
                root_id=target.root_id,
                folder_id=target.folder_id,
                folder_rel_path=target.folder_rel_path,
                display_path=target.display_path,
            )

        was_sim = self._leave_similar_for_navigation()
        prev_sidebar = self._active_sidebar
        self._active_sidebar = new_sidebar
        if new_sidebar is not None:
            self.folder_tree.select_target(new_sidebar)
        else:
            self.folder_tree.select_location(target.root_id, target.folder_id)

        if target == self._location and (prev_sidebar != new_sidebar or was_sim):
            self.table_model.clear_played_marks()
            self.path_edit.setText(target.display_path)
            self._push_nav_history(target, sidebar=new_sidebar)
            self._update_nav_buttons()
            self._refresh_active_view(from_navigation=True)
            return
        self._set_location(target, record_history=True)

    @Slot(object)
    def _on_tree_location_selected(self, loc: TreeLocation) -> None:
        self._leave_recent_sort_if_needed()
        was_sim = self._leave_similar_for_navigation()
        was_cleared = (
            self._clear_search_for_directory_browse()
            if (not was_sim and loc.root_id is not None)
            else False
        )
        was_sidebar = self._active_sidebar is not None
        self._active_sidebar = None
        was_dup = self._dup_mode
        if self._dup_mode:
            self._dup_mode = False
            self.dup_banner.setVisible(False)
            self._apply_col_layout(
                "ai" if (self._ai_mode or self._similar_request is not None) else "keyword",
                snapshot_previous=False,
            )
        if loc == self._location:
            if was_sidebar or was_dup or was_cleared or was_sim:
                self.table_model.clear_played_marks()
                self._push_nav_history(loc, sidebar=None)
            self.path_edit.setText(loc.display_path)
            self._update_nav_buttons()
            self._refresh_active_view(from_navigation=True)
            return
        self._set_location(loc, record_history=True)

    @Slot(bool)
    def _on_scope_toggled(self, global_mode: bool) -> None:
        self.scope_btn.setText("范围：全局搜索" if global_mode else "范围：当前目录")
        self._refresh_active_view(scroll_to_top=True)

    # -- Search & Table ----------------------------------------------------
    @Slot(str)
    def _on_search_text_changed(self, text: str) -> None:
        if self._dup_mode:
            return
        if self._similar_request is not None:
            if self._ai_mode:
                if not text.strip():
                    self._similar_subquery_submitted = ""
                    if self._similar_base_resp is not None:
                        self._ai_search_gen += 1
                        self._pending_ai_scroll_top = False
                        self._ai_worker.invalidate(self._ai_search_gen)
                        self._render_similar_base_results(
                            scroll_to_top=True, preserve_played_marks=True
                        )
                return
            self._apply_similar_keyword_filter(
                scroll_to_top=True, preserve_played_marks=True
            )
            return
        if self._ai_mode:
            if not text.strip():
                self._update_ai_banner_idle()
                self._dispatch_query()
            return
        self._keyword_sort_override = False
        self._search_timer.start()
        if text.strip():
            self._history_record_timer.start()
        else:
            self._history_record_timer.stop()
            self._pending_keyword_history_query = None

    @Slot()
    def _on_search_return_pressed(self) -> None:
        if self._dup_mode:
            return
        if self._similar_request is not None:
            if self._ai_mode:
                self._dispatch_ai_search()
            else:
                self._apply_similar_keyword_filter(
                    scroll_to_top=True, preserve_played_marks=True
                )
            return
        if self._ai_mode:
            self._dispatch_ai_search()
        else:
            self._history_record_timer.stop()
            if self._search_timer.isActive():
                self._search_timer.stop()
                self._dispatch_query(record_history=True, scroll_to_top=True)
            else:
                self._record_keyword_history()
                self.table_view.scrollToTop()

    def _set_search_mode(self, ai_enabled: bool, *, dispatch: bool = True) -> None:
        self.mode_keyword_btn.setChecked(not ai_enabled)
        self.mode_ai_btn.setChecked(ai_enabled)
        self._ai_mode = ai_enabled
        self.search_input.setProperty("aiMode", bool(ai_enabled))
        st = self.search_input.style()
        if st is not None:
            st.unpolish(self.search_input)
            st.polish(self.search_input)
        self.search_input.update()
        self.ai_search_btn.setVisible(ai_enabled)
        self._update_search_placeholder()

        # When inside Find-Similar context, switching mode toggles how the similar pool is sub-filtered
        # without exiting Find-Similar (until the user clicks "返回列表" or navigates away).
        if self._similar_request is not None:
            self._similar_subquery_submitted = ""
            self._apply_col_layout("ai")
            self.ai_banner.setVisible(True)
            self.ai_audition_seed_btn.setVisible(True)
            self.exclude_same_pkg_btn.setVisible(True)
            self.ai_exit_similar_btn.setVisible(True)
            if self._similar_base_resp is not None:
                self._ai_search_gen += 1
                self._pending_ai_scroll_top = False
                self._ai_worker.invalidate(self._ai_search_gen)
                if ai_enabled:
                    self._render_similar_base_results(
                        scroll_to_top=False, preserve_played_marks=True
                    )
                    if self.search_input.text().strip():
                        base_n = len(self._similar_base_resp.records)
                        self.ai_banner_label.setText(
                            f"已切到同类 AI 语义精筛（候选 {base_n:,} 条）；按 Enter 或点击「检索」精筛"
                        )
                elif dispatch:
                    self._apply_similar_keyword_filter(
                        scroll_to_top=True, preserve_played_marks=True
                    )
            return

        self._ai_search_gen += 1
        self._pending_ai_scroll_top = False
        self._ai_worker.invalidate(self._ai_search_gen)
        was_dup = self._leave_duplicate_mode_silently(
            target_layout=None, restore_location_ui=True
        )
        self.exclude_same_pkg_btn.setVisible(False)
        self.ai_exit_similar_btn.setVisible(False)
        if ai_enabled:
            self._apply_col_layout("ai", snapshot_previous=not was_dup)
            self.ai_banner.setVisible(True)
            if self.search_input.text().strip():
                self.ai_banner_label.setText(
                    "已切到 AI 语义模式（保留搜索词）；按 Enter 或点击「检索」开始搜索"
                )
                self.ai_load_more_btn.setVisible(False)
                if dispatch:
                    self._dispatch_query()
            else:
                self._update_ai_banner_idle()
                if dispatch and was_dup:
                    self._dispatch_query()
        else:
            self._apply_col_layout("keyword", snapshot_previous=not was_dup)
            self.ai_banner.setVisible(False)
            self.ai_load_more_btn.setVisible(False)
            self._keyword_sort_override = False
            kw_text = self.search_input.text()
            kw_is_abs = extract_absolute_path_query(kw_text) is not None
            if self._should_use_keyword_relevance(kw_text, is_abs_path=kw_is_abs):
                self._sync_sort_indicator(KEYWORD_RELEVANCE_SORT, True)
            else:
                self._sync_sort_indicator(self._sort_column, self._sort_asc)
            if dispatch:
                self._dispatch_query()

    @Slot(str, bool)
    def _on_sort_changed(self, sort_column: str, ascending: bool) -> None:
        if self.table_model.is_ai_mode or self.table_model.is_duplicate_mode:
            self.table_model.sort_ai_records(sort_column, ascending)
            self.table_view.scrollToTop()
            return
        if sort_column in AI_COL_KEYS:
            self._sync_sort_indicator(
                self.table_model.sort_column, self.table_model.sort_asc
            )
            return
        if (not self._ai_mode) and bool(self.search_input.text().strip()):
            self._keyword_sort_override = True
        self._saved_sort_before_recent = None
        self._sort_column = sort_column
        self._sort_asc = ascending
        self._dispatch_query(scroll_to_top=True)

    def _current_filters(self, *, ignore_sidebar_scope: bool = False) -> QueryFilter:
        ext = str(self.filter_ext_combo.currentData() or "") or None
        dur_key = str(self.filter_dur_combo.currentData() or "")
        min_dur: float | None = None
        max_dur: float | None = None
        if dur_key == "lt1":
            max_dur = 1.0
        elif dur_key == "1_5":
            min_dur, max_dur = 1.0, 5.0
        elif dur_key == "5_15":
            min_dur, max_dur = 5.0, 15.0
        elif dur_key == "gt15":
            min_dur = 15.0
        fav_only = self.filter_fav_cb.isChecked()
        online_only = self.filter_online_cb.isChecked()
        recent_only = False
        coll_id: int | None = None
        if not ignore_sidebar_scope and self._active_sidebar is not None:
            if self._active_sidebar.kind == KIND_FAVORITES:
                fav_only = True
            elif self._active_sidebar.kind == KIND_RECENT:
                recent_only = True
            elif self._active_sidebar.kind == KIND_COLLECTION:
                coll_id = self._active_sidebar.collection_id
        return QueryFilter(
            ext=ext,
            min_duration=min_dur,
            max_duration=max_dur,
            favorites_only=fav_only,
            online_only=online_only,
            recent_only=recent_only,
            collection_id=coll_id,
            include_hidden=False,
        )

    def _should_use_keyword_relevance(self, query_text: str, *, is_abs_path: bool) -> bool:
        if self._ai_mode or self._dup_mode or self._similar_request is not None:
            return False
        if self._keyword_sort_override:
            return False
        if is_abs_path:
            return False
        return has_positive_keyword_terms(query_text)

    def _sync_sort_indicator(self, sort_column: str, ascending: bool) -> None:
        header = self.table_view.horizontalHeader()
        if sort_column in (KEYWORD_RELEVANCE_SORT, "played_at"):
            blocked = header.blockSignals(True)
            try:
                header.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
            finally:
                header.blockSignals(blocked)
            return
        col_keys = [c[0] for c in COLUMNS]
        if sort_column not in col_keys or sort_column in NON_SORTABLE_COL_KEYS:
            return
        sort_idx = col_keys.index(sort_column)
        blocked = header.blockSignals(True)
        try:
            header.setSortIndicator(
                sort_idx,
                Qt.SortOrder.AscendingOrder if ascending else Qt.SortOrder.DescendingOrder,
            )
        finally:
            header.blockSignals(blocked)

    def _is_directory_browse_mode(self, scope: dict[str, Any], filters: QueryFilter) -> bool:
        if self._similar_request is not None or self._dup_mode:
            return False
        if (not self._ai_mode) and self.search_input.text().strip():
            return False
        if scope["root_id"] is None:
            return False
        if self._active_sidebar is not None and self._active_sidebar.kind != KIND_COLLECTION_FOLDER:
            return False
        return not (
            filters.ext
            or filters.min_duration is not None
            or filters.max_duration is not None
            or filters.favorites_only
            or filters.recent_only
            or filters.collection_id is not None
        )

    def _is_collection_browse_mode(self, filters: QueryFilter, *, is_global: bool) -> bool:
        if is_global or self._similar_request is not None or self._dup_mode:
            return False
        if self._active_sidebar is None or self._active_sidebar.kind != KIND_COLLECTION:
            return False
        if self._active_sidebar.collection_id is None:
            return False
        if (not self._ai_mode) and self.search_input.text().strip():
            return False
        return not (
            filters.ext
            or filters.min_duration is not None
            or filters.max_duration is not None
            or filters.favorites_only
            or filters.recent_only
        )

    def _dispatch_query(
        self,
        *,
        reveal_file_id: int | None = None,
        record_history: bool = False,
        scroll_to_top: bool = True,
    ) -> None:
        if self._closing:
            return
        if self._dup_mode:
            self._load_duplicate_table(scroll_to_top=scroll_to_top)
            return
        self._ai_search_gen += 1
        self._pending_ai_scroll_top = False
        self._ai_worker.invalidate(self._ai_search_gen)
        self._query_gen += 1
        if record_history:
            self._pending_keyword_history_query = None
        self._pending_query_scroll_top = self._pending_query_scroll_top or bool(scroll_to_top)
        query_text = "" if self._ai_mode else self.search_input.text()
        is_abs_path = (not self._ai_mode) and (extract_absolute_path_query(query_text) is not None)
        is_global = self._is_global_search_active(for_search=False) or is_abs_path
        scope = self._current_scope_args(global_override=is_global)
        filters = self._current_filters(ignore_sidebar_scope=is_global)
        if self._is_collection_browse_mode(filters, is_global=is_global):
            filters = replace(filters, collection_direct_only=True)
            include_sub = False
        else:
            include_sub = not self._is_directory_browse_mode(scope, filters)
        use_kw_rel = self._should_use_keyword_relevance(
            query_text, is_abs_path=is_abs_path
        )
        eff_sort_col = KEYWORD_RELEVANCE_SORT if use_kw_rel else self._sort_column
        eff_sort_asc = True if use_kw_rel else self._sort_asc
        params = (
            query_text,
            scope["root_id"],
            scope["folder_id"],
            scope["folder_rel_path"],
            include_sub,
            eff_sort_col,
            eff_sort_asc,
            filters,
        )
        self._query_worker.submit(
            self._query_gen,
            params,
            reveal_file_id=reveal_file_id,
            record_history=record_history,
        )

    @Slot(int, int, list, list, tuple, object)
    def _on_query_finished(
        self,
        generation: int,
        total_count: int,
        first_page: list[FileRecord],
        folders: list[tuple[Any, str, bool]],
        params: tuple,
        reveal_payload: object = None,
    ) -> None:
        if self._closing or generation != self._query_gen or self._dup_mode:
            return
        should_scroll_top = self._pending_query_scroll_top
        self._pending_query_scroll_top = False
        query, root_id, folder_id, rel_path, include_sub, sort_col, sort_asc, filters = params
        q_clean = str(query or "").strip()
        self._last_finished_query_gen = generation
        self._last_finished_query_text = q_clean
        self._last_finished_query_total = int(total_count)
        if self._pending_keyword_history_query is not None:
            pending_q = self._pending_keyword_history_query
            self._pending_keyword_history_query = None
            if (
                pending_q == q_clean
                and q_clean
                and not self._ai_mode
                and not self._dup_mode
                and self._similar_request is None
            ):
                self._db_worker.enqueue_search_history(
                    q_clean, "keyword", int(total_count)
                )
        extra_pages = (
            reveal_payload[2]
            if isinstance(reveal_payload, tuple) and len(reveal_payload) == 3
            else None
        )
        self.table_model.apply_snapshot(
            total_count=total_count,
            first_page=first_page,
            query=query,
            root_id=root_id,
            folder_id=folder_id,
            folder_rel_path=rel_path,
            include_subfolders=include_sub,
            sort_column=sort_col,
            sort_asc=sort_asc,
            filters=filters,
            folders=folders,
            extra_pages=extra_pages,
        )
        self._sync_sort_indicator(sort_col, sort_asc)
        revealed = False
        if isinstance(reveal_payload, tuple) and len(reveal_payload) == 3:
            _target_id, file_pos, _extra = reveal_payload
            row = len(folders) + int(file_pos)
            if 0 <= row < self.table_model.rowCount():
                idx = self.table_model.index(row, 0)
                self.table_view.setCurrentIndex(idx)
                self.table_view.selectRow(row)
                self.table_view.scrollTo(idx, QAbstractItemView.ScrollHint.PositionAtCenter)
                revealed = True
        if should_scroll_top and not revealed:
            self.table_view.scrollToTop()
        if total_count == 0 and self._current_file is not None:
            self._clear_current_file(stop_playback=True)
        if not self._startup_first_query_logged:
            self._startup_first_query_logged = True
            self._startup_profiler.mark("first_query_ready")
            self._maybe_flush_startup_profile()
        total_lib = self.store.total_file_count()
        if folders:
            parts = [f"{len(folders):,} 个文件夹"]
            if total_count > 0:
                parts.append(f"{total_count:,} 条")
            view_str = " · ".join(parts)
        else:
            view_str = f"{total_count:,} 条"
        self.count_label.setText(view_str)
        self.status_total.setText(f"总库: {total_lib:,} 条")
        if sort_col == KEYWORD_RELEVANCE_SORT:
            self.status_view.setText(f"当前: {view_str} · 按相关度")
        else:
            self.status_view.setText(f"当前: {view_str}")

    @Slot(int, str)
    def _on_query_failed(self, generation: int, message: str) -> None:
        if self._closing or generation != self._query_gen or self._dup_mode:
            return
        self._pending_query_scroll_top = False
        self.status_view.setText(f"查询异常: {message}")

    # -- Transport, Selection, Peaks & Audition ----------------------------
    @Slot(float)
    def _apply_volume_db(self, value: float) -> None:
        self.audition.set_volume_db(float(value))

    def _reanchor_silent_video_rate(self, new_rate: float) -> None:
        clamped = max(0.25, float(new_rate))
        if self._silent_video_state == "playing":
            now = time.monotonic()
            old_rate = max(0.25, float(self._silent_video_rate))
            elapsed = max(0.0, now - self._silent_video_anchor_mono) * old_rate
            self._silent_video_pos = self._silent_video_anchor_pos + elapsed
            self._silent_video_anchor_pos = self._silent_video_pos
            self._silent_video_anchor_mono = now
        self._silent_video_rate = clamped

    @Slot(float)
    def _on_pitch_rate_changed(self, _value: float = 0.0) -> None:
        rate = self.rate_knob.value()
        self._reanchor_silent_video_rate(rate)
        self.audition.set_pitch_rate(self.pitch_knob.value(), rate)

    @Slot()
    def _reset_tone(self) -> None:
        self.pitch_knob.reset()
        self.rate_knob.reset()
        self._reanchor_silent_video_rate(1.0)
        self.audition.set_pitch_rate(0.0, 1.0)

    def _should_bake_drag(self) -> bool:
        return self.bake_drag_btn.isChecked() and (
            abs(self.pitch_knob.value()) > 1e-4 or abs(self.rate_knob.value() - 1.0) > 1e-4
        )

    def _resolve_table_drag_paths(
        self, records: list[FileRecord]
    ) -> list[tuple[Path, int]]:
        if not records:
            return []
        if not self._should_bake_drag():
            return [(rec.full_path, rec.id) for rec in records]
        pitch = self.pitch_knob.value()
        rate = self.rate_knob.value()
        preserve = self.preserve_pitch_btn.isChecked()
        out: list[tuple[Path, int]] = []
        rendered_count = 0
        last_err: Exception | None = None
        for rec in records:
            try:
                rendered = render_range(
                    rec.full_path,
                    start_seconds=0.0,
                    end_seconds=None,
                    out_dir=self._render_dir,
                    pitch_semitones=pitch,
                    rate=rate,
                    preserve_pitch=preserve,
                )
                out.append((rendered, rec.id))
                rendered_count += 1
            except Exception as exc:
                last_err = exc
                out.append((rec.full_path, rec.id))
        if rendered_count > 0:
            prune_render_dir(self._render_dir, max_files=max(50, rendered_count))
            self._maybe_show_reaper_copy_reminder()
        if last_err is not None:
            self._set_audio_temp_error(f"拖出烘焙失败: {last_err}")
        return out

    def _resolve_table_drag_path(self, rec: FileRecord) -> Path:
        resolved = self._resolve_table_drag_paths([rec])
        return resolved[0][0] if resolved else rec.full_path

    @staticmethod
    def _is_silent_video(rec: FileRecord | None) -> bool:
        return rec is not None and is_video_path(rec.full_path) and rec.sample_rate <= 0

    def _current_playback_pos(self) -> float:
        if self._is_silent_video(self._current_file):
            return float(self._silent_video_pos)
        return float(self.audition.position_seconds)

    def _clear_current_file(self, *, stop_playback: bool = True) -> None:
        if stop_playback:
            self._stop_playback()
        self._current_file = None
        self._selection = None
        self._pending_seek_sec = 0.0
        self._pending_zoom = None
        self._zoom_timer.stop()
        self._peak_gen += 1
        self.audition.set_selection(None)
        self.waveform.clear("")
        self.inspector.show_file(None)
        self._update_transport_time(0.0)

    @Slot()
    def _on_stop_clicked(self) -> None:
        self._stop_playback()

    def _stop_playback(self) -> None:
        self.audition.stop()
        self._stop_silent_video(
            reset_pos=True,
            clear_state=not self._is_silent_video(self._current_file),
        )

    def _start_silent_video(
        self,
        rec: FileRecord,
        start_seconds: float = 0.0,
        *,
        end_seconds: float | None = None,
    ) -> None:
        self.audition.stop()
        self._silent_video_timer.stop()
        dur = max(0.0, float(rec.duration_sec))
        if dur <= 0.0:
            self._stop_silent_video(reset_pos=True, clear_state=True)
            return
        start = max(0.0, min(float(start_seconds), max(0.0, dur - 0.02)))
        end = None if end_seconds is None else max(start + 0.02, min(float(end_seconds), dur))
        self._silent_video_start = start
        self._silent_video_end = end
        self._silent_video_pos = start
        self._silent_video_rate = max(0.25, float(self.rate_knob.value()))
        self._silent_video_anchor_pos = start
        self._silent_video_anchor_mono = time.monotonic()
        self._silent_video_state = "playing"
        self.table_model.set_playing_file(rec.id)
        ratio = max(0.0, min(1.0, start / dur))
        self.table_view.set_playing_progress(rec.id, ratio)
        self.waveform.set_playback_head(start)
        self._update_transport_time(start)
        self._update_play_btn_visual(True)
        self.inspector.set_video_playing(True)
        self.inspector.sync_video_time(start)
        self._silent_video_timer.start()

    def _pause_silent_video(self) -> None:
        if self._silent_video_state != "playing":
            return
        self._silent_video_timer.stop()
        rate = max(0.25, float(self._silent_video_rate))
        elapsed = max(0.0, time.monotonic() - self._silent_video_anchor_mono) * rate
        pos = self._silent_video_anchor_pos + elapsed
        rec = self._current_file
        if rec is not None and rec.duration_sec > 0.0:
            bound = (
                self._silent_video_end
                if self._silent_video_end is not None
                else float(rec.duration_sec)
            )
            pos = min(pos, max(0.0, bound))
        self._silent_video_pos = pos
        self._silent_video_state = "paused"
        self.table_model.set_playing_file(None)
        self._update_play_btn_visual(False)
        self.inspector.set_video_playing(False)

    def _resume_silent_video(self) -> None:
        rec = self._current_file
        if not self._is_silent_video(rec) or self._silent_video_state != "paused":
            return
        assert rec is not None
        dur = max(0.0, float(rec.duration_sec))
        if dur <= 0.0:
            self._stop_silent_video(reset_pos=True, clear_state=True)
            return
        if self._selection is not None:
            s0 = max(0.0, min(float(self._selection[0]), max(0.0, dur - 0.02)))
            s1 = max(s0 + 0.02, min(float(self._selection[1]), dur))
            self._silent_video_start = s0
            self._silent_video_end = s1
            if not (s0 <= self._silent_video_pos < s1):
                self._silent_video_pos = s0
        else:
            self._silent_video_start = 0.0
            self._silent_video_end = None
        self._silent_video_rate = max(0.25, float(self.rate_knob.value()))
        self._silent_video_anchor_pos = self._silent_video_pos
        self._silent_video_anchor_mono = time.monotonic()
        self._silent_video_state = "playing"
        self.table_model.set_playing_file(rec.id)
        self._update_play_btn_visual(True)
        self.inspector.set_video_playing(True)
        self._silent_video_timer.start()

    def _stop_silent_video(self, *, reset_pos: bool = True, clear_state: bool = False) -> None:
        was_active = self._silent_video_state != "empty" or self._silent_video_timer.isActive()
        self._silent_video_timer.stop()
        keep_paused = (not clear_state) and self._is_silent_video(self._current_file)
        self._silent_video_state = "paused" if keep_paused else "empty"
        if reset_pos:
            self._silent_video_pos = 0.0
        if was_active:
            self.waveform.set_playback_head(None)
            self.table_model.set_playing_file(None)
            self.table_view.set_playing_progress(None, None)
            self._update_transport_time(self._silent_video_pos)
            self._update_play_btn_visual(False)
            self.inspector.set_video_playing(False)
            if (
                reset_pos
                and keep_paused
                and self._current_file is not None
                and is_video_path(self._current_file.full_path)
            ):
                self.inspector.sync_video_time(0.0)

    @Slot()
    def _tick_silent_video(self) -> None:
        rec = self._current_file
        if self._silent_video_state != "playing" or not self._is_silent_video(rec):
            self._silent_video_timer.stop()
            return
        assert rec is not None
        dur = max(0.0, float(rec.duration_sec))
        bound_end = self._silent_video_end if self._silent_video_end is not None else dur
        if dur <= 0.0 or bound_end <= 0.0:
            self._stop_silent_video(reset_pos=True, clear_state=True)
            return
        rate = max(0.25, float(self._silent_video_rate))
        elapsed = max(0.0, time.monotonic() - self._silent_video_anchor_mono) * rate
        pos = self._silent_video_anchor_pos + elapsed
        if pos >= bound_end:
            if self.loop_btn.isChecked():
                pos = self._silent_video_start
                self._silent_video_anchor_pos = pos
                self._silent_video_anchor_mono = time.monotonic()
            else:
                self._stop_silent_video(reset_pos=True, clear_state=True)
                return
        self._silent_video_pos = pos
        ratio = max(0.0, min(1.0, pos / dur))
        self.waveform.set_playback_head(pos)
        self.table_view.set_playing_progress(rec.id, ratio)
        self._update_transport_time(pos)
        self.inspector.sync_video_time(pos)

    def _play_file(
        self,
        rec: FileRecord,
        start_seconds: float = 0.0,
        *,
        end_seconds: float | None = None,
    ) -> None:
        if self._is_silent_video(rec):
            self._start_silent_video(rec, start_seconds, end_seconds=end_seconds)
        else:
            self._stop_silent_video(reset_pos=True, clear_state=True)
            self.audition.play_file(rec.id, rec.full_path, start_seconds, end_seconds=end_seconds)
        if rec.id > 0:
            self.table_model.mark_played(rec.id)
            self._db_worker.enqueue_recent_play(rec.id)

    @Slot()
    def _on_play_button(self) -> None:
        rec = self._current_file
        if rec is None:
            row = self.table_view.currentIndex().row()
            if row >= 0:
                rec = self.table_model.record_at(row)
        if rec is None:
            return
        if self._is_silent_video(rec):
            if not rec.is_available or not safe_path_exists(rec.full_path):
                return
            if self._silent_video_state == "playing":
                self._pause_silent_video()
                return
            if self._silent_video_state == "paused" and self._silent_video_pos > 1e-4:
                self._resume_silent_video()
                return
            start = self._selection[0] if self._selection is not None else self._pending_seek_sec
            end = self._selection[1] if self._selection is not None else None
            self._play_file(rec, start, end_seconds=end)
            return
        if self.audition.current_file_id == rec.id and self.audition.state in (
            "playing",
            "paused",
            "finished",
        ):
            if (
                self.audition.state == "playing"
                or getattr(self.audition, "is_loading", False)
                or getattr(self.audition, "can_resume_buffered", True)
            ):
                self.audition.toggle_pause_resume()
                return
        if not rec.is_available or not safe_path_exists(rec.full_path):
            return
        start = self._selection[0] if self._selection is not None else self._pending_seek_sec
        end = self._selection[1] if self._selection is not None else None
        self._play_file(rec, start, end_seconds=end)

    def _prepare_file_selection(self, rec: FileRecord, *, ai_hit: Any | None = None) -> bool:
        self._stop_silent_video(reset_pos=True, clear_state=True)
        self._current_file = rec
        self._selection = None
        self._pending_seek_sec = 0.0
        self._pending_zoom = None
        self._zoom_timer.stop()
        self.audition.set_selection(None)
        fields = self.store.get_metadata_fields(rec.id) if rec.id > 0 else []
        self.inspector.show_file(rec, fields, ai_hit=ai_hit)
        self._update_transport_time(0.0)

        if not rec.is_available or not safe_path_exists(rec.full_path):
            if rec.is_available and rec.id > 0:
                rel_dir = Path(rec.rel_path).parent.as_posix()
                changed = self.store.mark_file_available(rec.id, False)
                fresh = self.store.get_file(rec.id)
                if fresh is not None:
                    self._current_file = fresh
                    self.inspector.show_file(fresh, fields, ai_hit=ai_hit)
                if changed:
                    if self.filter_online_cb.isChecked():
                        self._refresh_active_view()
                    else:
                        self._sync_similar_base_meta({rec.id})
                        self.table_model.refresh_file_meta({rec.id})
                        self.table_view.repaint_file_waveform(rec.id)
                self._db_worker.enqueue_offline_refresh(
                    rec.root_id, rel_dir if rel_dir and rel_dir != "." else None
                )
            self.waveform.clear("文件离线或不存在")
            self.audition.stop()
            self.table_model.set_playing_file(None)
            self.table_view.set_playing_progress(None, None)
            self.statusBar().showMessage(f"文件离线或已移动：{rec.filename}（可右键目录重定位路径）", 4000)
            return False

        if self._is_silent_video(rec):
            self.waveform.set_loading(rec.duration_sec, "视频无音轨 · 可在右侧检查器预览画面")
            return True

        self.waveform.set_loading(rec.duration_sec, "正在读取波形…")
        if self._closing:
            return False
        self._peak_gen += 1
        self._peak_worker.submit(
            self._peak_gen,
            rec.id,
            rec.full_path,
            rec.mtime_ns,
            require_spectral=self.spectral_peaks_btn.isChecked(),
        )
        return True

    @Slot(object)
    def _on_table_folder_activated(self, folder: Any) -> None:
        self._leave_recent_sort_if_needed()
        self._leave_similar_for_navigation()
        self._clear_search_for_directory_browse()
        if (
            self._active_sidebar is not None
            and self._active_sidebar.kind == KIND_COLLECTION
            and self._active_sidebar.collection_id is not None
        ):
            coll_id = int(self._active_sidebar.collection_id)
            mount_root_id = int(folder.root_id)
            mount_fid = getattr(folder, "id", None)
            mount_rel = str(getattr(folder, "rel_path", "") or "")
            disp = self._physical_display_path(mount_root_id, mount_rel)
            target = SidebarViewTarget(
                kind=KIND_COLLECTION_FOLDER,
                collection_id=coll_id,
                root_id=mount_root_id,
                folder_id=mount_fid,
                folder_rel_path=mount_rel,
                display_path=disp,
            )
            self._active_sidebar = target
            self.folder_tree.select_target(target)
            self._set_location(
                TreeLocation(mount_root_id, mount_fid, mount_rel, disp),
                record_history=True,
            )
            return

        if (
            self._active_sidebar is not None
            and self._active_sidebar.kind == KIND_COLLECTION_FOLDER
        ):
            coll_id = self._active_sidebar.collection_id
            disp = self._physical_display_path(int(folder.root_id), folder.rel_path)
            target = SidebarViewTarget(
                kind=KIND_COLLECTION_FOLDER,
                collection_id=coll_id,
                root_id=int(folder.root_id),
                folder_id=folder.id,
                folder_rel_path=folder.rel_path,
                display_path=disp,
            )
            self._active_sidebar = target
            self.folder_tree.select_target(target)
            self._set_location(
                TreeLocation(int(folder.root_id), folder.id, folder.rel_path, disp),
                record_history=True,
            )
            return

        disp = self._physical_display_path(folder.root_id, folder.rel_path)
        self._active_sidebar = None
        self.folder_tree.select_location(folder.root_id, folder.id)
        self._set_location(
            TreeLocation(folder.root_id, folder.id, folder.rel_path, disp),
            record_history=True,
        )

    @Slot(int)
    def _on_navigate_to_file_folder(self, file_id: int) -> None:
        if int(file_id) < 0:
            if (
                self._current_file is not None
                and self._current_file.id == int(file_id)
                and safe_path_exists(self._current_file.full_path)
            ):
                ok, err_msg = reveal_in_explorer(self._current_file.full_path)
                if not ok and err_msg:
                    self.statusBar().showMessage(err_msg, 5000)
            return
        rec = self.store.get_file(int(file_id))
        if rec is None:
            return
        root = self.store.get_root(rec.root_id)
        if root is None:
            return
        folder_id = rec.folder_id
        folder_rel = ""
        if folder_id is not None:
            folder = self.store.get_folder(folder_id)
            if folder is not None:
                folder_rel = folder.rel_path
            else:
                folder_id = None
        if not folder_rel:
            rel_parent = Path(rec.rel_path).parent.as_posix()
            if rel_parent and rel_parent != ".":
                folder_rel = rel_parent
        display_path = (
            str(Path(root.path) / Path(folder_rel)) if folder_rel else str(root.path)
        )
        target_loc = TreeLocation(root.id, folder_id, folder_rel, display_path)

        self._search_timer.stop()
        self._history_record_timer.stop()
        self._keyword_sort_override = False
        self._leave_recent_sort_if_needed()
        self._active_sidebar = None
        self._similar_request = None
        self._similar_base_resp = None
        self._similar_seed_label = ""
        self._similar_subquery_submitted = ""
        self._pre_similar_snapshot = None
        self._pending_preserve_similar_marks = False
        self._ai_search_gen += 1
        self._pending_ai_scroll_top = False
        self._ai_worker.invalidate(self._ai_search_gen)
        if self._ai_mode:
            self._set_search_mode(False, dispatch=False)
        else:
            was_dup = self._leave_duplicate_mode_silently(
                target_layout="keyword", restore_location_ui=False
            )
            if not was_dup:
                self._apply_col_layout("keyword")
            self.ai_banner.setVisible(False)
            self.ai_load_more_btn.setVisible(False)
            self.ai_audition_seed_btn.setVisible(False)
            self.exclude_same_pkg_btn.setVisible(False)
            self.ai_exit_similar_btn.setVisible(False)
            self._update_search_placeholder()

        blocked_search = self.search_input.blockSignals(True)
        try:
            self.search_input.clear()
        finally:
            self.search_input.blockSignals(blocked_search)

        filter_widgets = (
            self.filter_ext_combo,
            self.filter_dur_combo,
            self.filter_fav_cb,
            self.filter_online_cb,
        )
        for w in filter_widgets:
            w.blockSignals(True)
        try:
            self.filter_ext_combo.setCurrentIndex(0)
            self.filter_dur_combo.setCurrentIndex(0)
            self.filter_fav_cb.setChecked(False)
            if not rec.is_available and self.filter_online_cb.isChecked():
                self.filter_online_cb.setChecked(False)
        finally:
            for w in filter_widgets:
                w.blockSignals(False)

        self.folder_tree.select_location(
            target_loc.root_id,
            target_loc.folder_id,
            expand=False,
            prefer_shortcut=True,
            scroll=True,
        )
        self._set_location(target_loc, record_history=True, reveal_file_id=rec.id)
        if rec.is_hidden:
            self.statusBar().showMessage(
                f"已跳转到所在目录（该副本当前已在库中隐藏）：{target_loc.display_path}",
                4500,
            )
        else:
            self.statusBar().showMessage(f"已跳转到所在目录：{target_loc.display_path}", 3500)

    @Slot(int)
    def _on_audition_row(self, row: int) -> None:
        if self.table_model.is_folder_row(row):
            self._stop_silent_video(reset_pos=True, clear_state=True)
            self.audition.stop()
            self.table_model.set_playing_file(None)
            self.table_view.set_playing_progress(None, None)
            return
        rec = self.table_model.record_at(row)
        if rec is None:
            return
        switching = self._current_file is not None and rec.full_path != self._current_file.full_path
        if switching and self.reset_switch_btn.isChecked():
            self._reset_tone()
        ai_hit = self.table_model.ai_hit_for(rec.id)
        if not self._prepare_file_selection(rec, ai_hit=ai_hit):
            return
        start_sec = 0.0
        if (
            ai_hit is not None
            and ai_hit.hit_start_sec is not None
            and ai_hit.hit_end_sec is not None
            and rec.duration_sec > 10.0
        ):
            h0 = float(ai_hit.hit_start_sec)
            h1 = float(ai_hit.hit_end_sec)
            start_sec = max(0.0, min(h0, max(0.0, rec.duration_sec - 0.05)))
            self._pending_seek_sec = start_sec
            self.waveform.set_highlight_range(
                (h0, h1), f"AI 命中 {_fmt_short_clock(h0)}-{_fmt_short_clock(h1)}"
            )
            self.waveform.set_cursor(start_sec)
            self._update_transport_time(start_sec)
        if self.autoplay_btn.isChecked():
            self._play_file(rec, start_sec)
        else:
            self._stop_playback()

    @Slot(int, float)
    def _on_waveform_cell_seek(self, row: int, ratio: float) -> None:
        rec = self.table_model.record_at(row)
        if rec is None:
            return
        had_prev = self._current_file is not None
        switching = self._current_file is None or self._current_file.id != rec.id
        if switching:
            if had_prev and self.reset_switch_btn.isChecked():
                self._reset_tone()
            ai_hit = self.table_model.ai_hit_for(rec.id)
            if not self._prepare_file_selection(rec, ai_hit=ai_hit):
                return
        elif not rec.is_available or not safe_path_exists(rec.full_path):
            self._stop_silent_video(reset_pos=True, clear_state=True)
            self.waveform.clear("文件离线或不存在")
            self.audition.stop()
            self.table_model.set_playing_file(None)
            self.table_view.set_playing_progress(None, None)
            return

        dur = max(0.0, float(rec.duration_sec))
        seek_sec = max(0.0, min(ratio * dur, max(0.0, dur - 0.005))) if dur > 0.0 else 0.0
        if not switching and self._selection is not None:
            if not (self._selection[0] <= seek_sec < self._selection[1]):
                self._clear_selection()
        end = (
            self._selection[1]
            if self._selection is not None and self._selection[0] <= seek_sec < self._selection[1]
            else None
        )
        self.waveform.set_cursor(seek_sec)
        self.table_view.set_playing_progress(rec.id, ratio)
        self._play_file(rec, seek_sec, end_seconds=end)

    @Slot(int)
    def _on_spot_row(self, row: int) -> None:
        rec = self.table_model.record_at(row)
        if rec is None:
            return
        self._spot_record(rec)

    @Slot(list)
    def _on_spot_files(self, file_ids: list[int]) -> None:
        if not file_ids:
            return
        by_id = self.store.get_files_by_ids([int(fid) for fid in file_ids])
        ordered = [by_id[int(fid)] for fid in file_ids if int(fid) in by_id]
        if ordered:
            self._spot_records(ordered)

    def _spot_record(self, rec: FileRecord) -> None:
        if not rec.is_available or not safe_path_exists(rec.full_path):
            self.statusBar().showMessage("文件离线或不存在，无法插入 REAPER", 3500)
            return
        st = self._spot_client.status()
        if not st.connected:
            self._refresh_reaper_status()
            self.statusBar().showMessage(
                "REAPER 未连接：可点击底部「REAPER 未连接」一键安装脚本，或直接拖拽音频到工程中",
                5000,
            )
            return

        sel = (
            self._selection
            if (self._current_file is not None and self._current_file.id == rec.id)
            else None
        )
        start_sec = sel[0] if sel is not None else 0.0
        end_sec = sel[1] if sel is not None else None
        result = self._spot_client.spot(
            rec.full_path,
            start_sec=start_sec,
            end_sec=end_sec,
            pitch_semitones=self.pitch_knob.value(),
            rate=self.rate_knob.value(),
            preserve_pitch=self.preserve_pitch_btn.isChecked(),
            apply_tone=self.bake_drag_btn.isChecked(),
            move_cursor=True,
            take_name=rec.filename,
        )
        if result.ok:
            self.statusBar().showMessage(
                f"已插入 REAPER：{result.track_name or '轨道'} @ {result.position:.2f}s（{rec.filename}）",
                4000,
            )
            self._refresh_reaper_status()
        else:
            self.statusBar().showMessage(f"插入 REAPER 失败：{result.message}", 4500)

    def _spot_records(self, records: list[FileRecord]) -> None:
        if not records:
            return
        if len(records) == 1:
            self._spot_record(records[0])
            return
        st = self._spot_client.status()
        if not st.connected:
            self._refresh_reaper_status()
            self.statusBar().showMessage(
                "REAPER 未连接：可点击底部「REAPER 未连接」一键安装脚本，或直接拖拽多条音频到工程中",
                5000,
            )
            return

        pitch = self.pitch_knob.value()
        rate = self.rate_knob.value()
        preserve = self.preserve_pitch_btn.isChecked()
        apply_tone = self.bake_drag_btn.isChecked()

        inserted = 0
        skipped_offline = 0
        first_pos: float | None = None
        last_track = ""
        failed_msg = ""

        for rec in records:
            if not rec.is_available or not safe_path_exists(rec.full_path):
                skipped_offline += 1
                continue
            result = self._spot_client.spot(
                rec.full_path,
                start_sec=0.0,
                end_sec=None,
                pitch_semitones=pitch,
                rate=rate,
                preserve_pitch=preserve,
                apply_tone=apply_tone,
                move_cursor=True,
                take_name=rec.filename,
            )
            if not result.ok:
                failed_msg = result.message
                break
            if first_pos is None:
                first_pos = result.position
            last_track = result.track_name or last_track
            inserted += 1

        self._refresh_reaper_status()
        if inserted > 0:
            pos_str = f"起始 {first_pos:.2f}s" if first_pos is not None else ""
            extra: list[str] = []
            if pos_str:
                extra.append(pos_str)
            if last_track:
                extra.append(f"轨道 {last_track}")
            if skipped_offline:
                extra.append(f"跳过离线 {skipped_offline} 条")
            if failed_msg:
                extra.append(f"中断：{failed_msg}")
            detail = " · ".join(extra)
            self.statusBar().showMessage(
                f"已连续插入 REAPER：{inserted} 条音频（{detail}）" if detail else f"已连续插入 REAPER：{inserted} 条音频",
                4500,
            )
        elif failed_msg:
            self.statusBar().showMessage(f"连续插入 REAPER 失败：{failed_msg}", 4500)
        else:
            self.statusBar().showMessage("所选文件均离线或不存在，无法插入 REAPER", 3500)

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        st = widget.style()
        if st is not None:
            st.unpolish(widget)
            st.polish(widget)
        widget.update()

    @Slot(str)
    def apply_ui_scale(self, scale_key: str, *, persist: bool = True) -> None:
        resolved = normalize_ui_scale(scale_key)
        self._ui_scale = resolved
        spec = ui_scale_spec(resolved)
        app = QApplication.instance()
        if app is not None:
            apply_theme(app, resolved)

        mode_btn_h = max(24, spec.input_h - 6)
        for btn in (self.back_btn, self.forward_btn, self.up_btn):
            btn.setFixedHeight(spec.btn_h)
        self.mode_track.setFixedHeight(spec.input_h)
        self.mode_keyword_btn.setFixedHeight(mode_btn_h)
        self.mode_ai_btn.setFixedHeight(mode_btn_h)
        self.search_input.setFixedHeight(spec.input_h)
        self.ai_search_btn.setFixedHeight(spec.input_h)
        self.external_similar_btn.setFixedSize(spec.input_h, spec.input_h)
        self.play_btn.setFixedSize(int(round(36 * spec.scale)), spec.btn_h)
        self.stop_btn.setFixedSize(int(round(30 * spec.scale)), spec.btn_h)

        self.count_label.setFont(mono_font(spec.mono_pt))
        self.transport_time_label.setFont(mono_font(spec.mono_pt))

        self.folder_tree.apply_ui_scale(resolved)
        self.table_view.apply_ui_scale(resolved)
        self.inspector.apply_ui_scale(resolved)
        self.volume_knob.apply_ui_scale(resolved)
        self.pitch_knob.apply_ui_scale(resolved)
        self.rate_knob.apply_ui_scale(resolved)

        self._repolish(self.status_audio)
        self._repolish(self.status_mode)
        if persist:
            self._schedule_save_settings()

    def set_output_device(
        self,
        device_name: str,
        *,
        refresh_portaudio: bool = False,
        persist: bool = True,
    ) -> tuple[bool, str]:
        requested = str(device_name or "").strip()
        self._output_device_name = requested
        matched = True
        active_name = ""
        setter = getattr(self.audition, "set_output_device", None)
        if callable(setter):
            matched, active_name = setter(requested, refresh_portaudio=refresh_portaudio)
        self._update_device_status()
        if persist:
            self._schedule_save_settings()
        return matched, active_name

    def set_index_video_files(self, enabled: bool, *, persist: bool = True) -> None:
        self._index_video_files = bool(enabled)
        if persist:
            self._schedule_save_settings()

    def set_ai_warmup_on_startup(self, enabled: bool, *, persist: bool = True) -> None:
        self._ai_warmup_on_startup = bool(enabled)
        if not self._ai_warmup_on_startup:
            self._ai_warmup_timer.stop()
            self._ai_warmup_cancel.set()
            self._ai_worker.cancel_warmup()
        elif not self._ai_warmup_started:
            self._ai_warmup_timer.start()
        if persist:
            self._schedule_save_settings()

    @Slot()
    def _open_settings_dialog(self, initial_tab: str = "appearance") -> None:
        dlg = SettingsDialog(self, initial_tab=initial_tab, parent=self)
        try:
            dlg.exec()
        finally:
            dlg.deleteLater()

    @Slot()
    def _schedule_silent_update_check(self) -> None:
        if self._closing:
            return
        if self._update_thread is not None and self._update_thread.is_alive():
            return

        def _run_check() -> None:
            res = check_for_updates(timeout=5.0)
            if self._closing_event.is_set():
                return
            try:
                self._update_signals.finished.emit(res)
            except RuntimeError:
                pass

        self._update_thread = threading.Thread(
            target=_run_check, name="WhistleSilentUpdate", daemon=True
        )
        self._update_thread.start()

    @Slot(object)
    def _on_silent_update_checked(self, result: UpdateCheckResult) -> None:
        if self._closing:
            return
        self._latest_update_result = result
        if result.status in ("patch_available", "full_update_required") and result.manifest is not None:
            self.status_version.setText(f"↑ v{result.manifest.version}")
            self.status_version.setProperty("statusState", "ok")
            self._repolish(self.status_version)
            self.status_version.setToolTip(f"{result.message}\n点击打开更新窗口")

    @Slot()
    def _open_update_dialog(self) -> None:
        dlg = UpdateDialog(initial_result=self._latest_update_result, parent=self)
        dlg.restartRequested.connect(self._restart_application)
        dlg.cudaUpgradeRestartRequested.connect(self._apply_cuda_upgrade_and_restart)
        try:
            dlg.exec()
        finally:
            dlg.deleteLater()

    @Slot(str)
    def _apply_cuda_upgrade_and_restart(self, script_path: str) -> None:
        if self._active_write_back_threads():
            self.statusBar().showMessage(
                "正在执行元数据写回或撤销，请等待完成后再重启应用。",
                5000,
            )
            return
        from audiosearch.browser.cuda_updater import launch_apply_cuda_script

        self._flush_saved_settings()
        if self._ai_indexer is not None:
            self._ai_indexer.cancel()
        try:
            self.audition.stop()
        except Exception:
            pass
        launch_apply_cuda_script(Path(script_path))
        self.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    @Slot()
    def _restart_application(self) -> None:
        if self._active_write_back_threads():
            self.statusBar().showMessage(
                "正在执行元数据写回或撤销，请等待完成后再重启应用。",
                5000,
            )
            return
        self._flush_saved_settings()
        cli_args = _strip_one_shot_cli_args(list(sys.argv[1:]))
        if is_frozen():
            cmd = [sys.executable, *cli_args]
        else:
            cmd = [sys.executable, "-m", "audiosearch.browser", *cli_args]
        helper_cmd, popen_kwargs = _build_delayed_restart_command(os.getpid(), cmd)
        subprocess.Popen(helper_cmd, **popen_kwargs)  # noqa: S603
        if self._on_before_restart is not None:
            try:
                self._on_before_restart()
            except Exception:
                pass
        self.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def _resolved_reaper_dir(self) -> Path | None:
        raw = self._reaper_resource_dir.strip()
        return Path(raw) if raw else None

    def _current_reaper_media_copy_state(self) -> ReaperMediaCopyState:
        return resolve_reaper_media_copy_state(
            self._resolved_reaper_dir(),
            spot_status=self._spot_client.status(),
        )

    @Slot()
    def _dismiss_reaper_copy_reminder(self) -> None:
        self._reaper_copy_tip_dismissed = True
        self.reaper_copy_banner.setVisible(False)
        self._schedule_save_settings()

    def _maybe_show_reaper_copy_reminder(self) -> None:
        if self._reaper_copy_tip_dismissed:
            return
        state = self._current_reaper_media_copy_state()
        if state.status == "enabled":
            self.reaper_copy_banner.setVisible(False)
            return
        if state.status == "disabled":
            if state.reason == "project_force_no_copy":
                self.reaper_copy_banner_label.setText(
                    "⚠ 当前 REAPER 工程设为「Do not copy media to project path」（已覆盖全局设置）："
                    "本次拖出的渲染 WAV 存于 data/renders（满 50 个自动删旧），"
                    "请按 Alt+Enter → Media 改为「Use global preference」或「Copy media to project path」，"
                    "或改用 Enter 无损插入。"
                )
            else:
                self.reaper_copy_banner_label.setText(
                    "⚠ 检测到 REAPER 未开启「导入时复制媒体」："
                    "本次拖出的渲染 WAV 存于 data/renders（满 50 个自动删旧），"
                    "建议在 REAPER 按 Ctrl+P → Media → Import 勾选 "
                    "Copy imported media to project media directory，或改用 Enter 无损插入。"
                )
        else:
            self.reaper_copy_banner_label.setText(
                "⚠ 本次拖出的渲染 WAV 存于 data/renders（满 50 个自动删旧）："
                "请确保 REAPER 已开启 Ctrl+P → Media → Import → "
                "Copy imported media to project media directory，避免旧工程媒体离线。"
            )
        self.reaper_copy_banner.setVisible(True)

    def _publish_whistle_presence(self, *, alive: bool = True) -> None:
        if not self._enable_reaper_reverse_ipc:
            return
        fn = getattr(self._spot_client, "publish_whistle_presence", None)
        if not callable(fn):
            return
        hwnd = 0
        if alive and sys.platform == "win32":
            try:
                hwnd = int(self.winId())
            except Exception:
                hwnd = 0
        state = (bool(alive), bool(self._reaper_similar_no_focus), int(hwnd))
        now = time.monotonic()
        if (
            alive
            and self._last_presence_state == state
            and (now - self._last_presence_ts) < 5.0
        ):
            return
        self._last_presence_state = state
        self._last_presence_ts = now
        fn(
            alive=alive,
            pid=os.getpid(),
            hwnd=hwnd,
            no_focus=self._reaper_similar_no_focus,
        )

    def set_reaper_similar_no_focus(self, enabled: bool) -> None:
        val = bool(enabled)
        if val != self._reaper_similar_no_focus:
            self._reaper_similar_no_focus = val
            self._schedule_save_settings()
        self._publish_whistle_presence(alive=not self._closing)

    @Slot()
    def _poll_reaper_similar_requests(self) -> None:
        if self._closing:
            return
        fn = getattr(self._spot_client, "poll_similar_requests", None)
        if not callable(fn):
            return
        requests = fn()
        if not requests:
            return
        latest = requests[-1]
        if not self._reaper_similar_no_focus:
            self.bring_to_front()
        self.handle_external_similar_request(
            {
                "path": str(latest.path),
                "start_sec": latest.start_sec,
                "end_sec": latest.end_sec,
                "label": latest.label,
                "mode": latest.mode,
            }
        )

    @Slot()
    def _open_reaper_setup_dialog(self) -> None:
        dlg = ReaperSetupDialog(
            self._spot_client,
            reaper_dir=self._resolved_reaper_dir(),
            no_focus_similar=self._reaper_similar_no_focus,
            on_no_focus_changed=self.set_reaper_similar_no_focus,
            on_import_shortcuts=lambda reaper_dir: self._on_import_reaper_shortcuts(
                reaper_dir=reaper_dir
            ),
            parent=self,
        )
        try:
            dlg.exec()
            chosen_dir = dlg.selected_reaper_dir()
            no_focus_val = dlg.similar_no_focus_enabled()
        finally:
            dlg.deleteLater()
        if no_focus_val != self._reaper_similar_no_focus:
            self.set_reaper_similar_no_focus(no_focus_val)
        default_dir = default_reaper_resource_dir()
        new_dir = str(chosen_dir) if chosen_dir != default_dir and chosen_dir.is_dir() else ""
        if new_dir != self._reaper_resource_dir:
            self._reaper_resource_dir = new_dir
            self._schedule_save_settings()
        copy_state = self._current_reaper_media_copy_state()
        if copy_state.status == "enabled":
            self.reaper_copy_banner.setVisible(False)
        self._refresh_reaper_status()

    def _refresh_reaper_status(self) -> None:
        self._publish_whistle_presence(alive=not self._closing)
        st = self._spot_client.status()
        if st.connected:
            track = st.track_name or "(新建轨道)"
            state_str = "ok"
            text = f"REAPER 已连接 · {track}"
            tooltip = (
                f"工程：{st.project_name or '未命名'}\n"
                f"目标轨：{track}\n"
                f"光标：{st.cursor_sec:.2f}s\n"
                "点击查看 REAPER 桥接状态或重新安装脚本"
            )
        else:
            state_str = "idle"
            text = "REAPER 未连接"
            tooltip = (
                "双击 / Enter 无破坏插入需要 REAPER 启动并运行 audiosearch_spot_bridge.lua\n"
                "点击此处可一键安装 / 配置 REAPER 桥接脚本（平时也可直接拖拽音频导入）"
            )
        key = (state_str, text, tooltip)
        if key == self._last_reaper_status_key:
            return
        self._last_reaper_status_key = key
        self.status_mode.setText(text)
        self.status_mode.setToolTip(tooltip)
        if self.status_mode.property("statusState") != state_str:
            self.status_mode.setProperty("statusState", state_str)
            self._repolish(self.status_mode)

    @Slot()
    def _on_thumbnails_ready(self) -> None:
        if self._closing:
            return
        ids = self.thumbnail_manager.drain_ready_ids()
        if ids:
            self.table_view.repaint_file_waveforms(ids)

    @Slot(float)
    def _on_waveform_seek(self, seconds: float) -> None:
        rec = self._current_file
        if rec is None or not rec.is_available or not safe_path_exists(rec.full_path):
            return
        end = (
            self._selection[1]
            if self._selection is not None and self._selection[0] <= seconds < self._selection[1]
            else None
        )
        self._play_file(rec, seconds, end_seconds=end)

    @Slot(object)
    def _on_selection_changed(self, selection: tuple[float, float] | None) -> None:
        self._selection = selection
        self.audition.set_selection(selection)
        if self._is_silent_video(self._current_file):
            if selection is not None:
                self._silent_video_start = max(0.0, float(selection[0]))
                self._silent_video_end = max(
                    self._silent_video_start + 0.02, float(selection[1])
                )
            else:
                self._silent_video_start = 0.0
                self._silent_video_end = None
        self._update_transport_time(self._current_playback_pos())

    @Slot(float, float)
    def _on_selection_committed(self, start: float, end: float) -> None:
        rec = self._current_file
        if rec is None or not rec.is_available or not safe_path_exists(rec.full_path):
            return
        self._selection = (start, end)
        self.audition.set_selection(self._selection)
        self._update_transport_time(start)
        is_silent = self._is_silent_video(rec)
        is_playing = (
            self._silent_video_state == "playing"
            if is_silent
            else self.audition.state == "playing"
        )
        if self.autoplay_btn.isChecked() or is_playing:
            self._play_file(rec, start, end_seconds=end)
        elif is_silent:
            self._silent_video_start = start
            self._silent_video_end = end
            self._silent_video_pos = start
            self.inspector.sync_video_time(start)

    def _clear_selection(self) -> None:
        self._selection = None
        self.waveform.set_selection(None)
        self.audition.set_selection(None)
        if self._is_silent_video(self._current_file):
            self._silent_video_start = 0.0
            self._silent_video_end = None
        self._update_transport_time(self._current_playback_pos())

    @Slot(float, float, bool)
    def _on_selection_drag(self, start: float, end: float, fade_5ms: bool) -> None:
        rec = self._current_file
        if rec is None or not rec.is_available or not safe_path_exists(rec.full_path):
            return
        bake = self._should_bake_drag()
        try:
            rendered = render_range(
                rec.full_path,
                start_seconds=start,
                end_seconds=end,
                out_dir=self._render_dir,
                fade_ms=5.0 if fade_5ms else 0.0,
                pitch_semitones=self.pitch_knob.value() if bake else 0.0,
                rate=self.rate_knob.value() if bake else 1.0,
                preserve_pitch=self.preserve_pitch_btn.isChecked() if bake else False,
            )
            prune_render_dir(self._render_dir, max_files=50)
        except Exception as exc:
            self._set_audio_temp_error(f"选区渲染失败: {exc}")
            return
        start_file_drag(self.waveform, rendered)
        self._maybe_show_reaper_copy_reminder()

    @Slot(bool)
    def _on_spectral_peaks_toggled(self, enabled: bool) -> None:
        self.waveform.set_spectral_peaks(enabled)
        self.table_view.set_spectral_peaks(enabled)
        rec = self._current_file
        if (
            not enabled
            or rec is None
            or not rec.is_available
            or not safe_path_exists(rec.full_path)
            or not self.waveform.needs_spectral_data()
        ):
            return
        overview = self.waveform._overview_peaks
        if overview is not None and overview.spectral is None:
            if self._closing:
                return
            self._peak_gen += 1
            self._peak_worker.submit(
                self._peak_gen,
                rec.id,
                rec.full_path,
                rec.mtime_ns,
                require_spectral=True,
            )
            return
        v0, v1 = self.waveform.view
        if self.waveform.duration > 0 and (v1 - v0) < self.waveform.duration * 0.25:
            self._on_zoom_range_requested(v0, v1)

    @Slot(float, float)
    def _on_zoom_range_requested(self, start_sec: float, end_sec: float) -> None:
        self._pending_zoom = (start_sec, end_sec)
        self._zoom_timer.start()

    @Slot()
    def _load_zoom_peaks(self) -> None:
        if self._closing:
            return
        rec = self._current_file
        if (
            rec is None
            or self._pending_zoom is None
            or not rec.is_available
            or self._is_silent_video(rec)
        ):
            return
        s0, s1 = self._pending_zoom
        self._peak_gen += 1
        self._peak_worker.submit(
            self._peak_gen,
            rec.id,
            rec.full_path,
            rec.mtime_ns,
            start_seconds=s0,
            end_seconds=s1,
            require_spectral=self.spectral_peaks_btn.isChecked(),
        )

    @Slot(int, int, object)
    def _on_peaks_loaded(self, generation: int, file_id: int, peak_data: PeakData) -> None:
        if self._closing or generation != self._peak_gen:
            return
        if self._current_file is None or self._current_file.id != file_id:
            return
        self.waveform.set_peaks(peak_data)
        is_full = peak_data.start_seconds <= 1e-4 and (
            peak_data.duration_seconds <= 0
            or abs(peak_data.end_seconds - peak_data.duration_seconds) <= 0.05
        )
        if is_full and file_id > 0:
            thumb = peaks_to_thumbnail(peak_data)
            spec_thumb = peaks_to_thumbnail_spectral(peak_data) or None
            if thumb:
                self.thumbnail_manager.inject(
                    file_id, self._current_file.mtime_ns, thumb, spectral_blob=spec_thumb
                )
        if is_full and self.waveform.duration > 0:
            v0, v1 = self.waveform.view
            if (v1 - v0) < self.waveform.duration * 0.25:
                self._on_zoom_range_requested(v0, v1)

    @Slot(int, int, str)
    def _on_peaks_failed(self, generation: int, file_id: int, message: str) -> None:
        if self._closing or generation != self._peak_gen:
            return
        if self._current_file is None or self._current_file.id != file_id:
            return
        self.waveform.set_peaks(None, message=f"波形不可用：{message}")

    @Slot(int, float)
    def _on_audition_position(self, file_id: int, seconds: float) -> None:
        if self._closing:
            return
        if self._current_file is None or self._current_file.id != file_id:
            return
        dur = self._current_file.duration_sec
        ratio = max(0.0, min(1.0, seconds / dur)) if dur > 0.0 else 0.0
        if self.audition.state == "playing":
            self.waveform.set_playback_head(seconds)
            self.table_view.set_playing_progress(file_id, ratio)
            self._update_transport_time(seconds)
            if is_video_path(self._current_file.full_path):
                self.inspector.sync_video_time(seconds)
        elif self.audition.state == "finished":
            self.waveform.set_playback_head(None)
            self.table_view.set_playing_progress(None, None)
            self._update_transport_time(0.0)
            if is_video_path(self._current_file.full_path):
                self.inspector.set_video_playing(False)
                self.inspector.sync_video_time(
                    self._selection[0] if self._selection is not None else 0.0
                )
        elif self.audition.state == "paused":
            if seconds > 1e-4:
                self.table_view.set_playing_progress(file_id, ratio)
            else:
                self.table_view.set_playing_progress(None, None)
            self._update_transport_time(seconds)
            if is_video_path(self._current_file.full_path):
                self.inspector.set_video_playing(False)
                self.inspector.sync_video_time(seconds)

    def _update_play_btn_visual(self, playing: bool) -> None:
        is_playing = bool(playing)
        self.play_btn.setIcon(self._icon_pause if is_playing else self._icon_play)
        if bool(self.play_btn.property("playing")) != is_playing:
            self.play_btn.setProperty("playing", is_playing)
            st = self.play_btn.style()
            if st is not None:
                st.unpolish(self.play_btn)
                st.polish(self.play_btn)
            self.play_btn.update()

    @Slot(str)
    def _on_audition_state(self, state: str) -> None:
        if self._closing:
            return
        if state == "playing" and self._current_file is not None:
            self.table_model.set_playing_file(self._current_file.id)
            self._update_play_btn_visual(True)
            if is_video_path(self._current_file.full_path):
                self.inspector.set_video_playing(True)
        elif state in ("finished", "empty"):
            self.waveform.set_playback_head(None)
            self.table_model.set_playing_file(None)
            self.table_view.set_playing_progress(None, None)
            self._update_play_btn_visual(False)
            self.inspector.set_video_playing(False)
        elif state == "paused":
            self.table_model.set_playing_file(None)
            self._update_play_btn_visual(False)
            self.inspector.set_video_playing(False)
        self._update_device_status()

    def _set_audio_temp_error(self, text: str) -> None:
        tooltip = f"{text}\n点击打开「试听与音频」设置切换输出设备"
        self._last_device_status_key = ("error", text, tooltip)
        self.status_audio.setText(text)
        self.status_audio.setToolTip(tooltip)
        if self.status_audio.property("statusState") != "error":
            self.status_audio.setProperty("statusState", "error")
            self._repolish(self.status_audio)

    @Slot(str)
    def _on_audition_failed(self, message: str) -> None:
        if self._closing:
            return
        self._set_audio_temp_error(f"声卡异常: {message}")

    def _update_transport_time(self, pos_sec: float) -> None:
        dur = self._current_file.duration_sec if self._current_file is not None else 0.0
        text = f"{_fmt_clock(pos_sec)} / {_fmt_clock(dur)}"
        if self._selection is not None:
            s0, s1 = self._selection
            text += f"  [{_fmt_clock(s0)}-{_fmt_clock(s1)}]"
        self.transport_time_label.setText(text)

    def _update_device_status(self) -> None:
        err = self.audition.device_error
        rate = int(getattr(self.audition, "output_rate_hz", 48000) or 48000)
        rate_str = f"{rate // 1000}kHz" if rate % 1000 == 0 else f"{rate / 1000:.1f}kHz"
        active_name = str(getattr(self.audition, "active_device_name", "") or "").strip()
        fallback = bool(getattr(self.audition, "device_fallback", False))
        if err:
            state_str = "error"
            text = f"声卡异常: {err}"
            tooltip = f"{err}\n点击打开「试听与音频」设置切换输出设备"
        else:
            state_str = "idle"
            if self._output_device_name and active_name and not fallback:
                short = active_name if len(active_name) <= 18 else f"{active_name[:16]}…"
                text = f"声卡就绪 · {short} ({rate_str})"
            else:
                text = f"声卡就绪 ({rate_str})"
            dev_line = active_name or "系统默认输出设备"
            fb_line = (
                f"\n注意：原选设备「{self._output_device_name}」未连接，已自动回退"
                if fallback
                else ""
            )
            tooltip = (
                f"输出设备：{dev_line}\n采样率：{rate_str}（WASAPI 共享模式）{fb_line}\n点击切换音频输出设备"
            )
        key = (state_str, text, tooltip)
        if key == self._last_device_status_key:
            return
        self._last_device_status_key = key
        self.status_audio.setText(text)
        self.status_audio.setToolTip(tooltip)
        if self.status_audio.property("statusState") != state_str:
            self.status_audio.setProperty("statusState", state_str)
            self._repolish(self.status_audio)

    # -- Roots & Scanning --------------------------------------------------
    @Slot()
    def _choose_and_add_root(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "选择音效库文件夹")
        if not chosen:
            return
        self.add_and_scan_root(Path(chosen))

    def add_and_scan_root(self, path: Path) -> None:
        try:
            root = self.store.add_root(path)
        except OSError as exc:
            QMessageBox.warning(
                self, "无法添加文件夹", f"无法访问路径：{path}\n{exc}"
            )
            return
        self.folder_tree.set_local_roots_expanded(True)
        self.folder_tree.reload(
            keep_location=self._location, keep_target=self._active_sidebar
        )
        self._schedule_save_settings()
        self.start_scan_root(root.id)

    def _cancel_scan_for_root(self, root_id: int) -> bool:
        th = self._scan_thread
        if (
            th is not None
            and th.is_alive()
            and (self._scan_root_id is None or self._scan_root_id == int(root_id))
        ):
            self._scan_run_token += 1
            if self._scanner is not None:
                self._scanner.cancel()
            th.join(timeout=2.0)
            if th.is_alive():
                QMessageBox.warning(
                    self,
                    "正在扫描该目录",
                    "该根目录的后台扫描正在停止，请稍候再执行移除或重定位操作。",
                )
                return False
            self.scan_pause_btn.setVisible(False)
            self.scan_label.setText("扫描已取消")
            self._scan_root_id = None
        rth = self._error_retry_thread
        if rth is not None and rth.is_alive():
            rsc = self._error_retry_scanner
            if rsc is not None:
                rsc.cancel()
            rth.join(timeout=2.0)
            if rth.is_alive():
                QMessageBox.warning(
                    self,
                    "正在处理扫描异常",
                    "后台扫描异常重试正在停止，请稍候再执行移除或重定位操作。",
                )
                return False
        return True

    def _prune_history_for_root(self, root_id: int) -> None:
        rid = int(root_id)
        kept: list[_NavHistoryEntry] = []
        new_idx = self._history_idx
        for idx, entry in enumerate(self._history):
            matches = entry.location.root_id == rid or (
                entry.sidebar is not None and entry.sidebar.root_id == rid
            )
            if matches:
                if idx <= self._history_idx:
                    new_idx -= 1
                continue
            kept.append(entry)
        if not kept:
            kept = [_NavHistoryEntry(TreeLocation(None, None, "", "全部素材"))]
            new_idx = 0
        else:
            new_idx = max(0, min(new_idx, len(kept) - 1))
        self._history = kept
        self._history_idx = new_idx

    @Slot(int)
    def start_scan_root(self, root_id: int) -> None:
        if self._closing:
            return
        if self._scan_thread is not None and self._scan_thread.is_alive():
            self.scan_label.setText("已有扫描在进行中")
            return
        if self._error_retry_thread is not None and self._error_retry_thread.is_alive():
            self.scan_label.setText("异常重试正在收尾，请稍候再启动扫描")
            return
        self._scan_run_token += 1
        token = self._scan_run_token
        self._scan_root_id = int(root_id)
        scanner = LibraryScanner(self.store.db_path, include_videos=self._index_video_files)
        self._scanner = scanner
        self._scan_started_at = time.monotonic()
        self.scan_pause_btn.setText("暂停扫描")
        self.scan_pause_btn.setVisible(True)
        self.scan_label.setText("扫描启动中…")

        def _emit_progress(p: ScanProgress) -> None:
            if self._closing_event.is_set():
                return
            try:
                self._scan_signals.progress.emit(p, token)
            except RuntimeError:
                pass

        def run_scan() -> None:
            try:
                report = scanner.scan_root(root_id, on_progress=_emit_progress)
                if not self._closing_event.is_set():
                    try:
                        self._scan_signals.done.emit(report, token)
                    except RuntimeError:
                        pass
            except Exception as exc:
                if not self._closing_event.is_set():
                    try:
                        self._scan_signals.failed.emit(str(exc), token)
                    except RuntimeError:
                        pass

        self._scan_thread = threading.Thread(target=run_scan, daemon=True)
        self._scan_thread.start()

    @Slot()
    def _toggle_scan_pause(self) -> None:
        if self._scanner is None:
            return
        if self._scanner.is_paused:
            self._scanner.resume()
            self.scan_pause_btn.setText("暂停扫描")
        else:
            self._scanner.pause()
            self.scan_pause_btn.setText("继续扫描")

    @Slot(int)
    def _remove_root(self, root_id: int) -> None:
        if not self._cancel_scan_for_root(root_id):
            return
        removed_ids = self.store.file_ids_for_root(root_id)
        removed_set = set(removed_ids)
        if self._current_file is not None and (
            self._current_file.root_id == root_id
            or self._current_file.id in removed_set
        ):
            self._clear_current_file(stop_playback=True)
        self.store.remove_root(root_id)
        ai_cleanup_warning: str | None = None
        if removed_ids:
            idx: Any | None = None
            try:
                idx = self._ensure_ai_index()
                if idx is not None and hasattr(idx, "deactivate_file_ids"):
                    idx.deactivate_file_ids(removed_ids)
                elif idx is None:
                    err_kind = getattr(self, "_ai_index_error_kind", None)
                    if isinstance(err_kind, str):
                        ai_cleanup_warning = _ai_index_cleanup_warning(err_kind)
            except (PermissionError, TimeoutError, OSError, sqlite3.Error) as exc:
                logger.warning(
                    "Failed to deactivate %d AI vector rows after removing root %d: %s",
                    len(removed_ids),
                    root_id,
                    exc,
                )
                err_kind, _err_detail = _classify_ai_index_error(exc)
                is_ro = (
                    err_kind == "readonly"
                    or getattr(idx, "read_only", False) is True
                )
                ai_cleanup_warning = _ai_index_cleanup_warning(err_kind, read_only=is_ro)
            if ai_cleanup_warning:
                pending_ids = getattr(self, "_pending_ai_deactivate_ids", None)
                if isinstance(pending_ids, set):
                    pending_ids.update(int(fid) for fid in removed_ids)
                self._ai_prune_retry_after = 0.0
                self._ai_auto_pruned = False
        removed_active = self._location.root_id == root_id
        removed_sidebar = (
            self._active_sidebar is not None
            and self._active_sidebar.kind == KIND_COLLECTION_FOLDER
            and self._active_sidebar.root_id == root_id
        )
        if removed_sidebar:
            self._active_sidebar = None
        if removed_active or removed_sidebar:
            self._location = TreeLocation(None, None, "", "全部素材")
            self.path_edit.setText("全部素材")
        self._prune_history_for_root(root_id)
        self._update_nav_buttons()
        self.folder_tree.reload(keep_location=self._location, keep_target=self._active_sidebar)
        self._refresh_dirty_status()
        self._refresh_scan_error_badge()
        self._refresh_ai_coverage()
        if self._ai_mode and self._similar_request is None and not self.search_input.text().strip():
            self._update_ai_banner_idle()
        self._refresh_active_view(scroll_to_top=removed_active or removed_sidebar)
        if ai_cleanup_warning:
            status_bar_fn = getattr(self, "statusBar", None)
            if callable(status_bar_fn):
                try:
                    sb = status_bar_fn()
                    if sb is not None:
                        sb.showMessage(ai_cleanup_warning, 6000)
                except Exception:
                    pass

    @Slot(object, int)
    def _on_scan_progress(
        self, p: ScanProgress, run_token: int | None = None
    ) -> None:
        if self._closing:
            return
        if run_token is not None and run_token != self._scan_run_token:
            return
        state_zh = {
            "scanning": "扫描中",
            "paused": "已暂停",
            "offline": "离线",
            "finalizing": "汇总目录中",
        }.get(p.status, p.status)
        elapsed = time.monotonic() - self._scan_started_at if self._scan_started_at > 0.0 else 0.0
        rate_str = (
            f" · {int(p.scanned / elapsed):,}/s"
            if p.status == "scanning" and elapsed >= 1.0 and p.scanned > 0
            else ""
        )
        self.scan_label.setText(
            f"{state_zh}：已扫 {p.scanned:,} · 新增 {p.added:,} · 跳过 {p.skipped:,}{rate_str}"
        )
        if p.errors > 0:
            self.scan_error_btn.setText(f"⚠ 异常 {p.errors:,} ▸")
            self.scan_error_btn.setVisible(True)

    @Slot(object, int)
    def _on_scan_done(
        self, report: ScanReport, run_token: int | None = None
    ) -> None:
        if self._closing:
            return
        if run_token is not None and run_token != self._scan_run_token:
            return
        self._scan_root_id = None
        self.scan_pause_btn.setVisible(False)
        self.scan_label.setText(
            f"扫描完成：新增 {report.added:,} · 更新 {report.updated:,} · 跳过 {report.skipped:,}"
        )
        self.store.bump_index_version()
        self.table_model.invalidate_id_cache()
        self.folder_tree.reload(keep_location=self._location, keep_target=self._active_sidebar)
        self._refresh_dirty_status()
        self._refresh_scan_error_badge()
        if report.removed > 0:
            self._schedule_ai_orphan_prune()
        changed_total = report.added + report.updated + report.removed
        if changed_total > 0:
            self._db_worker.enqueue_analyze(force=False, changed_rows=changed_total)
        self._refresh_ai_coverage()
        self._refresh_active_view()

    def _refresh_scan_error_badge(self) -> None:
        try:
            count = self.store.scan_error_count()
        except Exception:
            count = 0
        if count > 0:
            self.scan_error_btn.setText(f"⚠ 异常 {count:,} ▸")
            self.scan_error_btn.setVisible(True)
        else:
            self.scan_error_btn.setText("")
            self.scan_error_btn.setVisible(False)

    def _set_error_retry_task(
        self,
        thread: threading.Thread | None,
        scanner: LibraryScanner | None,
    ) -> None:
        if scanner is not None:
            self._error_retry_thread = thread
            self._error_retry_scanner = scanner
        elif thread is None or self._error_retry_thread is thread:
            self._error_retry_thread = None
            self._error_retry_scanner = None

    def _emit_async_retry_settled(self, report: Any) -> None:
        if self._closing_event.is_set():
            return
        try:
            self._scan_signals.retrySettled.emit(report)
        except RuntimeError:
            pass

    @Slot(object)
    def _on_async_retry_settled(self, report: Any) -> None:
        if self._closing:
            return
        files_idx = int(getattr(report, "files_indexed", 0) or 0)
        rec_cnt = int(getattr(report, "recovered", 0) or 0)
        if rec_cnt == 0 and files_idx == 0:
            payload: bool | int = False
        elif bool(getattr(report, "analyzed", False)) or files_idx == 0:
            payload = True
        else:
            payload = files_idx
        self._on_scan_errors_changed(payload)

    def open_scan_errors_dialog(self, *, root_id: int | None = None) -> None:
        if self._closing:
            return
        from audiosearch.browser.scan_errors_dialog import ScanErrorsDialog

        dlg_ref: list[ScanErrorsDialog] = []

        def _is_busy() -> bool:
            if self._scan_thread is not None and self._scan_thread.is_alive():
                return True
            eth = self._error_retry_thread
            if eth is not None and eth.is_alive():
                own = dlg_ref[0]._retry_thread if dlg_ref else None
                if eth is not own:
                    return True
            return False

        dlg = ScanErrorsDialog(
            self.store,
            initial_root_id=root_id,
            include_videos=self._index_video_files,
            on_changed=self._on_scan_errors_changed,
            is_scan_busy=_is_busy,
            on_retry_lifecycle=self._set_error_retry_task,
            on_async_settled=self._emit_async_retry_settled,
            parent=self,
        )
        dlg_ref.append(dlg)
        try:
            dlg.exec()
        finally:
            dlg.deleteLater()

    def _on_scan_errors_changed(self, recovered_files: bool | int) -> None:
        if self._closing:
            return
        self._refresh_scan_error_badge()
        if recovered_files:
            if not isinstance(recovered_files, bool) and int(recovered_files) > 0:
                self._db_worker.enqueue_analyze(
                    force=False, changed_rows=int(recovered_files)
                )
            self.store.bump_index_version()
            self.table_model.invalidate_id_cache()
            self.folder_tree.reload(
                keep_location=self._location, keep_target=self._active_sidebar
            )
            self._refresh_dirty_status()
            self._refresh_ai_coverage()
            self._refresh_active_view()

    @Slot(str, int)
    def _on_scan_failed(
        self, message: str, run_token: int | None = None
    ) -> None:
        if self._closing:
            return
        if run_token is not None and run_token != self._scan_run_token:
            return
        self._scan_root_id = None
        self.scan_pause_btn.setVisible(False)
        self.scan_label.setText(f"扫描失败：{message}")

    # -- AI Semantic Search, Find Similar & Background Indexing -------------
    def _ensure_ai_index(self) -> Any | None:
        if self._closing:
            return None
        if self._ai_index is not None:
            return self._ai_index
        with self._ai_init_lock:
            if self._closing:
                return None
            if self._ai_index is not None:
                return self._ai_index
            retry_after = getattr(self, "_ai_index_retry_after", 0.0)
            if isinstance(retry_after, (int, float)) and time.monotonic() < float(retry_after):
                return None
            try:
                from audiosearch.ai.vector_store import LibraryVectorIndex, vector_dir_for_db

                vec_dir = vector_dir_for_db(self.store.db_path, self._settings.ai_profile)
                self._ai_index = LibraryVectorIndex(
                    vec_dir,
                    profile=self._settings.ai_profile,
                    busy_timeout_ms=_AI_INDEX_OPEN_TIMEOUT_MS,
                )
                self._ai_index_error_kind = None
                self._ai_index_error_detail = ""
                self._ai_index_retry_after = 0.0
                return self._ai_index
            except Exception as exc:
                err_kind, err_detail = _classify_ai_index_error(exc)
                self._ai_index_error_kind = err_kind
                self._ai_index_error_detail = err_detail
                self._ai_index_retry_after = (
                    0.0
                    if err_kind == "missing_deps"
                    else time.monotonic() + _AI_INDEX_RETRY_COOLDOWN_SEC
                )
                if err_kind != "missing_deps":
                    logger.warning("Failed to open AI vector index (%s): %s", err_kind, exc)
                return None

    def _ensure_ai_engine(self) -> Any | None:
        if self._closing:
            return None
        if self._ai_engine is not None:
            return self._ai_engine
        idx = self._ensure_ai_index()
        if idx is None or self._closing:
            return None
        with self._ai_init_lock:
            if self._closing:
                return None
            if self._ai_engine is not None:
                return self._ai_engine
            from audiosearch.ai.search_engine import AiSearchEngine

            self._ai_engine = AiSearchEngine(
                self.store, idx, coordinator=self._ai_coordinator
            )
            return self._ai_engine

    @Slot()
    def _on_ai_warmup_timer(self) -> None:
        if self._closing or not self._ai_warmup_on_startup or self._ai_warmup_started:
            return
        if not self._ai_coverage_initialized:
            self._ai_warmup_pending = True
            return
        self._schedule_ai_warmup()

    @Slot()
    def _schedule_ai_warmup(self) -> bool:
        if self._closing or not self._ai_warmup_on_startup or self._ai_warmup_started:
            return False
        if self._ai_index_thread is not None and self._ai_index_thread.is_alive():
            return False
        cov = self._last_ai_coverage if self._ai_coverage_initialized else None
        if cov is None:
            idx = self._ensure_ai_index()
            if idx is None:
                return False
            try:
                cov = idx.coverage(self.store.total_file_count())
            except (PermissionError, OSError, sqlite3.Error) as exc:
                logger.warning("Failed to read AI vector coverage for warmup: %s", exc)
                return False
            self._last_ai_coverage = cov
        if cov.text_files <= 0 and cov.audio_files <= 0:
            return False
        engine = self._ensure_ai_engine()
        if engine is None or not hasattr(engine, "warmup"):
            return False
        self._ai_warmup_cancel.clear()
        self._ai_warmup_started = True
        self._ai_warmup_pending = False
        self._ai_worker.submit_warmup(
            engine,
            include_text=cov.text_files > 0,
            include_audio=cov.audio_files > 0,
            cancel_check=self._ai_warmup_cancel.is_set,
        )
        return True

    def _apply_ai_coverage(self, cov: Any | None, total: int) -> None:
        self._last_ai_coverage = cov
        if cov is None:
            raw_kind = getattr(self, "_ai_index_error_kind", None)
            err_kind = raw_kind if isinstance(raw_kind, str) else None
            if err_kind is None and getattr(self, "_ai_index", None) is not None:
                err_kind = "unavailable"
            raw_detail = getattr(self, "_ai_index_error_detail", "")
            err_detail = raw_detail if isinstance(raw_detail, str) else ""
            label, tip = _ai_index_status_text(err_kind)
            if err_detail and err_kind in ("locked", "readonly", "unavailable"):
                tip = f"{tip}\n详情：{err_detail}" if tip else err_detail
            self.status_ai.setText(label)
            self.status_ai.setToolTip(tip)
            self.ai_index_btn.setEnabled(err_kind in ("locked", "readonly", "unavailable"))
            return
        self.ai_index_btn.setEnabled(True)
        audio_windows = int(getattr(cov, "audio_windows", 0))
        if cov.text_files == 0 and cov.audio_files == 0:
            self.status_ai.setText("AI 索引: 未建库")
            self.status_ai.setToolTip(f"当前素材库共 {total:,} 条，尚未构建 AI 向量索引。")
        else:
            self.status_ai.setText(
                f"AI 索引: {cov.overall_percent:.0f}% (文本 {cov.text_files:,} · 声波 {cov.audio_files:,})"
            )
            tip_lines = [
                f"当前素材库共 {total:,} 条",
                f"文本索引：{cov.text_files:,} 条",
                f"声波索引：{cov.audio_files:,} 条（{audio_windows:,} 个声波窗口）",
            ]
            if cov.text_files > cov.audio_files:
                diff = cov.text_files - cov.audio_files
                tip_lines.append(
                    f"差值 {diff:,} 条：通常为 0 秒空文件或无法解码的损坏音频，跳过声波建库"
                )
            self.status_ai.setToolTip("\n".join(tip_lines))
            if (cov.text_files > total or cov.audio_files > total) and not self._ai_auto_pruned:
                self._ai_auto_pruned = True
                self._schedule_ai_orphan_prune()
        pending_ids = getattr(self, "_pending_ai_deactivate_ids", None)
        prune_retry = getattr(self, "_ai_prune_retry_after", 0.0)
        if (
            isinstance(pending_ids, set)
            and pending_ids
            and getattr(self._ai_index, "read_only", False) is not True
            and isinstance(prune_retry, (int, float))
            and time.monotonic() >= float(prune_retry)
        ):
            self._schedule_ai_orphan_prune()

    def _schedule_ai_coverage_refresh(self) -> None:
        if self._closing:
            return
        total = self.store.total_file_count()
        self._db_worker.request_ai_coverage(self._ensure_ai_index, total)

    @Slot(object, int)
    def _on_ai_coverage_ready(self, cov: Any | None, total: int) -> None:
        if self._closing:
            return
        self._ai_coverage_initialized = True
        indexing_active = (
            self._ai_index_thread is not None and self._ai_index_thread.is_alive()
        )
        if indexing_active:
            self._last_ai_coverage = cov
        else:
            self._apply_ai_coverage(cov, int(total))
        if not self._startup_ai_cov_logged:
            self._startup_ai_cov_logged = True
            self._startup_profiler.mark("post_show_ai_cov_done")
            self._maybe_flush_startup_profile()
        if self._ai_warmup_pending and not self._ai_warmup_started and not indexing_active:
            self._ai_warmup_pending = False
            self._schedule_ai_warmup()

    def _refresh_ai_coverage(self) -> None:
        if self._closing:
            return
        idx = self._ensure_ai_index()
        if idx is None:
            self._apply_ai_coverage(None, 0)
            return
        total = self.store.total_file_count()
        try:
            cov = idx.coverage(total)
        except (PermissionError, TimeoutError, OSError, sqlite3.Error) as exc:
            logger.warning("Failed to refresh AI vector coverage: %s", exc)
            err_kind, err_detail = _classify_ai_index_error(exc)
            self._ai_index_error_kind = err_kind
            self._ai_index_error_detail = err_detail
            self._apply_ai_coverage(None, total)
            return
        self._ai_index_error_kind = None
        self._ai_index_error_detail = ""
        self._apply_ai_coverage(cov, total)

    @Slot()
    def _on_ai_coverage_reconciled(self) -> None:
        self._ai_prune_running = False
        if self._closing:
            return
        if self._ai_index_thread is not None and self._ai_index_thread.is_alive():
            return
        self._refresh_ai_coverage()
        if self._ai_mode and self._similar_request is None and not self.search_input.text().strip():
            self._update_ai_banner_idle()

    def _schedule_ai_orphan_prune(self) -> None:
        if self._closing or self._ai_prune_running:
            return
        if self._ai_index_thread is not None and self._ai_index_thread.is_alive():
            return
        idx = self._ensure_ai_index()
        if (
            idx is None
            or not hasattr(idx, "prune_missing_file_ids")
            or getattr(idx, "read_only", False) is True
        ):
            return
        self._ai_prune_running = True
        db_path = self.store.db_path
        pending_ids = getattr(self, "_pending_ai_deactivate_ids", None)
        pending_snapshot = set(pending_ids) if isinstance(pending_ids, set) else set()

        def _prune() -> None:
            worker_store: LibraryStore | None = None
            try:
                if self._closing_event.is_set():
                    return
                worker_store = LibraryStore(db_path)
                valid_ids = worker_store.all_file_ids()
                if self._closing_event.is_set():
                    return
                idx.prune_missing_file_ids(valid_ids)
                if isinstance(pending_ids, set) and pending_snapshot:
                    pending_ids.difference_update(pending_snapshot)
                self._ai_prune_retry_after = 0.0
            except Exception:
                self._ai_prune_retry_after = time.monotonic() + 5.0
            finally:
                if hasattr(idx, "close_current_thread"):
                    try:
                        idx.close_current_thread()
                    except Exception:
                        pass
                if worker_store is not None:
                    try:
                        worker_store.close()
                    except Exception:
                        pass
                if not self._closing_event.is_set():
                    try:
                        self._ai_index_signals.coverageChanged.emit()
                    except RuntimeError:
                        pass

        self._ai_prune_thread = threading.Thread(
            target=_prune, daemon=True, name="ai-orphan-prune"
        )
        self._ai_prune_thread.start()

    def _current_ai_limit(self) -> int:
        if hasattr(self, "ai_limit_combo"):
            val = self.ai_limit_combo.currentData()
            if val is not None:
                try:
                    return max(50, min(5000, int(val)))
                except (TypeError, ValueError):
                    pass
        return max(50, min(5000, int(self._active_ai_limit)))

    def _set_ai_limit_combo(self, limit: int) -> None:
        if not hasattr(self, "ai_limit_combo"):
            return
        target = max(50, min(5000, int(limit)))
        self._active_ai_limit = target
        blocked = self.ai_limit_combo.blockSignals(True)
        try:
            best_idx = 1
            best_diff = 10**9
            for i in range(self.ai_limit_combo.count()):
                item_val = int(self.ai_limit_combo.itemData(i) or 500)
                diff = abs(item_val - target)
                if diff < best_diff:
                    best_diff = diff
                    best_idx = i
            self.ai_limit_combo.setCurrentIndex(best_idx)
        finally:
            self.ai_limit_combo.blockSignals(blocked)

    @Slot()
    def _on_ai_limit_changed(self) -> None:
        self._active_ai_limit = self._current_ai_limit()
        self._schedule_save_settings()
        if not self._settings_ready or self._dup_mode:
            return
        if self._similar_request is not None:
            self._dispatch_active_similar_request(
                scroll_to_top=False, preserve_subquery=True
            )
        elif self._ai_mode and self.table_model.is_ai_mode and self.search_input.text().strip():
            self._dispatch_ai_search(scroll_to_top=False)

    @Slot()
    def _on_ai_load_more(self) -> None:
        cur = self._current_ai_limit()
        steps = (200, 500, 1000, 2000, 5000)
        next_limit = next((s for s in steps if s > cur), 5000)
        if next_limit == cur and cur >= 5000:
            return
        self._set_ai_limit_combo(next_limit)
        self._schedule_save_settings()
        if self._similar_request is not None:
            self._dispatch_active_similar_request(
                scroll_to_top=False, preserve_subquery=True
            )
        elif self._ai_mode and self.search_input.text().strip():
            self._dispatch_ai_search(scroll_to_top=False)

    def _update_ai_banner_idle(self) -> None:
        self.ai_load_more_btn.setVisible(False)
        idx = self._ensure_ai_index()
        if idx is None:
            raw_kind = getattr(self, "_ai_index_error_kind", None)
            err_kind = raw_kind if isinstance(raw_kind, str) else None
            self.ai_banner_label.setText(_ai_index_idle_banner_unavailable(err_kind))
            return
        try:
            cov = idx.coverage(self.store.total_file_count())
        except (PermissionError, OSError, sqlite3.Error) as exc:
            logger.warning("Failed to read AI vector coverage for idle banner: %s", exc)
            return
        if cov.text_files == 0 and cov.audio_files == 0:
            self.ai_banner_label.setText(
                "AI 语义就绪：请先点击右下角「AI 建库」构建本地向量库，之后可按中文自然语言搜氛围/质感"
            )
        else:
            self.ai_banner_label.setText(
                f"AI 语义就绪：已索引文本 {cov.text_files:,} 条 · 声波 {cov.audio_files:,} 条（输入描述按 Enter 检索）"
            )

    def _is_global_search_active(self, *, for_search: bool = False) -> bool:
        if not self.scope_btn.isChecked():
            return False
        if for_search or self._similar_request is not None:
            return True
        return (not self._ai_mode) and bool(self.search_input.text().strip())

    def _current_scope_args(
        self,
        *,
        for_search: bool = False,
        global_override: bool | None = None,
    ) -> dict[str, Any]:
        global_mode = (
            self._is_global_search_active(for_search=for_search)
            if global_override is None
            else bool(global_override)
        )
        if global_mode:
            return {"root_id": None, "folder_id": None, "folder_rel_path": ""}
        if self._active_sidebar is not None:
            if self._active_sidebar.kind == KIND_COLLECTION_FOLDER:
                return {
                    "root_id": self._active_sidebar.root_id,
                    "folder_id": self._active_sidebar.folder_id,
                    "folder_rel_path": self._active_sidebar.folder_rel_path,
                }
            if self._active_sidebar.kind in (KIND_FAVORITES, KIND_RECENT, KIND_COLLECTION):
                return {"root_id": None, "folder_id": None, "folder_rel_path": ""}
        return {
            "root_id": self._location.root_id,
            "folder_id": self._location.folder_id,
            "folder_rel_path": self._location.folder_rel_path,
        }

    def _capture_pre_similar_snapshot(self, seed_file_id: int | None) -> _PreSimilarSnapshot:
        is_global = self.scope_btn.isChecked()
        eff_global = self._is_global_search_active(for_search=True)
        was_ai = bool(self.table_model.is_ai_mode and not self._dup_mode)
        ai_recs: list[FileRecord] | None = None
        ai_hits: dict[int, Any] | None = None
        ai_col = "relevance"
        ai_asc = False
        if was_ai:
            ai_recs, ai_hits, ai_col, ai_asc = self.table_model.ai_snapshot()
        return _PreSimilarSnapshot(
            ai_mode=bool(self._ai_mode),
            query_text=self.search_input.text(),
            seed_file_id=None if seed_file_id is None else int(seed_file_id),
            scope_global=bool(is_global),
            filters=self._current_filters(ignore_sidebar_scope=eff_global),
            was_ai_results=was_ai,
            ai_records=ai_recs,
            ai_hits=ai_hits,
            ai_sort_column=ai_col,
            ai_sort_asc=ai_asc,
            ai_banner_text=self.ai_banner_label.text(),
            ai_has_more=bool(self.ai_load_more_btn.isVisible()),
            count_text=self.count_label.text(),
            status_view_text=self.status_view.text(),
        )

    def _render_similar_base_results(
        self,
        *,
        scroll_to_top: bool,
        preserve_played_marks: bool,
    ) -> None:
        resp = self._similar_base_resp
        if resp is None:
            return
        hits_map = {h.file_id: h for h in resp.hits}
        if preserve_played_marks and self.table_model.is_ai_mode:
            _, _, sort_col, sort_asc = self.table_model.ai_snapshot()
        else:
            sort_col, sort_asc = "relevance", False
        self.table_model.apply_ai_results(
            list(resp.records),
            hits_map,
            sort_column=sort_col,
            sort_asc=sort_asc,
            preserve_played_marks=preserve_played_marks,
        )
        self._sync_sort_indicator(sort_col, sort_asc)
        if scroll_to_top:
            self.table_view.scrollToTop()

        count = len(resp.records)
        has_more = bool(getattr(resp, "has_more", False)) and count < 5000
        self.ai_load_more_btn.setVisible(has_more)
        self.count_label.setText(f"{count:,}+ 条" if has_more else f"{count:,} 条")
        self.status_view.setText(f"AI 结果: {count:,} 条 ({resp.elapsed_ms:.0f}ms)")
        if has_more:
            summary = f"音色找同类显示前 {count:,} 条（有更多命中 · {resp.elapsed_ms:.0f}ms）"
        else:
            summary = f"音色找同类命中 {count:,} 条 ({resp.elapsed_ms:.0f}ms)"
        custom_lbl = (
            self._similar_request.custom_label.strip()
            if self._similar_request is not None
            else ""
        )
        if resp.note:
            if custom_lbl and custom_lbl not in resp.note:
                summary += f" · 参考：{custom_lbl} · {resp.note}"
            else:
                summary += f" · {resp.note}"
        elif self._similar_seed_label:
            summary += f" · 参考：{self._similar_seed_label}"
        self.ai_banner_label.setText(summary)

    def _apply_similar_keyword_filter(
        self,
        *,
        scroll_to_top: bool = True,
        preserve_played_marks: bool = True,
    ) -> None:
        base_resp = self._similar_base_resp
        if base_resp is None:
            return
        raw_query = self.search_input.text()
        if not raw_query.strip():
            self._render_similar_base_results(
                scroll_to_top=scroll_to_top,
                preserve_played_marks=preserve_played_marks,
            )
            return

        filtered_recs = filter_records_by_me_query(base_resp.records, raw_query)
        base_hits = {h.file_id: h for h in base_resp.hits}
        hits_map = {r.id: base_hits[r.id] for r in filtered_recs if r.id in base_hits}
        if self.table_model.is_ai_mode:
            _, _, sort_col, sort_asc = self.table_model.ai_snapshot()
        else:
            sort_col, sort_asc = "relevance", False
        self.table_model.apply_ai_results(
            filtered_recs,
            hits_map,
            sort_column=sort_col,
            sort_asc=sort_asc,
            preserve_played_marks=preserve_played_marks,
        )
        self._sync_sort_indicator(sort_col, sort_asc)
        if scroll_to_top:
            self.table_view.scrollToTop()

        base_count = len(base_resp.records)
        sub_count = len(filtered_recs)
        has_more = bool(getattr(base_resp, "has_more", False)) and base_count < 5000
        self.ai_load_more_btn.setVisible(has_more)
        base_str = f"{base_count:,}+" if has_more else f"{base_count:,}"
        self.count_label.setText(f"{sub_count:,} / {base_str} 条")
        self.status_view.setText(f"同类筛选: {sub_count:,} / {base_str} 条")
        seed_info = f" · 参考：{self._similar_seed_label}" if self._similar_seed_label else ""
        self.ai_banner_label.setText(
            f"音色找同类内筛选：{sub_count:,} / {base_str} 条{seed_info}"
        )

    def _dispatch_similar_semantic_refinement(self, *, scroll_to_top: bool = True) -> None:
        query = self.search_input.text().strip()
        if not query:
            self._similar_subquery_submitted = ""
            if self._similar_base_resp is not None:
                self._render_similar_base_results(
                    scroll_to_top=scroll_to_top, preserve_played_marks=True
                )
            return
        engine = self._ensure_ai_engine()
        if engine is None:
            self.ai_banner.setVisible(True)
            self.ai_banner_label.setText("AI 检索引擎不可用，请确认已安装 ai 依赖组")
            return
        self._similar_subquery_submitted = query
        base_resp = self._similar_base_resp
        if base_resp is None:
            self.ai_banner.setVisible(True)
            self.ai_banner_label.setText("正在检索音色相似素材并准备 AI 语义精筛…")
            return
        if not base_resp.records:
            self.table_model.apply_ai_results(
                [], {}, sort_column="relevance", sort_asc=False, preserve_played_marks=True
            )
            self.count_label.setText("0 / 0 条")
            self.status_view.setText("同类精筛: 0 / 0 条")
            seed_info = f" · 参考：{self._similar_seed_label}" if self._similar_seed_label else ""
            self.ai_banner_label.setText(f"音色找同类内语义精筛：0 / 0 条{seed_info}")
            return

        self._query_gen += 1
        self._pending_query_scroll_top = False
        self._ai_search_gen += 1
        self._pending_ai_scroll_top = self._pending_ai_scroll_top or bool(scroll_to_top)
        self.ai_banner.setVisible(True)
        self.ai_load_more_btn.setVisible(False)
        self.ai_banner_label.setText(
            f"正在「{self._similar_seed_label or '参考音频'}」的 {len(base_resp.records):,} 条同类结果中执行 AI 语义精筛…"
        )
        payload = {
            "query": query,
            "base_resp": base_resp,
        }
        self._ai_worker.submit(engine, self._ai_search_gen, "similar_semantic", payload)

    @Slot()
    def _dispatch_ai_search(self, *, scroll_to_top: bool = True) -> None:
        if self._similar_request is not None:
            self._dispatch_similar_semantic_refinement(scroll_to_top=scroll_to_top)
            return
        query = self.search_input.text().strip()
        if not query:
            self._update_ai_banner_idle()
            return
        engine = self._ensure_ai_engine()
        if engine is None:
            self.ai_banner.setVisible(True)
            self.ai_banner_label.setText("AI 检索引擎不可用，请确认已安装 ai 依赖组")
            return
        self._query_gen += 1
        self._pending_query_scroll_top = False
        self._ai_search_gen += 1
        self._pending_ai_scroll_top = self._pending_ai_scroll_top or bool(scroll_to_top)
        self.ai_banner.setVisible(True)
        self.ai_load_more_btn.setVisible(False)
        self.ai_banner_label.setText("正在执行 AI 语义 + 声波融合检索…")
        is_global = self._is_global_search_active(for_search=True)
        payload = {
            "query": query,
            "limit": self._current_ai_limit(),
            **self._current_scope_args(global_override=is_global),
            "filters": self._current_filters(ignore_sidebar_scope=is_global),
        }
        self._ai_worker.submit(engine, self._ai_search_gen, "semantic", payload)

    def _build_external_file_record(
        self,
        path: Path,
        *,
        description: str = "",
        lookup_library: bool = True,
    ) -> FileRecord | None:
        if not safe_path_exists(path):
            return None
        if lookup_library:
            lib_rec = self.store.find_file_by_path(path)
            if lib_rec is not None:
                return lib_rec
        from audiosearch.fs_paths import safe_stat

        try:
            st = safe_stat(path)
        except OSError:
            return None
        norm_key = (os.path.normcase(str(path.resolve(strict=False))), int(st.st_mtime_ns))
        cached = self._external_record_cache.get(norm_key)
        if cached is not None:
            self._external_record_cache.move_to_end(norm_key)
            return cached

        dur = 0.0
        sr = 0
        ch = 0
        bits = 0
        try:
            if is_video_path(path):
                from audiosearch.audioio.video import probe_video

                vinfo = probe_video(path)
                dur = float(getattr(vinfo, "duration_sec", 0.0) or 0.0)
                sr = int(getattr(vinfo, "sample_rate", 0) or 0)
                ch = int(getattr(vinfo, "channels", 0) or 0)
                bits = int(getattr(vinfo, "bit_depth", 0) or 0)
            else:
                from audiosearch.audioio.decode import open_audio_file

                with open_audio_file(path) as handle:
                    sr = int(getattr(handle, "samplerate", 0) or 0)
                    ch = int(getattr(handle, "channels", 0) or 0)
                    dur = len(handle) / float(max(1, sr)) if sr > 0 else 0.0
                    sub = str(getattr(handle, "subtype", "") or "").upper()
                    if "24" in sub:
                        bits = 24
                    elif "32" in sub or "FLOAT" in sub:
                        bits = 32
                    elif "16" in sub:
                        bits = 16
                    elif "8" in sub:
                        bits = 8
        except Exception:
            pass

        virtual_id = self._next_external_file_id
        self._next_external_file_id -= 1
        rec = FileRecord(
            id=virtual_id,
            root_id=-1,
            folder_id=None,
            root_path=str(path.parent),
            rel_path=path.name,
            filename=path.name,
            ext=path.suffix.lstrip(".").lower(),
            size_bytes=int(st.st_size),
            mtime_ns=int(st.st_mtime_ns),
            duration_sec=dur,
            sample_rate=sr,
            channels=ch,
            bit_depth=bits,
            package="外部参考",
            description=description or "外部参考音频（未入库）",
            embedded_text="",
            bext_json="{}",
            ixml_json="{}",
            is_available=True,
        )
        self._external_record_cache[norm_key] = rec
        self._external_record_cache.move_to_end(norm_key)
        while len(self._external_record_cache) > 64:
            self._external_record_cache.popitem(last=False)
        return rec

    def _apply_seed_range_on_waveform(self, seed_range: tuple[float, float] | None) -> None:
        if seed_range is None:
            self._selection = None
            self.waveform.set_selection(None)
            self.audition.set_selection(None)
            return
        s0 = max(0.0, float(seed_range[0]))
        s1 = max(s0 + 0.05, float(seed_range[1]))
        self._selection = (s0, s1)
        self.waveform.set_selection((s0, s1))
        self.audition.set_selection((s0, s1))
        self.waveform.set_cursor(s0)
        self._update_transport_time(s0)

    def _dispatch_active_similar_request(
        self,
        *,
        scroll_to_top: bool = True,
        preserve_subquery: bool = False,
    ) -> None:
        req = self._similar_request
        if req is None:
            return
        if req.file_id is not None:
            self._start_find_similar(
                req.file_id,
                req.seed_range,
                custom_label=req.custom_label,
                scroll_to_top=scroll_to_top,
                preserve_subquery=preserve_subquery,
            )
        elif req.external_path is not None:
            self._start_find_similar_external(
                req.external_path,
                req.seed_range,
                custom_label=req.custom_label,
                load_waveform=False,
                scroll_to_top=scroll_to_top,
                preserve_subquery=preserve_subquery,
            )

    @Slot()
    def _choose_and_find_similar_external(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "选择参考音频 / 视频找同类（无需入库）",
            "",
            _reference_file_dialog_filter(),
        )
        if not chosen:
            return
        self._start_find_similar_external(
            Path(chosen),
            load_waveform=True,
        )

    def handle_external_similar_request(self, payload: dict[str, Any]) -> None:
        """Handle a similarity request arriving from CLI handoff or REAPER bridge."""
        raw_path = str(payload.get("path") or "").strip()
        if not raw_path:
            return
        path = Path(raw_path)
        s0_raw = payload.get("start_sec")
        s1_raw = payload.get("end_sec")
        seed_range: tuple[float, float] | None = None
        if s0_raw is not None and s1_raw is not None:
            try:
                s0 = max(0.0, float(s0_raw))
                s1 = float(s1_raw)
                if math.isfinite(s0) and math.isfinite(s1) and s1 > s0:
                    seed_range = (s0, max(s0 + 0.05, s1))
            except (TypeError, ValueError):
                seed_range = None
        custom_label = str(payload.get("label") or "").strip()
        self._start_find_similar_external(
            path,
            seed_range,
            custom_label=custom_label,
            load_waveform=True,
        )

    @Slot()
    def _on_audition_similar_seed(self) -> None:
        req = self._similar_request
        if req is None:
            return
        seed_rec: FileRecord | None = None
        if req.file_id is not None:
            seed_rec = self.store.get_file(req.file_id)
        elif req.external_path is not None:
            seed_rec = self._build_external_file_record(
                req.external_path, description=req.custom_label
            )
        if seed_rec is None or not safe_path_exists(seed_rec.full_path):
            self.statusBar().showMessage("参考音频不存在或已离线，无法试听", 3500)
            return
        same_loaded = (
            self._current_file is not None
            and self._current_file.id == seed_rec.id
            and os.path.normcase(str(self._current_file.full_path))
            == os.path.normcase(str(seed_rec.full_path))
        )
        if not same_loaded:
            if not self._prepare_file_selection(seed_rec):
                return
        self.table_model.set_playing_file(None)
        self.table_view.set_playing_progress(None, None)
        if req.seed_range is not None:
            self._apply_seed_range_on_waveform(req.seed_range)
            s0, s1 = self._selection or req.seed_range
            self._play_file(seed_rec, s0, end_seconds=s1)
        else:
            self._apply_seed_range_on_waveform(None)
            self._play_file(seed_rec, 0.0)

    def _start_find_similar_external(
        self,
        path: Path,
        seed_range: tuple[float, float] | None = None,
        *,
        custom_label: str = "",
        load_waveform: bool = True,
        scroll_to_top: bool = True,
        preserve_subquery: bool = False,
    ) -> None:
        engine = self._ensure_ai_engine()
        if engine is None:
            self.statusBar().showMessage("AI 找同类不可用，请确认已安装 ai 依赖组", 3500)
            return
        if not safe_path_exists(path):
            self.statusBar().showMessage(f"参考文件不存在或无法访问：{path}", 4000)
            return

        lib_rec = self.store.find_file_by_path(path)
        if lib_rec is not None:
            if load_waveform and self._prepare_file_selection(lib_rec):
                self._apply_seed_range_on_waveform(seed_range)
            self._start_find_similar(
                lib_rec.id,
                seed_range,
                custom_label=custom_label,
                scroll_to_top=scroll_to_top,
                preserve_subquery=preserve_subquery,
            )
            return

        if load_waveform:
            ext_rec = self._build_external_file_record(
                path, description=custom_label, lookup_library=False
            )
            if ext_rec is not None and self._prepare_file_selection(ext_rec):
                self._apply_seed_range_on_waveform(seed_range)

        if self._similar_request is None:
            self._pre_similar_snapshot = self._capture_pre_similar_snapshot(None)
        if not preserve_subquery:
            self._set_search_input_silently("")
            self._similar_subquery_submitted = ""
        self._similar_base_resp = None
        self._similar_request = _SimilarSeedRequest(
            file_id=None,
            external_path=path,
            seed_range=seed_range,
            custom_label=custom_label,
        )
        self._similar_seed_label = self._format_similar_seed_label(
            None,
            seed_range,
            external_path=path,
            custom_label=custom_label,
        )
        self._pending_preserve_similar_marks = bool(preserve_subquery)
        was_dup = self._leave_duplicate_mode_silently(
            target_layout=None, restore_location_ui=True
        )
        self._update_search_placeholder()
        self._apply_col_layout("ai", snapshot_previous=not was_dup)
        self.ai_banner.setVisible(True)
        self.ai_load_more_btn.setVisible(False)
        self.ai_audition_seed_btn.setVisible(True)
        self.exclude_same_pkg_btn.setVisible(True)
        self.ai_exit_similar_btn.setVisible(True)
        self.ai_banner_label.setText(
            f"正在以外部参考「{self._similar_seed_label}」检索音色相似素材…"
        )
        self._query_gen += 1
        self._pending_query_scroll_top = False
        self._ai_search_gen += 1
        self._pending_ai_scroll_top = self._pending_ai_scroll_top or bool(scroll_to_top)
        is_global = self._is_global_search_active(for_search=True)
        payload: dict[str, Any] = {
            "seed_path": path,
            "seed_range": seed_range,
            "seed_label": custom_label,
            "skip_library_lookup": True,
            "limit": self._current_ai_limit(),
            "exclude_same_folder_or_package": self.exclude_same_pkg_btn.isChecked(),
            **self._current_scope_args(global_override=is_global),
            "filters": self._current_filters(ignore_sidebar_scope=is_global),
        }
        self._ai_worker.submit(engine, self._ai_search_gen, "similar_external", payload)

    @Slot(int)
    def _on_find_similar_row(self, row: int) -> None:
        rec = self.table_model.record_at(row)
        if rec is None:
            return
        self._start_find_similar(rec.id, None)

    @Slot(int)
    def _on_find_similar_file(self, file_id: int) -> None:
        self._start_find_similar(int(file_id), None)

    @Slot(object)
    def _on_find_similar_waveform(self, range_sec: object) -> None:
        rec = self._current_file
        if rec is None:
            return
        parsed = (
            (float(range_sec[0]), float(range_sec[1]))
            if isinstance(range_sec, tuple) and len(range_sec) == 2
            else None
        )
        if rec.id < 0:
            self._start_find_similar_external(
                rec.full_path,
                parsed,
                load_waveform=False,
            )
            return
        self._start_find_similar(rec.id, parsed)

    def _start_find_similar(
        self,
        file_id: int,
        seed_range: tuple[float, float] | None,
        *,
        custom_label: str = "",
        scroll_to_top: bool = True,
        preserve_subquery: bool = False,
    ) -> None:
        engine = self._ensure_ai_engine()
        if engine is None:
            self.statusBar().showMessage("AI 找同类不可用，请确认已安装 ai 依赖组", 3500)
            return
        if self._similar_request is None:
            self._pre_similar_snapshot = self._capture_pre_similar_snapshot(file_id)
        if not preserve_subquery:
            self._set_search_input_silently("")
            self._similar_subquery_submitted = ""
        self._similar_base_resp = None
        self._similar_request = _SimilarSeedRequest(
            file_id=file_id,
            external_path=None,
            seed_range=seed_range,
            custom_label=custom_label,
        )
        self._similar_seed_label = self._format_similar_seed_label(
            file_id, seed_range, custom_label=custom_label
        )
        self._pending_preserve_similar_marks = bool(preserve_subquery)
        was_dup = self._leave_duplicate_mode_silently(
            target_layout=None, restore_location_ui=True
        )
        self._update_search_placeholder()
        self._apply_col_layout("ai", snapshot_previous=not was_dup)
        self.ai_banner.setVisible(True)
        self.ai_load_more_btn.setVisible(False)
        self.ai_audition_seed_btn.setVisible(True)
        self.exclude_same_pkg_btn.setVisible(True)
        self.ai_exit_similar_btn.setVisible(True)
        self.ai_banner_label.setText(
            f"正在检索与「{self._similar_seed_label}」音色相似的素材…"
        )
        self._query_gen += 1
        self._pending_query_scroll_top = False
        self._ai_search_gen += 1
        self._pending_ai_scroll_top = self._pending_ai_scroll_top or bool(scroll_to_top)
        is_global = self._is_global_search_active(for_search=True)
        payload: dict[str, Any] = {
            "file_id": file_id,
            "limit": self._current_ai_limit(),
            "exclude_same_folder_or_package": self.exclude_same_pkg_btn.isChecked(),
            **self._current_scope_args(global_override=is_global),
            "filters": self._current_filters(ignore_sidebar_scope=is_global),
        }
        if custom_label.strip():
            payload["seed_label"] = custom_label.strip()
        if seed_range is not None:
            kind = "similar_range"
            payload["start_sec"] = seed_range[0]
            payload["end_sec"] = seed_range[1]
        else:
            kind = "similar_file"
        self._ai_worker.submit(engine, self._ai_search_gen, kind, payload)

    @Slot(bool)
    def _on_exclude_same_pkg_toggled(self, _checked: bool) -> None:
        if self._similar_request is not None:
            self._dispatch_active_similar_request(
                scroll_to_top=True, preserve_subquery=True
            )

    @Slot()
    def _exit_similar_mode(self) -> None:
        snap = self._pre_similar_snapshot
        self._similar_request = None
        self._similar_base_resp = None
        self._similar_seed_label = ""
        self._similar_subquery_submitted = ""
        self._pre_similar_snapshot = None
        self._pending_preserve_similar_marks = False
        self._ai_search_gen += 1
        self._pending_ai_scroll_top = False
        self._ai_worker.invalidate(self._ai_search_gen)
        self.ai_audition_seed_btn.setVisible(False)
        self.exclude_same_pkg_btn.setVisible(False)
        self.ai_exit_similar_btn.setVisible(False)

        target_ai_mode = snap.ai_mode if snap is not None else self._ai_mode
        target_query = snap.query_text if snap is not None else ""
        if target_ai_mode != self._ai_mode:
            self.mode_keyword_btn.setChecked(not target_ai_mode)
            self.mode_ai_btn.setChecked(target_ai_mode)
            self._ai_mode = target_ai_mode
            self.search_input.setProperty("aiMode", bool(target_ai_mode))
            st = self.search_input.style()
            if st is not None:
                st.unpolish(self.search_input)
                st.polish(self.search_input)
            self.search_input.update()
            self.ai_search_btn.setVisible(target_ai_mode)

        self._set_search_input_silently(target_query)
        self._update_search_placeholder()

        if self._ai_mode:
            self._apply_col_layout("ai")
            self.ai_banner.setVisible(True)
            eff_global = self._is_global_search_active(for_search=True)
            same_env = (
                snap is not None
                and self.scope_btn.isChecked() == snap.scope_global
                and self._current_filters(ignore_sidebar_scope=eff_global) == snap.filters
            )
            if (
                snap is not None
                and snap.was_ai_results
                and snap.ai_records is not None
                and snap.ai_hits is not None
                and same_env
            ):
                fresh_map = self.store.get_files_by_ids([r.id for r in snap.ai_records])
                restored_recs = [fresh_map.get(r.id, r) for r in snap.ai_records if r.id in fresh_map]
                self.table_model.apply_ai_results(
                    restored_recs,
                    snap.ai_hits,
                    sort_column=snap.ai_sort_column,
                    sort_asc=snap.ai_sort_asc,
                )
                self._sync_sort_indicator(snap.ai_sort_column, snap.ai_sort_asc)
                self.table_view.scrollToTop()
                self.ai_load_more_btn.setVisible(snap.ai_has_more)
                self.ai_banner_label.setText(snap.ai_banner_text)
                self.count_label.setText(snap.count_text)
                self.status_view.setText(snap.status_view_text)
                return
            if target_query.strip():
                if snap is not None and snap.was_ai_results:
                    self._dispatch_ai_search(scroll_to_top=True)
                else:
                    self.ai_load_more_btn.setVisible(False)
                    self.ai_banner_label.setText(
                        "已返回列表（保留搜索词）；按 Enter 或点击「检索」开始搜索"
                    )
                    self._dispatch_query(scroll_to_top=True)
            else:
                self._update_ai_banner_idle()
                self._dispatch_query(scroll_to_top=True)
        else:
            self._apply_col_layout("keyword")
            self.ai_banner.setVisible(False)
            self.ai_load_more_btn.setVisible(False)
            self._keyword_sort_override = False
            kw_is_abs = extract_absolute_path_query(target_query) is not None
            if self._should_use_keyword_relevance(target_query, is_abs_path=kw_is_abs):
                self._sync_sort_indicator(KEYWORD_RELEVANCE_SORT, True)
            else:
                self._sync_sort_indicator(self._sort_column, self._sort_asc)
            self._dispatch_query(scroll_to_top=True)

    @Slot(int, object)
    def _on_ai_search_finished(self, generation: int, resp: Any) -> None:
        if self._closing or generation != self._ai_search_gen:
            return
        should_scroll_top = self._pending_ai_scroll_top
        self._pending_ai_scroll_top = False
        preserve_marks = self._pending_preserve_similar_marks
        self._pending_preserve_similar_marks = False

        if resp.mode == "similar":
            self._similar_base_resp = resp
            custom_lbl = (
                self._similar_request.custom_label.strip()
                if self._similar_request is not None
                else ""
            )
            if custom_lbl:
                self._similar_seed_label = custom_lbl
                self._update_search_placeholder()
            elif getattr(resp, "seed_label", ""):
                self._similar_seed_label = str(resp.seed_label)
                self._update_search_placeholder()
            sub_q = self.search_input.text().strip()
            if (not self._ai_mode) and sub_q:
                self._apply_similar_keyword_filter(
                    scroll_to_top=should_scroll_top,
                    preserve_played_marks=preserve_marks,
                )
                return
            if self._ai_mode and sub_q:
                if self._similar_subquery_submitted == sub_q:
                    self._dispatch_similar_semantic_refinement(
                        scroll_to_top=should_scroll_top
                    )
                    return
                self._render_similar_base_results(
                    scroll_to_top=should_scroll_top,
                    preserve_played_marks=preserve_marks,
                )
                self.ai_banner_label.setText(
                    f"{self.ai_banner_label.text()} · 按 Enter 执行语义精筛"
                )
                return
            self._render_similar_base_results(
                scroll_to_top=should_scroll_top,
                preserve_played_marks=preserve_marks,
            )
            return

        if resp.mode == "similar_refined":
            hits_map = {h.file_id: h for h in resp.hits}
            self.table_model.apply_ai_results(
                list(resp.records),
                hits_map,
                sort_column="relevance",
                sort_asc=False,
                preserve_played_marks=True,
            )
            self._sync_sort_indicator("relevance", False)
            if should_scroll_top:
                self.table_view.scrollToTop()
            base_resp = self._similar_base_resp
            base_count = len(base_resp.records) if base_resp is not None else len(resp.records)
            sub_count = len(resp.records)
            has_more = (
                bool(getattr(base_resp, "has_more", False)) and base_count < 5000
                if base_resp is not None
                else False
            )
            self.ai_load_more_btn.setVisible(has_more)
            base_str = f"{base_count:,}+" if has_more else f"{base_count:,}"
            self.count_label.setText(f"{sub_count:,} / {base_str} 条")
            self.status_view.setText(
                f"同类精筛: {sub_count:,} / {base_str} 条 ({resp.elapsed_ms:.0f}ms)"
            )
            summary = f"音色找同类内语义精筛：{sub_count:,} / {base_str} 条 ({resp.elapsed_ms:.0f}ms)"
            if resp.note:
                summary += f" · {resp.note}"
            self.ai_banner_label.setText(summary)
            return

        hits_map = {h.file_id: h for h in resp.hits}
        self.table_model.apply_ai_results(
            list(resp.records), hits_map, sort_column="relevance", sort_asc=False
        )
        self._sync_sort_indicator("relevance", False)
        if should_scroll_top:
            self.table_view.scrollToTop()

        count = len(resp.records)
        if count == 0 and self._current_file is not None:
            self._clear_current_file(stop_playback=True)
        hist_q = str(getattr(resp, "query_text", "") or "").strip()
        if hist_q:
            self._db_worker.enqueue_search_history(hist_q, "ai", count)
        has_more = bool(getattr(resp, "has_more", False)) and count < 5000
        self.ai_load_more_btn.setVisible(has_more)
        self.count_label.setText(f"{count:,}+ 条" if has_more else f"{count:,} 条")
        self.status_view.setText(f"AI 结果: {count:,} 条 ({resp.elapsed_ms:.0f}ms)")
        if has_more:
            summary = f"AI 语义显示前 {count:,} 条（有更多命中 · {resp.elapsed_ms:.0f}ms）"
        else:
            summary = f"AI 语义命中 {count:,} 条 ({resp.elapsed_ms:.0f}ms)"
        if resp.note:
            summary += f" · {resp.note}"
        self.ai_banner_label.setText(summary)

    # -- R4: Favorites, Notes, Filters, History, Collections, Duplicates & Drives
    def _leave_recent_sort_if_needed(self) -> None:
        if self._saved_sort_before_recent is not None:
            self._sort_column, self._sort_asc = self._saved_sort_before_recent
            self._saved_sort_before_recent = None

    def _active_collection_id(self) -> int | None:
        if self._active_sidebar is not None and self._active_sidebar.kind in (
            KIND_COLLECTION,
            KIND_COLLECTION_FOLDER,
        ):
            return self._active_sidebar.collection_id
        return None

    @Slot(bool)
    def _on_filter_bar_toggled(self, visible: bool) -> None:
        self.center_pane.setUpdatesEnabled(False)
        try:
            self.filter_bar.setVisible(bool(visible))
            lay = self.center_pane.layout()
            if lay is not None:
                lay.activate()
        finally:
            self.center_pane.setUpdatesEnabled(True)
        self.center_pane.update()

    @Slot()
    def _on_filter_changed(self) -> None:
        self._refresh_active_view(scroll_to_top=True)

    @Slot(bool)
    def _on_hide_offline_toggled(self, checked: bool) -> None:
        self._refresh_active_view(scroll_to_top=True)
        if checked:
            self._db_worker.enqueue_offline_refresh(
                self._location.root_id, self._location.folder_rel_path
            )

    @Slot()
    def _reset_filters(self) -> None:
        for w in (
            self.filter_ext_combo,
            self.filter_dur_combo,
            self.filter_fav_cb,
            self.filter_online_cb,
        ):
            w.blockSignals(True)
        try:
            self.filter_ext_combo.setCurrentIndex(0)
            self.filter_dur_combo.setCurrentIndex(0)
            self.filter_fav_cb.setChecked(False)
            self.filter_online_cb.setChecked(False)
        finally:
            for w in (
                self.filter_ext_combo,
                self.filter_dur_combo,
                self.filter_fav_cb,
                self.filter_online_cb,
            ):
                w.blockSignals(False)
        self._refresh_active_view(scroll_to_top=True)

    @Slot()
    def _record_keyword_history(self) -> None:
        if self._ai_mode or self._dup_mode or self._similar_request is not None:
            self._pending_keyword_history_query = None
            return
        q = self.search_input.text().strip()
        if not q:
            self._pending_keyword_history_query = None
            return
        if (
            self._last_finished_query_gen == self._query_gen
            and self._last_finished_query_text == q
        ):
            self._pending_keyword_history_query = None
            self._db_worker.enqueue_search_history(
                q, "keyword", self._last_finished_query_total
            )
        else:
            self._pending_keyword_history_query = q

    @Slot()
    def _show_history_menu(self) -> None:
        menu = QMenu(self)
        entries = self.store.list_search_history(limit=25)
        if not entries:
            empty = QAction("暂无搜索历史", menu)
            empty.setEnabled(False)
            menu.addAction(empty)
        else:
            for entry in entries:
                pin_tag = "📌 " if entry.pinned else ""
                mode_tag = "[AI]" if entry.mode == "ai" else "[词]"
                label = f"{pin_tag}{mode_tag} {entry.query}  ({entry.result_count:,} 条)"
                sub = menu.addMenu(label)
                use_act = QAction("立即搜索", sub)
                use_act.triggered.connect(lambda _c=False, e=entry: self._apply_history_entry(e))
                sub.addAction(use_act)

                pin_act = QAction("取消置顶" if entry.pinned else "📌 置顶常用", sub)
                pin_act.triggered.connect(
                    lambda _c=False, eid=entry.id, p=not entry.pinned: self.store.set_search_history_pinned(
                        eid, p
                    )
                )
                sub.addAction(pin_act)

                del_act = QAction("删除此条", sub)
                del_act.triggered.connect(
                    lambda _c=False, eid=entry.id: self.store.delete_search_history(eid)
                )
                sub.addAction(del_act)

            menu.addSeparator()
            clear_act = QAction("清空非置顶历史", menu)
            clear_act.triggered.connect(lambda _c=False: self.store.clear_search_history(keep_pinned=True))
            menu.addAction(clear_act)
        menu.exec(self.history_btn.mapToGlobal(self.history_btn.rect().bottomLeft()))

    def _apply_history_entry(self, entry: Any) -> None:
        self._leave_similar_for_navigation()
        if entry.mode == "ai" and not self._ai_mode:
            self._set_search_mode(True, dispatch=False)
        elif entry.mode == "keyword" and self._ai_mode:
            self._set_search_mode(False, dispatch=False)
        elif self._dup_mode:
            self._leave_duplicate_mode_silently(
                target_layout="ai" if self._ai_mode else "keyword",
                restore_location_ui=True,
            )
        self._set_search_input_silently(entry.query)
        if entry.mode == "ai":
            self._dispatch_ai_search()
        else:
            self._keyword_sort_override = False
            self._dispatch_query()

    @Slot(int)
    def _on_toggle_favorite(self, file_id: int) -> None:
        fav = self.store.toggle_favorite(file_id)
        self._sync_similar_base_meta([file_id])
        self.table_model.refresh_file_meta([file_id])
        if self._current_file is not None and self._current_file.id == file_id:
            fresh = self.store.get_file(file_id)
            if fresh is not None:
                self._current_file = fresh
            self.inspector.set_favorite_state(file_id, fav)
        self._db_worker.request_quick_counts()

    @Slot(list, bool)
    def _on_batch_favorite(self, file_ids: list[int], favorite: bool) -> None:
        if not file_ids:
            return
        self.store.set_favorites(file_ids, favorite)
        self._sync_similar_base_meta(file_ids)
        self.table_model.refresh_file_meta(file_ids)
        if self._current_file is not None and self._current_file.id in file_ids:
            fresh = self.store.get_file(self._current_file.id)
            if fresh is not None:
                self._current_file = fresh
            self.inspector.set_favorite_state(self._current_file.id, favorite)
        self._db_worker.request_quick_counts()
        self.statusBar().showMessage(
            f"已{'加入收藏' if favorite else '取消收藏'} {len(file_ids)} 条素材", 2500
        )

    @Slot(list, bool)
    def _on_set_played_marks(self, file_ids: list[int], marked: bool) -> None:
        if not file_ids:
            return
        self.table_model.mark_played_many([int(x) for x in file_ids], marked)

    @Slot()
    def _on_clear_played_marks(self) -> None:
        n = self.table_model.clear_played_marks()
        if n > 0:
            self.statusBar().showMessage(f"已清空 {n:,} 条已听标记", 2500)

    @Slot(int, bool)
    def _on_inspector_favorite_toggled(self, file_id: int, favorite: bool) -> None:
        fid = int(file_id)
        if fid <= 0:
            if self._current_file is None:
                return
            fid = self._current_file.id
        self.store.set_favorites([fid], bool(favorite))
        if self._current_file is not None and self._current_file.id == fid:
            fresh = self.store.get_file(fid)
            if fresh is not None:
                self._current_file = fresh
        self._sync_similar_base_meta([fid])
        self.table_model.refresh_file_meta([fid])
        self._db_worker.request_quick_counts()

    @Slot(int, str)
    def _on_inspector_note_changed(self, file_id: int, note: str) -> None:
        self.store.set_note(file_id, note)
        self._sync_similar_base_meta([file_id])
        self.table_model.refresh_file_meta([file_id])
        if self._current_file is not None and self._current_file.id == file_id:
            fresh = self.store.get_file(file_id)
            if fresh is not None:
                self._current_file = fresh

    @Slot(object)
    def _on_sidebar_view_selected(self, target: SidebarViewTarget) -> None:
        self._leave_similar_for_navigation()
        self._clear_search_for_directory_browse()
        if target.kind == KIND_COLLECTION_FOLDER and target.root_id is not None:
            disp = self._physical_display_path(target.root_id, target.folder_rel_path)
            norm_target = SidebarViewTarget(
                kind=KIND_COLLECTION_FOLDER,
                collection_id=target.collection_id,
                root_id=int(target.root_id),
                folder_id=target.folder_id,
                folder_rel_path=target.folder_rel_path,
                display_path=disp,
            )
            if norm_target != self._active_sidebar:
                self.table_model.clear_played_marks()
            self._active_sidebar = norm_target
            self.path_edit.setText(disp)
            loc = TreeLocation(
                int(target.root_id),
                target.folder_id,
                target.folder_rel_path,
                disp,
            )
            self._location = loc
            self._push_nav_history(loc, sidebar=norm_target)
            self._update_nav_buttons()
        else:
            if target != self._active_sidebar:
                self.table_model.clear_played_marks()
            self._active_sidebar = target
            disp = target.display_path or (
                self._collection_name_by_id(int(target.collection_id))
                if target.collection_id is not None
                else "我的合集"
            )
            self.path_edit.setText(disp)
            loc = TreeLocation(None, None, "", disp)
            self._location = loc
            self._push_nav_history(loc, sidebar=target)
            self._update_nav_buttons()

        if target.kind == KIND_RECENT:
            if self._saved_sort_before_recent is None:
                self._saved_sort_before_recent = (self._sort_column, self._sort_asc)
            self._sort_column = "played_at"
            self._sort_asc = False
        else:
            self._leave_recent_sort_if_needed()

        if target.kind == KIND_DUPLICATES:
            self._enter_duplicate_mode()
            return
        if self._dup_mode:
            self._dup_mode = False
            self.dup_banner.setVisible(False)
            self._apply_col_layout(
                "ai" if (self._ai_mode or self._similar_request is not None) else "keyword",
                snapshot_previous=False,
            )
        self._refresh_active_view(from_navigation=True)

    @Slot()
    def _on_import_reaper_shortcuts(self, *, reaper_dir: Path | None = None) -> None:
        resolved_dir = (
            reaper_dir if reaper_dir is not None else self._resolved_reaper_dir()
        )
        ini_path = default_reaper_ini_path(resolved_dir)
        dlg = ReaperShortcutsImportDialog(self.store, ini_path=ini_path, parent=self)
        try:
            if dlg.exec() != QDialog.DialogCode.Accepted or dlg.import_report is None:
                return
            report = dlg.import_report
            should_collapse = dlg.collapse_after_import()
        finally:
            dlg.deleteLater()
        if should_collapse and report.imported_collection_ids:
            collapsed = set(self.folder_tree.collapsed_collection_ids())
            collapsed.update(int(cid) for cid in report.imported_collection_ids)
            self.folder_tree.set_collapsed_collection_ids(sorted(collapsed))
        self.folder_tree.reload(keep_location=self._location, keep_target=self._active_sidebar)
        self._flush_saved_settings()
        total_groups = report.collections_created + report.collections_reused
        self.statusBar().showMessage(
            f"已从 REAPER 导入 {total_groups} 个分组（新增 {report.folders_added} / 更新 {report.folders_updated} 个目录）",
            4500,
        )

    @Slot()
    def _on_create_collection(self) -> None:
        name, ok = QInputDialog.getText(self, "新建合集", "合集名称：")
        if not ok or not name.strip():
            return
        try:
            coll = self.store.create_collection(name.strip())
        except (ValueError, sqlite3.IntegrityError) as exc:
            QMessageBox.warning(self, "无法创建合集", str(exc))
            return
        self.folder_tree.reload(keep_location=self._location, keep_target=self._active_sidebar)
        self.statusBar().showMessage(f"已创建合集：{coll.name}", 2500)

    @Slot(int)
    def _on_rename_collection(self, collection_id: int) -> None:
        colls = {c.id: c for c in self.store.list_collections()}
        old = colls.get(collection_id)
        if old is None:
            return
        name, ok = QInputDialog.getText(self, "重命名合集", "新的合集名称：", text=old.name)
        if not ok or not name.strip():
            return
        new_name = name.strip()
        try:
            self.store.rename_collection(collection_id, new_name)
        except (ValueError, sqlite3.IntegrityError) as exc:
            QMessageBox.warning(self, "无法重命名合集", str(exc))
            return
        if (
            self._active_sidebar is not None
            and self._active_sidebar.kind == KIND_COLLECTION
            and self._active_sidebar.collection_id == collection_id
        ):
            self._active_sidebar = replace(
                self._active_sidebar, display_path=new_name
            )
            self._location = TreeLocation(None, None, "", new_name)
            self.path_edit.setText(new_name)
        updated_hist: list[_NavHistoryEntry] = []
        for entry in self._history:
            if (
                entry.sidebar is not None
                and entry.sidebar.kind == KIND_COLLECTION
                and entry.sidebar.collection_id == collection_id
            ):
                updated_hist.append(
                    _NavHistoryEntry(
                        TreeLocation(None, None, "", new_name),
                        sidebar=replace(entry.sidebar, display_path=new_name),
                    )
                )
            else:
                updated_hist.append(entry)
        self._history = updated_hist
        self._update_nav_buttons()
        self.folder_tree.reload(keep_location=self._location, keep_target=self._active_sidebar)

    @Slot(int)
    def _on_delete_collection(self, collection_id: int) -> None:
        self.store.delete_collection(collection_id)
        was_active = (
            self._active_sidebar is not None
            and self._active_sidebar.collection_id == collection_id
        )
        if was_active:
            was_coll_root = (
                self._active_sidebar is not None
                and self._active_sidebar.kind == KIND_COLLECTION
            )
            self._active_sidebar = None
            if was_coll_root or self._location.root_id is None:
                self._location = TreeLocation(None, None, "", "全部素材")
            self.path_edit.setText(self._location.display_path)
        kept: list[_NavHistoryEntry] = []
        new_idx = self._history_idx
        for idx, entry in enumerate(self._history):
            if (
                entry.sidebar is not None
                and entry.sidebar.collection_id == collection_id
            ):
                if idx <= self._history_idx:
                    new_idx -= 1
                continue
            kept.append(entry)
        if not kept:
            kept = [_NavHistoryEntry(TreeLocation(None, None, "", "全部素材"))]
            new_idx = 0
        else:
            new_idx = max(0, min(new_idx, len(kept) - 1))
        self._history = kept
        self._history_idx = new_idx
        self._update_nav_buttons()
        self.folder_tree.reload(keep_location=self._location, keep_target=self._active_sidebar)
        if was_active:
            self._refresh_active_view(scroll_to_top=True)

    @Slot(int)
    def _on_remove_collection_folder(self, entry_id: int) -> None:
        removed_from_active = False
        if (
            self._active_sidebar is not None
            and self._active_sidebar.kind == KIND_COLLECTION_FOLDER
            and self._active_sidebar.collection_id is not None
        ):
            for cf in self.store.list_collection_folders(
                int(self._active_sidebar.collection_id)
            ):
                if cf.id == int(entry_id):
                    removed_from_active = True
                    break
        self.store.remove_folder_from_collection(entry_id)
        if removed_from_active and self._active_sidebar is not None:
            still_covered = self._collection_covers_location(
                self._active_sidebar.collection_id,
                self._location.root_id,
                self._location.folder_rel_path,
            )
            if not still_covered:
                self._active_sidebar = None
                self._update_nav_buttons()
        self.folder_tree.reload(keep_location=self._location, keep_target=self._active_sidebar)
        self._refresh_dirty_status()
        self._refresh_active_view()

    @Slot(list)
    def _on_roots_reordered(self, root_ids: list) -> None:
        self.store.reorder_roots([int(rid) for rid in root_ids])
        self.folder_tree.reload(keep_location=self._location, keep_target=self._active_sidebar)

    @Slot(list)
    def _on_collections_reordered(self, collection_ids: list) -> None:
        self.store.reorder_collections([int(cid) for cid in collection_ids])
        self.folder_tree.reload(keep_location=self._location, keep_target=self._active_sidebar)

    @Slot(int, int, int)
    def _on_collection_folder_moved(
        self, entry_id: int, target_collection_id: int, target_index: int
    ) -> None:
        was_active_mount = False
        if (
            self._active_sidebar is not None
            and self._active_sidebar.kind == KIND_COLLECTION_FOLDER
            and self._active_sidebar.collection_id is not None
        ):
            cur_rel = str(self._active_sidebar.folder_rel_path or "").strip("/").casefold()
            for cf in self.store.list_collection_folders(
                int(self._active_sidebar.collection_id)
            ):
                if cf.id == int(entry_id):
                    cf_rel = str(cf.folder_rel_path or "").strip("/").casefold()
                    if cf.root_id == self._active_sidebar.root_id and (
                        not cf_rel
                        or cur_rel == cf_rel
                        or cur_rel.startswith(cf_rel + "/")
                    ):
                        was_active_mount = True
                    break

        moved = self.store.move_or_reorder_collection_folder(
            int(entry_id), int(target_collection_id), int(target_index)
        )
        if not moved:
            return
        collapsed = set(self.folder_tree.collapsed_collection_ids())
        layout_changed = int(target_collection_id) in collapsed
        if layout_changed:
            collapsed.discard(int(target_collection_id))
            self.folder_tree.set_collapsed_collection_ids(collapsed)

        if (
            was_active_mount
            and self._active_sidebar is not None
            and self._active_sidebar.kind == KIND_COLLECTION_FOLDER
        ):
            target_cfs = self.store.list_collection_folders(int(target_collection_id))
            matched = next(
                (cf for cf in target_cfs if cf.id == int(entry_id)),
                None,
            )
            if matched is not None:
                self._active_sidebar = replace(
                    self._active_sidebar,
                    collection_id=matched.collection_id,
                )

        self.folder_tree.reload(keep_location=self._location, keep_target=self._active_sidebar)
        if layout_changed:
            self._schedule_save_settings()
        if self._active_sidebar is not None and self._active_sidebar.kind == KIND_COLLECTION:
            self._refresh_active_view()

    @Slot(int, int, object, str, str)
    def _on_add_folder_to_collection(
        self,
        collection_id: int,
        root_id: int,
        folder_id: object,
        rel_path: str,
        label: str,
    ) -> None:
        coll_id = int(collection_id)
        coll_name = ""
        if coll_id <= 0:
            name, ok = QInputDialog.getText(self, "新建并加入合集", "请输入新合集名称：")
            if not ok or not name.strip():
                return
            try:
                coll = self.store.create_collection(name.strip())
            except ValueError as exc:
                QMessageBox.warning(self, "无法创建合集", str(exc))
                return
            coll_id = coll.id
            coll_name = coll.name
        else:
            existing = next((c for c in self.store.list_collections() if c.id == coll_id), None)
            if existing is None:
                return
            coll_name = existing.name
        root = self.store.get_root(root_id)
        clean_label = label.strip() or (Path(rel_path).name if rel_path else (root.label if root else "根目录"))
        fid_int = None if folder_id is None else int(folder_id)
        self.store.add_folder_to_collection(coll_id, root_id, fid_int, rel_path, label=clean_label)
        self.folder_tree.reload(keep_location=self._location, keep_target=self._active_sidebar)
        if self._active_sidebar and self._active_sidebar.collection_id == coll_id:
            self._refresh_active_view()
        self.statusBar().showMessage(f"已将目录「{clean_label}」加入合集「{coll_name}」", 3000)

    @Slot(int, list)
    @Slot(list, int)
    def _on_files_dropped_on_collection(self, a: int | list[int], b: list[int] | int) -> None:
        if isinstance(a, int):
            coll_id, file_ids = a, [int(x) for x in b]  # type: ignore[union-attr]
        else:
            file_ids, coll_id = [int(x) for x in a], int(b)  # type: ignore[arg-type]
        if not file_ids:
            return
        self.store.add_files_to_collection(coll_id, file_ids)
        self.folder_tree.reload(keep_location=self._location, keep_target=self._active_sidebar)
        if self._active_sidebar and self._active_sidebar.collection_id == coll_id:
            self._refresh_active_view()
        self.statusBar().showMessage(f"已将 {len(file_ids)} 个文件加入合集", 2500)

    @Slot(int, list)
    def _on_urls_dropped_on_collection(self, coll_id: int, paths: list[str]) -> None:
        raw_paths = [str(p) for p in paths if str(p or "").strip()]
        if not raw_paths:
            return
        resolved_targets: set[str] = set()
        for p in raw_paths:
            try:
                resolved_targets.add(str(Path(p).resolve()).casefold())
            except (OSError, ValueError):
                try:
                    resolved_targets.add(
                        os.path.normcase(os.path.abspath(p)).casefold()
                    )
                except (OSError, ValueError):
                    continue
        by_path: dict[str, int] = {}
        for r in self.table_view.selected_records():
            try:
                key = str(r.full_path.resolve()).casefold()
            except (OSError, ValueError):
                key = os.path.normcase(str(r.full_path)).casefold()
            by_path[key] = r.id
        matched_ids: list[int] = []
        seen_ids: set[int] = set()
        for key in resolved_targets:
            fid = by_path.get(key)
            if fid is not None and fid not in seen_ids:
                seen_ids.add(fid)
                matched_ids.append(fid)
        if len(matched_ids) < len(resolved_targets):
            for fid in self.store.resolve_file_ids_by_paths(raw_paths):
                if fid not in seen_ids:
                    seen_ids.add(fid)
                    matched_ids.append(fid)
        if matched_ids:
            self._on_files_dropped_on_collection(coll_id, matched_ids)

    @Slot(list)
    def _on_remove_files_from_active_collection(self, file_ids: list[int]) -> None:
        cid = self._active_collection_id()
        if cid is None or not file_ids:
            return
        self.store.remove_files_from_collection(cid, file_ids)
        self.folder_tree.reload(keep_location=self._location, keep_target=self._active_sidebar)
        self._refresh_dirty_status()
        self._refresh_active_view()

    # -- Duplicate Finder (Read-Only Safe) ---------------------------------
    def _leave_duplicate_mode_silently(
        self,
        *,
        target_layout: str | None = None,
        restore_location_ui: bool = True,
    ) -> bool:
        if not self._dup_mode:
            return False
        self._dup_mode = False
        self.dup_banner.setVisible(False)
        if (
            self._active_sidebar is not None
            and self._active_sidebar.kind == KIND_DUPLICATES
        ):
            self._active_sidebar = None
            if (
                self._location.root_id is None
                and self._location.display_path == "重复文件"
            ):
                self._location = TreeLocation(None, None, "", "全部素材")
            if restore_location_ui:
                self.folder_tree.select_location(
                    self._location.root_id, self._location.folder_id
                )
                self.path_edit.setText(self._location.display_path)
                self._update_nav_buttons()
        if target_layout is not None:
            self._apply_col_layout(target_layout, snapshot_previous=False)
        return True

    def _enter_duplicate_mode(self) -> None:
        if not self._dup_mode and self._settings_ready:
            self._snapshot_current_col_layout(self._active_col_layout_mode)
        self._dup_mode = True
        self._similar_request = None
        self._similar_base_resp = None
        self._similar_seed_label = ""
        self._similar_subquery_submitted = ""
        self._pre_similar_snapshot = None
        self._pending_preserve_similar_marks = False
        self._query_gen += 1
        self._ai_search_gen += 1
        self._pending_ai_scroll_top = False
        self._pending_query_scroll_top = False
        self._ai_worker.invalidate(self._ai_search_gen)
        self.ai_audition_seed_btn.setVisible(False)
        self.exclude_same_pkg_btn.setVisible(False)
        self.ai_exit_similar_btn.setVisible(False)
        self._update_search_placeholder()
        self.ai_banner.setVisible(False)
        self.dup_banner.setVisible(True)
        self.table_view.set_ai_columns_visible(True)
        self.dup_mode_name_btn.setChecked(self._dup_scan_mode == "name_duration")
        self.dup_mode_exact_btn.setChecked(self._dup_scan_mode == "exact")
        self._load_duplicate_table(scroll_to_top=True)

    @Slot()
    def _exit_duplicate_mode(self) -> None:
        target_layout = (
            "ai"
            if (self._ai_mode or self._similar_request is not None)
            else "keyword"
        )
        self._leave_duplicate_mode_silently(
            target_layout=target_layout, restore_location_ui=True
        )
        self._refresh_active_view(scroll_to_top=True)

    def _set_duplicate_mode(self, mode: str) -> None:
        changed = mode != self._dup_scan_mode
        self._dup_scan_mode = mode
        self.dup_mode_name_btn.setChecked(mode == "name_duration")
        self.dup_mode_exact_btn.setChecked(mode == "exact")
        if self._dup_mode:
            if changed:
                self.table_model.clear_played_marks()
            self._load_duplicate_table(scroll_to_top=changed)

    def _load_duplicate_table(self, *, scroll_to_top: bool = False) -> None:
        rows = self.store.list_duplicate_rows(mode=self._dup_scan_mode, include_hidden=True)
        self.table_model.apply_duplicate_results(rows)
        self._sync_sort_indicator("hit_reason", True)
        if scroll_to_top:
            self.table_view.scrollToTop()
        if not rows and self._current_file is not None:
            self._clear_current_file(stop_playback=True)
        groups, _tot, redundant, wasted = self.store.duplicate_summary(mode=self._dup_scan_mode)
        self.count_label.setText(f"{len(rows):,} 条")
        self.status_view.setText(f"重复项: {groups:,} 组 / {len(rows):,} 条")
        mode_zh = "同源多格式" if self._dup_scan_mode == "name_duration" else "完全字节重复"
        if groups == 0:
            self.dup_banner_label.setText(
                f"当前「{mode_zh}」暂无扫描结果，点击右侧「开始查重」（只读分析，绝不删文件）"
            )
        else:
            mb = wasted / (1024.0 * 1024.0)
            self.dup_banner_label.setText(
                f"「{mode_zh}」共 {groups:,} 组 · {redundant:,} 个可隐藏冗余副本（约 {mb:.1f} MB）"
            )

    @Slot()
    def _toggle_duplicate_scan(self) -> None:
        if self._closing:
            return
        if self._dup_thread is not None and self._dup_thread.is_alive():
            if self._dup_scanner is not None:
                if self._dup_scanner.is_paused:
                    self._dup_scanner.resume()
                    self.dup_scan_btn.setText("暂停查重")
                else:
                    self._dup_scanner.pause()
                    self.dup_scan_btn.setText("继续查重")
            return

        self._dup_run_token += 1
        token = self._dup_run_token
        scanner = DuplicateScanner(self.store.db_path)
        self._dup_scanner = scanner
        mode = self._dup_scan_mode
        self.dup_scan_btn.setText("暂停查重")
        self.dup_banner_label.setText("正在后台执行只读查重扫描…")

        def _emit_dup_progress(p: DuplicateProgress) -> None:
            if self._closing_event.is_set():
                return
            try:
                self._dup_signals.progress.emit(p, token)
            except RuntimeError:
                pass

        def run_dup() -> None:
            try:
                rep = scanner.scan(mode=mode, on_progress=_emit_dup_progress)
                if not self._closing_event.is_set():
                    try:
                        self._dup_signals.done.emit(rep, token)
                    except RuntimeError:
                        pass
            except Exception as exc:
                if not self._closing_event.is_set():
                    try:
                        self._dup_signals.failed.emit(str(exc), token)
                    except RuntimeError:
                        pass

        self._dup_thread = threading.Thread(target=run_dup, daemon=True)
        self._dup_thread.start()

    @Slot(object, int)
    def _on_dup_scan_progress(
        self, p: DuplicateProgress, run_token: int | None = None
    ) -> None:
        if self._closing or not self._dup_mode:
            return
        if run_token is not None and run_token != self._dup_run_token:
            return
        if p.stage == "paused":
            self.dup_banner_label.setText(p.message or "查重已暂停")
            return
        self.dup_banner_label.setText(
            f"查重中：{p.scanned:,}/{p.total:,} · 发现 {p.groups_found:,} 组"
        )

    @Slot(object, int)
    def _on_dup_scan_done(
        self, report: DuplicateScanReport, run_token: int | None = None
    ) -> None:
        if self._closing:
            return
        if run_token is not None and run_token != self._dup_run_token:
            return
        self.dup_scan_btn.setText("开始查重")
        self.folder_tree.refresh_quick_counts()
        if self._dup_mode:
            self._load_duplicate_table()
        mb = report.reclaimable_bytes / (1024.0 * 1024.0)
        self.statusBar().showMessage(
            f"查重完成：发现 {report.groups_found:,} 组重复 · 可隐藏副本 {report.redundant_files:,} 条（约 {mb:.1f} MB）",
            4500,
        )

    @Slot(str, int)
    def _on_dup_scan_failed(
        self, message: str, run_token: int | None = None
    ) -> None:
        if self._closing:
            return
        if run_token is not None and run_token != self._dup_run_token:
            return
        self.dup_scan_btn.setText("开始查重")
        self.dup_banner_label.setText(f"查重失败：{message}")

    @Slot(int, int)
    def _on_set_duplicate_primary(self, group_id: int, file_id: int) -> None:
        self.store.set_duplicate_primary(group_id, file_id)
        if self._dup_mode:
            self._load_duplicate_table()

    @Slot(list)
    def _on_hide_duplicates(self, file_ids: list[int]) -> None:
        n = self.store.hide_files(file_ids, reason="duplicate")
        if self._dup_mode:
            self._load_duplicate_table()
        self.statusBar().showMessage(f"已在库中隐藏 {n} 个副本（磁盘原文件未动）", 3000)

    @Slot()
    def _on_hide_all_non_primary(self) -> None:
        n = self.store.hide_all_non_primary_duplicates(self._dup_scan_mode)
        if self._dup_mode:
            self._load_duplicate_table()
        self.statusBar().showMessage(f"已隐藏全部 {n:,} 个非主版本副本（磁盘原文件完好）", 3500)

    @Slot()
    def _on_unhide_all_duplicates(self) -> None:
        n = self.store.unhide_files()
        if self._dup_mode:
            self._load_duplicate_table()
        else:
            self._refresh_active_view()
        self.statusBar().showMessage(f"已恢复显示 {n:,} 个已隐藏副本", 3000)

    # -- Offline Drives & Root Relocation ----------------------------------
    @Slot()
    @Slot(object)
    @Slot(object, str)
    def _refresh_online_now(self, root_id: object = None, rel_path: str = "") -> None:
        if self._closing:
            return
        rid = None if root_id is None else int(root_id)
        rp = str(rel_path or "").strip("/")
        if rp:
            scope_label = Path(rp).name or rp
        elif rid is not None:
            root = self.store.get_root(rid)
            scope_label = root.label if root is not None else f"根目录 #{rid}"
        else:
            scope_label = "全部目录"

        accepted = self._online_worker.submit_manual(rid, rp, scope_label)
        if not accepted:
            self.statusBar().showMessage(f"正在后台刷新在线状态（{scope_label}），请稍候…", 2500)
            return
        self.statusBar().showMessage(f"正在后台刷新在线状态：{scope_label}…", 0)

    @Slot(bool, bool, str)
    def _on_manual_online_refresh_finished(
        self, changed: bool, cancelled: bool, scope_label: str
    ) -> None:
        if self._closing or cancelled:
            return
        self.folder_tree.reload(keep_location=self._location, keep_target=self._active_sidebar)
        self._refresh_dirty_status()
        if changed:
            self._refresh_active_view()
        label_part = f"（{scope_label}）" if scope_label else ""
        suffix = "，发现状态变化" if changed else "，状态无变化"
        self.statusBar().showMessage(f"已刷新在线状态{label_part}{suffix}", 3000)

    @Slot(int, int, int, int)
    def _on_quick_counts_ready(
        self, total: int, fav: int, recent: int, dup_groups: int
    ) -> None:
        if self._closing:
            return
        self.folder_tree.apply_quick_counts(total, fav, recent, dup_groups)

    @Slot(bool)
    def _on_offline_refresh_done(self, changed: bool) -> None:
        if self._closing or not changed:
            return
        self.folder_tree.reload(
            keep_location=self._location, keep_target=self._active_sidebar
        )
        if self.filter_online_cb.isChecked():
            self._refresh_active_view()
        elif self._current_file is not None:
            self._sync_similar_base_meta([self._current_file.id])
            self.table_model.refresh_file_meta([self._current_file.id])

    @Slot()
    def _on_natural_sort_index_ready(self) -> None:
        if self._closing:
            return
        self.table_model.invalidate_id_cache()
        if (
            not self.table_model.is_ai_mode
            and not self.table_model.is_duplicate_mode
            and self.table_model.sort_column
            in ("filename", "rel_path", KEYWORD_RELEVANCE_SORT)
        ):
            self._dispatch_query(scroll_to_top=False)

    @Slot()
    def _schedule_online_check(self) -> None:
        if self._closing:
            return
        self._online_worker.trigger()

    @Slot(bool)
    def _on_online_check_finished(self, changed: bool) -> None:
        if self._closing:
            return
        if not self._startup_online_logged:
            self._startup_online_logged = True
            self._startup_profiler.mark("post_show_online_done")
            self._maybe_flush_startup_profile()
        if changed:
            self.folder_tree.reload(
                keep_location=self._location, keep_target=self._active_sidebar
            )
            self._refresh_active_view()

    def _refresh_current_file_after_relocate(self, root_id: int) -> None:
        if self._current_file is None or self._current_file.root_id != root_id:
            return
        fresh = self.store.get_file(self._current_file.id)
        if fresh is None:
            self._clear_current_file(stop_playback=True)
            return
        self._current_file = fresh
        self.inspector.show_file(
            fresh,
            self.store.get_metadata_fields(fresh.id),
            ai_hit=self.table_model.ai_hit_for(fresh.id),
        )

    @Slot(int)
    def _on_relocate_root(self, root_id: int) -> None:
        root = self.store.get_root(root_id)
        if root is None:
            return
        chosen = QFileDialog.getExistingDirectory(
            self,
            f"重定位根目录：{root.path}",
            str(root.path) if safe_path_exists(root.path) else "",
        )
        if not chosen:
            return
        if not self._cancel_scan_for_root(root_id):
            return
        try:
            updated = self.store.relocate_root(root_id, Path(chosen))
        except (ValueError, FileNotFoundError) as exc:
            QMessageBox.warning(self, "重定位失败", str(exc))
            return
        if self._location.root_id == root_id:
            disp = self._physical_display_path(root_id, self._location.folder_rel_path)
            self._location = TreeLocation(
                root_id,
                self._location.folder_id,
                self._location.folder_rel_path,
                disp,
            )
            self.path_edit.setText(disp)
        if (
            self._active_sidebar is not None
            and self._active_sidebar.kind == KIND_COLLECTION_FOLDER
            and self._active_sidebar.root_id == root_id
        ):
            sb_disp = self._physical_display_path(
                root_id, self._active_sidebar.folder_rel_path
            )
            self._active_sidebar = replace(
                self._active_sidebar, display_path=sb_disp
            )
        updated_hist: list[_NavHistoryEntry] = []
        for entry in self._history:
            loc = entry.location
            sb = entry.sidebar
            if loc.root_id == root_id:
                loc = TreeLocation(
                    root_id,
                    loc.folder_id,
                    loc.folder_rel_path,
                    self._physical_display_path(root_id, loc.folder_rel_path),
                )
            if (
                sb is not None
                and sb.kind == KIND_COLLECTION_FOLDER
                and sb.root_id == root_id
            ):
                sb = replace(
                    sb,
                    display_path=self._physical_display_path(
                        root_id, sb.folder_rel_path
                    ),
                )
            updated_hist.append(_NavHistoryEntry(loc, sidebar=sb))
        self._history = updated_hist
        self._refresh_current_file_after_relocate(root_id)
        self._update_nav_buttons()
        self.folder_tree.reload(keep_location=self._location, keep_target=self._active_sidebar)
        self._refresh_dirty_status()
        self._refresh_active_view()
        self.statusBar().showMessage(f"已将根目录重定位到：{updated.path}", 4000)

    @Slot(int, int)
    def _on_relocate_folder(self, root_id: int, folder_id: int) -> None:
        root = self.store.get_root(root_id)
        folder = self.store.get_folder(folder_id)
        if root is None or folder is None:
            return
        old_rel = str(folder.rel_path or "").strip("/")
        old_full = Path(root.path) / Path(folder.rel_path)
        start_dir = str(
            old_full.parent
            if safe_path_exists(old_full.parent)
            else (Path(root.path) if safe_path_exists(root.path) else Path.home())
        )
        chosen = QFileDialog.getExistingDirectory(
            self,
            f"重定位目录：{old_full}",
            start_dir,
        )
        if not chosen:
            return
        if not self._cancel_scan_for_root(root_id):
            return
        try:
            new_rid, new_fid, new_rel, new_disp = self.store.relocate_folder(
                root_id, folder_id, Path(chosen)
            )
        except (ValueError, FileNotFoundError) as exc:
            QMessageBox.warning(self, "重定位失败", str(exc))
            return

        folder_map = self.store.list_all_folder_paths(new_rid)
        old_cf = old_rel.casefold()

        def _remap(
            cur_rid: int | None, cur_fid: int | None, cur_rel: str
        ) -> tuple[int, int | None, str, str] | None:
            if cur_rid != root_id:
                return None
            cur_clean = str(cur_rel or "").strip("/")
            cur_cf = cur_clean.casefold()
            if cur_fid == folder_id or (old_cf and cur_cf == old_cf):
                return new_rid, new_fid, new_rel, new_disp
            if old_cf and cur_cf.startswith(old_cf + "/"):
                suffix = cur_clean[len(old_rel) + 1 :]
                mapped_rel = f"{new_rel}/{suffix}" if new_rel else suffix
                hit = folder_map.get(mapped_rel.casefold())
                mapped_fid = hit[0] if hit is not None else None
                exact_rel = hit[1] if hit is not None else mapped_rel
                mapped_disp = self._physical_display_path(new_rid, exact_rel)
                return new_rid, mapped_fid, exact_rel, mapped_disp
            return None

        mapped_loc = _remap(
            self._location.root_id,
            self._location.folder_id,
            self._location.folder_rel_path,
        )
        if mapped_loc is not None:
            self._location = TreeLocation(*mapped_loc)
            self.path_edit.setText(mapped_loc[3])
        if (
            self._active_sidebar is not None
            and self._active_sidebar.kind == KIND_COLLECTION_FOLDER
        ):
            mapped_sb = _remap(
                self._active_sidebar.root_id,
                self._active_sidebar.folder_id,
                self._active_sidebar.folder_rel_path,
            )
            if mapped_sb is not None:
                self._active_sidebar = replace(
                    self._active_sidebar,
                    root_id=mapped_sb[0],
                    folder_id=mapped_sb[1],
                    folder_rel_path=mapped_sb[2],
                    display_path=mapped_sb[3],
                )
        updated_hist: list[_NavHistoryEntry] = []
        for entry in self._history:
            loc = entry.location
            sb = entry.sidebar
            ml = _remap(loc.root_id, loc.folder_id, loc.folder_rel_path)
            if ml is not None:
                loc = TreeLocation(*ml)
            if sb is not None and sb.kind == KIND_COLLECTION_FOLDER:
                ms = _remap(sb.root_id, sb.folder_id, sb.folder_rel_path)
                if ms is not None:
                    sb = replace(
                        sb,
                        root_id=ms[0],
                        folder_id=ms[1],
                        folder_rel_path=ms[2],
                        display_path=ms[3],
                    )
            updated_hist.append(_NavHistoryEntry(loc, sidebar=sb))
        self._history = updated_hist
        self._refresh_current_file_after_relocate(root_id)
        self._update_nav_buttons()
        self.folder_tree.reload(keep_location=self._location, keep_target=self._active_sidebar)
        self._refresh_dirty_status()
        self._refresh_active_view()
        self.statusBar().showMessage(f"已将目录重定位到：{new_disp}", 4000)

    @Slot(int, str)
    def _on_ai_search_failed(self, generation: int, message: str) -> None:
        if self._closing or generation != self._ai_search_gen:
            return
        self._pending_ai_scroll_top = False
        self.ai_banner.setVisible(True)
        self.ai_banner_label.setText(f"AI 检索失败：{message}")
        self.status_view.setText("AI 检索异常")

    @Slot()
    def _toggle_ai_indexing(self) -> None:
        if self._closing:
            return
        if self._ai_index_thread is not None and self._ai_index_thread.is_alive():
            if self._ai_indexer is not None:
                if self._ai_indexer.is_paused:
                    self._ai_indexer.resume()
                    self.ai_index_btn.setText("暂停建库")
                else:
                    self._ai_indexer.pause()
                    self.ai_index_btn.setText("继续建库")
            return

        from audiosearch.ai.indexer import VectorIndexer

        self._ai_index_run_token += 1
        token = self._ai_index_run_token
        self._ai_warmup_timer.stop()
        self._ai_warmup_cancel.set()
        self._ai_worker.cancel_warmup()
        indexer = VectorIndexer(
            self.store.db_path,
            profile=self._settings.ai_profile,
            coordinator=self._ai_coordinator,
        )
        self._ai_indexer = indexer
        self.ai_index_btn.setText("暂停建库")
        self.status_ai.setText("AI 建库启动中…")

        def _emit_idx_progress(p: Any) -> None:
            if self._closing_event.is_set():
                return
            try:
                self._ai_index_signals.progress.emit(p, token)
            except RuntimeError:
                pass

        def run_index() -> None:
            try:
                report = indexer.run(on_progress=_emit_idx_progress)
                if not self._closing_event.is_set():
                    try:
                        self._ai_index_signals.done.emit(report, token)
                    except RuntimeError:
                        pass
            except Exception as exc:
                try:
                    import traceback
                    from datetime import datetime

                    log_path = self.store.db_path.parent / "logs" / "browser-crash.log"
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    ts = datetime.now().isoformat(timespec="seconds")
                    with log_path.open("a", encoding="utf-8") as fh:
                        fh.write(f"\n[{ts}] AI indexing failed\n")
                        traceback.print_exception(type(exc), exc, exc.__traceback__, file=fh)
                except OSError:
                    pass
                if not self._closing_event.is_set():
                    try:
                        self._ai_index_signals.failed.emit(str(exc), token)
                    except RuntimeError:
                        pass

        self._ai_index_thread = threading.Thread(target=run_index, daemon=True)
        self._ai_index_thread.start()

    @Slot()
    def _on_analyze_timer(self) -> None:
        if self._closing:
            return
        if self._scan_thread is not None and self._scan_thread.is_alive():
            return
        self._db_worker.enqueue_analyze(force=False)

    @Slot(object, int)
    def _on_ai_index_progress(
        self, p: Any, run_token: int | None = None
    ) -> None:
        if self._closing:
            return
        if run_token is not None and run_token != self._ai_index_run_token:
            return
        if p.phase == "prepare":
            if p.status == "paused":
                self.status_ai.setText(p.message or "AI 建库已暂停（准备阶段）")
            else:
                self.status_ai.setText(p.message or "AI 建库准备中…")
            return
        total = max(1, 2 * int(p.total_files))
        pct = min(100, int(round(((p.text_done + p.audio_done) / total) * 100.0)))
        if p.status == "paused":
            self.status_ai.setText(f"AI 建库已暂停 {pct}%")
            return
        rate = f" · {p.items_per_sec:.0f}/s" if p.items_per_sec >= 1.0 else ""
        self.status_ai.setText(
            f"AI 建库中 {pct}% (文本 {p.text_done:,}/{p.total_files:,} · 声波 {p.audio_done:,}/{p.total_files:,}{rate})"
        )

    @Slot(object, int)
    def _on_ai_index_done(
        self, report: Any, run_token: int | None = None
    ) -> None:
        if self._closing:
            return
        if run_token is not None and run_token != self._ai_index_run_token:
            return
        self.ai_index_btn.setText("AI 建库")
        self._refresh_ai_coverage()
        if self._ai_mode and self._similar_request is None and not self.search_input.text().strip():
            self._update_ai_banner_idle()
        self.statusBar().showMessage(
            f"AI 建库结束（新增文本 {report.encoded_text:,}、声波 {report.encoded_audio:,}，耗时 {report.elapsed_seconds:.1f}s）",
            4500,
        )

    @Slot(str, int)
    def _on_ai_index_failed(
        self, message: str, run_token: int | None = None
    ) -> None:
        if self._closing:
            return
        if run_token is not None and run_token != self._ai_index_run_token:
            return
        self.ai_index_btn.setText("AI 建库")
        lines = [line.strip() for line in str(message).splitlines() if line.strip()]
        summary = lines[0] if lines else "未知错误"
        if len(summary) > 96:
            summary = summary[:95] + "…"
        self.status_ai.setText(f"AI 建库失败: {summary}")
        self.status_ai.setToolTip(
            f"AI 建库失败：\n{message}\n\n完整堆栈已写入 logs/browser-crash.log"
        )

    def _extract_drop_targets(self, event: QDragEnterEvent | QDragMoveEvent | QDropEvent) -> tuple[Path | None, Path | None]:
        mime = event.mimeData()
        if mime is None or mime.hasFormat(FILE_IDS_MIME):
            return (None, None)
        src = event.source()
        if src is not None and (src is self or self.isAncestorOf(src)):
            return (None, None)
        if not mime.hasUrls():
            return (None, None)
        first_media: Path | None = None
        first_dir: Path | None = None
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            local = Path(url.toLocalFile())
            if not safe_path_exists(local):
                continue
            if first_media is None and local.is_file() and is_supported_reference_media(local):
                first_media = local
            elif first_dir is None and local.is_dir():
                first_dir = local
        return (first_media, first_dir)

    def _try_paste_reference_media(self, *, in_text_input: bool) -> bool:
        cb = QGuiApplication.clipboard()
        if cb is None:
            return False
        mime = cb.mimeData()
        if mime is None:
            return False
        if mime.hasUrls():
            for url in mime.urls():
                if not url.isLocalFile():
                    continue
                local = Path(url.toLocalFile())
                if local.is_file() and is_supported_reference_media(local) and safe_path_exists(local):
                    self._start_find_similar_external(local, load_waveform=True)
                    return True
        if not in_text_input and mime.hasText():
            raw = mime.text().strip().strip('"')
            if raw and "\n" not in raw and "\r" not in raw:
                cand = Path(raw)
                if cand.is_file() and is_supported_reference_media(cand) and safe_path_exists(cand):
                    self._start_find_similar_external(cand, load_waveform=True)
                    return True
        return False

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        media, folder = self._extract_drop_targets(event)
        self._cached_drop_targets = (media, folder)
        if media is not None:
            event.acceptProposedAction()
            self.statusBar().showMessage(f"松开以「{media.name}」找同类 (AI)", 3000)
            return
        if folder is not None:
            event.acceptProposedAction()
            self.statusBar().showMessage(f"松开添加文件夹「{folder.name}」到素材库", 3000)
            return
        event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:  # noqa: N802
        media, folder = self._cached_drop_targets
        if media is not None or folder is not None:
            event.acceptProposedAction()
            return
        event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:  # noqa: N802
        self._cached_drop_targets = (None, None)
        event.accept()

    def _confirm_and_add_dropped_folder(self, folder: Path) -> None:
        if self._closing:
            return
        reply = QMessageBox.question(
            self,
            "添加文件夹到素材库",
            f"是否将以下文件夹添加到素材库并开始扫描？\n{folder}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.add_and_scan_root(folder)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        media, folder = self._extract_drop_targets(event)
        self._cached_drop_targets = (None, None)
        if media is not None:
            event.acceptProposedAction()
            self._start_find_similar_external(media, load_waveform=True)
            return
        if folder is not None:
            event.acceptProposedAction()
            QTimer.singleShot(
                0, lambda f=folder: self._confirm_and_add_dropped_folder(f)
            )
            return
        event.ignore()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        self._startup_profiler.mark("window_show")
        if self._use_native_frameless and not self._win32_frame_applied:
            self._win32_frame_applied = True
            apply_win32_frameless_style(self)
        if hasattr(self, "title_bar"):
            self.title_bar.set_maximized(self.isMaximized())

    def nativeEvent(self, event_type, message):  # noqa: N802
        if getattr(self, "_closing", False):
            return super().nativeEvent(event_type, message)
        if self._use_native_frameless and hasattr(self, "title_bar"):
            res = handle_win32_native_event(self, self.title_bar, event_type, message)
            if res is not None:
                return res
        return super().nativeEvent(event_type, message)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        if getattr(self, "_settings_ready", False):
            self._schedule_save_settings()

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            if hasattr(self, "title_bar"):
                self.title_bar.set_maximized(self.isMaximized())
            if getattr(self, "_settings_ready", False):
                self._schedule_save_settings()

    def _register_background_thread(self, thread: threading.Thread) -> None:
        self._external_worker_threads = [
            th for th in self._external_worker_threads if th.is_alive()
        ]
        self._external_worker_threads.append(thread)

    def _active_write_back_threads(self) -> list[threading.Thread]:
        """Return live R5 metadata write-back or undo threads (excludes read-only preview)."""
        return [
            th
            for th in self._external_worker_threads
            if th.is_alive() and th.name in ("WhistleWriteBack", "WhistleUndoWriteBack")
        ]

    # -- Shutdown ----------------------------------------------------------
    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self._closing:
            event.accept()
            return
        if self._active_write_back_threads():
            event.ignore()
            self.statusBar().showMessage(
                "正在执行元数据写回或撤销，请等待当前操作完成后再关闭窗口。",
                5000,
            )
            return
        self._closing = True
        self._closing_event.set()

        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        for timer in (
            self._search_timer,
            self._history_record_timer,
            self._zoom_timer,
            self._reaper_timer,
            self._reaper_req_timer,
            self._online_timer,
            self._analyze_timer,
            self._save_settings_timer,
            self._ai_warmup_timer,
            self._silent_update_timer,
            self._silent_video_timer,
        ):
            timer.stop()

        self._publish_whistle_presence(alive=False)

        self._ai_warmup_cancel.set()
        self._ai_worker.cancel_warmup()

        # Persist user edits & window geometry before hiding the window.
        self.inspector.flush_pending_note()
        self._flush_saved_settings()
        self._settings_ready = False

        # Hide window and abort audio output immediately so Windows never ghosts the UI.
        inspector_threads = self.inspector.begin_shutdown()
        self.hide()
        self.audition.close()

        # Phase 1: broadcast non-blocking cancellation to every background subsystem.
        if self._scanner is not None:
            self._scanner.cancel()
        err_retry_scanner = self._error_retry_scanner
        if err_retry_scanner is not None:
            err_retry_scanner.cancel()
        if self._dup_scanner is not None:
            self._dup_scanner.cancel()
        if self._ai_indexer is not None:
            self._ai_indexer.cancel()
        agent_ipc_thread = (
            self._agent_ipc_server.begin_shutdown()
            if self._agent_ipc_server is not None
            else None
        )
        query_thread = self._query_worker.begin_shutdown()
        peak_thread = self._peak_worker.begin_shutdown()
        online_thread = self._online_worker.begin_shutdown()
        db_thread = self._db_worker.begin_shutdown()
        table_threads = self.table_model.begin_shutdown()
        thumb_threads = self.thumbnail_manager.begin_shutdown()
        protected_write_tids: set[int] = {
            int(th.ident)
            for th in self._active_write_back_threads()
            if th.ident is not None
        }
        self.store.interrupt_all(skip_thread_ids=protected_write_tids or None)
        with self._ai_init_lock:
            idx_for_interrupt = self._ai_index
        if (
            self._ai_owns_index
            and idx_for_interrupt is not None
            and hasattr(idx_for_interrupt, "interrupt_all")
        ):
            idx_for_interrupt.interrupt_all()

        # Phase 2: stop & join embedded IPC first before closing AI engine/index/store.
        deadline = time.monotonic() + 0.5
        if agent_ipc_thread is not None and agent_ipc_thread.is_alive():
            rem = max(0.0, deadline - time.monotonic())
            agent_ipc_thread.join(timeout=rem)

        ipc_lingering = bool(agent_ipc_thread is not None and agent_ipc_thread.is_alive())
        with self._ai_init_lock:
            engine_to_close = (
                self._ai_engine if (self._ai_owns_engine and not ipc_lingering) else None
            )
        ai_worker_thread = self._ai_worker.begin_shutdown(engine_to_close=engine_to_close)

        fast_candidates = [
            *table_threads,
            *thumb_threads,
            *inspector_threads,
            query_thread,
            peak_thread,
            online_thread,
            db_thread,
            self._scan_thread,
            self._error_retry_thread,
            self._dup_thread,
            self._ai_index_thread,
            self._ai_prune_thread,
            self._update_thread,
            *self._external_worker_threads,
            agent_ipc_thread,
        ]
        seen_threads: set[int] = set()
        fast_threads: list[threading.Thread] = []
        for th in fast_candidates:
            if th is not None and id(th) not in seen_threads:
                seen_threads.add(id(th))
                fast_threads.append(th)

        for th in fast_threads:
            if th.is_alive():
                rem = max(0.0, deadline - time.monotonic())
                th.join(timeout=rem)

        if ai_worker_thread is not None and ai_worker_thread.is_alive():
            rem = max(0.0, deadline - time.monotonic())
            ai_worker_thread.join(timeout=rem)

        # Defense-in-depth: wait gracefully for any unexpected R5 write-back/undo thread.
        write_grace_deadline = time.monotonic() + 1.5
        for th in self._active_write_back_threads():
            if th.is_alive():
                rem = max(0.0, write_grace_deadline - time.monotonic())
                th.join(timeout=rem)

        active_write_tids: set[int] = {
            int(th.ident)
            for th in self._active_write_back_threads()
            if th.ident is not None
        }
        all_threads = list(fast_threads)
        if ai_worker_thread is not None and id(ai_worker_thread) not in seen_threads:
            all_threads.append(ai_worker_thread)
        lingering_tids: set[int] = {
            int(th.ident)
            for th in all_threads
            if th.is_alive()
            and th.ident is not None
            and int(th.ident) not in active_write_tids
        }
        skip_close_tids = lingering_tids | active_write_tids
        self._has_lingering_workers = bool(lingering_tids) and not active_write_tids

        # Phase 3: close shared AI encoders & SQLite connections safely.
        ai_threads_lingering = any(
            th is not None and th.is_alive()
            for th in (agent_ipc_thread, self._ai_index_thread, ai_worker_thread)
        )
        if not ai_threads_lingering:
            self._ai_coordinator.close_all()

        with self._ai_init_lock:
            idx_to_close = self._ai_index
        if self._ai_owns_index and idx_to_close is not None and hasattr(idx_to_close, "close"):
            try:
                idx_to_close.close(skip_thread_ids=skip_close_tids)
            except TypeError:
                if not skip_close_tids:
                    idx_to_close.close()
        self.store.close(skip_thread_ids=skip_close_tids)

        event.accept()
        super().closeEvent(event)

    # -- R5a: Metadata Editing, UCS & Safe Write-Back ----------------------
    def _refresh_dirty_status(self) -> None:
        count = self.store.dirty_file_count()
        self.write_back_btn.setText(f"待写回: {count:,}")
        self.write_back_btn.setVisible(count > 0)

    def _refresh_after_metadata_change(self, file_ids: list[int] | None = None) -> None:
        self._refresh_dirty_status()
        if file_ids:
            id_set = set(int(x) for x in file_ids)
            self._sync_similar_base_meta(id_set)
            self.table_model.refresh_file_meta(id_set)
            if self._current_file is not None and self._current_file.id in file_ids:
                fresh = self.store.get_file(self._current_file.id)
                if fresh is not None:
                    self._current_file = fresh
                    self.inspector.show_file(
                        fresh,
                        self.store.get_metadata_fields(fresh.id),
                        ai_hit=self.table_model.ai_hit_for(fresh.id),
                    )
            return
        self._refresh_active_view()
        if self._current_file is not None:
            fresh = self.store.get_file(self._current_file.id)
            if fresh is not None:
                self._current_file = fresh
                self.inspector.show_file(
                    fresh,
                    self.store.get_metadata_fields(fresh.id),
                    ai_hit=self.table_model.ai_hit_for(fresh.id),
                )

    @Slot(int, str, str)
    def _on_inline_metadata_edited(self, file_id: int, field_key: str, new_value: str) -> None:
        self.store.update_file_metadata(file_id, {field_key: new_value}, source="user")
        self._refresh_after_metadata_change([file_id])
        self.statusBar().showMessage("已保存到工具库并标记「待写回」（源文件尚未改动）", 3000)

    @Slot(list)
    def _on_edit_metadata_requested(self, file_ids: list[int]) -> None:
        ids = self.store.filter_non_video_file_ids([int(x) for x in file_ids])
        if not ids:
            self.statusBar().showMessage("视频文件暂不支持元数据编辑", 3000)
            return
        dlg = MetadataEditorDialog(self.store, ids, parent=self)
        dlg.metadataSaved.connect(lambda changed: self._refresh_after_metadata_change(changed))
        try:
            dlg.exec()
        finally:
            dlg.deleteLater()

    @Slot(list)
    def _on_parse_ucs_requested(self, file_ids: list[int]) -> None:
        ids = self.store.filter_non_video_file_ids([int(x) for x in file_ids])
        if not ids:
            self.statusBar().showMessage("视频文件暂不支持 UCS 元数据解析", 3000)
            return
        recs = self.store.get_files_by_ids(ids)
        updated: list[int] = []
        for fid in ids:
            rec = recs.get(fid)
            if rec is None:
                continue
            parsed = parse_ucs_filename(rec.filename)
            if parsed.matched and parsed.fields:
                self.store.update_file_metadata(fid, parsed.fields, source="user")
                updated.append(fid)
        if updated:
            self._refresh_after_metadata_change(updated)
            self.statusBar().showMessage(
                f"已从文件名解析并更新 {len(updated):,} 条 UCS 元数据（仅存工具库）", 3500
            )
        else:
            self.statusBar().showMessage("选中文件名中未检测到可识别的 UCS 规范前缀", 3500)

    def _prepare_files_for_disk_write(
        self,
        file_ids: list[int],
        *,
        wait_timeout: float = _DISK_WRITE_WAIT_TIMEOUT_SEC,
    ) -> None:
        target_set = {int(fid) for fid in file_ids} if file_ids else set()
        target_paths: list[Path] = []
        resolved_all_paths = False
        if target_set:
            try:
                recs = self.store.get_files_by_ids(list(target_set))
                target_paths = [
                    recs[fid].full_path for fid in target_set if fid in recs
                ]
                resolved_all_paths = len(target_paths) == len(target_set)
            except Exception:
                target_paths = []
                resolved_all_paths = False
        audition_fid = getattr(self.audition, "current_file_id", None)
        affects_playback = (
            not resolved_all_paths
            or (self._current_file is not None and self._current_file.id in target_set)
            or (audition_fid is not None and int(audition_fid) in target_set)
        )
        if (
            not affects_playback
            and target_paths
            and not hasattr(self.audition, "current_file_id")
        ):
            cur_checker = getattr(self.audition, "is_current_path_in", None)
            if callable(cur_checker) and cur_checker(target_paths):
                affects_playback = True
        if affects_playback:
            self.audition.stop()
            self._stop_silent_video(reset_pos=True, clear_state=True)
        released = True
        if resolved_all_paths and target_paths:
            waiter = getattr(self.audition, "wait_for_paths", None)
            if callable(waiter):
                released = bool(waiter(target_paths, timeout=wait_timeout))
        else:
            wait_all = getattr(self.audition, "wait_for_all_workers", None)
            if callable(wait_all):
                released = bool(wait_all(timeout=wait_timeout))
            else:
                wait_workers = getattr(self.audition, "wait_for_workers", None)
                if callable(wait_workers):
                    released = bool(wait_workers(timeout=wait_timeout))
                else:
                    waiter = getattr(self.audition, "wait_for_paths", None)
                    if callable(waiter):
                        try:
                            released = bool(waiter(None, timeout=wait_timeout))
                        except TypeError:
                            released = True
        if not released:
            logger.warning(
                "Timed out waiting %.1fs for audition decoder workers to release handles "
                "(resolved_all_paths=%s, target_count=%d)",
                wait_timeout,
                resolved_all_paths,
                len(target_set),
            )
            status_bar_fn = getattr(self, "statusBar", None)
            if callable(status_bar_fn):
                try:
                    sb = status_bar_fn()
                    if sb is not None:
                        sb.showMessage(
                            "等待试听解码线程释放文件句柄超时，将继续尝试磁盘操作",
                            4000,
                        )
                except Exception:
                    pass
        inspector_fid = getattr(self.inspector, "_current_file_id", None)
        if (
            not target_set
            or affects_playback
            or (inspector_fid is not None and int(inspector_fid) in target_set)
        ):
            self.inspector.release_media_handles()
        self._peak_worker.cancel_and_wait(file_ids or None)
        self.thumbnail_manager.wait_for_files(file_ids or None)

    @Slot(list)
    def _on_write_back_requested(self, file_ids: list[int]) -> None:
        ids = self.store.filter_non_video_file_ids([int(x) for x in file_ids])
        if not ids:
            self.statusBar().showMessage("所选文件无待写回修改", 3500)
            return
        dirty_set = set(self.store.dirty_file_ids())
        filtered = [fid for fid in ids if fid in dirty_set]
        if not filtered:
            self.statusBar().showMessage("所选文件无待写回修改", 3500)
            return
        self._open_write_back_dialog(filtered)

    def _open_write_back_dialog(self, file_ids: list[int] | None) -> None:
        dlg = WriteBackDialog(
            self.store,
            file_ids,
            before_disk_write=self._prepare_files_for_disk_write,
            async_preview=True,
            on_worker_started=self._register_background_thread,
            parent=self,
        )
        dlg.libraryChanged.connect(lambda: self._refresh_after_metadata_change(None))
        try:
            dlg.exec()
        finally:
            dlg.deleteLater()

    # -- R5b: AI Enrichment, Batch Rename & CSV Tools ----------------------
    @Slot(object, object)
    def _on_custom_ai_done(self, callback: Any, result: Any) -> None:
        if self._closing:
            return
        if callable(callback):
            callback(result)

    @Slot(object, str)
    def _on_custom_ai_failed(self, callback: Any, message: str) -> None:
        if self._closing:
            return
        if callable(callback):
            callback(message)

    @Slot(list)
    def _on_ai_enrich_requested(self, file_ids: list[int]) -> None:
        ids = self.store.filter_non_video_file_ids([int(x) for x in file_ids])
        if not ids:
            self.statusBar().showMessage("视频文件暂不支持 AI 元数据增强", 3000)
            return
        idx = self._ensure_ai_index()
        dlg = AiEnrichDialog(
            self.store,
            ids,
            run_ai_job=self._ai_worker.run_custom,
            ai_index=idx,
            ai_engine_provider=self._ensure_ai_engine,
            parent_cancel_event=self._closing_event,
            parent=self,
        )
        dlg.metadataSaved.connect(lambda changed: self._refresh_after_metadata_change(changed))
        try:
            dlg.exec()
        finally:
            dlg.deleteLater()

    @Slot(list)
    def _on_batch_rename_requested(self, file_ids: list[int]) -> None:
        ids = [int(x) for x in file_ids]
        if not ids:
            return
        dlg = BatchRenameDialog(
            self.store,
            ids,
            before_disk_rename=self._prepare_files_for_disk_write,
            parent=self,
        )
        dlg.libraryChanged.connect(lambda: self._refresh_after_metadata_change(None))
        try:
            dlg.exec()
        finally:
            dlg.deleteLater()

    @Slot(list)
    def _on_csv_metadata_requested(self, file_ids: list[int]) -> None:
        ids = [int(x) for x in file_ids]
        dlg = CsvMetadataDialog(self.store, ids, parent=self)
        dlg.libraryChanged.connect(lambda: self._refresh_after_metadata_change(None))
        try:
            dlg.exec()
        finally:
            dlg.deleteLater()


def _fmt_clock(seconds: float) -> str:
    try:
        val = float(seconds)
    except (TypeError, ValueError):
        return "0:00.000"
    if not math.isfinite(val) or val <= 0.0:
        return "0:00.000"
    total_ms = int(round(val * 1000.0))
    total_sec, ms = divmod(total_ms, 1000)
    mins, sec = divmod(total_sec, 60)
    return f"{mins}:{sec:02d}.{ms:03d}"


def _fmt_short_clock(seconds: float) -> str:
    try:
        val = float(seconds)
    except (TypeError, ValueError):
        return "0:00"
    if not math.isfinite(val) or val <= 0.0:
        return "0:00"
    total_sec = int(round(val))
    mins, sec = divmod(total_sec, 60)
    return f"{mins}:{sec:02d}"


def create_app(argv: list[str] | None = None) -> QApplication:
    from audiosearch.browser.runtime_paths import resolve_app_icon_path

    app = QApplication.instance()
    if app is None:
        app = QApplication(argv or [])
    app.setApplicationName("Whistle")
    app.setApplicationDisplayName("Whistle")
    apply_theme(app)
    icon_path = resolve_app_icon_path()
    if icon_path is not None:
        icon = QIcon(str(icon_path))
        if not icon.isNull():
            app.setWindowIcon(icon)
    return app
