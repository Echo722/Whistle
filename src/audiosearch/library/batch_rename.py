"""R5b template-driven batch file renaming with collision resolution & two-phase swap-safe Undo."""

from __future__ import annotations

import json
import os
import re
import stat
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from audiosearch.fs_paths import (
    safe_access,
    safe_open,
    safe_rename,
    safe_replace,
    safe_stat,
    safe_unlink,
)
from audiosearch.library.schema import open_connection
from audiosearch.library.store import FileRecord, LibraryStore, safe_path_exists

RENAME_PRESETS: tuple[tuple[str, str], ...] = (
    ("UCS 标准（含序号）", "{CatID}_{FXName}_{Designer}_{Library}_{Index:02d}"),
    ("UCS 简洁", "{CatID}_{FXName}_{Index:02d}"),
    ("分类前缀 + 原文件名", "{CatID}_{OrigName}"),
    ("素材库 + 原名 + 序号", "{Library}_{OrigName}_{Index:03d}"),
)

PLACEHOLDER_HELP: tuple[tuple[str, str], ...] = (
    ("{CatID}", "UCS 编号"),
    ("{Category}", "主分类"),
    ("{SubCategory}", "子分类"),
    ("{FXName}", "音效名称"),
    ("{Description}", "描述"),
    ("{Designer}", "设计师"),
    ("{Library}", "素材库"),
    ("{Notes}", "备注"),
    ("{OrigName}", "原文件名(不含扩展名)"),
    ("{Folder}", "直接父目录"),
    ("{Ext}", "扩展名"),
    ("{Index:02d}", "两位序号(01,02...)"),
)

_WINDOWS_ILLEGAL_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z0-9_]+)(?::([^}]*))?\}")


@dataclass(frozen=True, slots=True)
class RenamePreviewItem:
    file_id: int
    old_path: Path
    new_path: Path
    old_filename: str
    new_filename: str
    old_rel_path: str
    new_rel_path: str
    status: str  # "ready" | "unchanged" | "conflict" | "skipped"
    reason: str = ""


@dataclass(frozen=True, slots=True)
class RenamePreview:
    items: tuple[RenamePreviewItem, ...]
    ready_count: int
    conflict_count: int
    skipped_count: int


@dataclass(frozen=True, slots=True)
class RenameOutcome:
    file_id: int
    old_filename: str
    new_filename: str
    success: bool
    message: str


@dataclass(frozen=True, slots=True)
class RenameBatchResult:
    batch_id: str
    status: str  # "committed" | "conflict" | "empty" | "failed"
    manifest_path: str
    renamed: tuple[RenameOutcome, ...]
    failed: tuple[RenameOutcome, ...]
    skipped: tuple[RenamePreviewItem, ...]


@dataclass(frozen=True, slots=True)
class UndoRenameResult:
    batch_id: str
    status: str
    restored: tuple[RenameOutcome, ...]
    failed: tuple[RenameOutcome, ...]


def sanitize_filename_stem(raw: str, *, space_mode: str = "keep") -> str:
    """Sanitize a rendered stem for Windows filesystems while preserving readable separators."""
    text = str(raw or "")
    text = _WINDOWS_ILLEGAL_RE.sub("_", text)
    if space_mode == "underscore":
        text = re.sub(r"\s+", "_", text)
    elif space_mode == "camel":
        words = [w for w in re.split(r"\s+", text) if w]
        text = "".join(w[:1].upper() + w[1:] if len(w) > 1 else w.upper() for w in words)
    else:
        text = re.sub(r"\s+", " ", text)

    text = re.sub(r"[_\s]*_[_\s]*", "_", text)
    text = text.strip(" ._")
    if len(text) > 180:
        text = text[:180].rstrip(" ._")
    if text.split(".", 1)[0].rstrip(" ").upper() in _WINDOWS_RESERVED:
        text = f"_{text}"
    return text


def render_rename_template(
    template: str,
    *,
    canonical: dict[str, str],
    rec: FileRecord,
    index: int,
    space_mode: str = "keep",
) -> str:
    """Render filename (preserving original suffix) from a placeholder template."""
    orig_p = Path(rec.filename)
    orig_stem = orig_p.stem
    ext_suffix = orig_p.suffix
    parent_rel = Path(rec.rel_path).parent
    folder_name = parent_rel.name if str(parent_rel) not in ("", ".") else ""

    values: dict[str, Any] = {
        "catid": canonical.get("cat_id", ""),
        "category": canonical.get("category", ""),
        "subcategory": canonical.get("subcategory", ""),
        "fxname": canonical.get("fx_name", "") or canonical.get("description", ""),
        "description": canonical.get("description", "") or canonical.get("fx_name", ""),
        "designer": canonical.get("designer", ""),
        "creatorid": canonical.get("designer", ""),
        "library": canonical.get("library", "") or rec.package,
        "sourceid": canonical.get("library", "") or rec.package,
        "package": rec.package,
        "notes": canonical.get("notes", ""),
        "origname": orig_stem,
        "stem": orig_stem,
        "folder": folder_name,
        "ext": ext_suffix.lstrip("."),
        "index": int(index),
    }

    def _sub(match: re.Match[str]) -> str:
        key = match.group(1).casefold()
        fmt = match.group(2)
        if key not in values:
            return match.group(0)
        val = values[key]
        if key == "index" and fmt:
            try:
                return format(int(val), fmt)
            except ValueError:
                return str(val)
        return str(val or "")

    rendered = _PLACEHOLDER_RE.sub(_sub, template.strip())
    # Clean leftover empty separator segments caused by missing fields (e.g., "_FX_" -> "FX").
    stem = sanitize_filename_stem(rendered, space_mode=space_mode)
    if not stem:
        return ""
    return f"{stem}{ext_suffix}"


def _build_rel_path(old_rel_path: str, new_filename: str) -> str:
    parent = Path(old_rel_path).parent
    if str(parent) in ("", "."):
        return new_filename
    return f"{parent.as_posix()}/{new_filename}"


def _can_write_file(path: Path) -> bool:
    try:
        st = safe_stat(path)
        return (
            stat.S_ISREG(st.st_mode)
            and bool(st.st_mode & stat.S_IWRITE)
            and safe_access(path, os.W_OK)
        )
    except OSError:
        return False


def _validate_target_path_length(candidate_path: Path, candidate_name: str) -> str | None:
    if len(candidate_name) > 255:
        return "目标文件名超过 255 字符上限"
    if os.name == "nt":
        path_str = str(candidate_path)
        if len(path_str) >= 32000:
            return "目标完整路径长度超过 Windows 扩展路径上限"
    return None


def _parent_rel_dir(rel_path: str) -> str:
    parent = Path(rel_path).parent
    if str(parent) in ("", "."):
        return ""
    return parent.as_posix().strip("/")


_WIN_REPLACE_BACKOFFS = (0.02, 0.04, 0.06, 0.08, 0.10)


def _replace_file_atomic(src: Path, dst: Path) -> None:
    if os.name != "nt":
        safe_replace(src, dst)
        return
    for delay in _WIN_REPLACE_BACKOFFS:
        try:
            safe_replace(src, dst)
            return
        except OSError as exc:
            winerr = getattr(exc, "winerror", None)
            if not isinstance(exc, PermissionError) and winerr not in (5, 32):
                raise
            time.sleep(delay)
    safe_replace(src, dst)


def _write_manifest_atomic(manifest_path: Path, data: dict[str, Any]) -> None:
    tmp = manifest_path.with_name(f".{manifest_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    raw = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    try:
        with safe_open(tmp, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        _replace_file_atomic(tmp, manifest_path)
    except Exception:
        safe_unlink(tmp, missing_ok=True)
        raise


def _ensure_no_dangling_tx(store: LibraryStore) -> None:
    """Ensure the store's active thread connection has no dangling uncommitted transaction."""
    try:
        conn = store._conn()
        if conn.in_transaction:
            conn.rollback()
    except Exception:
        pass


def _read_persisted_rename_batch_status(db_path: Path, batch_id: str) -> str | None:
    """Inspect persisted ``rename_batches.status`` via an independent read-only connection."""
    ro_conn = open_connection(db_path, read_only=True)
    try:
        row = ro_conn.execute(
            "SELECT status FROM rename_batches WHERE batch_id = ?",
            (batch_id,),
        ).fetchone()
        return None if row is None else str(row["status"])
    finally:
        ro_conn.close()


def _manifest_file_exists(manifest_path: Path) -> bool:
    try:
        return safe_path_exists(manifest_path) and manifest_path.is_file()
    except OSError:
        return False


def build_rename_preview(
    store: LibraryStore,
    file_ids: list[int],
    template: str,
    *,
    space_mode: str = "keep",
    collision_policy: str = "error",  # "error" | "auto_suffix"
    start_index: int = 1,
) -> RenamePreview:
    """Compute a Dry-run batch rename plan checking filesystem, DB, and in-batch collisions."""
    unique_ids = list(dict.fromkeys(int(fid) for fid in file_ids))
    if not unique_ids:
        return RenamePreview(items=(), ready_count=0, conflict_count=0, skipped_count=0)

    recs = store.get_files_by_ids(unique_ids)
    raw_items: list[tuple[FileRecord, Path, str]] = []
    preliminary: list[RenamePreviewItem] = []

    idx_counter = int(start_index)
    for fid in unique_ids:
        rec = recs.get(fid)
        if rec is None:
            continue
        old_path = rec.full_path
        if not rec.is_available or not safe_path_exists(old_path):
            preliminary.append(
                RenamePreviewItem(
                    fid,
                    old_path,
                    old_path,
                    rec.filename,
                    rec.filename,
                    rec.rel_path,
                    rec.rel_path,
                    "skipped",
                    "文件离线或不存在",
                )
            )
            continue
        if not _can_write_file(old_path):
            preliminary.append(
                RenamePreviewItem(
                    fid,
                    old_path,
                    old_path,
                    rec.filename,
                    rec.filename,
                    rec.rel_path,
                    rec.rel_path,
                    "skipped",
                    "文件只读或无写入权限",
                )
            )
            continue
        canon_full = store.get_canonical_metadata(fid)
        canon_map = {k: v for k, (v, _s, _d) in canon_full.items()}
        rendered_name = render_rename_template(
            template, canonical=canon_map, rec=rec, index=idx_counter, space_mode=space_mode
        )
        idx_counter += 1
        if not rendered_name:
            preliminary.append(
                RenamePreviewItem(
                    fid,
                    old_path,
                    old_path,
                    rec.filename,
                    rec.filename,
                    rec.rel_path,
                    rec.rel_path,
                    "conflict",
                    "模板渲染结果为空",
                )
            )
            continue
        raw_items.append((rec, old_path, rendered_name))

    batch_source_ids = {r.id for r, _op, _n in raw_items}
    old_path_keys = {str(op).casefold() for _r, op, _n in raw_items}
    db_taken_exact: set[tuple[int, str]] = set()
    db_taken_cf: set[tuple[int, str]] = set()
    loaded_dirs: set[tuple[int, str]] = set()
    for rec, _op, _n in raw_items:
        dir_key = (rec.root_id, _parent_rel_dir(rec.rel_path))
        if dir_key in loaded_dirs:
            continue
        loaded_dirs.add(dir_key)
        for existing_fid, existing_rel in store.list_rel_paths_in_folder(dir_key[0], dir_key[1]):
            if existing_fid in batch_source_ids:
                continue
            db_taken_exact.add((rec.root_id, existing_rel))
            db_taken_cf.add((rec.root_id, existing_rel.casefold()))

    used_targets: set[str] = set()
    resolved_items: list[RenamePreviewItem] = list(preliminary)

    # First pass for unchanged vs target assignment
    for rec, old_path, candidate_name in raw_items:
        parent_dir = old_path.parent
        candidate_path = parent_dir / candidate_name
        candidate_key = str(candidate_path).casefold()
        candidate_rel = _build_rel_path(rec.rel_path, candidate_name)

        def _collision_reason(
            path_obj: Path,
            p_key: str,
            cand_rel: str,
            root_id: int = rec.root_id,
        ) -> str | None:
            if p_key in used_targets:
                return "目标文件名与批次内其他文件重名"
            if (root_id, cand_rel) in db_taken_exact or (
                os.name == "nt" and (root_id, cand_rel.casefold()) in db_taken_cf
            ):
                return "库中已存在同路径记录（含离线或未同步文件）"
            if safe_path_exists(path_obj) and p_key not in old_path_keys:
                return "磁盘已存在同名非本批次文件"
            return None

        reason = _collision_reason(candidate_path, candidate_key, candidate_rel)
        if reason is not None:
            if collision_policy == "auto_suffix":
                stem = Path(candidate_name).stem
                suffix = Path(candidate_name).suffix
                seq = 1
                while True:
                    alt_name = f"{stem}_{seq:02d}{suffix}"
                    alt_path = parent_dir / alt_name
                    alt_key = str(alt_path).casefold()
                    alt_rel = _build_rel_path(rec.rel_path, alt_name)
                    if _collision_reason(alt_path, alt_key, alt_rel) is None:
                        candidate_name = alt_name
                        candidate_path = alt_path
                        candidate_key = alt_key
                        candidate_rel = alt_rel
                        break
                    seq += 1
            else:
                resolved_items.append(
                    RenamePreviewItem(
                        rec.id,
                        old_path,
                        candidate_path,
                        rec.filename,
                        candidate_name,
                        rec.rel_path,
                        candidate_rel,
                        "conflict",
                        reason,
                    )
                )
                continue

        len_err = _validate_target_path_length(candidate_path, candidate_name)
        if len_err is not None:
            resolved_items.append(
                RenamePreviewItem(
                    rec.id,
                    old_path,
                    candidate_path,
                    rec.filename,
                    candidate_name,
                    rec.rel_path,
                    candidate_rel,
                    "conflict",
                    len_err,
                )
            )
            continue

        used_targets.add(candidate_key)
        if candidate_name == rec.filename:
            resolved_items.append(
                RenamePreviewItem(
                    rec.id,
                    old_path,
                    candidate_path,
                    rec.filename,
                    candidate_name,
                    rec.rel_path,
                    rec.rel_path,
                    "unchanged",
                    "与原文件名一致",
                )
            )
        else:
            resolved_items.append(
                RenamePreviewItem(
                    rec.id,
                    old_path,
                    candidate_path,
                    rec.filename,
                    candidate_name,
                    rec.rel_path,
                    candidate_rel,
                    "ready",
                    "",
                )
            )

    ready_count = sum(1 for x in resolved_items if x.status == "ready")
    conflict_count = sum(1 for x in resolved_items if x.status == "conflict")
    skipped_count = sum(1 for x in resolved_items if x.status in ("skipped", "unchanged"))
    return RenamePreview(
        items=tuple(resolved_items),
        ready_count=ready_count,
        conflict_count=conflict_count,
        skipped_count=skipped_count,
    )


def _two_phase_rename(pairs: list[tuple[Path, Path]]) -> None:
    """Perform cyclic-swap-safe and Windows case-only-safe batch renames with strict rollback."""
    if not pairs:
        return
    token = uuid.uuid4().hex[:8]
    staged: list[tuple[Path, Path, Path]] = []  # (old_p, tmp_p, new_p)
    try:
        # Phase 1: old -> short unique tmp in same folder
        for idx, (old_p, new_p) in enumerate(pairs):
            tmp_p = old_p.with_name(f".r_{token}_{idx}")
            while safe_path_exists(tmp_p):
                tmp_p = old_p.with_name(f".r_{uuid.uuid4().hex[:8]}_{idx}")
            safe_rename(old_p, tmp_p)
            staged.append((old_p, tmp_p, new_p))
    except Exception as exc:
        rollback_errors: list[str] = []
        for old_p, tmp_p, _new_p in reversed(staged):
            try:
                if safe_path_exists(tmp_p):
                    safe_rename(tmp_p, old_p)
            except OSError as rb_exc:
                rollback_errors.append(f"{tmp_p.name}->{old_p.name}: {rb_exc}")
        if rollback_errors:
            raise RuntimeError(
                f"改名第一阶段失败且部分回滚失败（{'; '.join(rollback_errors)}）：{exc}"
            ) from exc
        raise

    moved_final: list[tuple[Path, Path, Path]] = []
    try:
        # Phase 2: tmp -> final new_p
        for old_p, tmp_p, new_p in staged:
            safe_rename(tmp_p, new_p)
            moved_final.append((old_p, tmp_p, new_p))
    except Exception as exc:
        rollback_errors = []
        # Two-phase reverse rollback: vacate new_p -> tmp_p, then restore tmp_p -> old_p.
        for _old_p, tmp_p, new_p in reversed(moved_final):
            try:
                if safe_path_exists(new_p):
                    safe_rename(new_p, tmp_p)
            except OSError as rb_exc:
                rollback_errors.append(f"{new_p.name}->{tmp_p.name}: {rb_exc}")
        for old_p, tmp_p, _new_p in reversed(staged):
            try:
                if safe_path_exists(tmp_p):
                    safe_rename(tmp_p, old_p)
            except OSError as rb_exc:
                rollback_errors.append(f"{tmp_p.name}->{old_p.name}: {rb_exc}")
        if rollback_errors:
            raise RuntimeError(
                f"改名第二阶段失败且部分回滚失败（{'; '.join(rollback_errors)}）：{exc}"
            ) from exc
        raise


def execute_batch_rename(
    store: LibraryStore,
    file_ids: list[int],
    template: str,
    *,
    space_mode: str = "keep",
    collision_policy: str = "error",
    start_index: int = 1,
    backup_root: Path | None = None,
) -> RenameBatchResult:
    """Execute validated batch rename, sync SQLite preserving ``file_id``, and save Undo manifest."""
    preview = build_rename_preview(
        store,
        file_ids,
        template,
        space_mode=space_mode,
        collision_policy=collision_policy,
        start_index=start_index,
    )
    b_root = backup_root or (store.db_path.parent / "metadata-backups" / "renames")
    batch_id = time.strftime("ren_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    batch_dir = b_root / batch_id
    manifest_path = batch_dir / "rename_manifest.json"
    skipped = tuple(x for x in preview.items if x.status in ("skipped", "unchanged"))

    if preview.conflict_count > 0:
        conflicts = tuple(
            RenameOutcome(x.file_id, x.old_filename, x.new_filename, False, x.reason)
            for x in preview.items
            if x.status == "conflict"
        )
        return RenameBatchResult(
            batch_id=batch_id,
            status="conflict",
            manifest_path="",
            renamed=(),
            failed=conflicts,
            skipped=skipped,
        )

    ready = [x for x in preview.items if x.status == "ready"]
    if not ready:
        return RenameBatchResult(
            batch_id=batch_id,
            status="empty",
            manifest_path="",
            renamed=(),
            failed=(),
            skipped=skipped,
        )

    batch_dir.mkdir(parents=True, exist_ok=True)
    store.create_rename_batch(
        batch_id,
        file_count=len(ready),
        template=template,
        manifest_path=str(manifest_path),
        status="pending",
    )

    manifest_data = {
        "batch_id": batch_id,
        "created_at": time.time(),
        "template": template,
        "entries": [
            {
                "file_id": x.file_id,
                "old_path": str(x.old_path),
                "new_path": str(x.new_path),
                "old_filename": x.old_filename,
                "new_filename": x.new_filename,
                "old_rel_path": x.old_rel_path,
                "new_rel_path": x.new_rel_path,
            }
            for x in ready
        ],
    }

    # Persist the rename plan before touching any audio files on disk.
    try:
        _write_manifest_atomic(manifest_path, manifest_data)
    except Exception as exc:
        try:
            store.update_rename_batch_status(batch_id, "failed", file_count=0)
        except Exception:
            pass
        return RenameBatchResult(
            batch_id=batch_id,
            status="failed",
            manifest_path="",
            renamed=(),
            failed=tuple(
                RenameOutcome(
                    x.file_id,
                    x.old_filename,
                    x.new_filename,
                    False,
                    f"写入改名恢复清单失败，未改动任何文件：{exc}",
                )
                for x in ready
            ),
            skipped=skipped,
        )

    rename_pairs = [(x.old_path, x.new_path) for x in ready]
    try:
        _two_phase_rename(rename_pairs)
    except Exception as exc:
        if all(safe_path_exists(old_p) for old_p, _new_p in rename_pairs):
            manifest_path.unlink(missing_ok=True)
        try:
            store.update_rename_batch_status(batch_id, "failed", file_count=0)
        except Exception:
            pass
        return RenameBatchResult(
            batch_id=batch_id,
            status="failed",
            manifest_path=str(manifest_path) if _manifest_file_exists(manifest_path) else "",
            renamed=(),
            failed=tuple(
                RenameOutcome(x.file_id, x.old_filename, x.new_filename, False, str(exc))
                for x in ready
            ),
            skipped=skipped,
        )

    try:
        with store.transaction():
            store.apply_file_renames_db(
                [(x.file_id, x.new_rel_path, x.new_filename) for x in ready]
            )
            store.update_rename_batch_status(batch_id, "committed", file_count=len(ready))
    except Exception as exc:
        _ensure_no_dangling_tx(store)
        committed_in_db = False
        try:
            committed_in_db = (
                _read_persisted_rename_batch_status(store.db_path, batch_id) == "committed"
            )
        except Exception:
            committed_in_db = False
        if committed_in_db:
            return RenameBatchResult(
                batch_id=batch_id,
                status="committed",
                manifest_path=str(manifest_path) if _manifest_file_exists(manifest_path) else "",
                renamed=tuple(
                    RenameOutcome(x.file_id, x.old_filename, x.new_filename, True, "改名成功")
                    for x in ready
                ),
                failed=(),
                skipped=skipped,
            )
        rollback_note = ""
        try:
            _two_phase_rename([(new_p, old_p) for old_p, new_p in rename_pairs])
            manifest_path.unlink(missing_ok=True)
        except Exception as rb_exc:
            if _manifest_file_exists(manifest_path):
                rollback_note = f"（磁盘回滚失败，已保留恢复清单：{rb_exc}）"
            else:
                rollback_note = f"（磁盘回滚失败，恢复清单未写入或不存在：{rb_exc}）"
        try:
            store.update_rename_batch_status(batch_id, "failed", file_count=0)
        except Exception:
            pass
        return RenameBatchResult(
            batch_id=batch_id,
            status="failed",
            manifest_path=str(manifest_path) if _manifest_file_exists(manifest_path) else "",
            renamed=(),
            failed=tuple(
                RenameOutcome(
                    x.file_id,
                    x.old_filename,
                    x.new_filename,
                    False,
                    f"{exc}{rollback_note}",
                )
                for x in ready
            ),
            skipped=skipped,
        )

    return RenameBatchResult(
        batch_id=batch_id,
        status="committed",
        manifest_path=str(manifest_path),
        renamed=tuple(
            RenameOutcome(x.file_id, x.old_filename, x.new_filename, True, "改名成功")
            for x in ready
        ),
        failed=(),
        skipped=skipped,
    )


def undo_rename_batch(store: LibraryStore, batch_id: str) -> UndoRenameResult:
    """Undo a committed batch rename atomically using two-phase swap-safe restoration."""
    batch = store.get_rename_batch(batch_id)
    if batch is None:
        raise ValueError(f"未找到改名批次：{batch_id}")
    if batch.status == "reverted":
        raise ValueError("该改名批次已撤销")
    if batch.status != "committed":
        raise ValueError(f"改名批次状态为 {batch.status!r}，仅支持撤销已提交的批次")

    manifest_path = Path(batch.manifest_path)
    if not safe_path_exists(manifest_path):
        raise FileNotFoundError(f"改名清单不存在：{manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = list(data.get("entries", []))

    batch_file_ids = {int(e["file_id"]) for e in entries}
    plan: list[tuple[FileRecord, Path, Path, str, str, str]] = []
    # (rec, cur_p, old_p, old_rel_path, old_filename, new_filename)
    for e in entries:
        fid = int(e["file_id"])
        expected_new_rel = str(e["new_rel_path"])
        old_filename = str(e["old_filename"])
        new_filename = str(e["new_filename"])

        rec = store.get_file(fid)
        if rec is None:
            raise ValueError(f"文件记录不存在（file_id={fid}），无法安全撤销改名")
        rel_matches = (
            rec.rel_path.casefold() == expected_new_rel.casefold()
            if os.name == "nt"
            else rec.rel_path == expected_new_rel
        )
        if not rel_matches:
            raise ValueError(
                f"文件 {rec.filename}（id={fid}）当前库路径 {rec.rel_path!r} "
                f"与批次记录 {expected_new_rel!r} 不一致，已被后续改名/移动，已拒绝撤销"
            )
        target_old_rel = _build_rel_path(rec.rel_path, old_filename)
        cur_p = rec.full_path
        old_p = rec.full_path.parent / old_filename
        len_err = _validate_target_path_length(old_p, old_filename)
        if len_err is not None:
            raise ValueError(f"{old_filename}: {len_err}")
        plan.append((rec, cur_p, old_p, target_old_rel, old_filename, new_filename))

    cur_keys = {str(cur_p).casefold() for _r, cur_p, _op, _or, _of, _nf in plan}
    loaded_dirs: set[tuple[int, str]] = set()
    db_taken_exact: set[tuple[int, str]] = set()
    db_taken_cf: set[tuple[int, str]] = set()
    for rec, _cur_p, _old_p, old_rel_path, _of, _nf in plan:
        dir_key = (rec.root_id, _parent_rel_dir(old_rel_path))
        if dir_key in loaded_dirs:
            continue
        loaded_dirs.add(dir_key)
        for existing_fid, existing_rel in store.list_rel_paths_in_folder(dir_key[0], dir_key[1]):
            if existing_fid in batch_file_ids:
                continue
            db_taken_exact.add((rec.root_id, existing_rel))
            db_taken_cf.add((rec.root_id, existing_rel.casefold()))

    for rec, cur_p, old_p, old_rel_path, _of, _nf in plan:
        if not safe_path_exists(cur_p):
            raise FileNotFoundError(f"目标文件已不存在，无法撤销：{cur_p.name}")
        if safe_path_exists(old_p) and str(old_p).casefold() not in cur_keys:
            raise FileExistsError(f"原路径已被其他文件占用：{old_p.name}")
        if (rec.root_id, old_rel_path) in db_taken_exact or (
            os.name == "nt" and (rec.root_id, old_rel_path.casefold()) in db_taken_cf
        ):
            raise FileExistsError(f"库中原路径已被其他记录占用，无法撤销：{old_rel_path}")

    rename_pairs = [(cur_p, old_p) for _r, cur_p, old_p, _or, _of, _nf in plan]
    _two_phase_rename(rename_pairs)
    try:
        with store.transaction():
            store.apply_file_renames_db(
                [
                    (rec.id, old_rel_path, old_filename)
                    for rec, _c, _o, old_rel_path, old_filename, _nf in plan
                ]
            )
            store.update_rename_batch_status(batch_id, "reverted")
    except Exception as exc:
        _ensure_no_dangling_tx(store)
        reverted_in_db = False
        try:
            reverted_in_db = (
                _read_persisted_rename_batch_status(store.db_path, batch_id) == "reverted"
            )
        except Exception:
            reverted_in_db = False
        if not reverted_in_db:
            try:
                _two_phase_rename([(dst, src) for src, dst in rename_pairs])
            except Exception as rb_exc:
                raise RuntimeError(
                    f"撤销改名更新数据库失败且磁盘回滚失败（{rb_exc}）：{exc}"
                ) from exc
        raise

    return UndoRenameResult(
        batch_id=batch_id,
        status="reverted",
        restored=tuple(
            RenameOutcome(rec.id, new_filename, old_filename, True, "已恢复原文件名")
            for rec, _c, _o, _or, old_filename, new_filename in plan
        ),
        failed=(),
    )


__all__ = [
    "PLACEHOLDER_HELP",
    "RENAME_PRESETS",
    "RenameBatchResult",
    "RenameOutcome",
    "RenamePreview",
    "RenamePreviewItem",
    "UndoRenameResult",
    "build_rename_preview",
    "execute_batch_rename",
    "render_rename_template",
    "sanitize_filename_stem",
    "undo_rename_batch",
]
