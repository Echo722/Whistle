"""100% Python standard-library read-only SQLite fast path for status & FTS5 keyword search.

Allows ``whistle-cli status`` and ``whistle-cli search --mode keyword`` to finish in <40 ms
with zero VRAM and without spawning any background worker process.
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

_TOKEN_RE = re.compile(r'(-?)"([^"]*)"|(\S+)')
_DRIVE_ABS_RE = re.compile(r"^[A-Za-z]:[\\/]")
_MAX_DESC_CHARS = 160


def _safe_exists(path: str | Path) -> bool:
    try:
        return Path(path).exists()
    except OSError:
        return False


def _safe_is_file(path: str | Path) -> bool:
    try:
        return Path(path).is_file()
    except OSError:
        return False


def _sqlite_readonly_uri(path: Path, *, immutable: bool = False) -> str:
    """Build a percent-encoded SQLite read-only ``file:`` URI (local, UNC, and POSIX)."""
    suffix = "?mode=ro&immutable=1" if immutable else "?mode=ro"
    raw = str(path)
    if raw.startswith(("\\\\?\\UNC\\", "//?/UNC/")):
        unc_body = raw[8:].replace("\\", "/").lstrip("/")
        return f"file:////{quote(unc_body, safe='/')}{suffix}"
    if raw.startswith(("\\\\?\\", "//?/")):
        raw = raw[4:]
    if raw.startswith(("\\\\", "//")):
        unc_body = raw.replace("\\", "/").lstrip("/")
        return f"file:////{quote(unc_body, safe='/')}{suffix}"
    if len(raw) >= 2 and raw[1] == ":":
        abs_raw = os.path.abspath(raw) if os.name == "nt" else raw
        posix = abs_raw.replace("\\", "/")
        encoded = posix[:2] + quote(posix[2:], safe="/")
        return f"file:///{encoded}{suffix}"
    abs_path = os.path.abspath(raw)
    posix = abs_path.replace("\\", "/")
    if posix.startswith("//"):
        return f"file:////{quote(posix.lstrip('/'), safe='/')}{suffix}"
    if posix.startswith("/"):
        return f"file://{quote(posix, safe='/')}{suffix}"
    if len(posix) >= 2 and posix[1] == ":":
        encoded = posix[:2] + quote(posix[2:], safe="/")
        return f"file:///{encoded}{suffix}"
    return f"file:{quote(posix, safe='/')}{suffix}"


def _open_ro(db_path: Path) -> sqlite3.Connection:
    if not _safe_is_file(db_path):
        raise FileNotFoundError(f"Whistle SQLite database not found: {db_path}")
    uri = _sqlite_readonly_uri(db_path, immutable=False)
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        return conn
    except sqlite3.OperationalError as exc:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass
        msg = str(exc).lower()
        if "locked" in msg or "busy" in msg:
            raise
        # Cautious immutable=1 fallback for read-only dirs lacking -shm:
        # refuse if a non-empty -wal sidecar exists so we never read stale/empty pages.
        wal_path = db_path.with_name(db_path.name + "-wal")
        if _safe_is_file(wal_path):
            try:
                if wal_path.stat().st_size > 0:
                    raise
            except OSError:
                raise exc from None
        imm_uri = _sqlite_readonly_uri(db_path, immutable=True)
        imm_conn = sqlite3.connect(imm_uri, uri=True, timeout=5.0)
        try:
            imm_conn.row_factory = sqlite3.Row
            imm_conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            return imm_conn
        except Exception:
            imm_conn.close()
            raise


def _strip_casefolded_prefix(norm_orig: str, prefix_cf: str) -> str:
    """Slice ``norm_orig`` past ``prefix_cf`` using segment count (safe for Unicode casefold)."""
    slash_count = prefix_cf.count("/")
    parts = norm_orig.split("/", slash_count)
    return parts[slash_count].strip("/") if len(parts) > slash_count else ""


def _normalize_slashes(value: str) -> str:
    return re.sub(r"\\+", "/", value)


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _extract_abs_path_query(query: str) -> str | None:
    s = query.replace("\x00", "").strip()
    if not s:
        return None
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'") and s[0] not in s[1:-1]:
        s = s[1:-1].strip()
    if not s:
        return None
    if _DRIVE_ABS_RE.match(s):
        return s
    if s.startswith("\\\\") and len(s) >= 3 and s[2] != "\\":
        return s
    if os.name != "nt" and s.startswith("/") and len(s) >= 2:
        return s
    return None


def _normalize_abs_path(raw: str) -> tuple[str, str, bool]:
    trailing_sep = raw.endswith(("\\", "/"))
    if raw.startswith("\\\\") or raw.startswith("//"):
        rest = re.sub(r"[\\/]+", "/", raw[2:]).rstrip("/")
        norm = f"//{rest}" if rest else "//"
        return norm.casefold(), norm, trailing_sep
    if _DRIVE_ABS_RE.match(raw):
        norm = re.sub(r"[\\/]+", "/", raw)
        if len(norm) > 3:
            norm = norm.rstrip("/")
        return norm.casefold(), norm, trailing_sep
    norm = re.sub(r"/+", "/", raw.replace("\\", "/"))
    if len(norm) > 1:
        norm = norm.rstrip("/")
    return norm.casefold(), norm, trailing_sep


def _resolve_abs_path_where(
    conn: sqlite3.Connection, root_paths: dict[int, str], query: str
) -> tuple[bool, list[str], list[Any]] | None:
    raw_abs = _extract_abs_path_query(query)
    if raw_abs is None:
        return None
    norm_cf, norm_orig, trailing_sep = _normalize_abs_path(raw_abs)
    root_entries: list[tuple[int, str, str]] = []
    for rid, rp in root_paths.items():
        r_cf, r_orig, _ = _normalize_abs_path(rp)
        if r_cf:
            root_entries.append((rid, r_cf, r_orig))
    root_entries.sort(key=lambda item: len(item[1]), reverse=True)

    for rid, root_cf, _root_orig in root_entries:
        if norm_cf == root_cf:
            return False, ["f.root_id = ?"], [rid]
        prefix_cf = root_cf if root_cf.endswith("/") else f"{root_cf}/"
        if norm_cf.startswith(prefix_cf):
            rel_orig = _strip_casefolded_prefix(norm_orig, prefix_cf)
            if not rel_orig:
                return False, ["f.root_id = ?"], [rid]
            rel_cf = rel_orig.casefold()

            if not trailing_sep:
                row = conn.execute(
                    "SELECT id FROM files WHERE root_id = ? AND rel_path = ? LIMIT 1",
                    (rid, rel_orig),
                ).fetchone()
                hit_id = None if row is None else int(row["id"])
                if hit_id is None:
                    if len(rel_orig) >= 3:
                        fts_term = '"' + rel_orig.replace('"', '""') + '"'
                        cand_rows = conn.execute(
                            "SELECT f.id, f.rel_path FROM files f "
                            "JOIN files_fts ON files_fts.rowid = f.id "
                            "WHERE f.root_id = ? AND files_fts MATCH ?",
                            (rid, fts_term),
                        ).fetchall()
                        for cand in cand_rows:
                            if str(cand["rel_path"]).casefold() == rel_cf:
                                hit_id = int(cand["id"])
                                break
                    else:
                        cand = conn.execute(
                            "SELECT id FROM files WHERE root_id = ? "
                            "AND rel_path = ? COLLATE NOCASE LIMIT 1",
                            (rid, rel_orig),
                        ).fetchone()
                        if cand is not None:
                            hit_id = int(cand["id"])
                if hit_id is not None:
                    return False, ["f.id = ?"], [hit_id]

            f_row = conn.execute(
                "SELECT rel_path FROM folders WHERE root_id = ? AND rel_path = ? LIMIT 1",
                (rid, rel_orig),
            ).fetchone()
            if f_row is None:
                f_row = conn.execute(
                    "SELECT rel_path FROM folders WHERE root_id = ? "
                    "AND rel_path = ? COLLATE NOCASE LIMIT 1",
                    (rid, rel_orig),
                ).fetchone()
            if f_row is not None:
                exact_rel = str(f_row["rel_path"]).strip("/")
                return (
                    False,
                    ["f.root_id = ?", "f.rel_path >= ?", "f.rel_path < ?"],
                    [rid, f"{exact_rel}/", f"{exact_rel}0"],
                )

            like_pat = (
                f"{_escape_like(rel_orig)}/%" if trailing_sep else f"{_escape_like(rel_orig)}%"
            )
            if len(rel_orig) >= 3:
                fts_term = '"' + rel_orig.replace('"', '""') + '"'
                return (
                    True,
                    [
                        "files_fts MATCH ?",
                        "f.root_id = ?",
                        "f.rel_path LIKE ? ESCAPE '\\'",
                    ],
                    [fts_term, rid, like_pat],
                )
            return (
                False,
                ["f.root_id = ?", "f.rel_path LIKE ? ESCAPE '\\'"],
                [rid, like_pat],
            )

    prefix_root_ids: list[int] = []
    for rid, root_cf, _ in root_entries:
        if root_cf == norm_cf:
            prefix_root_ids.append(rid)
        elif norm_cf.endswith("/") and root_cf.startswith(norm_cf):
            prefix_root_ids.append(rid)
        elif not trailing_sep and root_cf.startswith(norm_cf):
            prefix_root_ids.append(rid)
        elif trailing_sep and root_cf.startswith(f"{norm_cf}/"):
            prefix_root_ids.append(rid)
    if prefix_root_ids:
        ph = ",".join("?" for _ in prefix_root_ids)
        return False, [f"f.root_id IN ({ph})"], prefix_root_ids
    return False, ["0 = 1"], []


@dataclass(frozen=True, slots=True)
class _Term:
    raw: str
    quoted: bool
    negated: bool

    @property
    def fts_core(self) -> str:
        return _normalize_slashes(self.raw if self.quoted else self.raw.strip("*"))

    @property
    def is_fts_compatible(self) -> bool:
        core = self.fts_core
        if len(core) < 3:
            return False
        if not self.quoted and "*" in core:
            return False
        return True

    def to_fts_expr(self) -> str:
        escaped = self.fts_core.replace('"', '""')
        return f'"{escaped}"'

    def to_like_pattern(self) -> str:
        text = _normalize_slashes(self.raw)
        if not self.quoted and "*" in text:
            escaped = _escape_like(text).replace("*", "%")
            if not escaped.startswith("%"):
                escaped = f"%{escaped}"
            if not escaped.endswith("%"):
                escaped = f"{escaped}%"
            return escaped
        return f"%{_escape_like(text)}%"


def _tokenize_me(query: str) -> list[list[_Term]]:
    cleaned = query.replace("\x00", "").strip()
    tokens: list[tuple[str, bool, bool]] = []
    for m in _TOKEN_RE.finditer(cleaned):
        if m.group(2) is not None:
            tokens.append((m.group(2), True, m.group(1) == "-"))
        else:
            tokens.append((m.group(3), False, False))

    groups: list[list[_Term]] = [[]]
    pending_not = False
    for raw, quoted, prefix_neg in tokens:
        if not quoted and raw.upper() == "OR":
            if groups[-1]:
                groups.append([])
            pending_not = False
            continue
        if not quoted and raw.upper() == "NOT":
            pending_not = True
            continue
        if not quoted and not pending_not and raw == "AND":
            continue
        negated = pending_not or prefix_neg
        pending_not = False
        if not quoted and raw.startswith("-") and len(raw) > 1:
            negated = True
            raw = raw[1:]
        if raw:
            groups[-1].append(_Term(raw=raw, quoted=quoted, negated=negated))
    return [g for g in groups if g]


def _term_like_sql(term: _Term, alias: str = "f") -> tuple[str, list[str]]:
    pat = term.to_like_pattern()
    cols = (
        f"{alias}.filename",
        f"{alias}.description",
        f"{alias}.package",
        f"{alias}.rel_path",
        f"{alias}.embedded_text",
    )
    ors = " OR ".join(f"{c} LIKE ? ESCAPE '\\'" for c in cols)
    return f"({ors})", [pat] * len(cols)


def _build_me_where(query: str, alias: str = "f") -> tuple[bool, list[str], list[Any]]:
    groups = _tokenize_me(query)
    if not groups:
        return False, [], []

    can_pure_fts = all(
        any(not t.negated for t in g) and all(t.is_fts_compatible for t in g) for g in groups
    )
    if can_pure_fts:
        exprs: list[str] = []
        for g in groups:
            pos = [t.to_fts_expr() for t in g if not t.negated]
            neg = [t.to_fts_expr() for t in g if t.negated]
            e = " AND ".join(pos) if len(pos) > 1 else pos[0]
            if len(pos) > 1 and neg:
                e = f"({e})"
            for n in neg:
                e = f"{e} NOT {n}"
            exprs.append(f"({e})" if len(groups) > 1 else e)
        return True, ["files_fts MATCH ?"], [" OR ".join(exprs)]

    if len(groups) == 1:
        g = groups[0]
        fts_pos = [t.to_fts_expr() for t in g if not t.negated and t.is_fts_compatible]
        fts_neg = [t for t in g if t.negated and t.is_fts_compatible]
        likes = [t for t in g if not t.is_fts_compatible]
        clauses: list[str] = []
        params: list[Any] = []
        join_fts = False
        if fts_pos:
            join_fts = True
            e = " AND ".join(fts_pos) if len(fts_pos) > 1 else fts_pos[0]
            if len(fts_pos) > 1 and fts_neg:
                e = f"({e})"
            for n in fts_neg:
                e = f"{e} NOT {n.to_fts_expr()}"
            clauses.append("files_fts MATCH ?")
            params.append(e)
        else:
            for n in fts_neg:
                clauses.append(
                    f"{alias}.id NOT IN (SELECT rowid FROM files_fts WHERE files_fts MATCH ?)"
                )
                params.append(n.to_fts_expr())
        for t in likes:
            sql, p = _term_like_sql(t, alias)
            clauses.append(f"NOT {sql}" if t.negated else sql)
            params.extend(p)
        return join_fts, clauses, params

    or_sqls: list[str] = []
    params = []
    for g in groups:
        and_sqls: list[str] = []
        for t in g:
            if t.is_fts_compatible:
                sub = f"{alias}.id IN (SELECT rowid FROM files_fts WHERE files_fts MATCH ?)"
                and_sqls.append(f"NOT ({sub})" if t.negated else sub)
                params.append(t.to_fts_expr())
            else:
                sql, p = _term_like_sql(t, alias)
                and_sqls.append(f"NOT {sql}" if t.negated else sql)
                params.extend(p)
        or_sqls.append(f"({' AND '.join(and_sqls)})")
    return False, [f"({' OR '.join(or_sqls)})"], params


def read_vector_coverage_ro(
    data_dir: Path, total_files: int, profile: str = "large"
) -> dict[str, Any]:
    idx_db = data_dir / "vectors" / profile / "index.sqlite3"
    text_indexed = 0
    audio_indexed = 0
    audio_windows = 0
    if _safe_is_file(idx_db):
        conn = _open_ro(idx_db)
        try:
            r1 = conn.execute(
                "SELECT COUNT(DISTINCT file_id) AS c FROM text_rows WHERE active = 1"
            ).fetchone()
            text_indexed = int(r1["c"]) if r1 else 0
            r2 = conn.execute(
                "SELECT COUNT(DISTINCT file_id) AS fc, COUNT(*) AS wc "
                "FROM audio_rows WHERE active = 1"
            ).fetchone()
            if r2:
                audio_indexed = int(r2["fc"])
                audio_windows = int(r2["wc"])
        except sqlite3.Error:
            pass
        finally:
            conn.close()

    if total_files > 0:
        ct = min(total_files, max(0, text_indexed))
        ca = min(total_files, max(0, audio_indexed))
        pct = round(min(100.0, ((ct + ca) / (2.0 * total_files)) * 100.0), 2)
    else:
        pct = 0.0
    return {
        "profile": profile,
        "text_indexed": text_indexed,
        "audio_indexed": audio_indexed,
        "audio_windows": audio_windows,
        "coverage_pct": pct,
    }


def _detect_profile_for_data_dir(data_dir: Path) -> str:
    import json

    for fname in ("browser-settings.json", "settings.json"):
        p = data_dir / fname
        if not _safe_is_file(p):
            continue
        try:
            raw = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(raw, dict):
            prof = str(raw.get("ai_profile") or "").strip().lower()
            if prof in {"large", "small"}:
                return prof
    return "large"


def query_status_ro(
    db_path: Path,
    *,
    worker_hb: dict[str, Any] | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    conn = _open_ro(db_path)
    try:
        total_row = conn.execute("SELECT COUNT(*) AS c FROM files").fetchone()
        total_files = int(total_row["c"]) if total_row else 0

        root_rows = conn.execute(
            "SELECT id, path, label, is_online, file_count, status FROM roots "
            "ORDER BY CASE WHEN sort_order > 0 THEN 0 ELSE 1 END, "
            "sort_order ASC, label COLLATE NOCASE"
        ).fetchall()
        roots = [
            {
                "id": int(r["id"]),
                "label": str(r["label"]),
                "path": str(r["path"]),
                "is_online": _safe_exists(str(r["path"])),
                "file_count": int(r["file_count"]),
                "status": str(r["status"]),
            }
            for r in root_rows
        ]

        collections: list[dict[str, Any]] = []
        has_col = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='collections'"
        ).fetchone()
        if has_col:
            col_rows = conn.execute(
                "SELECT id, name FROM collections ORDER BY sort_order ASC, name COLLATE NOCASE"
            ).fetchall()
            for c in col_rows:
                cid = int(c["id"])
                fc_row = conn.execute(
                    "SELECT COUNT(*) AS c FROM collection_folders WHERE collection_id = ?", (cid,)
                ).fetchone()
                it_row = conn.execute(
                    "SELECT COUNT(*) AS c FROM collection_files WHERE collection_id = ?", (cid,)
                ).fetchone()
                direct_cnt = int(it_row["c"]) if it_row else 0
                collections.append(
                    {
                        "id": cid,
                        "name": str(c["name"]),
                        "folder_count": int(fc_row["c"]) if fc_row else 0,
                        "file_count": direct_cnt,
                        "direct_item_count": direct_cnt,
                    }
                )
    finally:
        conn.close()

    eff_profile = (profile or "").strip().lower()
    if eff_profile not in {"large", "small"}:
        eff_profile = _detect_profile_for_data_dir(db_path.parent)
    vectors = read_vector_coverage_ro(db_path.parent, total_files, profile=eff_profile)
    worker_info = (
        {
            "running": True,
            "owner": worker_hb.get("owner", "unknown"),
            "pid": worker_hb.get("pid"),
            "models_loaded": worker_hb.get("models_loaded", []),
        }
        if worker_hb is not None
        else {"running": False, "owner": None, "pid": None, "models_loaded": []}
    )
    return {
        "ok": True,
        "db_path": str(db_path),
        "data_dir": str(db_path.parent),
        "total_files": total_files,
        "roots": roots,
        "vectors": vectors,
        "collections": collections,
        "worker": worker_info,
    }


def _truncate(text: str) -> str:
    clean = " ".join((text or "").split())
    return clean if len(clean) <= _MAX_DESC_CHARS else clean[: _MAX_DESC_CHARS - 1].rstrip() + "…"


def _package_bucket_key(package: str, rel_path: str, root_id: int) -> str:
    pkg = (package or "").strip().casefold()
    if pkg:
        return f"pkg:{pkg}"
    parent = Path(rel_path or "").parent.as_posix().strip("/").casefold()
    return f"dir:{root_id}:{parent}"


def _validate_diversity(diversity: str | None) -> str:
    div = (diversity or "").strip().lower()
    if div and div not in ("low", "medium", "high"):
        raise ValueError(f"Unsupported diversity={diversity!r}; expected low|medium|high")
    return div


def _diversify_rows(
    rows: list[Any],
    *,
    limit: int,
    sort_mode: str,
    max_per_package: int | None,
    diversity: str | None,
) -> list[Any]:
    div = _validate_diversity(diversity)
    eff_cap = max_per_package
    if eff_cap is None and div == "high":
        eff_cap = 2

    if sort_mode == "filename":
        if not eff_cap or eff_cap <= 0:
            return rows[:limit]
        counts: dict[str, int] = {}
        kept: list[Any] = []
        for row in rows:
            bkey = _package_bucket_key(
                str(row["package"] or ""), str(row["rel_path"] or ""), int(row["root_id"])
            )
            c = counts.get(bkey, 0)
            if c >= eff_cap:
                continue
            counts[bkey] = c + 1
            kept.append(row)
            if len(kept) >= limit:
                break
        return kept

    stride = 14 if div == "high" else (3 if div == "low" else 7)
    occ_counts: dict[str, int] = {}
    scored: list[tuple[float, int, Any]] = []
    for orig_idx, row in enumerate(rows):
        bkey = _package_bucket_key(
            str(row["package"] or ""), str(row["rel_path"] or ""), int(row["root_id"])
        )
        occ = occ_counts.get(bkey, 0)
        if eff_cap is not None and eff_cap > 0 and occ >= eff_cap:
            continue
        occ_counts[bkey] = occ + 1
        eff_rank = float(orig_idx + occ * stride)
        scored.append((eff_rank, orig_idx, row))

    scored.sort(key=lambda it: (it[0], it[1]))
    return [it[2] for it in scored[:limit]]


def query_keyword_rows_ro(
    db_path: Path,
    query: str,
    *,
    min_dur: float | None = None,
    max_dur: float | None = None,
    ext: str | None = None,
    favorites_only: bool = False,
    online_only: bool = True,
    collection: int | str | None = None,
    root_id: int | None = None,
    exclude_roots: list[int] | set[int] | None = None,
    exclude_file_ids: list[int] | set[int] | None = None,
    max_per_package: int | None = None,
    diversity: str | None = None,
    sort: str = "diversified",
    folder_rel_path: str = "",
    limit: int = 15,
    max_limit: int = 200,
    apply_diversify: bool = True,
) -> tuple[list[dict[str, Any]], int, dict[int, str], str, str]:
    """Shared stdlib read-only SQLite keyword query engine for both fast-path and IPC worker.

    Returns ``(rows, total_candidates, root_paths, sort_mode, note)``.
    """
    sort_mode = (sort or "diversified").strip().lower()
    if sort_mode not in ("diversified", "filename"):
        raise ValueError(f"Unsupported keyword sort={sort!r}; expected 'diversified' or 'filename'")
    div_norm = _validate_diversity(diversity)

    conn = _open_ro(db_path)
    try:
        online_roots: set[int] = set()
        root_paths: dict[int, str] = {}
        for r in conn.execute("SELECT id, path, is_online FROM roots").fetchall():
            rid = int(r["id"])
            rp = str(r["path"])
            root_paths[rid] = rp
            if _safe_exists(rp):
                online_roots.add(rid)

        abs_plan = _resolve_abs_path_where(conn, root_paths, query)
        if abs_plan is not None:
            join_fts, where_parts, params = abs_plan[0], list(abs_plan[1]), list(abs_plan[2])
        else:
            join_fts, where_parts, params = _build_me_where(query, alias="f")
        from_sql = "FROM files f JOIN roots r ON r.id = f.root_id"

        has_hidden_tbl = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='hidden_files'"
            ).fetchone()
            is not None
        )
        if has_hidden_tbl:
            has_hidden = conn.execute("SELECT 1 FROM hidden_files LIMIT 1").fetchone() is not None
            if has_hidden:
                from_sql += " LEFT JOIN hidden_files hf ON hf.file_id = f.id"
                where_parts.append("hf.file_id IS NULL")

        if favorites_only:
            from_sql += " JOIN user_meta um ON um.file_id = f.id"
            where_parts.append("um.favorite = 1")

        if join_fts:
            from_sql += " JOIN files_fts ON files_fts.rowid = f.id"

        if online_only:
            if not online_roots:
                return [], 0, root_paths, sort_mode, "所有挂载根目录当前均处于离线状态"
            ph = ",".join("?" for _ in online_roots)
            where_parts.append(f"f.is_available = 1 AND f.root_id IN ({ph})")
            params.extend(sorted(online_roots))

        if exclude_roots:
            ex_r = sorted({int(x) for x in exclude_roots})
            if ex_r:
                ph = ",".join("?" for _ in ex_r)
                where_parts.append(f"f.root_id NOT IN ({ph})")
                params.extend(ex_r)

        if exclude_file_ids:
            ex_f = sorted({int(x) for x in exclude_file_ids})
            if ex_f:
                if len(ex_f) <= 900:
                    ph = ",".join("?" for _ in ex_f)
                    where_parts.append(f"f.id NOT IN ({ph})")
                    params.extend(ex_f)
                else:
                    # Validated Python integers: exact B-tree filtering without bind-param cap.
                    int_csv = ",".join(str(i) for i in ex_f)
                    where_parts.append(f"f.id NOT IN ({int_csv})")

        if ext:
            ext_norm = ext.strip().lower().lstrip(".")
            if ext_norm == "__audio__":
                where_parts.append(
                    "f.ext COLLATE NOCASE NOT IN ('mp4', 'mov', 'mkv', 'webm', 'avi', 'm4v')"
                )
            elif ext_norm == "__video__":
                where_parts.append(
                    "f.ext COLLATE NOCASE IN ('mp4', 'mov', 'mkv', 'webm', 'avi', 'm4v')"
                )
            elif ext_norm == "aif":
                where_parts.append("f.ext COLLATE NOCASE IN ('aif', 'aiff')")
            elif ext_norm:
                where_parts.append("f.ext COLLATE NOCASE = ?")
                params.append(ext_norm)

        if min_dur is not None:
            where_parts.append("f.duration_sec >= ?")
            params.append(float(min_dur))
        if max_dur is not None:
            where_parts.append("f.duration_sec <= ?")
            params.append(float(max_dur))

        if collection is not None and str(collection).strip() != "":
            raw_c = str(collection).strip()
            if raw_c.isdigit():
                cid = int(raw_c)
            else:
                target_cf = raw_c.casefold()
                cid = None
                for crow in conn.execute("SELECT id, name FROM collections").fetchall():
                    if str(crow["name"]).strip().casefold() == target_cf:
                        cid = int(crow["id"])
                        break
                if cid is None:
                    raise ValueError(f"Collection not found: {collection!r}")

            col_ors: list[str] = [
                "f.id IN (SELECT file_id FROM collection_files WHERE collection_id = ?)"
            ]
            col_params: list[Any] = [cid]
            mounts = conn.execute(
                "SELECT root_id, folder_rel_path FROM collection_folders WHERE collection_id = ?",
                (cid,),
            ).fetchall()
            for m in mounts:
                m_rid = int(m["root_id"])
                m_rp = str(m["folder_rel_path"] or "").strip("/")
                if not m_rp:
                    col_ors.append("f.root_id = ?")
                    col_params.append(m_rid)
                else:
                    col_ors.append("(f.root_id = ? AND f.rel_path >= ? AND f.rel_path < ?)")
                    col_params.extend([m_rid, f"{m_rp}/", f"{m_rp}0"])
            where_parts.append(f"({' OR '.join(col_ors)})")
            params.extend(col_params)

        if root_id is not None:
            where_parts.append("f.root_id = ?")
            params.append(int(root_id))
        clean_folder = _normalize_slashes(folder_rel_path or "").strip("/")
        if clean_folder and abs_plan is None:
            if os.name == "nt":
                if root_id is not None:
                    f_rows = conn.execute(
                        "SELECT rel_path FROM folders WHERE root_id = ? "
                        "AND rel_path = ? COLLATE NOCASE",
                        (int(root_id), clean_folder),
                    ).fetchall()
                else:
                    f_rows = conn.execute(
                        "SELECT DISTINCT rel_path FROM folders "
                        "WHERE rel_path = ? COLLATE NOCASE",
                        (clean_folder,),
                    ).fetchall()
                matched_rels = [
                    str(r["rel_path"]).strip("/")
                    for r in f_rows
                    if str(r["rel_path"]).strip("/")
                ]
                if matched_rels:
                    if len(matched_rels) == 1:
                        exact_rel = matched_rels[0]
                        where_parts.append("f.rel_path >= ? AND f.rel_path < ?")
                        params.extend([f"{exact_rel}/", f"{exact_rel}0"])
                    else:
                        ors = ["(f.rel_path >= ? AND f.rel_path < ?)" for _ in matched_rels]
                        where_parts.append(f"({' OR '.join(ors)})")
                        for exact_rel in matched_rels:
                            params.extend([f"{exact_rel}/", f"{exact_rel}0"])
                else:
                    where_parts.append("f.rel_path LIKE ? ESCAPE '\\'")
                    params.append(f"{_escape_like(clean_folder)}/%")
            else:
                where_parts.append("f.rel_path >= ? AND f.rel_path < ?")
                params.extend([f"{clean_folder}/", f"{clean_folder}0"])

        where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
        eff_limit = max(1, min(int(limit), int(max_limit)))

        count_row = conn.execute(f"SELECT COUNT(*) AS c {from_sql}{where_sql}", params).fetchone()
        total = int(count_row["c"]) if count_row else 0

        if apply_diversify:
            need_pool = (
                sort_mode == "diversified"
                or (max_per_package is not None and max_per_package > 0)
                or div_norm == "high"
            )
            fetch_limit = min(max(eff_limit * 20, 400), 1200) if need_pool else eff_limit
        else:
            fetch_limit = eff_limit

        if sort_mode == "diversified" and join_fts:
            order_sql = "ORDER BY bm25(files_fts, 5.0, 1.0, 1.5, 2.0, 0.5), f.id ASC"
        else:
            order_sql = "ORDER BY f.filename COLLATE NOCASE ASC, f.id ASC"

        raw_rows = [
            dict(r)
            for r in conn.execute(
                f"SELECT f.id, f.root_id, f.rel_path, f.filename, f.package, f.description, "
                f"f.embedded_text, f.duration_sec, f.sample_rate, f.channels, f.bit_depth "
                f"{from_sql}{where_sql} "
                f"{order_sql} LIMIT ?",
                [*params, fetch_limit],
            ).fetchall()
        ]

        if apply_diversify:
            out_rows = _diversify_rows(
                raw_rows,
                limit=eff_limit,
                sort_mode=sort_mode,
                max_per_package=max_per_package,
                diversity=diversity,
            )
        else:
            out_rows = raw_rows[:eff_limit]
        return out_rows, total, root_paths, sort_mode, ""
    finally:
        conn.close()


def search_keyword_ro(
    db_path: Path,
    query: str,
    *,
    min_dur: float | None = None,
    max_dur: float | None = None,
    ext: str | None = None,
    favorites_only: bool = False,
    online_only: bool = True,
    collection: int | str | None = None,
    root_id: int | None = None,
    exclude_roots: list[int] | set[int] | None = None,
    exclude_file_ids: list[int] | set[int] | None = None,
    max_per_package: int | None = None,
    diversity: str | None = None,
    sort: str = "diversified",
    folder_rel_path: str = "",
    limit: int = 15,
) -> dict[str, Any]:
    """Execute read-only FTS5 trigram keyword search directly via stdlib sqlite3."""
    t0 = time.perf_counter()
    rows, total, root_paths, sort_mode, note = query_keyword_rows_ro(
        db_path,
        query,
        min_dur=min_dur,
        max_dur=max_dur,
        ext=ext,
        favorites_only=favorites_only,
        online_only=online_only,
        collection=collection,
        root_id=root_id,
        exclude_roots=exclude_roots,
        exclude_file_ids=exclude_file_ids,
        max_per_package=max_per_package,
        diversity=diversity,
        sort=sort,
        folder_rel_path=folder_rel_path,
        limit=limit,
        max_limit=200,
        apply_diversify=True,
    )

    hits: list[dict[str, Any]] = []
    for rank, row in enumerate(rows, start=1):
        rid = int(row["root_id"])
        full_p = Path(root_paths[rid]) / Path(str(row["rel_path"]))
        dur = round(float(row["duration_sec"]), 4)
        fid = int(row["id"])
        hints: list[str] = []
        if dur > 2.2:
            hints.append(
                f"duration {dur:.2f}s: run `whistle-cli inspect --ids {fid}` "
                "to split multi-take bounds & get exact peak_src_sec"
            )
        hits.append(
            {
                "rank": rank,
                "file_id": fid,
                "path": os.fspath(full_p),
                "filename": str(row["filename"]),
                "package": str(row["package"] or ""),
                "description": _truncate(str(row["description"] or row["embedded_text"] or "")),
                "duration_sec": dur,
                "sample_rate": int(row["sample_rate"]),
                "channels": int(row["channels"]),
                "bit_depth": int(row["bit_depth"]),
                "score": None,
                "relevance_pct": None,
                "hit_reason": "关键词匹配",
                "hit_window": None,
                "hints": hints,
            }
        )

    return {
        "mode": "keyword",
        "query": query,
        "sort": sort_mode,
        "count": len(hits),
        "total_candidates": total,
        "acoustic_budget_exhausted": False,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "note": note,
        "hits": hits,
    }
