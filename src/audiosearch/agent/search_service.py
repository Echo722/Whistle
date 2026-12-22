"""Read-only search, batch multi-layer retrieval, inspect, preview & audition service."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from audiosearch.agent.acoustic import (
    AcousticCriteria,
    inspect_audio_file,
    parse_acoustic_criteria,
    screen_file_acoustics,
)
from audiosearch.agent.preview import (
    DEFAULT_AUDITION_CLIP_SEC,
    DEFAULT_AUDITION_GAP_SEC,
    DEFAULT_MAX_BOOST_DB,
    DEFAULT_MAX_CACHED_FILES,
    DEFAULT_MAX_CLIP_SEC,
    DEFAULT_PEAK_CEILING_DBFS,
    DEFAULT_PREVIEW_SR,
    DEFAULT_TARGET_RMS_DBFS,
    PREVIEW_SUBDIR,
    _copy_passthrough_meta,
    prepare_preview_batch,
    prune_preview_dir,
    render_audition_strip,
)
from audiosearch.ai.query_rules import analyze_ai_query
from audiosearch.ai.search_engine import (
    DEFAULT_AUDIO_MIN_SCORE,
    DEFAULT_RRF_K,
    DEFAULT_SIMILAR_MIN_SCORE,
    DEFAULT_TEXT_MIN_SCORE,
    AiSearchEngine,
    AiSearchHit,
    AiSearchResponse,
    _fmt_window_clock,
    _matches_exclusions,
)
from audiosearch.ai.vector_store import LibraryVectorIndex, vector_dir_for_db
from audiosearch.library.store import FileRecord, LibraryStore, QueryFilter, safe_path_exists

_MAX_DESC_CHARS = 160
DEFAULT_LAYER_ACOUSTIC_BUDGET_SEC = 12.0
DEFAULT_BATCH_ACOUSTIC_BUDGET_SEC = 45.0


def _ensure_whistle_cli_importable() -> None:
    try:
        import whistle_cli  # noqa: F401

        return
    except ImportError:
        repo_cli = Path(__file__).resolve().parents[3] / "tools" / "whistle-cli"
        if (repo_cli / "whistle_cli" / "__init__.py").is_file():
            sys.path.insert(0, str(repo_cli))


def _merge_layer_spec(top_payload: dict[str, Any], layer: dict[str, Any]) -> dict[str, Any]:
    _ensure_whistle_cli_importable()
    from whistle_cli.cli import merge_batch_layer_spec

    return merge_batch_layer_spec(top_payload, layer)


def _truncate_text(text: str, max_chars: int = _MAX_DESC_CHARS) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 1].rstrip() + "…"


def _rec_bucket_key(rec: FileRecord) -> str:
    pkg = (rec.package or "").strip().casefold()
    if pkg:
        return f"pkg:{pkg}"
    parent = Path(rec.rel_path or "").parent.as_posix().strip("/").casefold()
    return f"dir:{rec.root_id}:{parent}"


def parse_exclusion_specs(
    spec: dict[str, Any],
) -> tuple[set[int], dict[int, list[tuple[float, float]]], set[int]]:
    """Parse file-level exclusions, sub-take slice exclusions, and root exclusions.

    Supports:
    - ``exclude_file_ids`` / ``exclude_ids``: ``[482910, "192034:0.12-0.58"]`` or comma string
    - ``exclude_slices``: ``[{"file_id": 192034, "src_start_sec": 0.12, "src_end_sec": 0.58}]``
    - ``exclude_roots``: ``[5, 6]`` or ``"5,6"``
    """
    whole_fids: set[int] = set()
    slices_by_fid: dict[int, list[tuple[float, float]]] = {}
    ex_roots: set[int] = set()

    def _consume_id_token(tok: Any) -> None:
        if tok is None:
            return
        if isinstance(tok, int):
            whole_fids.add(int(tok))
            return
        if isinstance(tok, dict):
            if tok.get("file_id") is not None:
                fid_i = int(tok["file_id"])
                s0 = tok.get("src_start_sec", tok.get("start_sec"))
                s1 = tok.get("src_end_sec", tok.get("end_sec"))
                if s0 is not None and s1 is not None:
                    slices_by_fid.setdefault(fid_i, []).append((float(s0), float(s1)))
                else:
                    whole_fids.add(fid_i)
            return
        s = str(tok).strip()
        if not s:
            return
        for part in (p.strip() for p in s.split(",") if p.strip()):
            if ":" in part:
                id_s, rng_s = part.split(":", 1)
                fid_i = int(id_s.strip())
                if "-" not in rng_s:
                    raise ValueError(
                        f"Invalid slice exclusion {part!r}; expected 'file_id:start-end'"
                    )
                a_s, b_s = rng_s.split("-", 1)
                s0_f = float(a_s.strip()) if a_s.strip() else 0.0
                s1_f = float(b_s.strip()) if b_s.strip() else 1e9
                slices_by_fid.setdefault(fid_i, []).append((s0_f, s1_f))
            else:
                whole_fids.add(int(part))

    for key in ("exclude_file_ids", "exclude_ids"):
        raw_val = spec.get(key)
        if isinstance(raw_val, list | tuple | set):
            for item in raw_val:
                _consume_id_token(item)
        elif raw_val is not None:
            _consume_id_token(raw_val)

    raw_slices = spec.get("exclude_slices")
    if isinstance(raw_slices, list | tuple):
        for item in raw_slices:
            _consume_id_token(item)

    raw_roots = spec.get("exclude_roots")
    if isinstance(raw_roots, list | tuple | set):
        for r in raw_roots:
            if str(r).strip():
                ex_roots.add(int(r))
    elif raw_roots is not None and str(raw_roots).strip():
        for part in str(raw_roots).split(","):
            if part.strip():
                ex_roots.add(int(part.strip()))

    return whole_fids, slices_by_fid, ex_roots


def format_hit_dict(
    rec: FileRecord,
    *,
    rank: int,
    score: float | None = None,
    relevance_pct: int | None = None,
    hit_reason: str = "关键词匹配",
    hit_start_sec: float | None = None,
    hit_end_sec: float | None = None,
    matched_sub_take: dict[str, Any] | None = None,
    reaper_item: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize one ``FileRecord`` + hit telemetry into a compact LLM-friendly dict."""
    window = (
        [round(float(hit_start_sec), 4), round(float(hit_end_sec), 4)]
        if hit_start_sec is not None and hit_end_sec is not None
        else None
    )
    hints: list[str] = []
    if rec.duration_sec > 2.2 and window is None and matched_sub_take is None:
        hints.append(
            f"duration {rec.duration_sec:.2f}s: run `whistle-cli inspect --ids {rec.id}` "
            "to split multi-take bounds & get exact peak_src_sec"
        )
    out: dict[str, Any] = {
        "rank": rank,
        "file_id": rec.id,
        "path": str(rec.full_path),
        "filename": rec.filename,
        "package": rec.package,
        "description": _truncate_text(rec.description or rec.embedded_text),
        "duration_sec": round(float(rec.duration_sec), 4),
        "sample_rate": int(rec.sample_rate),
        "channels": int(rec.channels),
        "bit_depth": int(rec.bit_depth),
        "score": round(float(score), 4) if score is not None else None,
        "relevance_pct": int(relevance_pct) if relevance_pct is not None else None,
        "hit_reason": hit_reason,
        "hit_window": window,
        "hints": hints,
    }
    if matched_sub_take is not None:
        out["matched_sub_take"] = matched_sub_take
    if reaper_item is not None:
        out["reaper_item"] = reaper_item
    return out


class WhistleAgentService:
    """Thread-safe service coordinating LibraryStore, LibraryVectorIndex, and AiSearchEngine."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        profile: str = "large",
        hf_cache_root: str | Path | None = None,
        store: LibraryStore | None = None,
        engine_getter: Callable[[], AiSearchEngine | None] | None = None,
        index_getter: Callable[[], LibraryVectorIndex | None] | None = None,
        engine_peek: Callable[[], AiSearchEngine | None] | None = None,
        index_peek: Callable[[], LibraryVectorIndex | None] | None = None,
        owner: str = "headless",
    ) -> None:
        self.db_path = Path(db_path).resolve()
        self.data_dir = self.db_path.parent
        self.profile = profile
        self.hf_cache_root = Path(hf_cache_root) if hf_cache_root is not None else None
        self.owner = owner
        self._lock = threading.RLock()

        self._owns_store = store is None
        self.store = store if store is not None else LibraryStore(self.db_path)
        self._external_engine_getter = engine_getter
        self._external_index_getter = index_getter
        self._external_engine_peek = engine_peek
        self._external_index_peek = index_peek
        self._cached_external_engine: AiSearchEngine | None = None
        self._cached_external_index: LibraryVectorIndex | None = None

        self._index: LibraryVectorIndex | None = None
        self._engine: AiSearchEngine | None = None
        self._index_mtime_ns: int = -1

    def _index_db_mtime_ns(self) -> int:
        idx_db = vector_dir_for_db(self.db_path, self.profile) / "index.sqlite3"
        try:
            return idx_db.stat().st_mtime_ns
        except OSError:
            return -1

    def _get_index(self) -> LibraryVectorIndex:
        if self._external_index_getter is not None:
            ext_idx = self._external_index_getter()
            if ext_idx is None:
                raise RuntimeError("Desktop AI index is unavailable or shutting down.")
            self._cached_external_index = ext_idx
            return ext_idx
        with self._lock:
            cur_mtime = self._index_db_mtime_ns()
            if self._index is None or cur_mtime != self._index_mtime_ns:
                if self._index is not None and hasattr(self._index, "close"):
                    try:
                        self._index.close()
                    except Exception:
                        pass
                vec_dir = vector_dir_for_db(self.db_path, self.profile)
                self._index = LibraryVectorIndex(vec_dir, profile=self.profile)
                if self._engine is not None:
                    self._engine.index = self._index
                self._index_mtime_ns = self._index_db_mtime_ns()
            return self._index

    def _get_engine(self) -> AiSearchEngine:
        if self._external_engine_getter is not None:
            ext_eng = self._external_engine_getter()
            if ext_eng is None:
                raise RuntimeError("Desktop AI engine is unavailable or shutting down.")
            self._cached_external_engine = ext_eng
            return ext_eng
        with self._lock:
            idx = self._get_index()
            if self._engine is None:
                self._engine = AiSearchEngine(
                    self.store,
                    idx,
                    hf_cache_root=self.hf_cache_root,
                )
            return self._engine

    def loaded_models(self) -> list[str]:
        """Pure read-only inspection of loaded models; never initializes AI engine or index."""
        if self._external_engine_peek is not None:
            eng = self._external_engine_peek()
        elif self._external_engine_getter is not None:
            eng = self._cached_external_engine
        else:
            eng = self._engine
        if eng is None:
            return []
        loaded: list[str] = []
        if getattr(eng, "_text_loaded", False):
            loaded.append("text")
        if getattr(eng, "_audio_loaded", False):
            loaded.append("audio")
        coord = getattr(eng, "_coordinator", None)
        if coord is not None and hasattr(coord, "loaded_towers"):
            for tower in coord.loaded_towers():
                if tower not in loaded:
                    loaded.append(tower)
        return loaded

    def close_current_thread(self) -> None:
        """Close the calling thread's SQLite connections on store and any opened vector index."""
        if hasattr(self.store, "close_current_thread"):
            try:
                self.store.close_current_thread()
            except Exception:
                pass
        indices: list[Any] = []
        if self._index is not None:
            indices.append(self._index)
        if self._cached_external_index is not None:
            indices.append(self._cached_external_index)
        if self._external_index_peek is not None:
            try:
                peeked = self._external_index_peek()
            except Exception:
                peeked = None
            if peeked is not None:
                indices.append(peeked)
        seen: set[int] = set()
        for idx in indices:
            if id(idx) in seen:
                continue
            seen.add(id(idx))
            if hasattr(idx, "close_current_thread"):
                try:
                    idx.close_current_thread()
                except Exception:
                    pass

    def unload_gpu_models(self) -> None:
        """Unload owned GPU encoders (never closes an engine borrowed from BrowserWindow)."""
        with self._lock:
            if self._engine is not None:
                self._engine.close()
                self._engine = None

    def close(self) -> None:
        with self._lock:
            if self._engine is not None:
                self._engine.close()
                self._engine = None
            if self._index is not None and hasattr(self._index, "close"):
                try:
                    self._index.close()
                except Exception:
                    pass
                self._index = None
            if self._owns_store:
                self.store.close()

    # -- filters, diversity & acoustic post-screening ----------------------
    def _resolve_collection_id(self, collection: int | str | None) -> int | None:
        if collection is None or collection == "":
            return None
        if isinstance(collection, int):
            return collection
        raw = str(collection).strip()
        if not raw:
            return None
        if raw.isdigit():
            return int(raw)
        target = raw.casefold()
        for col in self.store.list_collections():
            if col.name.strip().casefold() == target:
                return col.id
        raise ValueError(f"Collection not found: {collection!r}")

    def _build_filter(
        self, spec: dict[str, Any], criteria: AcousticCriteria | None = None
    ) -> QueryFilter:
        online_only = bool(spec.get("online_only", True))
        match_subtake = bool(spec.get("match_subtake", False))
        has_subtake_max = criteria is not None and criteria.subtake_max_dur is not None

        min_d = float(spec["min_dur"]) if spec.get("min_dur") is not None else None
        if min_d is None and criteria is not None and criteria.subtake_min_dur is not None:
            # Whole file duration is always >= its sub-take duration: safe SQL index bound!
            min_d = float(criteria.subtake_min_dur)

        if spec.get("max_dur") is not None:
            raw_max = float(spec["max_dur"])
            if match_subtake:
                # Allow multi-take sausage files up to 45s (or 25x target take) into candidate pool.
                max_d: float | None = max(45.0, raw_max * 25.0)
            else:
                max_d = raw_max
        elif has_subtake_max:
            assert criteria is not None and criteria.subtake_max_dur is not None
            max_d = max(45.0, float(criteria.subtake_max_dur) * 25.0)
        else:
            max_d = None

        return QueryFilter(
            ext=spec.get("ext") or None,
            min_duration=min_d,
            max_duration=max_d,
            favorites_only=bool(spec.get("favorites_only", False)),
            online_only=online_only,
            collection_id=self._resolve_collection_id(spec.get("collection")),
        )

    def _diversify_candidates(
        self,
        entries: list[dict[str, Any]],
        *,
        target_count: int,
        max_per_package: int | None,
        diversity: str | None,
        sort_mode: str = "diversified",
        use_vector_mmr: bool,
    ) -> list[dict[str, Any]]:
        """Apply per-package caps, package stride spreading, and CLAP2 MMR deduplication."""
        if not entries:
            return []

        div = (diversity or "").strip().lower()
        if div and div not in ("low", "medium", "high"):
            raise ValueError(f"Unsupported diversity={diversity!r}; expected low|medium|high")

        eff_cap = max_per_package
        if eff_cap is None and div == "high":
            eff_cap = 2

        if sort_mode == "filename":
            if not eff_cap or eff_cap <= 0:
                return entries[:target_count]
            fn_counts: dict[str, int] = {}
            fn_kept: list[dict[str, Any]] = []
            for item in entries:
                bkey = _rec_bucket_key(item["rec"])
                c = fn_counts.get(bkey, 0)
                if c >= eff_cap:
                    continue
                fn_counts[bkey] = c + 1
                fn_kept.append(item)
                if len(fn_kept) >= target_count:
                    break
            return fn_kept

        # Step 1: Enforce hard per-package cap (if any) and compute package-repetition penalty.
        pkg_counts: dict[str, int] = {}
        capped: list[tuple[float, int, dict[str, Any]]] = []
        for idx, item in enumerate(entries):
            rec: FileRecord = item["rec"]
            bkey = _rec_bucket_key(rec)
            occ = pkg_counts.get(bkey, 0)
            if eff_cap is not None and eff_cap > 0 and occ >= eff_cap:
                continue
            pkg_counts[bkey] = occ + 1

            raw_score = item.get("score")
            if raw_score is not None:
                # Soft score penalty for repeated hits from the same library pack.
                penalty = (0.045 if div == "high" else (0.025 if div == "medium" else 0.012)) * occ
                adj_score = float(raw_score) - penalty
                capped.append((-adj_score, idx, item))
            else:
                stride = 14 if div == "high" else (3 if div == "low" else 7)
                capped.append((float(idx + occ * stride), idx, item))

        capped.sort(key=lambda x: (x[0], x[1]))
        ordered = [x[2] for x in capped]

        if not (use_vector_mmr and div in ("medium", "high")) or len(ordered) <= 2:
            return ordered[:target_count]

        # Step 2: Acoustic vector MMR reranking on top pool (zero audio decoding — reads audio.f16).
        mmr_pool = ordered[: min(len(ordered), max(target_count * 3, 36), 72)]
        tail_rest = ordered[len(mmr_pool) :]
        idx_store = self._get_index()
        vecs: list[np.ndarray | None] = [
            idx_store.get_file_audio_vector(it["rec"].id) for it in mmr_pool
        ]
        if not any(v is not None for v in vecs):
            return ordered[:target_count]

        lam = 0.65 if div == "high" else 0.80
        scores = [
            float(it["score"]) if it.get("score") is not None else max(0.1, 1.0 - i * 0.015)
            for i, it in enumerate(mmr_pool)
        ]
        s_max = max(scores) or 1.0
        s_min = min(scores)
        s_span = max(1e-4, s_max - s_min)
        norm_scores = [0.25 + 0.75 * ((s - s_min) / s_span) for s in scores]

        selected_indices: list[int] = []
        selected_vecs: list[np.ndarray] = []
        remaining = list(range(len(mmr_pool)))

        while remaining and len(selected_indices) < target_count:
            best_pos = 0
            best_mmr = -1e9
            for r_pos, cand_i in enumerate(remaining):
                rel = norm_scores[cand_i]
                c_vec = vecs[cand_i]
                if c_vec is not None and selected_vecs:
                    max_sim = max(float(np.dot(c_vec, sv)) for sv in selected_vecs)
                else:
                    max_sim = 0.0
                mmr_val = lam * rel - (1.0 - lam) * max(0.0, max_sim)
                if mmr_val > best_mmr:
                    best_mmr = mmr_val
                    best_pos = r_pos

            chosen_i = remaining.pop(best_pos)
            selected_indices.append(chosen_i)
            chosen_vec = vecs[chosen_i]
            if chosen_vec is not None:
                selected_vecs.append(chosen_vec)

        out = [mmr_pool[i] for i in selected_indices]
        if len(out) < target_count:
            used = set(selected_indices)
            out.extend(mmr_pool[i] for i in range(len(mmr_pool)) if i not in used)
            out.extend(tail_rest)
        return out[:target_count]

    def _post_process_ranked_candidates(
        self,
        candidates: list[dict[str, Any]],
        *,
        limit: int,
        spec: dict[str, Any],
        criteria: AcousticCriteria,
        excluded_fids: set[int],
        excluded_slices: dict[int, list[tuple[float, float]]],
        excluded_roots: set[int],
        sort_mode: str = "diversified",
        use_vector_mmr: bool,
        deadline_mono: float | None = None,
    ) -> tuple[list[dict[str, Any]], int, bool]:
        """Filter exclusions, diversify packages/vectors, and run time-bounded acoustic screen."""
        filtered = [
            c
            for c in candidates
            if c["rec"].id not in excluded_fids and c["rec"].root_id not in excluded_roots
        ]

        max_per_pkg = (
            int(spec["max_per_package"]) if spec.get("max_per_package") is not None else None
        )
        diversity = str(spec.get("diversity") or "").strip() or None

        need_acoustic = criteria.active or bool(excluded_slices)
        div_target = min(len(filtered), max(limit * 4, 48), 80) if need_acoustic else limit
        diversified = self._diversify_candidates(
            filtered,
            target_count=div_target,
            max_per_package=max_per_pkg,
            diversity=diversity,
            sort_mode=sort_mode,
            use_vector_mmr=use_vector_mmr,
        )

        if not need_acoustic:
            return diversified[:limit], 0, False

        eff_deadline = deadline_mono
        if eff_deadline is None:
            budget = float(
                spec.get("acoustic_timeout_sec")
                if spec.get("acoustic_timeout_sec") is not None
                else DEFAULT_LAYER_ACOUSTIC_BUDGET_SEC
            )
            eff_deadline = time.monotonic() + max(0.05, budget)

        screened_out: list[dict[str, Any]] = []
        inspected_count = 0
        budget_exhausted = False

        def _screen_one(cand: dict[str, Any]) -> tuple[dict[str, Any] | None, bool]:
            rec_i: FileRecord = cand["rec"]
            ex_ranges = excluded_slices.get(rec_i.id, [])
            if not criteria.active and not ex_ranges:
                return cand, False
            if time.monotonic() >= eff_deadline:
                return None, False
            if not rec_i.full_path.is_file():
                return None, False
            hit_win = (
                (float(cand["hit_start_sec"]), float(cand["hit_end_sec"]))
                if cand.get("hit_start_sec") is not None and cand.get("hit_end_sec") is not None
                else None
            )
            try:
                screened = screen_file_acoustics(
                    rec_i.full_path,
                    file_id=rec_i.id,
                    hit_window=hit_win,
                    criteria=criteria,
                    excluded_ranges=ex_ranges,
                    max_analyze_sec=16.0,
                )
            except Exception:
                return None, True
            if screened is None:
                return None, True

            take = screened["best_sub_take"]
            tag_parts = [
                f"take#{take['index']}/{screened['sub_take_count']}",
                f"{take['span_src_sec']:.2f}s",
            ]
            if take["is_tonal"] and take["pitch_note"]:
                tag_parts.append(str(take["pitch_note"]))
            elif criteria.tonality in ("low", "unpitched", "noise"):
                tag_parts.append(f"非乐音({take['tonality_score']:.2f})")

            return (
                {
                    **cand,
                    "hit_reason": f"{cand['hit_reason']} · 声学({', '.join(tag_parts)})",
                    "matched_sub_take": take,
                    "sub_take_count": screened["sub_take_count"],
                    "reaper_item": screened["reaper_item"],
                },
                True,
            )

        from concurrent.futures import ThreadPoolExecutor

        batch_step = min(8, max(2, limit + 2))
        with ThreadPoolExecutor(max_workers=min(4, batch_step)) as pool:
            for b_start in range(0, len(diversified), batch_step):
                if time.monotonic() >= eff_deadline:
                    budget_exhausted = True
                    break
                chunk = diversified[b_start : b_start + batch_step]
                for enriched_opt, did_inspect in pool.map(_screen_one, chunk):
                    if did_inspect:
                        inspected_count += 1
                    if enriched_opt is not None:
                        screened_out.append(enriched_opt)
                        if len(screened_out) >= limit:
                            break
                if len(screened_out) >= limit:
                    break
                if (b_start + batch_step) < len(diversified) and time.monotonic() >= eff_deadline:
                    budget_exhausted = True
                    break

        return screened_out[:limit], inspected_count, budget_exhausted

    def _query_fts_candidates(
        self,
        query: str,
        *,
        qfilter: QueryFilter,
        collection_raw: int | str | None = None,
        root_id: int | None,
        folder_rel_path: str,
        excluded_roots: set[int],
        excluded_fids: set[int],
        sort_mode: str,
        fetch_limit: int,
    ) -> tuple[list[FileRecord], int, str]:
        """Single-source stdlib FTS5/abs-path candidate query shared 1:1 with ``sqlite_fast``."""
        _ensure_whistle_cli_importable()
        from whistle_cli.sqlite_fast import query_keyword_rows_ro

        eff_col = collection_raw if collection_raw is not None else qfilter.collection_id
        rows, total, _root_paths, _sort, note = query_keyword_rows_ro(
            self.db_path,
            query,
            min_dur=qfilter.min_duration,
            max_dur=qfilter.max_duration,
            ext=qfilter.ext,
            favorites_only=qfilter.favorites_only,
            online_only=qfilter.online_only,
            collection=eff_col,
            root_id=root_id,
            exclude_roots=excluded_roots or None,
            exclude_file_ids=excluded_fids or None,
            sort=sort_mode,
            folder_rel_path=folder_rel_path,
            limit=fetch_limit,
            max_limit=max(1200, int(fetch_limit)),
            apply_diversify=False,
        )
        ordered_ids = [int(r["id"]) for r in rows]
        rec_map = self.store.get_files_by_ids(ordered_ids) if ordered_ids else {}
        return [rec_map[fid] for fid in ordered_ids if fid in rec_map], total, note

    # -- status ------------------------------------------------------------
    def get_status(self) -> dict[str, Any]:
        self.store.refresh_roots_online()
        roots = self.store.list_roots()
        total = self.store.total_file_count()
        idx = self._get_index()
        cov = idx.coverage(total)
        collections = self.store.list_collections()
        return {
            "ok": True,
            "db_path": str(self.db_path),
            "data_dir": str(self.data_dir),
            "total_files": total,
            "roots": [
                {
                    "id": r.id,
                    "label": r.label,
                    "path": r.path,
                    "is_online": bool(r.is_online and safe_path_exists(r.path)),
                    "file_count": r.file_count,
                    "status": r.status,
                }
                for r in roots
            ],
            "vectors": {
                "profile": cov.profile,
                "text_indexed": cov.text_files,
                "audio_indexed": cov.audio_files,
                "audio_windows": cov.audio_windows,
                "coverage_pct": round(cov.overall_percent, 2),
            },
            "collections": [
                {
                    "id": c.id,
                    "name": c.name,
                    "folder_count": c.folder_count,
                    "file_count": c.file_count,
                }
                for c in collections
            ],
            "worker": {
                "running": True,
                "owner": self.owner,
                "models_loaded": self.loaded_models(),
            },
        }

    # -- search (keyword / semantic / hybrid + batch multi-layer) ----------
    def _batch_prime_query_caches(self, engine: AiSearchEngine, queries: list[str]) -> None:
        """Encode all uncached layer queries in one Qwen3 batch + one CLAP2 batch."""
        plans = [analyze_ai_query(q) for q in queries if (q or "").strip()]
        if not plans:
            return
        cov = engine.index.coverage(self.store.total_file_count())
        slot = engine.inference_slot() if hasattr(engine, "inference_slot") else engine._lock
        with slot:
            if cov.text_files > 0:
                uncached_texts = list(
                    dict.fromkeys(
                        p.positive_text_query
                        for p in plans
                        if p.positive_text_query
                        and p.positive_text_query not in engine._text_query_cache
                    )
                )
                if uncached_texts:
                    t_enc = engine._get_text_encoder()
                    t_vecs = np.asarray(t_enc.encode_queries(uncached_texts), dtype=np.float32)
                    for q_str, vec in zip(uncached_texts, t_vecs, strict=False):
                        engine._text_query_cache[q_str] = vec
                        if len(engine._text_query_cache) > engine._query_cache_max:
                            engine._text_query_cache.popitem(last=False)

            if cov.audio_files > 0:
                uncached_prompts = list(
                    dict.fromkeys(
                        p.audio_prompt
                        for p in plans
                        if p.audio_prompt and p.audio_prompt not in engine._audio_prompt_cache
                    )
                )
                if uncached_prompts:
                    a_enc = engine._get_audio_encoder()
                    a_vecs = np.asarray(a_enc.encode_texts(uncached_prompts), dtype=np.float32)
                    for p_str, vec in zip(uncached_prompts, a_vecs, strict=False):
                        engine._audio_prompt_cache[p_str] = vec
                        if len(engine._audio_prompt_cache) > engine._query_cache_max:
                            engine._audio_prompt_cache.popitem(last=False)

    def _serialize_candidates_to_hits(self, chosen: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            format_hit_dict(
                c["rec"],
                rank=idx,
                score=c.get("score"),
                relevance_pct=c.get("relevance_pct"),
                hit_reason=c.get("hit_reason", "关键词匹配"),
                hit_start_sec=c.get("hit_start_sec"),
                hit_end_sec=c.get("hit_end_sec"),
                matched_sub_take=c.get("matched_sub_take"),
                reaper_item=c.get("reaper_item"),
            )
            for idx, c in enumerate(chosen, start=1)
        ]

    def _run_keyword_search(
        self,
        query: str,
        *,
        spec: dict[str, Any],
        qfilter: QueryFilter,
        criteria: AcousticCriteria,
        excluded_fids: set[int],
        excluded_slices: dict[int, list[tuple[float, float]]],
        excluded_roots: set[int],
        root_id: int | None,
        folder_rel_path: str,
        limit: int,
        deadline_mono: float | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        sort_mode = str(spec.get("sort") or "diversified").strip().lower()
        if sort_mode not in ("diversified", "filename"):
            raise ValueError(
                f"Unsupported keyword sort={sort_mode!r}; expected diversified|filename"
            )

        need_pool = (
            sort_mode == "diversified"
            or spec.get("max_per_package") is not None
            or spec.get("diversity") is not None
            or criteria.active
            or bool(excluded_slices)
        )
        fetch_n = min(max(limit * 20, 400), 1200) if need_pool else limit
        recs, total, fts_note = self._query_fts_candidates(
            query,
            qfilter=qfilter,
            collection_raw=spec.get("collection"),
            root_id=root_id,
            folder_rel_path=folder_rel_path,
            excluded_roots=excluded_roots,
            excluded_fids=excluded_fids,
            sort_mode=sort_mode,
            fetch_limit=fetch_n,
        )

        raw_cands = [
            {
                "rec": rec,
                "score": None,
                "relevance_pct": None,
                "hit_reason": "关键词匹配",
                "hit_start_sec": None,
                "hit_end_sec": None,
            }
            for rec in recs
        ]
        chosen, inspected_n, timed_out = self._post_process_ranked_candidates(
            raw_cands,
            limit=limit,
            spec=spec,
            criteria=criteria,
            excluded_fids=excluded_fids,
            excluded_slices=excluded_slices,
            excluded_roots=excluded_roots,
            sort_mode=sort_mode,
            use_vector_mmr=False,
            deadline_mono=deadline_mono,
        )

        hits = self._serialize_candidates_to_hits(chosen)
        notes: list[str] = [fts_note] if fts_note else []
        if inspected_n > 0:
            notes.append(f"声学精筛已检验 {inspected_n} 条候选")
        if timed_out:
            notes.append("声学精筛达到时间预算已提前截断")
        return {
            "mode": "keyword",
            "query": query,
            "sort": sort_mode,
            "count": len(hits),
            "total_candidates": total,
            "acoustic_budget_exhausted": bool(timed_out),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "note": " | ".join(notes),
            "hits": hits,
        }

    def _run_single_ai_or_hybrid(
        self,
        query: str,
        *,
        mode: str,
        spec: dict[str, Any],
        qfilter: QueryFilter,
        criteria: AcousticCriteria,
        excluded_fids: set[int],
        excluded_slices: dict[int, list[tuple[float, float]]],
        excluded_roots: set[int],
        root_id: int | None,
        folder_rel_path: str,
        limit: int,
        deadline_mono: float | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        engine = self._get_engine()
        extra_factor = (
            8 if (criteria.active or spec.get("max_per_package") or spec.get("diversity")) else 4
        )
        pool = min(1000, max(limit * extra_factor, 240) + len(excluded_fids))

        sem_resp = engine.search_semantic(
            query,
            root_id=root_id,
            folder_rel_path=folder_rel_path,
            filters=qfilter,
            limit=pool,
            candidate_pool=max(pool * 2, 1200),
            text_min_score=DEFAULT_TEXT_MIN_SCORE,
            audio_min_score=DEFAULT_AUDIO_MIN_SCORE,
        )

        # Graceful fallback when vector index is completely unbuilt.
        if (
            sem_resp.total_indexed_text == 0
            and sem_resp.total_indexed_audio == 0
            and mode == "hybrid"
        ):
            kw = self._run_keyword_search(
                query,
                spec=spec,
                qfilter=qfilter,
                criteria=criteria,
                excluded_fids=excluded_fids,
                excluded_slices=excluded_slices,
                excluded_roots=excluded_roots,
                root_id=root_id,
                folder_rel_path=folder_rel_path,
                limit=limit,
                deadline_mono=deadline_mono,
            )
            kw["note"] = "AI 向量尚未建库，已自动回退至 FTS5 关键词检索" + (
                f" | {kw['note']}" if kw.get("note") else ""
            )
            return kw

        if mode == "semantic":
            sem_cands = [
                {
                    "rec": rec,
                    "score": h.score,
                    "relevance_pct": h.relevance_pct,
                    "hit_reason": h.hit_reason,
                    "hit_start_sec": h.hit_start_sec,
                    "hit_end_sec": h.hit_end_sec,
                }
                for h, rec in zip(sem_resp.hits, sem_resp.records, strict=False)
            ]
            chosen, inspected_n, timed_out = self._post_process_ranked_candidates(
                sem_cands,
                limit=limit,
                spec=spec,
                criteria=criteria,
                excluded_fids=excluded_fids,
                excluded_slices=excluded_slices,
                excluded_roots=excluded_roots,
                use_vector_mmr=True,
                deadline_mono=deadline_mono,
            )
            hits = self._serialize_candidates_to_hits(chosen)
            notes = [sem_resp.note] if sem_resp.note else []
            if inspected_n > 0:
                notes.append(f"声学精筛已检验 {inspected_n} 条候选")
            if timed_out:
                notes.append("声学精筛达到时间预算已提前截断")
            return {
                "mode": "semantic",
                "query": query,
                "audio_prompt": sem_resp.audio_prompt,
                "exclusions": list(sem_resp.exclusions),
                "count": len(hits),
                "total_candidates": sem_resp.total_candidates,
                "acoustic_budget_exhausted": bool(timed_out),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "note": " | ".join(notes),
                "hits": hits,
            }

        # Hybrid: fuse BM25+diversified FTS5 exact matches with dual-tower AI hits.
        plan = analyze_ai_query(query)
        fts_query_parts: list[str] = []
        if plan.positive_text_query:
            fts_query_parts.append(plan.positive_text_query)
        for ex in plan.hard_exclusions:
            fts_query_parts.append(f"-{ex}")
        fts_q = " ".join(fts_query_parts).strip()

        kw_recs: list[FileRecord] = []
        if fts_q:
            try:
                raw_kw_recs, _, _ = self._query_fts_candidates(
                    fts_q,
                    qfilter=qfilter,
                    collection_raw=spec.get("collection"),
                    root_id=root_id,
                    folder_rel_path=folder_rel_path,
                    excluded_roots=excluded_roots,
                    excluded_fids=excluded_fids,
                    sort_mode="diversified",
                    fetch_limit=600,
                )
                kw_diversified = self._diversify_candidates(
                    [{"rec": r, "score": None} for r in raw_kw_recs],
                    target_count=min(pool, 240),
                    max_per_package=None,
                    diversity="medium",
                    use_vector_mmr=False,
                )
                kw_recs = [it["rec"] for it in kw_diversified]
            except Exception:
                kw_recs = []

        sem_map: dict[int, tuple[int, AiSearchHit, FileRecord]] = {
            h.file_id: (idx + 1, h, rec)
            for idx, (h, rec) in enumerate(zip(sem_resp.hits, sem_resp.records, strict=False))
        }
        kw_map: dict[int, tuple[int, FileRecord]] = {
            rec.id: (idx + 1, rec)
            for idx, rec in enumerate(kw_recs)
            if not _matches_exclusions(rec, plan.hard_exclusions)
        }

        all_ids = list(dict.fromkeys([*sem_map.keys(), *kw_map.keys()]))
        fused: list[tuple[float, int, FileRecord, AiSearchHit | None, bool]] = []
        max_rrf = 1.65 / (DEFAULT_RRF_K + 1.0)
        for fid in all_ids:
            s_entry = sem_map.get(fid)
            k_entry = kw_map.get(fid)
            rec = s_entry[2] if s_entry is not None else k_entry[1]  # type: ignore[index]
            s_rrf = (1.0 / (DEFAULT_RRF_K + s_entry[0])) if s_entry is not None else 0.0
            k_rrf = (0.65 / (DEFAULT_RRF_K + k_entry[0])) if k_entry is not None else 0.0
            rrf_norm = min(1.0, (s_rrf + k_rrf) / max_rrf)
            sem_score = s_entry[1].score if s_entry is not None else 0.58
            combined = 0.55 * sem_score + 0.45 * rrf_norm
            fused.append(
                (
                    combined,
                    fid,
                    rec,
                    s_entry[1] if s_entry is not None else None,
                    k_entry is not None,
                )
            )

        fused.sort(key=lambda it: (-it[0], it[1]))
        hybrid_cands: list[dict[str, Any]] = []
        for comb_score, _fid, rec, s_hit, in_kw in fused:
            if s_hit is not None and in_kw:
                reason = f"精确词+{s_hit.hit_reason}"
            elif s_hit is not None:
                reason = s_hit.hit_reason
            else:
                reason = "精确关键词"
            pct = min(99, max(15, int(round(comb_score * 98.0))))
            hybrid_cands.append(
                {
                    "rec": rec,
                    "score": comb_score,
                    "relevance_pct": pct,
                    "hit_reason": reason,
                    "hit_start_sec": s_hit.hit_start_sec if s_hit is not None else None,
                    "hit_end_sec": s_hit.hit_end_sec if s_hit is not None else None,
                }
            )

        chosen, inspected_n, timed_out = self._post_process_ranked_candidates(
            hybrid_cands,
            limit=limit,
            spec=spec,
            criteria=criteria,
            excluded_fids=excluded_fids,
            excluded_slices=excluded_slices,
            excluded_roots=excluded_roots,
            use_vector_mmr=True,
            deadline_mono=deadline_mono,
        )
        out_hits = self._serialize_candidates_to_hits(chosen)
        notes = [sem_resp.note] if sem_resp.note else []
        if inspected_n > 0:
            notes.append(f"声学精筛已检验 {inspected_n} 条候选")
        if timed_out:
            notes.append("声学精筛达到时间预算已提前截断")

        return {
            "mode": "hybrid",
            "query": query,
            "audio_prompt": sem_resp.audio_prompt,
            "exclusions": list(sem_resp.exclusions),
            "count": len(out_hits),
            "total_candidates": len(all_ids),
            "acoustic_budget_exhausted": bool(timed_out),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "note": " | ".join(notes),
            "hits": out_hits,
        }

    def _execute_one_search_spec(
        self,
        spec: dict[str, Any],
        *,
        default_mode: str,
        default_limit: int,
        deadline_mono: float | None = None,
    ) -> dict[str, Any]:
        query = str(spec.get("query") or "").strip()
        mode = str(spec.get("mode") or default_mode).strip().lower()
        if mode not in ("hybrid", "semantic", "keyword"):
            raise ValueError(f"Unsupported search mode {mode!r}; expected hybrid|semantic|keyword")
        limit = max(1, min(int(spec.get("limit") or default_limit), 200))
        root_id = int(spec["root_id"]) if spec.get("root_id") is not None else None
        folder_rel = str(spec.get("folder") or "").strip("/")

        criteria = parse_acoustic_criteria(spec)
        ex_fids, ex_slices, ex_roots = parse_exclusion_specs(spec)
        qfilter = self._build_filter(spec, criteria=criteria)

        if mode == "keyword":
            res = self._run_keyword_search(
                query,
                spec=spec,
                qfilter=qfilter,
                criteria=criteria,
                excluded_fids=ex_fids,
                excluded_slices=ex_slices,
                excluded_roots=ex_roots,
                root_id=root_id,
                folder_rel_path=folder_rel,
                limit=limit,
                deadline_mono=deadline_mono,
            )
        else:
            res = self._run_single_ai_or_hybrid(
                query,
                mode=mode,
                spec=spec,
                qfilter=qfilter,
                criteria=criteria,
                excluded_fids=ex_fids,
                excluded_slices=ex_slices,
                excluded_roots=ex_roots,
                root_id=root_id,
                folder_rel_path=folder_rel,
                limit=limit,
                deadline_mono=deadline_mono,
            )

        for meta_key in ("cue_id", "layer_id"):
            if spec.get(meta_key) is not None and str(spec.get(meta_key)) != "":
                res[meta_key] = spec[meta_key]
        return res

    def search(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute single search or multi-layer batch search (``layers: [...]``)."""
        t0 = time.perf_counter()
        self.store.refresh_roots_online()
        default_mode = str(payload.get("mode") or "hybrid").strip().lower()
        if default_mode not in ("hybrid", "semantic", "keyword"):
            raise ValueError(
                f"Unsupported search mode {default_mode!r}; expected hybrid|semantic|keyword"
            )

        layers = payload.get("layers")
        if isinstance(layers, list):
            if not layers:
                raise ValueError("'layers' array must not be empty")
            merged_specs: list[dict[str, Any]] = []
            for idx, layer in enumerate(layers):
                l_id = str(layer.get("layer_id") or layer.get("id") or f"layer_{idx + 1}")
                if not str(layer.get("query") or "").strip():
                    raise ValueError(f"Batch search layer {l_id!r} requires a non-empty 'query'")
                m = _merge_layer_spec(payload, layer)
                m["layer_id"] = l_id
                merged_specs.append(m)

            ai_queries = [
                str(m.get("query") or "")
                for m in merged_specs
                if str(m.get("mode") or default_mode).strip().lower() in ("hybrid", "semantic")
            ]
            if ai_queries:
                self._batch_prime_query_caches(self._get_engine(), ai_queries)

            batch_budget = float(
                payload.get("acoustic_timeout_sec")
                if payload.get("acoustic_timeout_sec") is not None
                else DEFAULT_BATCH_ACOUSTIC_BUDGET_SEC
            )
            batch_deadline = time.monotonic() + max(0.05, batch_budget)

            layer_results: list[dict[str, Any]] = []
            for merged in merged_specs:
                l_deadline = min(
                    batch_deadline,
                    time.monotonic()
                    + float(
                        merged.get("acoustic_timeout_sec")
                        if merged.get("acoustic_timeout_sec") is not None
                        else DEFAULT_LAYER_ACOUSTIC_BUDGET_SEC
                    ),
                )
                res = self._execute_one_search_spec(
                    merged,
                    default_mode=default_mode,
                    default_limit=10,
                    deadline_mono=l_deadline,
                )
                res["layer_id"] = merged["layer_id"]
                layer_results.append(res)

            out: dict[str, Any] = {
                "batch": True,
                "layer_count": len(layer_results),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "layers": layer_results,
            }
            if payload.get("cue_id"):
                out["cue_id"] = payload["cue_id"]
            return out

        return self._execute_one_search_spec(payload, default_mode=default_mode, default_limit=15)

    # -- find similar (library file_id OR external audio path + sub_query) --
    def _find_similar_external_path(
        self,
        engine: AiSearchEngine,
        seed_path: Path,
        *,
        seed_range: tuple[float, float] | None,
        root_id: int | None,
        folder_rel_path: str,
        qfilter: QueryFilter,
        limit: int,
        min_score: float,
    ) -> AiSearchResponse:
        t0 = time.perf_counter()
        if not seed_path.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {seed_path}")
        cov = engine.index.coverage(self.store.total_file_count())
        if seed_range is not None:
            s0 = max(0.0, float(seed_range[0]))
            s1 = max(s0 + 0.05, float(seed_range[1]))
            win = (s0, s1)
            label = f"{seed_path.name} [{_fmt_window_clock(s0)}-{_fmt_window_clock(s1)}]"
        else:
            from audiosearch.audioio.decode import open_audio_file

            with open_audio_file(seed_path) as h:
                dur = len(h) / float(max(1, int(h.samplerate)))
            win = (0.0, min(10.0, max(0.25, dur)))
            label = seed_path.name

        if cov.audio_files == 0:
            return AiSearchResponse(
                mode="similar",
                query_text=label,
                hits=(),
                records=(),
                total_indexed_text=cov.text_files,
                total_indexed_audio=0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                seed_label=label,
                seed_range=seed_range,
                note="声波向量索引为空，请先建立 AI 向量索引。",
            )

        scoped_ids = engine._resolve_scope(
            root_id=root_id,
            folder_id=None,
            folder_rel_path=folder_rel_path,
            filters=qfilter,
        )
        seed_vec = engine._encode_seed_audio(seed_path, win)
        eff_limit = max(1, min(int(limit), 5000))
        fetch_k = min(15000, max(eff_limit * 3, 1000))
        matches = engine._search_audio_index(
            seed_vec,
            top_k=fetch_k,
            min_score=min_score,
            allowed_file_ids=scoped_ids,
        )
        rec_map = self.store.get_files_by_ids([m.file_id for m in matches])
        seed_resolved = seed_path.resolve()

        hits: list[AiSearchHit] = []
        records: list[FileRecord] = []
        for match in matches:
            rec = rec_map.get(match.file_id)
            if rec is None:
                continue
            try:
                if rec.full_path.resolve() == seed_resolved:
                    continue
            except OSError:
                pass
            if len(hits) >= eff_limit:
                break
            pct = min(99, max(1, int(round(match.score * 100.0))))
            is_long = rec.duration_sec > 10.0
            hit_start = match.start_sec if is_long else None
            hit_end = match.end_sec if is_long else None
            reason = f"音色相似 {pct}%"
            if hit_start is not None and hit_end is not None:
                reason += f" · {_fmt_window_clock(hit_start)}-{_fmt_window_clock(hit_end)}"
            hits.append(
                AiSearchHit(
                    file_id=rec.id,
                    rank=len(hits) + 1,
                    score=match.score,
                    relevance_pct=pct,
                    hit_reason=reason,
                    audio_score=match.score,
                    hit_start_sec=hit_start,
                    hit_end_sec=hit_end,
                )
            )
            records.append(rec)

        return AiSearchResponse(
            mode="similar",
            query_text=label,
            hits=tuple(hits),
            records=tuple(records),
            total_indexed_text=cov.text_files,
            total_indexed_audio=cov.audio_files,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            seed_label=label,
            seed_range=seed_range,
            note=f"外部参考：{label}",
            total_candidates=len(matches),
            result_limit=eff_limit,
        )

    def find_similar(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.store.refresh_roots_online()
        engine = self._get_engine()
        limit = max(1, min(int(payload.get("limit") or 15), 200))
        sub_query = str(payload.get("sub_query") or "").strip()

        criteria = parse_acoustic_criteria(payload)
        ex_fids, ex_slices, ex_roots = parse_exclusion_specs(payload)
        qfilter = self._build_filter(payload, criteria=criteria)

        need_wide_pool = bool(
            sub_query
            or criteria.active
            or payload.get("max_per_package") is not None
            or payload.get("diversity") is not None
            or ex_fids
            or ex_slices
        )
        base_limit = max(limit * 6, 300) + len(ex_fids) if need_wide_pool else limit
        min_score = float(payload.get("min_score") or DEFAULT_SIMILAR_MIN_SCORE)
        exclude_same_pkg = bool(payload.get("exclude_same_package", False))
        root_id = int(payload["root_id"]) if payload.get("root_id") is not None else None
        folder_rel = str(payload.get("folder") or "").strip("/")

        s0 = (
            payload.get("start_sec")
            if payload.get("start_sec") is not None
            else payload.get("src_start_sec")
        )
        s1 = (
            payload.get("end_sec")
            if payload.get("end_sec") is not None
            else payload.get("src_end_sec")
        )
        seed_range = (float(s0), float(s1)) if (s0 is not None and s1 is not None) else None

        if payload.get("file_id") is not None:
            fid = int(payload["file_id"])
            if seed_range is not None:
                resp = engine.find_similar_range(
                    fid,
                    seed_range[0],
                    seed_range[1],
                    root_id=root_id,
                    folder_rel_path=folder_rel,
                    filters=qfilter,
                    exclude_same_folder_or_package=exclude_same_pkg,
                    limit=base_limit,
                    min_score=min_score,
                )
            else:
                resp = engine.find_similar_file(
                    fid,
                    root_id=root_id,
                    folder_rel_path=folder_rel,
                    filters=qfilter,
                    exclude_same_folder_or_package=exclude_same_pkg,
                    limit=base_limit,
                    min_score=min_score,
                )
        elif payload.get("path"):
            resp = self._find_similar_external_path(
                engine,
                Path(str(payload["path"])),
                seed_range=seed_range,
                root_id=root_id,
                folder_rel_path=folder_rel,
                qfilter=qfilter,
                limit=base_limit,
                min_score=min_score,
            )
        else:
            raise ValueError("Pass either 'file_id' or 'path' for similarity search")

        if sub_query and resp.records:
            resp = engine.refine_similar_semantic(sub_query, base_resp=resp)

        sim_cands = [
            {
                "rec": rec,
                "score": h.score,
                "relevance_pct": h.relevance_pct,
                "hit_reason": h.hit_reason,
                "hit_start_sec": h.hit_start_sec,
                "hit_end_sec": h.hit_end_sec,
            }
            for h, rec in zip(resp.hits, resp.records, strict=False)
        ]
        chosen, inspected_n, timed_out = self._post_process_ranked_candidates(
            sim_cands,
            limit=limit,
            spec=payload,
            criteria=criteria,
            excluded_fids=ex_fids,
            excluded_slices=ex_slices,
            excluded_roots=ex_roots,
            use_vector_mmr=True,
        )
        hits = self._serialize_candidates_to_hits(chosen)
        notes = [resp.note] if resp.note else []
        if inspected_n > 0:
            notes.append(f"声学精筛已检验 {inspected_n} 条候选")
        if timed_out:
            notes.append("声学精筛达到时间预算已提前截断")

        return {
            "mode": resp.mode,
            "seed_file_id": resp.seed_file_id,
            "seed_label": resp.seed_label,
            "sub_query": sub_query,
            "count": len(hits),
            "total_candidates": resp.total_candidates,
            "acoustic_budget_exhausted": bool(timed_out),
            "elapsed_ms": resp.elapsed_ms,
            "note": " | ".join(notes),
            "hits": hits,
        }

    # -- inspect, preview & loudness-matched audition -----------------------
    def inspect_items(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_specs: list[dict[str, Any]] = []
        if isinstance(payload.get("items"), list):
            for it in payload["items"]:
                if isinstance(it, dict):
                    raw_specs.append(it)
        for x in payload.get("file_ids") or []:
            raw_specs.append({"file_id": int(x)})
        for p_str in payload.get("paths") or []:
            if str(p_str).strip():
                raw_specs.append({"path": str(p_str).strip()})

        split_sub_takes = bool(payload.get("split_sub_takes", True))
        min_silence = float(payload.get("min_silence_sec", 0.12))
        min_take = float(payload.get("min_take_sec", 0.035))

        win_raw = payload.get("window")
        window: tuple[float, float | None] | None = None
        if isinstance(win_raw, list | tuple) and len(win_raw) == 2:
            window = (float(win_raw[0]), float(win_raw[1]) if win_raw[1] is not None else None)

        file_ids = [int(s["file_id"]) for s in raw_specs if s.get("file_id") is not None]
        rec_map = self.store.get_files_by_ids(file_ids) if file_ids else {}
        results: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        entries: list[dict[str, Any]] = []

        for idx, spec in enumerate(raw_specs):
            fid = int(spec["file_id"]) if spec.get("file_id") is not None else None
            raw_p = spec.get("path") or spec.get("file_path")
            meta = _copy_passthrough_meta(spec)
            try:
                if fid is not None:
                    rec = rec_map.get(fid)
                    if rec is None:
                        raise KeyError(f"file_id {fid} not found")
                    target_path = rec.full_path
                elif raw_p:
                    target_path = Path(str(raw_p))
                else:
                    raise ValueError("Each inspect entry requires 'file_id' or 'path'")

                res = inspect_audio_file(
                    target_path,
                    file_id=fid,
                    window=window,
                    split_sub_takes=split_sub_takes,
                    min_silence_sec=min_silence,
                    min_take_sec=min_take,
                )
                item_out = {"input_index": idx, "status": "ok", **meta, **res}
                results.append(item_out)
                entries.append(item_out)
            except Exception as exc:
                err_out = {
                    "index": idx,
                    "input_index": idx,
                    "status": "error",
                    **meta,
                    "file_id": fid,
                    "path": str(raw_p or ""),
                    "error": f"{type(exc).__name__}: {exc}",
                }
                errors.append(err_out)
                entries.append(err_out)

        return {
            "requested_count": len(raw_specs),
            "count": len(results),
            "error_count": len(errors),
            "partial_failure": bool(errors and results),
            "entries": entries,
            "items": results,
            "errors": errors,
        }

    def prepare_previews(self, payload: dict[str, Any]) -> dict[str, Any]:
        if bool(payload.get("concat", False)):
            return self.prepare_audition(payload)
        items = payload.get("items")
        if not isinstance(items, list) or not items:
            raise ValueError("'items' must be a non-empty list of preview specs")
        sr = int(payload.get("sample_rate") or DEFAULT_PREVIEW_SR)
        mono = bool(payload.get("mono", True))
        max_clip_sec = float(payload.get("max_clip_sec") or DEFAULT_MAX_CLIP_SEC)
        max_cached = int(payload.get("max_cached_files") or DEFAULT_MAX_CACHED_FILES)
        return prepare_preview_batch(
            items,
            store=self.store,
            data_dir=self.data_dir,
            sample_rate=sr,
            mono=mono,
            max_clip_sec=max_clip_sec,
            max_cached_files=max_cached,
        )

    def prepare_audition(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Build loudness-matched concatenated audition WAV strip(s) grouped by layer.

        Accepts either explicit candidate ``items`` or inline search ``query`` per layer!
        """
        t0 = time.perf_counter()
        self.store.refresh_roots_online()
        preview_dir = Path(self.data_dir) / PREVIEW_SUBDIR
        preview_dir.mkdir(parents=True, exist_ok=True)

        sr = int(payload.get("sample_rate") or DEFAULT_PREVIEW_SR)
        clip_max_sec = float(
            payload.get("clip_max_sec") or payload.get("max_clip_sec") or DEFAULT_AUDITION_CLIP_SEC
        )
        gap_sec = float(
            payload.get("gap_sec")
            if payload.get("gap_sec") is not None
            else DEFAULT_AUDITION_GAP_SEC
        )
        match_loudness = bool(payload.get("match_loudness", True))
        target_rms = float(
            payload.get("target_rms_dbfs")
            if payload.get("target_rms_dbfs") is not None
            else DEFAULT_TARGET_RMS_DBFS
        )
        max_boost = float(
            payload.get("max_boost_db")
            if payload.get("max_boost_db") is not None
            else DEFAULT_MAX_BOOST_DB
        )
        peak_ceiling = float(
            payload.get("peak_ceiling_dbfs")
            if payload.get("peak_ceiling_dbfs") is not None
            else DEFAULT_PEAK_CEILING_DBFS
        )
        max_cached = int(payload.get("max_cached_files") or DEFAULT_MAX_CACHED_FILES)

        raw_layers = payload.get("layers")
        if isinstance(raw_layers, list):
            if not raw_layers:
                raise ValueError("'layers' array in audition payload must not be empty")
            layer_specs = raw_layers
        else:
            layer_specs = [payload]

        # Batch-prime GPU encoders if any audition layer specifies an inline search query.
        default_mode = str(payload.get("mode") or "hybrid").strip().lower()
        inline_ai_queries = [
            str(ls.get("query") or "")
            for ls in layer_specs
            if not ls.get("items")
            and str(ls.get("query") or "").strip()
            and str(ls.get("mode") or default_mode).strip().lower() in ("hybrid", "semantic")
        ]
        if inline_ai_queries:
            self._batch_prime_query_caches(self._get_engine(), inline_ai_queries)

        batch_budget = float(
            payload.get("acoustic_timeout_sec")
            if payload.get("acoustic_timeout_sec") is not None
            else DEFAULT_BATCH_ACOUSTIC_BUDGET_SEC
        )
        batch_deadline = time.monotonic() + max(0.05, batch_budget)

        strips: list[dict[str, Any]] = []
        total_slots = 0
        total_errors = 0

        for l_idx, l_spec in enumerate(layer_specs):
            merged = (
                _merge_layer_spec(payload, l_spec) if isinstance(raw_layers, list) else dict(l_spec)
            )
            layer_id = str(
                l_spec.get("layer_id")
                or l_spec.get("id")
                or payload.get("layer_id")
                or (f"layer_{l_idx + 1}" if isinstance(raw_layers, list) else "candidates")
            )
            cue_id_val = merged.get("cue_id")
            cue_id = str(cue_id_val) if cue_id_val is not None and str(cue_id_val) != "" else None

            criteria = parse_acoustic_criteria(merged)
            ex_fids, ex_slices, _ = parse_exclusion_specs(merged)

            cand_items: list[dict[str, Any]] = []
            if isinstance(l_spec.get("items"), list) and l_spec["items"]:
                for it in l_spec["items"]:
                    if not isinstance(it, dict):
                        fid_int = int(it)
                        if fid_int not in ex_fids:
                            cand_items.append({"file_id": fid_int})
                        continue
                    fid_opt = int(it["file_id"]) if it.get("file_id") is not None else None
                    if fid_opt is not None and fid_opt in ex_fids:
                        continue
                    cand_items.append(it)
            elif str(merged.get("query") or "").strip():
                l_deadline = min(
                    batch_deadline,
                    time.monotonic()
                    + float(
                        merged.get("acoustic_timeout_sec")
                        if merged.get("acoustic_timeout_sec") is not None
                        else DEFAULT_LAYER_ACOUSTIC_BUDGET_SEC
                    ),
                )
                search_res = self._execute_one_search_spec(
                    merged,
                    default_mode=default_mode,
                    default_limit=10,
                    deadline_mono=l_deadline,
                )
                for hit in search_res.get("hits", []):
                    ri = hit.get("reaper_item")
                    cand_spec: dict[str, Any] = {
                        "file_id": hit["file_id"],
                        "filename": hit.get("filename"),
                        "package": hit.get("package"),
                        "hit_window": hit.get("hit_window"),
                        "cue_id": cue_id,
                        "layer_id": layer_id,
                    }
                    if hit.get("matched_sub_take") is not None:
                        cand_spec["matched_sub_take"] = hit["matched_sub_take"]
                    if ri is not None:
                        cand_spec["src_start_sec"] = ri["src_start_sec"]
                        cand_spec["src_end_sec"] = ri["src_end_sec"]
                    cand_items.append(cand_spec)
            else:
                raise ValueError(
                    f"Audition layer {layer_id!r} requires non-empty 'items' or a search 'query'"
                )

            strip = render_audition_strip(
                cand_items,
                store=self.store,
                preview_dir=preview_dir,
                layer_id=layer_id,
                cue_id=cue_id,
                criteria=criteria if criteria.active else None,
                excluded_slices_by_fid=ex_slices,
                sample_rate=sr,
                clip_max_sec=clip_max_sec,
                gap_sec=gap_sec,
                match_loudness=match_loudness,
                target_rms_dbfs=target_rms,
                max_boost_db=max_boost,
                peak_ceiling_dbfs=peak_ceiling,
            )
            strips.append(strip)
            total_slots += int(strip["slot_count"])
            total_errors += int(strip["error_count"])

        pruned = prune_preview_dir(preview_dir, max_files=max_cached)
        return {
            "preview_dir": str(preview_dir),
            "cue_id": payload.get("cue_id"),
            "strip_count": len(strips),
            "total_slots": total_slots,
            "error_count": total_errors,
            "partial_failure": bool(total_errors > 0 and total_slots > 0),
            "pruned_old_files": pruned,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "strips": strips,
        }
