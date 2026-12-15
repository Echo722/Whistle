"""Read-only search, batch multi-layer retrieval, similarity, inspect & preview service."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from audiosearch.agent.acoustic import inspect_audio_file
from audiosearch.agent.preview import (
    DEFAULT_MAX_CLIP_SEC,
    DEFAULT_PREVIEW_SR,
    prepare_preview_batch,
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


def _truncate_text(text: str, max_chars: int = _MAX_DESC_CHARS) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 1].rstrip() + "…"


def format_hit_dict(
    rec: FileRecord,
    *,
    rank: int,
    score: float | None = None,
    relevance_pct: int | None = None,
    hit_reason: str = "关键词匹配",
    hit_start_sec: float | None = None,
    hit_end_sec: float | None = None,
) -> dict[str, Any]:
    """Serialize one ``FileRecord`` + hit telemetry into a compact LLM-friendly dict."""
    window = (
        [round(float(hit_start_sec), 4), round(float(hit_end_sec), 4)]
        if hit_start_sec is not None and hit_end_sec is not None
        else None
    )
    hints: list[str] = []
    if rec.duration_sec > 2.2 and window is None:
        hints.append(
            f"duration {rec.duration_sec:.2f}s: run `whistle-cli inspect --ids {rec.id}` "
            "to split multi-take bounds & get exact peak_src_sec"
        )
    return {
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
            if ext_idx is not None:
                return ext_idx
        with self._lock:
            cur_mtime = self._index_db_mtime_ns()
            if self._index is None or (
                self._index_mtime_ns >= 0 and cur_mtime != self._index_mtime_ns
            ):
                if self._index is not None and hasattr(self._index, "close"):
                    try:
                        self._index.close()
                    except Exception:
                        pass
                vec_dir = vector_dir_for_db(self.db_path, self.profile)
                self._index = LibraryVectorIndex(vec_dir, profile=self.profile)
                if self._engine is not None:
                    self._engine.index = self._index
                self._index_mtime_ns = cur_mtime
            return self._index

    def _get_engine(self) -> AiSearchEngine:
        if self._external_engine_getter is not None:
            ext_eng = self._external_engine_getter()
            if ext_eng is not None:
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
        eng = (
            self._external_engine_getter()
            if self._external_engine_getter is not None
            else self._engine
        )
        if eng is None:
            return []
        loaded: list[str] = []
        if getattr(eng, "_text_loaded", False):
            loaded.append("text")
        if getattr(eng, "_audio_loaded", False):
            loaded.append("audio")
        return loaded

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

    # -- filters & collection resolution -----------------------------------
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

    def _build_filter(self, spec: dict[str, Any]) -> QueryFilter:
        online_only = bool(spec.get("online_only", True))
        return QueryFilter(
            ext=spec.get("ext") or None,
            min_duration=float(spec["min_dur"]) if spec.get("min_dur") is not None else None,
            max_duration=float(spec["max_dur"]) if spec.get("max_dur") is not None else None,
            favorites_only=bool(spec.get("favorites_only", False)),
            online_only=online_only,
            collection_id=self._resolve_collection_id(spec.get("collection")),
        )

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
        with engine._lock:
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

    def _run_keyword_search(
        self,
        query: str,
        *,
        qfilter: QueryFilter,
        root_id: int | None,
        folder_rel_path: str,
        limit: int,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        recs = self.store.query_page(
            offset=0,
            limit=limit,
            query=query,
            root_id=root_id,
            folder_rel_path=folder_rel_path or None,
            include_subfolders=True,
            sort_column="filename",
            sort_asc=True,
            filters=qfilter,
        )
        total = self.store.query_count(
            query=query,
            root_id=root_id,
            folder_rel_path=folder_rel_path or None,
            include_subfolders=True,
            filters=qfilter,
        )
        hits = [
            format_hit_dict(rec, rank=idx, hit_reason="关键词匹配")
            for idx, rec in enumerate(recs, start=1)
        ]
        return {
            "mode": "keyword",
            "query": query,
            "count": len(hits),
            "total_candidates": total,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "note": "",
            "hits": hits,
        }

    def _run_single_ai_or_hybrid(
        self,
        query: str,
        *,
        mode: str,
        qfilter: QueryFilter,
        root_id: int | None,
        folder_rel_path: str,
        limit: int,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        engine = self._get_engine()
        pool = max(limit * 4, 200)
        sem_resp = engine.search_semantic(
            query,
            root_id=root_id,
            folder_rel_path=folder_rel_path,
            filters=qfilter,
            limit=pool if mode == "hybrid" else limit,
            candidate_pool=max(pool * 2, 1000),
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
                qfilter=qfilter,
                root_id=root_id,
                folder_rel_path=folder_rel_path,
                limit=limit,
            )
            kw["note"] = "AI 向量尚未建库，已自动回退至 FTS5 关键词检索"
            return kw

        if mode == "semantic":
            hits = [
                format_hit_dict(
                    rec,
                    rank=h.rank,
                    score=h.score,
                    relevance_pct=h.relevance_pct,
                    hit_reason=h.hit_reason,
                    hit_start_sec=h.hit_start_sec,
                    hit_end_sec=h.hit_end_sec,
                )
                for h, rec in zip(sem_resp.hits[:limit], sem_resp.records[:limit], strict=False)
            ]
            return {
                "mode": "semantic",
                "query": query,
                "audio_prompt": sem_resp.audio_prompt,
                "exclusions": list(sem_resp.exclusions),
                "count": len(hits),
                "total_candidates": sem_resp.total_candidates,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "note": sem_resp.note,
                "hits": hits,
            }

        # Hybrid: fuse FTS5 exact matches (literal filenames/UCS tokens) with dual-tower AI hits.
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
                kw_recs = self.store.query_page(
                    offset=0,
                    limit=min(pool, 200),
                    query=fts_q,
                    root_id=root_id,
                    folder_rel_path=folder_rel_path or None,
                    include_subfolders=True,
                    sort_column="filename",
                    sort_asc=True,
                    filters=qfilter,
                )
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
        chosen = fused[:limit]
        out_hits: list[dict[str, Any]] = []
        for rank, (comb_score, _fid, rec, s_hit, in_kw) in enumerate(chosen, start=1):
            if s_hit is not None and in_kw:
                reason = f"精确词+{s_hit.hit_reason}"
            elif s_hit is not None:
                reason = s_hit.hit_reason
            else:
                reason = "精确关键词"
            pct = min(99, max(15, int(round(comb_score * 98.0))))
            out_hits.append(
                format_hit_dict(
                    rec,
                    rank=rank,
                    score=comb_score,
                    relevance_pct=pct,
                    hit_reason=reason,
                    hit_start_sec=s_hit.hit_start_sec if s_hit is not None else None,
                    hit_end_sec=s_hit.hit_end_sec if s_hit is not None else None,
                )
            )

        return {
            "mode": "hybrid",
            "query": query,
            "audio_prompt": sem_resp.audio_prompt,
            "exclusions": list(sem_resp.exclusions),
            "count": len(out_hits),
            "total_candidates": len(all_ids),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "note": sem_resp.note,
            "hits": out_hits,
        }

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
            ai_queries = [
                str(layer.get("query") or "")
                for layer in layers
                if str(layer.get("mode") or default_mode).strip().lower() in ("hybrid", "semantic")
            ]
            if ai_queries:
                self._batch_prime_query_caches(self._get_engine(), ai_queries)

            layer_results: list[dict[str, Any]] = []
            for idx, layer in enumerate(layers):
                merged = {**payload, **layer}
                l_id = str(layer.get("layer_id") or layer.get("id") or f"layer_{idx + 1}")
                l_query = str(layer.get("query") or "").strip()
                l_mode = str(layer.get("mode") or default_mode).strip().lower()
                l_limit = max(1, min(int(merged.get("limit") or 10), 200))
                l_root = int(merged["root_id"]) if merged.get("root_id") is not None else None
                l_folder = str(merged.get("folder") or "").strip("/")
                qfilter = self._build_filter(merged)

                if l_mode == "keyword":
                    res = self._run_keyword_search(
                        l_query,
                        qfilter=qfilter,
                        root_id=l_root,
                        folder_rel_path=l_folder,
                        limit=l_limit,
                    )
                else:
                    res = self._run_single_ai_or_hybrid(
                        l_query,
                        mode=l_mode,
                        qfilter=qfilter,
                        root_id=l_root,
                        folder_rel_path=l_folder,
                        limit=l_limit,
                    )
                res["layer_id"] = l_id
                layer_results.append(res)

            return {
                "batch": True,
                "layer_count": len(layer_results),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "layers": layer_results,
            }

        query = str(payload.get("query") or "").strip()
        limit = max(1, min(int(payload.get("limit") or 15), 200))
        root_id = int(payload["root_id"]) if payload.get("root_id") is not None else None
        folder_rel = str(payload.get("folder") or "").strip("/")
        qfilter = self._build_filter(payload)

        if default_mode == "keyword":
            return self._run_keyword_search(
                query, qfilter=qfilter, root_id=root_id, folder_rel_path=folder_rel, limit=limit
            )
        return self._run_single_ai_or_hybrid(
            query,
            mode=default_mode,
            qfilter=qfilter,
            root_id=root_id,
            folder_rel_path=folder_rel,
            limit=limit,
        )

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
        base_limit = max(limit * 6, 300) if sub_query else limit
        min_score = float(payload.get("min_score") or DEFAULT_SIMILAR_MIN_SCORE)
        exclude_same_pkg = bool(payload.get("exclude_same_package", False))
        root_id = int(payload["root_id"]) if payload.get("root_id") is not None else None
        folder_rel = str(payload.get("folder") or "").strip("/")
        qfilter = self._build_filter(payload)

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

        hits = [
            format_hit_dict(
                rec,
                rank=idx + 1,
                score=h.score,
                relevance_pct=h.relevance_pct,
                hit_reason=h.hit_reason,
                hit_start_sec=h.hit_start_sec,
                hit_end_sec=h.hit_end_sec,
            )
            for idx, (h, rec) in enumerate(
                zip(resp.hits[:limit], resp.records[:limit], strict=False)
            )
        ]
        return {
            "mode": resp.mode,
            "seed_file_id": resp.seed_file_id,
            "seed_label": resp.seed_label,
            "sub_query": sub_query,
            "count": len(hits),
            "total_candidates": resp.total_candidates,
            "elapsed_ms": resp.elapsed_ms,
            "note": resp.note,
            "hits": hits,
        }

    # -- inspect & preview --------------------------------------------------
    def inspect_items(self, payload: dict[str, Any]) -> dict[str, Any]:
        file_ids = [int(x) for x in (payload.get("file_ids") or [])]
        paths = [str(x) for x in (payload.get("paths") or []) if str(x).strip()]
        split_sub_takes = bool(payload.get("split_sub_takes", True))
        min_silence = float(payload.get("min_silence_sec", 0.12))
        min_take = float(payload.get("min_take_sec", 0.035))

        win_raw = payload.get("window")
        window: tuple[float, float | None] | None = None
        if isinstance(win_raw, list | tuple) and len(win_raw) == 2:
            window = (float(win_raw[0]), float(win_raw[1]) if win_raw[1] is not None else None)

        rec_map = self.store.get_files_by_ids(file_ids) if file_ids else {}
        results: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []

        for fid in file_ids:
            rec = rec_map.get(fid)
            if rec is None:
                errors.append({"file_id": fid, "error": f"file_id {fid} not found"})
                continue
            try:
                results.append(
                    inspect_audio_file(
                        rec.full_path,
                        file_id=fid,
                        window=window,
                        split_sub_takes=split_sub_takes,
                        min_silence_sec=min_silence,
                        min_take_sec=min_take,
                    )
                )
            except Exception as exc:
                errors.append(
                    {
                        "file_id": fid,
                        "path": str(rec.full_path),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

        for p_str in paths:
            try:
                results.append(
                    inspect_audio_file(
                        Path(p_str),
                        file_id=None,
                        window=window,
                        split_sub_takes=split_sub_takes,
                        min_silence_sec=min_silence,
                        min_take_sec=min_take,
                    )
                )
            except Exception as exc:
                errors.append({"path": p_str, "error": f"{type(exc).__name__}: {exc}"})

        return {"count": len(results), "items": results, "errors": errors}

    def prepare_previews(self, payload: dict[str, Any]) -> dict[str, Any]:
        items = payload.get("items")
        if not isinstance(items, list) or not items:
            raise ValueError("'items' must be a non-empty list of preview specs")
        sr = int(payload.get("sample_rate") or DEFAULT_PREVIEW_SR)
        mono = bool(payload.get("mono", True))
        max_clip_sec = float(payload.get("max_clip_sec") or DEFAULT_MAX_CLIP_SEC)
        return prepare_preview_batch(
            items,
            store=self.store,
            data_dir=self.data_dir,
            sample_rate=sr,
            mono=mono,
            max_clip_sec=max_clip_sec,
        )
