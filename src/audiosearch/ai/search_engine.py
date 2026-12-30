"""R3 AI semantic search & Audio-to-Audio similarity engine."""

from __future__ import annotations

import functools
import math
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from audiosearch.ai.indexer import (
    WINDOW_SECONDS,
    decode_audio_windows_mono,
    plan_audio_windows,
    resolve_hf_cache_root,
)
from audiosearch.ai.query_rules import AiQueryPlan, analyze_ai_query
from audiosearch.ai.vector_store import AudioWindowMatch, LibraryVectorIndex
from audiosearch.inference.clap2_encoder import Clap2Encoder, Clap2EncoderConfig
from audiosearch.inference.coordinator import InferenceCoordinator
from audiosearch.inference.qwen3_encoder import Qwen3TextEncoder, Qwen3TextEncoderConfig
from audiosearch.library.store import FileRecord, LibraryStore, QueryFilter, safe_path_exists

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

DEFAULT_TEXT_MIN_SCORE = 0.24
DEFAULT_AUDIO_MIN_SCORE = 0.16
DEFAULT_SIMILAR_MIN_SCORE = 0.55
DEFAULT_RRF_K = 60


@dataclass(frozen=True, slots=True)
class AiSearchHit:
    file_id: int
    rank: int
    score: float
    relevance_pct: int
    hit_reason: str
    text_score: float | None = None
    audio_score: float | None = None
    hit_start_sec: float | None = None
    hit_end_sec: float | None = None


@dataclass(frozen=True, slots=True)
class AiSearchResponse:
    mode: str  # "semantic" | "similar"
    query_text: str
    hits: tuple[AiSearchHit, ...]
    records: tuple[FileRecord, ...]
    total_indexed_text: int
    total_indexed_audio: int
    elapsed_ms: float
    audio_prompt: str = ""
    exclusions: tuple[str, ...] = ()
    note: str = ""
    seed_file_id: int | None = None
    seed_label: str = ""
    seed_range: tuple[float, float] | None = None
    seed_path: str = ""
    total_candidates: int = 0
    has_more: bool = False
    result_limit: int = 500


def _fmt_window_clock(seconds: float) -> str:
    raw = float(seconds)
    if not math.isfinite(raw):
        return "0:00"
    sec = max(0.0, raw)
    mins, rem = divmod(sec, 60.0)
    return f"{int(mins)}:{int(rem):02d}"


def _semantic_relevance_pct(score: float) -> int:
    return min(99, max(12, int(round(score * 98.0))))


@functools.lru_cache(maxsize=256)
def _compile_ascii_exclusion_re(term: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])")


def _matches_exclusions(rec: FileRecord, exclusions: tuple[str, ...]) -> bool:
    if not exclusions:
        return False
    haystack = " ".join(
        part
        for part in (
            rec.filename,
            rec.description,
            rec.package,
            rec.rel_path,
            rec.embedded_text,
        )
        if part
    ).casefold()
    for term in exclusions:
        if not term:
            continue
        if _CJK_RE.search(term):
            if term in haystack:
                return True
        else:
            if _compile_ascii_exclusion_re(term).search(haystack) is not None:
                return True
    return False


def _same_folder_or_package(rec: FileRecord, seed: FileRecord) -> bool:
    if rec.root_id == seed.root_id and rec.folder_id == seed.folder_id:
        return True
    seed_pkg = seed.package.strip().casefold()
    rec_pkg = rec.package.strip().casefold()
    return bool(seed_pkg and rec_pkg == seed_pkg)


class AiSearchEngine:
    """Thread-safe dual-tower semantic search + CLAP2 audio similarity engine."""

    def __init__(
        self,
        store: LibraryStore,
        index: LibraryVectorIndex,
        *,
        hf_cache_root: str | Path | None = None,
        text_encoder: Any | None = None,
        audio_encoder: Any | None = None,
        coordinator: InferenceCoordinator | None = None,
    ) -> None:
        self.store = store
        self.index = index
        prof_name = getattr(getattr(index, "profile", None), "name", None)
        self.hf_cache_root = resolve_hf_cache_root(
            store.db_path, hf_cache_root, profile=prof_name
        )
        self._coordinator = coordinator
        self._lock = threading.RLock()
        self._injected_text = text_encoder is not None
        self._injected_audio = audio_encoder is not None
        self._text_encoder = text_encoder
        self._audio_encoder = audio_encoder
        self._text_loaded = False
        self._audio_loaded = False
        self._text_query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._audio_prompt_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._query_cache_max = 32

    @contextmanager
    def inference_slot(self) -> Iterator[None]:
        """Acquire foreground-priority coordinator slot (if present) and engine lock."""
        if self._coordinator is not None:
            with self._coordinator.foreground_slot(), self._lock:
                yield
        else:
            with self._lock:
                yield

    def _get_text_encoder(self):
        with self.inference_slot():
            if not self._injected_text and self._coordinator is not None:
                prof = self.index.profile
                self._text_encoder = self._coordinator.acquire_text_encoder(
                    model_id=prof.text_model_id,
                    mrl_dim=prof.text_dim,
                    cache_root=self.hf_cache_root,
                    factory=lambda: Qwen3TextEncoder(
                        Qwen3TextEncoderConfig(
                            model_id=prof.text_model_id,
                            mrl_dim=prof.text_dim,
                            cache_root=self.hf_cache_root,
                        )
                    ),
                )
                self._text_loaded = True
                return self._text_encoder
            if self._text_encoder is None:
                prof = self.index.profile
                self._text_encoder = Qwen3TextEncoder(
                    Qwen3TextEncoderConfig(
                        model_id=prof.text_model_id,
                        mrl_dim=prof.text_dim,
                        cache_root=self.hf_cache_root,
                    )
                )
            if not self._text_loaded:
                self._text_encoder.load()
                self._text_loaded = True
            return self._text_encoder

    def _get_audio_encoder(self):
        with self.inference_slot():
            if not self._injected_audio and self._coordinator is not None:
                prof = self.index.profile
                self._audio_encoder = self._coordinator.acquire_audio_encoder(
                    model_id=prof.audio_model_id,
                    cache_root=self.hf_cache_root,
                    factory=lambda: Clap2Encoder(
                        Clap2EncoderConfig(
                            model_id=prof.audio_model_id,
                            revision="latest",
                            precision="auto",
                            cache_root=self.hf_cache_root,
                        )
                    ),
                )
                self._audio_loaded = True
                return self._audio_encoder
            if self._audio_encoder is None:
                prof = self.index.profile
                self._audio_encoder = Clap2Encoder(
                    Clap2EncoderConfig(
                        model_id=prof.audio_model_id,
                        revision="latest",
                        precision="auto",
                        cache_root=self.hf_cache_root,
                    )
                )
            if not self._audio_loaded:
                self._audio_encoder.load()
                self._audio_loaded = True
            return self._audio_encoder

    def _encode_cached(
        self,
        cache: OrderedDict[str, np.ndarray],
        key: str,
        encode_fn: Any,
    ) -> np.ndarray:
        """Encode ``key`` once under foreground inference slot and cache in bounded LRU."""
        with self._lock:
            cached = cache.get(key)
            if cached is not None:
                cache.move_to_end(key)
                return cached
        with self.inference_slot():
            cached = cache.get(key)
            if cached is not None:
                cache.move_to_end(key)
                return cached
            vec = np.asarray(encode_fn(key), dtype=np.float32)
            cache[key] = vec
            if len(cache) > self._query_cache_max:
                cache.popitem(last=False)
            return vec

    def _encode_text_query(self, query: str) -> np.ndarray:
        return self._encode_cached(
            self._text_query_cache,
            query,
            lambda q: self._get_text_encoder().encode_queries([q])[0],
        )

    def _encode_audio_prompt(self, prompt: str) -> np.ndarray:
        return self._encode_cached(
            self._audio_prompt_cache,
            prompt,
            lambda p: self._get_audio_encoder().encode_texts([p])[0],
        )

    def _encode_seed_audio(self, path: Path, win: tuple[float, float]) -> np.ndarray:
        span = float(win[1]) - float(win[0])
        if span > WINDOW_SECONDS:
            rel_wins = plan_audio_windows(span)
            sub_wins = [
                (round(win[0] + a, 4), round(min(win[1], win[0] + b), 4))
                for a, b in rel_wins
            ]
        else:
            sub_wins = [win]
        segs, sr = decode_audio_windows_mono(path, sub_wins)
        if not segs:
            raise ValueError(f"No readable audio frames in {path.name}")
        with self.inference_slot():
            a_enc = self._get_audio_encoder()
            vecs = np.asarray(
                a_enc.encode_audio_items(
                    [(s, sr) for s in segs], batch_size=min(len(segs), 16)
                ),
                dtype=np.float32,
            )
        if vecs.ndim == 2 and vecs.shape[0] > 1:
            mean_v = np.mean(vecs, axis=0)
            norm = float(np.linalg.norm(mean_v))
            return (mean_v / norm if norm > 1e-12 else mean_v).astype(np.float32)
        return np.asarray(vecs[0], dtype=np.float32)

    def warmup(
        self,
        *,
        include_text: bool = True,
        include_audio: bool = True,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Warm up vector metadata caches, CUDA context, and encoders without polluting caches."""
        t0 = time.perf_counter()

        def _cancelled() -> bool:
            return bool(cancel_check and cancel_check())

        errors: dict[str, str] = {}
        text_ready = False
        audio_ready = False
        index_stats: dict[str, Any] = {}

        if not _cancelled() and hasattr(self.index, "warmup"):
            try:
                try:
                    index_stats = dict(
                        self.index.warmup(
                            include_text=include_text,
                            include_audio=include_audio,
                            cancel_check=cancel_check,
                        )
                        or {}
                    )
                except TypeError:
                    index_stats = dict(
                        self.index.warmup(
                            include_text=include_text,
                            include_audio=include_audio,
                        )
                        or {}
                    )
            except Exception as exc:
                errors["index"] = str(exc)

        if include_text and not _cancelled():
            try:
                with self.inference_slot():
                    if not _cancelled():
                        enc = self._get_text_encoder()
                        if not _cancelled():
                            enc.encode_queries(["warmup"])
                            text_ready = True
            except Exception as exc:
                errors["text"] = str(exc)

        if include_audio and not _cancelled():
            try:
                with self.inference_slot():
                    if not _cancelled():
                        enc = self._get_audio_encoder()
                        if not _cancelled():
                            enc.encode_texts(["warmup"])
                            audio_ready = True
            except Exception as exc:
                errors["audio"] = str(exc)

        return {
            "text_ready": text_ready,
            "audio_ready": audio_ready,
            "cancelled": _cancelled(),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "index": index_stats,
            "errors": errors,
        }

    def close(self) -> None:
        with self._lock:
            self._text_query_cache.clear()
            self._audio_prompt_cache.clear()
            if not self._injected_text and self._text_encoder is not None:
                if self._coordinator is None and hasattr(self._text_encoder, "close"):
                    self._text_encoder.close()
                self._text_encoder = None
                self._text_loaded = False
            if not self._injected_audio and self._audio_encoder is not None:
                if self._coordinator is None and hasattr(self._audio_encoder, "close"):
                    self._audio_encoder.close()
                self._audio_encoder = None
                self._audio_loaded = False

    def _resolve_scope(
        self,
        *,
        root_id: int | None,
        folder_id: int | None,
        folder_rel_path: str,
        filters: QueryFilter | None = None,
    ) -> set[int] | None:
        has_filter = filters is not None and not filters.is_default()
        has_hidden = self.store.has_hidden_files()
        effective_root = root_id
        if (
            root_id is not None
            and folder_id is None
            and not folder_rel_path
            and self.store._is_sole_root(root_id)
        ):
            effective_root = None
        if (
            effective_root is None
            and folder_id is None
            and not folder_rel_path
            and not has_filter
            and not has_hidden
        ):
            return None
        return self.store.query_scoped_file_ids(
            root_id=effective_root,
            folder_id=folder_id,
            folder_rel_path=folder_rel_path,
            include_subfolders=True,
            filters=filters,
        )

    def _search_text_index(
        self,
        query_vec: np.ndarray,
        *,
        top_k: int,
        min_score: float,
        allowed_file_ids: set[int] | None,
        stats_out: dict[str, int] | None = None,
    ) -> list[tuple[int, float]]:
        try:
            return self.index.search_text(
                query_vec,
                top_k=top_k,
                min_score=min_score,
                allowed_file_ids=allowed_file_ids,
                stats_out=stats_out,
            )
        except TypeError:
            return self.index.search_text(
                query_vec,
                top_k=top_k,
                min_score=min_score,
                allowed_file_ids=allowed_file_ids,
            )

    def _search_audio_index(
        self,
        query_vec: np.ndarray,
        *,
        top_k: int,
        min_score: float,
        allowed_file_ids: set[int] | None,
        exclude_file_ids: set[int] | None = None,
        stats_out: dict[str, int] | None = None,
    ) -> list[AudioWindowMatch]:
        kwargs: dict[str, Any] = {
            "top_k": top_k,
            "min_score": min_score,
            "allowed_file_ids": allowed_file_ids,
        }
        if exclude_file_ids is not None:
            kwargs["exclude_file_ids"] = exclude_file_ids
        try:
            return self.index.search_audio(query_vec, **kwargs, stats_out=stats_out)
        except TypeError:
            return self.index.search_audio(query_vec, **kwargs)

    def search_semantic(
        self,
        query: str,
        *,
        root_id: int | None = None,
        folder_id: int | None = None,
        folder_rel_path: str = "",
        filters: QueryFilter | None = None,
        allowed_file_ids: set[int] | None = None,
        limit: int = 500,
        candidate_pool: int | None = None,
        text_min_score: float = DEFAULT_TEXT_MIN_SCORE,
        audio_min_score: float = DEFAULT_AUDIO_MIN_SCORE,
    ) -> AiSearchResponse:
        t0 = time.perf_counter()
        eff_limit = max(1, min(int(limit), 5000))
        eff_pool = (
            max(eff_limit, int(candidate_pool))
            if candidate_pool is not None
            else max(eff_limit * 2, 1000)
        )
        cov = self.index.coverage(self.store.total_file_count())
        plan: AiQueryPlan = analyze_ai_query(query)

        if not plan.raw_query:
            return AiSearchResponse(
                mode="semantic",
                query_text="",
                hits=(),
                records=(),
                total_indexed_text=cov.text_files,
                total_indexed_audio=cov.audio_files,
                elapsed_ms=0.0,
                result_limit=eff_limit,
            )

        if cov.text_files == 0 and cov.audio_files == 0:
            return AiSearchResponse(
                mode="semantic",
                query_text=plan.raw_query,
                hits=(),
                records=(),
                total_indexed_text=0,
                total_indexed_audio=0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                audio_prompt=plan.audio_prompt,
                exclusions=plan.hard_exclusions,
                note="AI 向量索引为空：请先点击右下角「AI 建库」建立本地向量索引。",
                result_limit=eff_limit,
            )

        if not plan.positive_text_query and not plan.audio_prompt:
            return AiSearchResponse(
                mode="semantic",
                query_text=plan.raw_query,
                hits=(),
                records=(),
                total_indexed_text=cov.text_files,
                total_indexed_audio=cov.audio_files,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                exclusions=plan.hard_exclusions,
                note="请至少输入一个正向描述词（当前仅包含排除条件）。",
                result_limit=eff_limit,
            )

        if allowed_file_ids is not None:
            if (
                root_id is None
                and folder_id is None
                and not folder_rel_path
                and (filters is None or filters.is_default())
                and not self.store.has_hidden_files()
            ):
                scoped_ids: set[int] | None = set(allowed_file_ids)
            else:
                resolved = self._resolve_scope(
                    root_id=root_id,
                    folder_id=folder_id,
                    folder_rel_path=folder_rel_path,
                    filters=filters,
                )
                scoped_ids = (
                    set(allowed_file_ids)
                    if resolved is None
                    else (resolved & set(allowed_file_ids))
                )
        else:
            scoped_ids = self._resolve_scope(
                root_id=root_id,
                folder_id=folder_id,
                folder_rel_path=folder_rel_path,
                filters=filters,
            )
        if scoped_ids is not None and not scoped_ids:
            return AiSearchResponse(
                mode="semantic",
                query_text=plan.raw_query,
                hits=(),
                records=(),
                total_indexed_text=cov.text_files,
                total_indexed_audio=cov.audio_files,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                audio_prompt=plan.audio_prompt,
                exclusions=plan.hard_exclusions,
                note="当前范围或筛选条件下无可检索素材。",
                result_limit=eff_limit,
            )

        has_text_route = bool(plan.positive_text_query and cov.text_files > 0)
        has_audio_route = bool(plan.audio_prompt and cov.audio_files > 0)

        text_matches: list[tuple[int, float]] = []
        text_stats: dict[str, int] = {}
        if has_text_route:
            q_vec = self._encode_text_query(plan.positive_text_query)
            text_matches = self._search_text_index(
                q_vec,
                top_k=eff_pool,
                min_score=text_min_score,
                allowed_file_ids=scoped_ids,
                stats_out=text_stats,
            )

        audio_matches: list[AudioWindowMatch] = []
        audio_stats: dict[str, int] = {}
        if has_audio_route:
            a_vec = self._encode_audio_prompt(plan.audio_prompt)
            audio_matches = self._search_audio_index(
                a_vec,
                top_k=eff_pool,
                min_score=audio_min_score,
                allowed_file_ids=scoped_ids,
                stats_out=audio_stats,
            )

        text_ranks = {fid: (idx + 1, sc) for idx, (fid, sc) in enumerate(text_matches)}
        audio_ranks = {m.file_id: (idx + 1, m) for idx, m in enumerate(audio_matches)}
        candidate_ids = list(dict.fromkeys([*text_ranks.keys(), *audio_ranks.keys()]))
        records_map = self.store.get_files_by_ids(candidate_ids)

        top1_audio = audio_matches[0].score if audio_matches else 0.0
        comp_floor = max(0.23, top1_audio * 0.88)
        active_weight = (plan.text_weight if has_text_route else 0.0) + (
            plan.audio_weight if has_audio_route else 0.0
        )
        max_rrf = active_weight / (DEFAULT_RRF_K + 1.0)
        comp_weight = 0.35 * min(plan.text_weight, plan.audio_weight)

        scored_entries: list[
            tuple[float, float, int, FileRecord, float | None, AudioWindowMatch | None, bool]
        ] = []
        for fid in candidate_ids:
            rec = records_map.get(fid)
            if rec is None:
                continue
            if _matches_exclusions(rec, plan.hard_exclusions):
                continue

            t_entry = text_ranks.get(fid)
            a_entry = audio_ranks.get(fid)
            t_rrf = (
                plan.text_weight / (DEFAULT_RRF_K + t_entry[0])
                if t_entry is not None
                else 0.0
            )
            a_rrf = (
                plan.audio_weight / (DEFAULT_RRF_K + a_entry[0])
                if a_entry is not None
                else 0.0
            )

            compensated = False
            if (
                has_text_route
                and a_entry is not None
                and not rec.description.strip()
                and a_entry[1].score >= comp_floor
                and (
                    t_entry is None
                    or t_entry[0] > a_entry[0] * 2
                    or t_entry[1] < 0.42
                )
            ):
                comp_cap = plan.text_weight / (DEFAULT_RRF_K + a_entry[0])
                boosted_t_rrf = min(
                    comp_cap,
                    t_rrf + comp_weight / (DEFAULT_RRF_K + a_entry[0]),
                )
                if boosted_t_rrf > t_rrf:
                    t_rrf = boosted_t_rrf
                    compensated = True

            rrf = t_rrf + a_rrf
            if rrf <= 0.0:
                continue

            t_score = t_entry[1] if t_entry is not None else None
            a_match = a_entry[1] if a_entry is not None else None
            t_conf = (
                min(1.0, max(0.0, (t_score - 0.20) / 0.35))
                if t_score is not None
                else 0.0
            )
            a_conf = (
                min(1.0, max(0.0, (a_match.score - 0.16) / 0.20))
                if a_match is not None
                else 0.0
            )
            raw_conf = max(t_conf, a_conf)
            rrf_ratio = min(1.0, rrf / max(max_rrf, 1e-6))
            final_score = 0.5 * rrf_ratio + 0.5 * raw_conf

            scored_entries.append(
                (
                    final_score,
                    rrf,
                    fid,
                    rec,
                    t_score,
                    a_match,
                    compensated,
                )
            )

        scored_entries.sort(key=lambda item: (-item[0], -item[1], item[2]))
        chosen = scored_entries[:eff_limit]
        has_more = (
            len(scored_entries) > eff_limit
            or (len(text_matches) >= eff_pool)
            or (len(audio_matches) >= eff_pool)
        )

        hits: list[AiSearchHit] = []
        records: list[FileRecord] = []
        for rank, (final_score, _rrf, fid, rec, t_score, a_match, compensated) in enumerate(chosen, start=1):
            is_long = rec.duration_sec > 10.0 and a_match is not None
            hit_start = a_match.start_sec if is_long and a_match is not None else None
            hit_end = a_match.end_sec if is_long and a_match is not None else None

            if compensated:
                base_reason = "声波高置信(无描述)"
            elif t_score is not None and a_match is not None:
                base_reason = "文本+声波"
            elif a_match is not None:
                base_reason = "声波匹配"
            else:
                base_reason = "文本语义"

            if hit_start is not None and hit_end is not None:
                reason = f"{base_reason} · {_fmt_window_clock(hit_start)}-{_fmt_window_clock(hit_end)}"
            else:
                reason = base_reason

            pct = _semantic_relevance_pct(final_score)
            hits.append(
                AiSearchHit(
                    file_id=fid,
                    rank=rank,
                    score=final_score,
                    relevance_pct=pct,
                    hit_reason=reason,
                    text_score=t_score,
                    audio_score=a_match.score if a_match is not None else None,
                    hit_start_sec=hit_start,
                    hit_end_sec=hit_end,
                )
            )
            records.append(rec)

        notes: list[str] = []
        if cov.audio_files == 0:
            notes.append("声波向量尚未建库（仅文本检索）")
        elif cov.audio_files < cov.total_files:
            notes.append(f"声波已索引 {cov.audio_files:,}/{cov.total_files:,} 条")
        if plan.audio_prompt:
            notes.append(f"声波提示：{plan.audio_prompt}")
        if plan.hard_exclusions:
            notes.append(f"硬排除：{'、'.join(plan.hard_exclusions)}")

        return AiSearchResponse(
            mode="semantic",
            query_text=plan.raw_query,
            hits=tuple(hits),
            records=tuple(records),
            total_indexed_text=cov.text_files,
            total_indexed_audio=cov.audio_files,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            audio_prompt=plan.audio_prompt,
            exclusions=plan.hard_exclusions,
            note=" | ".join(notes),
            total_candidates=len(scored_entries),
            has_more=has_more,
            result_limit=eff_limit,
        )

    def _collect_similar_hits(
        self,
        matches: list[Any],
        *,
        eff_limit: int,
        exclude_ids: set[int] | None = None,
        should_skip: Callable[[FileRecord], bool] | None = None,
    ) -> tuple[list[AiSearchHit], list[FileRecord], int]:
        records_map = self.store.get_files_by_ids([m.file_id for m in matches])
        hits: list[AiSearchHit] = []
        records: list[FileRecord] = []
        valid_candidates = 0
        for match in matches:
            rec = records_map.get(match.file_id)
            if rec is None:
                continue
            if exclude_ids and rec.id in exclude_ids:
                continue
            if should_skip is not None and should_skip(rec):
                continue
            valid_candidates += 1
            if len(hits) >= eff_limit:
                continue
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
        return hits, records, valid_candidates

    def find_similar_file(
        self,
        file_id: int,
        *,
        seed_label: str = "",
        root_id: int | None = None,
        folder_id: int | None = None,
        folder_rel_path: str = "",
        filters: QueryFilter | None = None,
        exclude_same_folder_or_package: bool = False,
        limit: int = 500,
        min_score: float = DEFAULT_SIMILAR_MIN_SCORE,
    ) -> AiSearchResponse:
        seed = self.store.get_file(file_id)
        if seed is None:
            cov = self.index.coverage(self.store.total_file_count())
            return AiSearchResponse(
                mode="similar",
                query_text="",
                hits=(),
                records=(),
                total_indexed_text=cov.text_files,
                total_indexed_audio=cov.audio_files,
                elapsed_ms=0.0,
                note="未找到参考音频记录。",
            )
        return self._find_similar_common(
            seed=seed,
            seed_range=None,
            seed_label=seed_label,
            root_id=root_id,
            folder_id=folder_id,
            folder_rel_path=folder_rel_path,
            filters=filters,
            exclude_same_folder_or_package=exclude_same_folder_or_package,
            limit=limit,
            min_score=min_score,
        )

    def find_similar_range(
        self,
        file_id: int,
        start_sec: float,
        end_sec: float,
        *,
        seed_label: str = "",
        root_id: int | None = None,
        folder_id: int | None = None,
        folder_rel_path: str = "",
        filters: QueryFilter | None = None,
        exclude_same_folder_or_package: bool = False,
        limit: int = 500,
        min_score: float = DEFAULT_SIMILAR_MIN_SCORE,
    ) -> AiSearchResponse:
        seed = self.store.get_file(file_id)
        if seed is None:
            cov = self.index.coverage(self.store.total_file_count())
            return AiSearchResponse(
                mode="similar",
                query_text="",
                hits=(),
                records=(),
                total_indexed_text=cov.text_files,
                total_indexed_audio=cov.audio_files,
                elapsed_ms=0.0,
                note="未找到参考音频记录。",
            )
        s0 = float(start_sec)
        s1 = float(end_sec)
        if not (math.isfinite(s0) and math.isfinite(s1)):
            raise ValueError("Selection range start_sec and end_sec must be finite numbers")
        if s0 < 0.0:
            s0 = 0.0
        if s1 <= s0:
            raise ValueError(f"Selection range requires start_sec < end_sec, got ({s0}, {s1})")
        s1 = max(s0 + 0.05, s1)
        return self._find_similar_common(
            seed=seed,
            seed_range=(s0, s1),
            seed_label=seed_label,
            root_id=root_id,
            folder_id=folder_id,
            folder_rel_path=folder_rel_path,
            filters=filters,
            exclude_same_folder_or_package=exclude_same_folder_or_package,
            limit=limit,
            min_score=min_score,
        )

    def find_similar_external(
        self,
        seed_path: str | Path,
        *,
        seed_range: tuple[float, float] | None = None,
        seed_label: str = "",
        skip_library_lookup: bool = False,
        root_id: int | None = None,
        folder_id: int | None = None,
        folder_rel_path: str = "",
        filters: QueryFilter | None = None,
        exclude_same_folder_or_package: bool = False,
        exclude_file_ids: set[int] | None = None,
        limit: int = 500,
        min_score: float = DEFAULT_SIMILAR_MIN_SCORE,
    ) -> AiSearchResponse:
        t0 = time.perf_counter()
        p = Path(seed_path)
        clean_range: tuple[float, float] | None = None
        if seed_range is not None:
            s0 = float(seed_range[0])
            s1 = float(seed_range[1])
            if not (math.isfinite(s0) and math.isfinite(s1)):
                raise ValueError("Selection range start_sec and end_sec must be finite numbers")
            if s0 < 0.0:
                s0 = 0.0
            if s1 <= s0:
                raise ValueError(f"Selection range requires start_sec < end_sec, got ({s0}, {s1})")
            clean_range = (s0, max(s0 + 0.05, s1))

        default_label = (
            f"{p.name} [{_fmt_window_clock(clean_range[0])}-{_fmt_window_clock(clean_range[1])}]"
            if clean_range is not None
            else p.name
        )
        eff_label = seed_label.strip() or default_label

        # Fast path: reuse indexed audio vector if the path already belongs to the library.
        lib_rec = (
            self.store.find_file_by_path(p)
            if (not skip_library_lookup and hasattr(self.store, "find_file_by_path"))
            else None
        )
        if lib_rec is not None and not exclude_file_ids:
            resp = self._find_similar_common(
                seed=lib_rec,
                seed_range=clean_range,
                seed_label=seed_label,
                root_id=root_id,
                folder_id=folder_id,
                folder_rel_path=folder_rel_path,
                filters=filters,
                exclude_same_folder_or_package=exclude_same_folder_or_package,
                limit=limit,
                min_score=min_score,
            )
            return replace(resp, seed_path=str(p) if seed_label.strip() else str(lib_rec.full_path))

        cov = self.index.coverage(self.store.total_file_count())
        if not safe_path_exists(p):
            return AiSearchResponse(
                mode="similar",
                query_text=eff_label,
                hits=(),
                records=(),
                total_indexed_text=cov.text_files,
                total_indexed_audio=cov.audio_files,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                seed_file_id=None,
                seed_label=eff_label,
                seed_range=clean_range,
                seed_path=str(p),
                note="外部参考音频不存在或无法访问。",
            )

        if cov.audio_files == 0:
            return AiSearchResponse(
                mode="similar",
                query_text=eff_label,
                hits=(),
                records=(),
                total_indexed_text=cov.text_files,
                total_indexed_audio=0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                seed_file_id=None,
                seed_label=eff_label,
                seed_range=clean_range,
                seed_path=str(p),
                note="声波向量索引为空：请先点击右下角「AI 建库」建立声波索引后再找同类。",
            )

        exclude_ids: set[int] = set(exclude_file_ids or ())
        scoped_ids = self._resolve_scope(
            root_id=root_id,
            folder_id=folder_id,
            folder_rel_path=folder_rel_path,
            filters=filters,
        )
        if scoped_ids is not None and not (scoped_ids - exclude_ids):
            return AiSearchResponse(
                mode="similar",
                query_text=eff_label,
                hits=(),
                records=(),
                total_indexed_text=cov.text_files,
                total_indexed_audio=cov.audio_files,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                seed_file_id=None,
                seed_label=eff_label,
                seed_range=clean_range,
                seed_path=str(p),
                note="当前范围或筛选条件下无可对比素材。",
            )

        if clean_range is not None:
            win = clean_range
        else:
            try:
                from audiosearch.audioio.decode import open_audio_file

                with open_audio_file(p) as handle:
                    dur = len(handle) / float(max(1, int(handle.samplerate)))
                if not math.isfinite(dur) or dur <= 0.0:
                    raise ValueError("音频时长为空或无效")
                win = (0.0, min(30.0, max(0.25, dur)))
            except Exception as exc:
                return AiSearchResponse(
                    mode="similar",
                    query_text=eff_label,
                    hits=(),
                    records=(),
                    total_indexed_text=cov.text_files,
                    total_indexed_audio=cov.audio_files,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    seed_file_id=None,
                    seed_label=eff_label,
                    seed_range=clean_range,
                    seed_path=str(p),
                    note=f"外部参考文件不含可解码的有效音轨：{exc}",
                )

        try:
            seed_vec = self._encode_seed_audio(p, win)
        except Exception as exc:
            return AiSearchResponse(
                mode="similar",
                query_text=eff_label,
                hits=(),
                records=(),
                total_indexed_text=cov.text_files,
                total_indexed_audio=cov.audio_files,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                seed_file_id=None,
                seed_label=eff_label,
                seed_range=clean_range,
                seed_path=str(p),
                note=f"外部参考音频无法解码有效音频帧：{exc}",
            )

        eff_limit = max(1, min(int(limit), 5000))
        fetch_k = min(15000, max(eff_limit * 3, 1000))
        if lib_rec is not None:
            exclude_ids.add(lib_rec.id)
        matches = self._search_audio_index(
            seed_vec,
            top_k=fetch_k,
            min_score=min_score,
            allowed_file_ids=scoped_ids,
            exclude_file_ids=exclude_ids or None,
        )
        seed_abs = p.absolute()
        seed_norms = {os.path.normcase(os.path.normpath(str(seed_abs)))}
        seed_parent_norms = {os.path.normcase(os.path.normpath(str(seed_abs.parent)))}
        try:
            seed_resolved = p.resolve(strict=False)
            seed_norms.add(os.path.normcase(os.path.normpath(str(seed_resolved))))
            seed_parent_norms.add(os.path.normcase(os.path.normpath(str(seed_resolved.parent))))
        except OSError:
            pass

        def _should_skip_external(rec: FileRecord) -> bool:
            # Pure string comparison in the candidate loop — never hit the filesystem.
            rec_norm = os.path.normcase(os.path.normpath(str(rec.full_path)))
            if rec_norm in seed_norms:
                return True
            if exclude_same_folder_or_package:
                rec_parent_norm = os.path.normcase(os.path.normpath(str(rec.full_path.parent)))
                if rec_parent_norm in seed_parent_norms:
                    return True
            return False

        hits, records, valid_candidates = self._collect_similar_hits(
            matches,
            eff_limit=eff_limit,
            exclude_ids=exclude_ids,
            should_skip=_should_skip_external,
        )
        has_extra_valid = valid_candidates > eff_limit
        return AiSearchResponse(
            mode="similar",
            query_text=eff_label,
            hits=tuple(hits),
            records=tuple(records),
            total_indexed_text=cov.text_files,
            total_indexed_audio=cov.audio_files,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            seed_file_id=None,
            seed_label=eff_label,
            seed_range=clean_range,
            seed_path=str(p),
            note=f"外部参考：{eff_label} · 已索引声波 {cov.audio_files:,} 条",
            total_candidates=valid_candidates,
            has_more=has_extra_valid or len(matches) >= fetch_k,
            result_limit=eff_limit,
        )

    def _find_similar_common(
        self,
        *,
        seed: FileRecord,
        seed_range: tuple[float, float] | None,
        seed_label: str = "",
        root_id: int | None,
        folder_id: int | None,
        folder_rel_path: str,
        filters: QueryFilter | None,
        exclude_same_folder_or_package: bool,
        limit: int,
        min_score: float,
    ) -> AiSearchResponse:
        t0 = time.perf_counter()
        cov = self.index.coverage(self.store.total_file_count())
        default_label = (
            f"{seed.filename} [{_fmt_window_clock(seed_range[0])}-{_fmt_window_clock(seed_range[1])}]"
            if seed_range is not None
            else seed.filename
        )
        eff_label = seed_label.strip() or default_label
        if cov.audio_files == 0:
            return AiSearchResponse(
                mode="similar",
                query_text=eff_label,
                hits=(),
                records=(),
                total_indexed_text=cov.text_files,
                total_indexed_audio=0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                seed_file_id=seed.id,
                seed_label=eff_label,
                seed_range=seed_range,
                note="声波向量索引为空：请先点击右下角「AI 建库」建立声波索引后再找同类。",
            )

        scoped_ids = self._resolve_scope(
            root_id=root_id,
            folder_id=folder_id,
            folder_rel_path=folder_rel_path,
            filters=filters,
        )
        if scoped_ids is not None and not (scoped_ids - {seed.id}):
            return AiSearchResponse(
                mode="similar",
                query_text=eff_label,
                hits=(),
                records=(),
                total_indexed_text=cov.text_files,
                total_indexed_audio=cov.audio_files,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                seed_file_id=seed.id,
                seed_label=eff_label,
                seed_range=seed_range,
                note="当前范围或筛选条件下无可对比素材。",
            )

        seed_vec = None
        if seed_range is None:
            seed_vec = self.index.get_file_audio_vector(seed.id)

        if seed_vec is None:
            if not seed.is_available or not safe_path_exists(seed.full_path):
                return AiSearchResponse(
                    mode="similar",
                    query_text=eff_label,
                    hits=(),
                    records=(),
                    total_indexed_text=cov.text_files,
                    total_indexed_audio=cov.audio_files,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    seed_file_id=seed.id,
                    seed_label=eff_label,
                    seed_range=seed_range,
                    note="参考音频离线或文件不存在，无法编码特征。",
                )
            win = (
                seed_range
                if seed_range is not None
                else (0.0, min(10.0, max(0.25, seed.duration_sec)))
            )
            try:
                seed_vec = self._encode_seed_audio(seed.full_path, win)
            except Exception as exc:
                return AiSearchResponse(
                    mode="similar",
                    query_text=eff_label,
                    hits=(),
                    records=(),
                    total_indexed_text=cov.text_files,
                    total_indexed_audio=cov.audio_files,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    seed_file_id=seed.id,
                    seed_label=eff_label,
                    seed_range=seed_range,
                    note=f"参考音频无法解码有效音频帧：{exc}",
                )

        eff_limit = max(1, min(int(limit), 5000))
        fetch_k = min(15000, max(eff_limit * 3, 1000))
        exclude_ids: set[int] = {seed.id}
        if exclude_same_folder_or_package and hasattr(
            self.store, "same_folder_or_package_file_ids"
        ):
            exclude_ids.update(self.store.same_folder_or_package_file_ids(seed))

        sim_stats: dict[str, int] = {}
        matches = self._search_audio_index(
            seed_vec,
            top_k=fetch_k,
            min_score=min_score,
            allowed_file_ids=scoped_ids,
            exclude_file_ids=exclude_ids,
            stats_out=sim_stats,
        )
        hits, records, valid_candidates = self._collect_similar_hits(
            matches,
            eff_limit=eff_limit,
            should_skip=(
                (lambda rec: _same_folder_or_package(rec, seed))
                if exclude_same_folder_or_package
                else None
            ),
        )
        has_extra_valid = valid_candidates > eff_limit
        return AiSearchResponse(
            mode="similar",
            query_text=eff_label,
            hits=tuple(hits),
            records=tuple(records),
            total_indexed_text=cov.text_files,
            total_indexed_audio=cov.audio_files,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            seed_file_id=seed.id,
            seed_label=eff_label,
            seed_range=seed_range,
            seed_path=str(seed.full_path),
            note=f"参考：{eff_label} · 已索引声波 {cov.audio_files:,} 条",
            total_candidates=valid_candidates,
            has_more=has_extra_valid or len(matches) >= fetch_k,
            result_limit=eff_limit,
        )

    def refine_similar_semantic(
        self,
        query: str,
        *,
        base_resp: AiSearchResponse,
        text_min_score: float = DEFAULT_TEXT_MIN_SCORE,
        audio_min_score: float = DEFAULT_AUDIO_MIN_SCORE,
    ) -> AiSearchResponse:
        """Refine an already-retrieved ``similar`` result pool via AI semantic search."""
        t0 = time.perf_counter()
        plan: AiQueryPlan = analyze_ai_query(query)
        if not plan.raw_query:
            return base_resp

        if not base_resp.records:
            return AiSearchResponse(
                mode="similar_refined",
                query_text=plan.raw_query,
                hits=(),
                records=(),
                total_indexed_text=base_resp.total_indexed_text,
                total_indexed_audio=base_resp.total_indexed_audio,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                seed_file_id=base_resp.seed_file_id,
                seed_label=base_resp.seed_label,
                seed_range=base_resp.seed_range,
                seed_path=base_resp.seed_path,
                note=base_resp.note,
                total_candidates=0,
                has_more=base_resp.has_more,
                result_limit=base_resp.result_limit,
            )

        # Pure exclusion inside a similar pool ("-loop" / "不要人声"): strip excluded items.
        if not plan.positive_text_query and not plan.audio_prompt:
            base_hits = {h.file_id: h for h in base_resp.hits}
            live_recs = self.store.get_files_by_ids([r.id for r in base_resp.records])
            kept_records: list[FileRecord] = []
            kept_hits: list[AiSearchHit] = []
            for rec in base_resp.records:
                fresh = live_recs.get(rec.id)
                if fresh is None or fresh.is_hidden:
                    continue
                if _matches_exclusions(fresh, plan.hard_exclusions):
                    continue
                b_hit = base_hits.get(rec.id)
                if b_hit is None:
                    continue
                kept_records.append(fresh)
                kept_hits.append(
                    AiSearchHit(
                        file_id=b_hit.file_id,
                        rank=len(kept_hits) + 1,
                        score=b_hit.score,
                        relevance_pct=b_hit.relevance_pct,
                        hit_reason=b_hit.hit_reason,
                        text_score=b_hit.text_score,
                        audio_score=b_hit.audio_score,
                        hit_start_sec=b_hit.hit_start_sec,
                        hit_end_sec=b_hit.hit_end_sec,
                    )
                )
            notes: list[str] = []
            if base_resp.seed_label:
                notes.append(f"参考：{base_resp.seed_label}")
            if plan.hard_exclusions:
                notes.append(f"硬排除：{'、'.join(plan.hard_exclusions)}")
            return AiSearchResponse(
                mode="similar_refined",
                query_text=plan.raw_query,
                hits=tuple(kept_hits),
                records=tuple(kept_records),
                total_indexed_text=base_resp.total_indexed_text,
                total_indexed_audio=base_resp.total_indexed_audio,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                exclusions=plan.hard_exclusions,
                note=" | ".join(notes),
                seed_file_id=base_resp.seed_file_id,
                seed_label=base_resp.seed_label,
                seed_range=base_resp.seed_range,
                seed_path=base_resp.seed_path,
                total_candidates=len(kept_records),
                has_more=base_resp.has_more,
                result_limit=base_resp.result_limit,
            )

        allowed_ids = {r.id for r in base_resp.records}
        sem_resp = self.search_semantic(
            query,
            allowed_file_ids=allowed_ids,
            limit=max(1, len(allowed_ids)),
            candidate_pool=max(len(allowed_ids), 1000),
            text_min_score=text_min_score,
            audio_min_score=audio_min_score,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return fuse_similar_and_semantic(base_resp, sem_resp, elapsed_ms=elapsed_ms)


def fuse_similar_and_semantic(
    base_resp: AiSearchResponse,
    sem_resp: AiSearchResponse,
    *,
    elapsed_ms: float | None = None,
) -> AiSearchResponse:
    """Fuse reference acoustic similarity (50%) with AI semantic score (50%) on ``base_resp``."""
    base_hits = {h.file_id: h for h in base_resp.hits}
    base_recs = {r.id: r for r in base_resp.records}

    fused_entries: list[tuple[int, float, int, FileRecord, AiSearchHit, AiSearchHit]] = []
    for sem_hit in sem_resp.hits:
        fid = sem_hit.file_id
        b_hit = base_hits.get(fid)
        rec = base_recs.get(fid)
        if b_hit is None or rec is None:
            continue
        if sem_resp.exclusions and _matches_exclusions(rec, sem_resp.exclusions):
            continue
        raw_avg = 0.5 * float(b_hit.relevance_pct) + 0.5 * float(sem_hit.relevance_pct)
        fused_pct = min(99, max(1, int(round(raw_avg))))
        fused_score = (
            0.5 * (float(b_hit.relevance_pct) / 100.0)
            + 0.5 * (float(sem_hit.relevance_pct) / 100.0)
            + 1e-4 * (0.5 * float(b_hit.score) + 0.5 * float(sem_hit.score))
        )
        fused_entries.append((fused_pct, fused_score, fid, rec, b_hit, sem_hit))

    fused_entries.sort(key=lambda item: (-item[0], -item[1], item[2]))

    hits: list[AiSearchHit] = []
    records: list[FileRecord] = []
    for rank, (fused_pct, fused_score, fid, rec, b_hit, sem_hit) in enumerate(
        fused_entries, start=1
    ):
        sem_base_reason = sem_hit.hit_reason.split(" · ", 1)[0].strip() or "语义匹配"
        hit_start = (
            sem_hit.hit_start_sec
            if sem_hit.hit_start_sec is not None
            else b_hit.hit_start_sec
        )
        hit_end = (
            sem_hit.hit_end_sec
            if sem_hit.hit_end_sec is not None
            else b_hit.hit_end_sec
        )
        reason = f"同类 {b_hit.relevance_pct}% · {sem_base_reason}"
        if hit_start is not None and hit_end is not None:
            reason += f" · {_fmt_window_clock(hit_start)}-{_fmt_window_clock(hit_end)}"
        hits.append(
            AiSearchHit(
                file_id=fid,
                rank=rank,
                score=fused_score,
                relevance_pct=fused_pct,
                hit_reason=reason,
                text_score=sem_hit.text_score,
                audio_score=(
                    sem_hit.audio_score if sem_hit.audio_score is not None else b_hit.audio_score
                ),
                hit_start_sec=hit_start,
                hit_end_sec=hit_end,
            )
        )
        records.append(rec)

    note_parts: list[str] = []
    if base_resp.seed_label:
        note_parts.append(f"参考：{base_resp.seed_label}")
    if sem_resp.note:
        note_parts.append(sem_resp.note)

    return AiSearchResponse(
        mode="similar_refined",
        query_text=sem_resp.query_text,
        hits=tuple(hits),
        records=tuple(records),
        total_indexed_text=sem_resp.total_indexed_text,
        total_indexed_audio=sem_resp.total_indexed_audio,
        elapsed_ms=sem_resp.elapsed_ms if elapsed_ms is None else elapsed_ms,
        audio_prompt=sem_resp.audio_prompt,
        exclusions=sem_resp.exclusions,
        note=" · ".join(note_parts),
        seed_file_id=base_resp.seed_file_id,
        seed_label=base_resp.seed_label,
        seed_range=base_resp.seed_range,
        seed_path=base_resp.seed_path,
        total_candidates=len(fused_entries),
        has_more=base_resp.has_more,
        result_limit=base_resp.result_limit,
    )


__all__ = [
    "DEFAULT_AUDIO_MIN_SCORE",
    "DEFAULT_SIMILAR_MIN_SCORE",
    "DEFAULT_TEXT_MIN_SCORE",
    "AiSearchEngine",
    "AiSearchHit",
    "AiSearchResponse",
    "fuse_similar_and_semantic",
]
