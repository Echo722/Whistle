"""Background incremental text & audio vector indexer."""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from audiosearch.ai.vector_store import (
    CURRENT_VIDEO_AUDIO_DECODE_VERSION,
    LibraryVectorIndex,
    resolve_profile,
    vector_dir_for_db,
)
from audiosearch.audioio.video import is_video_ext
from audiosearch.inference.clap2_encoder import (
    DEFAULT_CLAP2_MODEL,
    SMALL_CLAP2_MODEL,
    Clap2Encoder,
    Clap2EncoderConfig,
    is_valid_snapshot_dir,
)
from audiosearch.inference.coordinator import InferenceCoordinator
from audiosearch.inference.qwen3_encoder import (
    DEFAULT_QWEN3_MODEL,
    Qwen3TextEncoder,
    Qwen3TextEncoderConfig,
)
from audiosearch.library.schema import VIDEO_PROBE_VERSION
from audiosearch.library.store import FileRecord, LibraryStore

WINDOW_SECONDS = 10.0
HOP_SECONDS = 5.0
MAX_WINDOWS_PER_FILE = 24
MIN_CLAP2_AUDIO_SEC = 0.25
VIDEO_AUDIO_END_TOLERANCE_SEC = 0.005
_PROVISIONAL_VIDEO_AUDIO_DECODE_VERSION = max(1, CURRENT_VIDEO_AUDIO_DECODE_VERSION - 1)


def _target_video_decode_version(probe_version: int) -> int:
    """Return decode_version to stamp for a video given its source ``probe_version``.

    Videos whose source row has not yet been re-probed (``probe_version < VIDEO_PROBE_VERSION``)
    must not be stamped with ``CURRENT_VIDEO_AUDIO_DECODE_VERSION`` so a subsequent rescan
    that updates ``probe_version`` and ``duration_sec`` always triggers audio re-encoding.
    """
    if int(probe_version) >= VIDEO_PROBE_VERSION:
        return CURRENT_VIDEO_AUDIO_DECODE_VERSION
    return _PROVISIONAL_VIDEO_AUDIO_DECODE_VERSION


def _load_video_probe_versions(
    store: LibraryStore, records: list[FileRecord]
) -> dict[int, int]:
    """Load ``files.probe_version`` for video records (missing column treated as 0)."""
    video_ids = [rec.id for rec in records if is_video_ext(rec.ext)]
    if not video_ids:
        return {}
    conn_fn = getattr(store, "_conn", None)
    if not callable(conn_fn):
        return {fid: 0 for fid in video_ids}
    conn = conn_fn()
    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(files)").fetchall()}
    if "probe_version" not in cols:
        return {fid: 0 for fid in video_ids}
    versions: dict[int, int] = {}
    for i in range(0, len(video_ids), 500):
        chunk = video_ids[i : i + 500]
        placeholders = ",".join("?" for _ in chunk)
        rows = conn.execute(
            f"SELECT id, probe_version FROM files WHERE id IN ({placeholders})",
            chunk,
        ).fetchall()
        for r in rows:
            versions[int(r[0])] = int(r[1] or 0)
    return versions


def _refresh_video_audio_snapshots(
    store: LibraryStore, records: list[FileRecord]
) -> tuple[list[FileRecord], dict[int, int]]:
    """Read video audio metadata and ``probe_version`` atomically from one SQLite snapshot."""
    video_ids = [rec.id for rec in records if is_video_ext(rec.ext)]
    if not video_ids:
        return records, {}
    conn_fn = getattr(store, "_conn", None)
    if not callable(conn_fn):
        return records, {fid: 0 for fid in video_ids}
    conn = conn_fn()
    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(files)").fetchall()}
    audio_cols = {"mtime_ns", "duration_sec", "sample_rate", "channels"}
    if not (audio_cols <= cols):
        return records, _load_video_probe_versions(store, records)
    probe_expr = "probe_version" if "probe_version" in cols else "0 AS probe_version"
    snapshots: dict[int, tuple[int, float, int, int, int]] = {}
    for i in range(0, len(video_ids), 500):
        chunk = video_ids[i : i + 500]
        placeholders = ",".join("?" for _ in chunk)
        rows = conn.execute(
            f"SELECT id, mtime_ns, duration_sec, sample_rate, channels, {probe_expr} "
            f"FROM files WHERE id IN ({placeholders})",
            chunk,
        ).fetchall()
        for r in rows:
            snapshots[int(r[0])] = (
                int(r[1] or 0),
                float(r[2] or 0.0),
                int(r[3] or 0),
                int(r[4] or 0),
                int(r[5] or 0),
            )
    refreshed: list[FileRecord] = []
    versions: dict[int, int] = {}
    for rec in records:
        if not is_video_ext(rec.ext):
            refreshed.append(rec)
            continue
        snap = snapshots.get(rec.id)
        if snap is None:
            versions[rec.id] = 0
            refreshed.append(rec)
            continue
        mtime_ns, dur_sec, sr, ch, pv = snap
        versions[rec.id] = pv
        if (rec.mtime_ns, rec.duration_sec, rec.sample_rate, rec.channels) != (
            mtime_ns,
            dur_sec,
            sr,
            ch,
        ):
            refreshed.append(
                replace(
                    rec,
                    mtime_ns=mtime_ns,
                    duration_sec=dur_sec,
                    sample_rate=sr,
                    channels=ch,
                )
            )
        else:
            refreshed.append(rec)
    return refreshed, versions


def _needs_video_audio_reindex(
    rec: FileRecord,
    prev_max_end_sec: float,
    prev_decode_version: int,
    *,
    probe_version: int = VIDEO_PROBE_VERSION,
) -> bool:
    """Return True when an already-indexed video's audio windows must be re-encoded."""
    if not is_video_ext(rec.ext):
        return False
    target_decode_version = _target_video_decode_version(probe_version)
    if prev_decode_version < target_decode_version:
        return True
    if rec.duration_sec > 0.0:
        planned = plan_audio_windows(rec.duration_sec)
        expected_end = planned[-1][1] if planned else float(rec.duration_sec)
        if abs(expected_end - float(prev_max_end_sec)) > VIDEO_AUDIO_END_TOLERANCE_SEC + 1e-9:
            return True
    return False


def _model_repo_dir(cache_root: Path, model_id: str) -> Path:
    return cache_root / "hub" / ("models--" + model_id.replace("/", "--"))


def _has_valid_model_snapshot(cache_root: Path, model_id: str) -> bool:
    """Return True when ``cache_root`` holds a real non-empty snapshot for ``model_id``."""
    repo_dir = _model_repo_dir(cache_root, model_id)
    snapshots = repo_dir / "snapshots"
    refs_main = repo_dir / "refs" / "main"
    try:
        if refs_main.is_file():
            ref_rev = refs_main.read_text(encoding="utf-8").strip()
            if ref_rev and is_valid_snapshot_dir(snapshots / ref_rev):
                return True
        if snapshots.is_dir():
            return any(is_valid_snapshot_dir(p) for p in snapshots.iterdir())
    except OSError:
        return False
    return False


def _has_any_snapshot_dir(cache_root: Path, model_ids: tuple[str, ...]) -> bool:
    return any((_model_repo_dir(cache_root, m) / "snapshots").is_dir() for m in model_ids)


def _has_whistle_model_snapshot(cache_root: Path, *, profile: str | None = None) -> bool:
    """Return True when ``cache_root`` contains a valid Whistle text or audio model snapshot."""
    audio_models = (
        (resolve_profile(profile).audio_model_id,)
        if profile is not None
        else (DEFAULT_CLAP2_MODEL, SMALL_CLAP2_MODEL)
    )
    return any(
        _has_valid_model_snapshot(cache_root, mid)
        for mid in (DEFAULT_QWEN3_MODEL, *audio_models)
    )


def resolve_hf_cache_root(
    db_path: str | Path | None = None,
    cache_root: str | Path | None = None,
    *,
    profile: str | None = None,
) -> Path | None:
    """Find local HF cache (explicit -> AUDIOSEARCH_MODELS_DIR -> valid snapshots -> hub)."""
    import sys

    if cache_root is not None:
        return Path(cache_root).expanduser()
    env_models = os.environ.get("AUDIOSEARCH_MODELS_DIR", "").strip()
    if env_models:
        base = Path(env_models).expanduser()
        if (base / "hub").is_dir():
            return base
        if (base / "hf" / "hub").is_dir():
            return base / "hf"
        return base

    frozen = bool(getattr(sys, "frozen", False))
    candidates: list[Path] = []
    if db_path is not None:
        candidates.append(Path(db_path).resolve().parent / "models" / "hf")
    if frozen:
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "models" / "hf")
        candidates.append(exe_dir / "data" / "models" / "hf")
    else:
        candidates.append(Path(".local") / "models" / "hf")

    env_hf = os.environ.get("HF_HOME", "").strip()
    hf_home_path = Path(env_hf).expanduser() if env_hf else None
    snapshot_candidates = [*candidates, *([hf_home_path] if hf_home_path is not None else [])]

    all_models = (DEFAULT_QWEN3_MODEL, DEFAULT_CLAP2_MODEL, SMALL_CLAP2_MODEL)
    target_audio_models = (
        (resolve_profile(profile).audio_model_id,)
        if profile is not None
        else (DEFAULT_CLAP2_MODEL, SMALL_CLAP2_MODEL)
    )

    # Tier 1: both text and target audio towers have valid non-empty snapshots.
    for cand in snapshot_candidates:
        if _has_valid_model_snapshot(cand, DEFAULT_QWEN3_MODEL) and any(
            _has_valid_model_snapshot(cand, m) for m in target_audio_models
        ):
            return cand
    # Tier 2: any valid non-empty Whistle model snapshot (preferring target profile).
    for cand in snapshot_candidates:
        if _has_whistle_model_snapshot(cand, profile=profile):
            return cand
    if profile is not None:
        for cand in snapshot_candidates:
            if _has_whistle_model_snapshot(cand, profile=None):
                return cand
    # Tier 3: legacy empty Whistle snapshots/ directory (never overrides real snapshots).
    for cand in snapshot_candidates:
        if _has_any_snapshot_dir(cand, all_models):
            return cand
    # Tier 4: existing local hub/ directory.
    for cand in candidates:
        if (cand / "hub").is_dir():
            return cand
    if hf_home_path is not None:
        return hf_home_path
    return None


def build_file_meta_text(rec: FileRecord) -> str:
    """Build deterministic compact metadata string for Qwen3 text encoding."""
    stem = Path(rec.filename).stem
    folder_part = ""
    rel_parent = Path(rec.rel_path).parent
    if str(rel_parent) not in ("", "."):
        folder_part = " / ".join(rel_parent.parts[-3:])
    parts = [
        stem,
        rec.package.strip(),
        folder_part,
        rec.description.strip(),
        rec.embedded_text.strip()[:300] if rec.embedded_text else "",
    ]
    return " | ".join(p for p in parts if p)


def text_input_hash(meta_text: str) -> str:
    return "sha256:" + hashlib.sha256(meta_text.encode("utf-8")).hexdigest()


def plan_audio_windows(
    duration_sec: float,
    *,
    window_sec: float = WINDOW_SECONDS,
    hop_sec: float = HOP_SECONDS,
    max_windows: int = MAX_WINDOWS_PER_FILE,
) -> list[tuple[float, float]]:
    """Slice file duration into ``[start, end)`` windows bounded by ``max_windows``."""
    dur = float(duration_sec or 0.0)
    if dur <= 0.0:
        return []
    if dur <= window_sec:
        return [(0.0, dur)]

    # Moderate length: dense overlapping sliding windows covering the full clip.
    if dur <= window_sec + hop_sec * (max_windows - 1):
        windows: list[tuple[float, float]] = []
        t = 0.0
        while t + window_sec < dur - 1e-4 and len(windows) < max_windows:
            windows.append((round(t, 4), round(t + window_sec, 4)))
            t += hop_sec
        if not windows or dur - windows[-1][1] > 1.0:
            tail_start = max(0.0, dur - window_sec)
            windows.append((round(tail_start, 4), round(dur, 4)))
        elif windows[-1][1] < dur:
            last_s0 = windows[-1][0]
            if dur - last_s0 <= window_sec + 1e-4:
                windows[-1] = (last_s0, round(dur, 4))
        return windows[:max_windows]

    # Long file (e.g., 2–7 minute ambience): evenly spaced representative windows.
    span = max(0.0, dur - window_sec)
    if max_windows <= 1:
        return [(0.0, round(min(dur, window_sec), 4))]
    step = span / float(max_windows - 1)
    return [
        (round(i * step, 4), round(min(dur, i * step + window_sec), 4))
        for i in range(max_windows)
    ]


def _read_windows_from_handle(
    handle: Any,
    windows: list[tuple[float, float]],
) -> tuple[list[np.ndarray], int]:
    sr = int(handle.samplerate)
    total_frames = int(len(handle))
    if sr <= 0 or total_frames <= 0:
        if isinstance(windows, list):
            windows[:] = []
        return [], sr
    min_samples = max(160, int(round(MIN_CLAP2_AUDIO_SEC * sr)))
    segments: list[np.ndarray] = []
    valid_windows: list[tuple[float, float]] = []
    for idx, (s0, s1) in enumerate(windows):
        f0 = max(0, min(int(round(s0 * sr)), total_frames - 1))
        f1 = max(f0 + 1, min(int(round(s1 * sr)), total_frames))
        handle.seek(f0)
        frames = handle.read(f1 - f0, dtype="float32", always_2d=True)
        if frames.size == 0:
            if idx == 0:
                raise RuntimeError("Empty audio read at first window")
            continue
        if frames.shape[1] == 1:
            mono = frames[:, 0]
        else:
            mono = frames.mean(axis=1)
        mono = np.ascontiguousarray(mono, dtype=np.float32)
        if mono.shape[0] < min_samples:
            padded = np.zeros(min_samples, dtype=np.float32)
            padded[: mono.shape[0]] = mono
            mono = padded
        segments.append(mono)
        valid_windows.append((s0, s1))
    if isinstance(windows, list) and len(valid_windows) != len(windows):
        windows[:] = valid_windows
    return segments, sr


def _decode_windows_streaming_partial(
    path: Path,
    windows: list[tuple[float, float]],
) -> tuple[list[np.ndarray], int]:
    """Sequential chunk fallback for files whose decoder errors on seek or near EOF."""
    from audiosearch.audioio.decode import open_audio_file

    with open_audio_file(path) as handle:
        sr = int(handle.samplerate)
        if sr <= 0:
            if isinstance(windows, list):
                windows[:] = []
            return [], sr
        chunks: list[np.ndarray] = []
        while True:
            try:
                block = handle.read(4096, dtype="float32", always_2d=True)
            except Exception:
                break
            if block.size == 0:
                break
            mono_block = block[:, 0] if block.shape[1] == 1 else block.mean(axis=1)
            chunks.append(np.ascontiguousarray(mono_block, dtype=np.float32))

    if not chunks:
        raise RuntimeError(f"No readable audio frames in {path}")

    full_mono = np.concatenate(chunks)
    total_frames = int(full_mono.shape[0])
    min_samples = max(160, int(round(MIN_CLAP2_AUDIO_SEC * sr)))
    segments: list[np.ndarray] = []
    valid_windows: list[tuple[float, float]] = []
    for idx, (s0, s1) in enumerate(windows):
        raw_f0 = int(round(s0 * sr))
        if raw_f0 >= total_frames:
            if idx == 0:
                raise RuntimeError(f"First window starts past EOF in {path}")
            continue
        f0 = max(0, raw_f0)
        f1 = max(f0 + 1, min(int(round(s1 * sr)), total_frames))
        mono = np.ascontiguousarray(full_mono[f0:f1], dtype=np.float32)
        if mono.shape[0] < min_samples:
            padded = np.zeros(min_samples, dtype=np.float32)
            padded[: mono.shape[0]] = mono
            mono = padded
        segments.append(mono)
        valid_windows.append((s0, s1))
    if isinstance(windows, list) and len(valid_windows) != len(windows):
        windows[:] = valid_windows
    return segments, sr


def decode_audio_windows_mono(
    path: Path,
    windows: list[tuple[float, float]],
) -> tuple[list[np.ndarray], int]:
    """Decode specified ``[start, end)`` windows as contiguous mono float32 waveforms."""
    from audiosearch.audioio.decode import open_audio_file, open_pedalboard_audio

    try:
        with open_audio_file(path) as handle:
            return _read_windows_from_handle(handle, windows)
    except Exception as primary_exc:
        try:
            with open_pedalboard_audio(path) as pb_handle:
                return _read_windows_from_handle(pb_handle, windows)
        except Exception:
            pass
        try:
            return _decode_windows_streaming_partial(path, windows)
        except Exception:
            raise primary_exc from None


@dataclass(frozen=True, slots=True)
class IndexProgress:
    phase: str
    status: str
    total_files: int
    text_done: int
    audio_done: int
    encoded_text: int
    encoded_audio: int
    reused: int
    failed: int
    items_per_sec: float
    message: str


@dataclass(frozen=True, slots=True)
class IndexReport:
    profile: str
    status: str
    total_files: int
    encoded_text: int
    encoded_audio: int
    reused_text: int
    reused_audio: int
    audio_windows_added: int
    failed: int
    elapsed_seconds: float
    pruned_text: int = 0
    pruned_audio: int = 0
    skipped_audio: int = 0


class VectorIndexer:
    """Pauseable, cancellable incremental indexer writing into ``LibraryVectorIndex``."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        profile: str = "large",
        vector_dir: str | Path | None = None,
        hf_cache_root: str | Path | None = None,
        text_encoder: Any | None = None,
        audio_encoder: Any | None = None,
        coordinator: InferenceCoordinator | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.profile = profile
        self.vector_dir = (
            Path(vector_dir)
            if vector_dir is not None
            else vector_dir_for_db(self.db_path, profile)
        )
        self.hf_cache_root = resolve_hf_cache_root(
            self.db_path, hf_cache_root, profile=profile
        )
        self._injected_text = text_encoder
        self._injected_audio = audio_encoder
        self._coordinator = coordinator

        self._pause_event = threading.Event()
        self._pause_event.set()  # set == running
        self._cancel_event = threading.Event()

    @property
    def is_paused(self) -> bool:
        return not self._pause_event.is_set()

    def pause(self) -> None:
        self._pause_event.clear()

    def resume(self) -> None:
        self._pause_event.set()

    def cancel(self) -> None:
        self._cancel_event.set()
        self._pause_event.set()

    def _wait_if_paused(self, report_cb: Callable[[], None] | None = None) -> bool:
        """Block while paused; return True if cancelled."""
        notified = False
        while not self._pause_event.is_set():
            if not notified and report_cb is not None:
                notified = True
                report_cb()
            if self._cancel_event.wait(0.1):
                return True
        return self._cancel_event.is_set()

    def _bg_slot(self):
        if self._coordinator is None:
            return nullcontext()
        return self._coordinator.background_slot(cancel_check=self._cancel_event.is_set)

    def _yield_if_fg_waiting(self) -> bool:
        if self._cancel_event.is_set():
            return True
        if self._coordinator is None:
            return False
        return self._coordinator.wait_for_foreground(cancel_check=self._cancel_event.is_set)

    def run(
        self,
        *,
        root_id: int | None = None,
        folder_rel_path: str = "",
        limit: int | None = None,
        text_only: bool = False,
        audio_only: bool = False,
        text_batch_size: int = 64,
        audio_window_batch_size: int = 64,
        prefetch_workers: int | None = None,
        on_progress: Callable[[IndexProgress], None] | None = None,
    ) -> IndexReport:
        if limit is not None and int(limit) < 0:
            raise ValueError(f"limit must be >= 0, got {limit}")
        started = time.perf_counter()
        store: LibraryStore | None = None
        index: LibraryVectorIndex | None = None

        encoded_text = 0
        encoded_audio = 0
        reused_text = 0
        reused_audio = 0
        skipped_audio = 0
        windows_added = 0
        failed = 0
        pruned_text = 0
        pruned_audio = 0
        status = "done"

        try:
            store = LibraryStore(self.db_path)
            index = LibraryVectorIndex(self.vector_dir, profile=self.profile)
            prof = index.profile

            total_files = 0
            text_done = 0
            audio_done = 0
            last_prep_emit = 0.0

            def emit(phase: str, st: str, msg: str, t0: float, count_done: int) -> None:
                if on_progress is None:
                    return
                dt = max(0.001, time.perf_counter() - t0)
                on_progress(
                    IndexProgress(
                        phase=phase,
                        status=st,
                        total_files=total_files,
                        text_done=text_done,
                        audio_done=audio_done,
                        encoded_text=encoded_text,
                        encoded_audio=encoded_audio,
                        reused=reused_text + reused_audio,
                        failed=failed,
                        items_per_sec=count_done / dt,
                        message=msg,
                    )
                )

            def emit_prepare(msg: str, *, force: bool = False) -> None:
                nonlocal last_prep_emit
                now_mono = time.perf_counter()
                if not force and (now_mono - last_prep_emit) < 0.2:
                    return
                last_prep_emit = now_mono
                emit("prepare", "indexing", msg, started, 0)

            if self._wait_if_paused(
                lambda: emit("prepare", "paused", "AI 建库已暂停（准备阶段）", started, 0)
            ):
                status = "cancelled"

            if status != "cancelled" and root_id is None and not folder_rel_path and limit is None:
                emit_prepare("AI 建库准备：校验索引一致性…", force=True)
                pruned_text, pruned_audio = index.prune_missing_file_ids(store.all_file_ids())

            all_records: list[FileRecord] = []
            if status != "cancelled" and limit != 0:
                emit_prepare("AI 建库准备：读取素材清单…", force=True)
                for chunk in store.iter_files_for_indexing(
                    root_id=root_id,
                    folder_rel_path=folder_rel_path,
                    online_only=True,
                    batch_size=500,
                ):
                    if self._wait_if_paused(
                        lambda: emit("prepare", "paused", "AI 建库已暂停（准备阶段）", started, 0)
                    ):
                        status = "cancelled"
                        break
                    all_records.extend(chunk)
                    emit_prepare(f"AI 建库准备：读取素材清单 {len(all_records):,}…")
                    if limit is not None and len(all_records) >= limit:
                        all_records = all_records[:limit]
                        break

            total_files = len(all_records)

            # -- Phase 1: Text Embeddings (Qwen3-0.6B MRL 512d) -------------
            if status != "cancelled" and not audio_only and total_files > 0:
                emit_prepare("AI 建库准备：比对文本增量…", force=True)
                existing_text = index.indexed_text_map()
                text_todo: list[tuple[FileRecord, str, str]] = []
                for idx_i, rec in enumerate(all_records):
                    if (idx_i & 4095) == 0:
                        if self._wait_if_paused(
                            lambda: emit(
                                "prepare", "paused", "AI 建库已暂停（准备阶段）", started, 0
                            )
                        ):
                            status = "cancelled"
                            break
                        if idx_i > 0:
                            prep_pct = int(round((idx_i / total_files) * 100.0))
                            emit_prepare(f"AI 建库准备：比对文本增量 {prep_pct}%…")
                    mtxt = build_file_meta_text(rec)
                    h = text_input_hash(mtxt)
                    prev = existing_text.get(rec.id)
                    if prev is not None and prev == (rec.mtime_ns, h):
                        reused_text += 1
                    else:
                        text_todo.append((rec, mtxt, h))
                text_done = reused_text

                if status != "cancelled" and text_todo:
                    if self._wait_if_paused(
                        lambda: emit("text", "paused", "AI 建库已暂停（文本阶段）", started, 0)
                    ):
                        status = "cancelled"
                    else:
                        t_phase = time.perf_counter()
                        encoder: Any = None
                        owns_text_encoder = False
                        try:
                            emit("text", "indexing", "正在加载文本向量模型…", t_phase, 0)
                            if self._yield_if_fg_waiting():
                                status = "cancelled"
                            else:
                                with self._bg_slot():
                                    if self._cancel_event.is_set():
                                        status = "cancelled"
                                    elif self._injected_text is not None:
                                        encoder = self._injected_text
                                        encoder.load()
                                    elif self._coordinator is not None:
                                        encoder = self._coordinator.acquire_text_encoder(
                                            model_id=prof.text_model_id,
                                            mrl_dim=prof.text_dim,
                                            cache_root=self.hf_cache_root,
                                            factory=lambda: Qwen3TextEncoder(
                                                Qwen3TextEncoderConfig(
                                                    model_id=prof.text_model_id,
                                                    mrl_dim=prof.text_dim,
                                                    batch_size=text_batch_size,
                                                    cache_root=self.hf_cache_root,
                                                )
                                            ),
                                        )
                                    else:
                                        owns_text_encoder = True
                                        encoder = Qwen3TextEncoder(
                                            Qwen3TextEncoderConfig(
                                                model_id=prof.text_model_id,
                                                mrl_dim=prof.text_dim,
                                                batch_size=text_batch_size,
                                                cache_root=self.hf_cache_root,
                                            )
                                        )
                                        encoder.load()

                            if status != "cancelled" and encoder is not None:
                                for start in range(0, len(text_todo), text_batch_size):
                                    cur_encoded_text = encoded_text
                                    if self._wait_if_paused(
                                        lambda cnt=cur_encoded_text: emit(
                                            "text",
                                            "paused",
                                            "AI 建库已暂停（文本阶段）",
                                            t_phase,
                                            cnt,
                                        )
                                    ):
                                        status = "cancelled"
                                        break
                                    if self._yield_if_fg_waiting():
                                        status = "cancelled"
                                        break
                                    batch = text_todo[start : start + text_batch_size]
                                    with self._bg_slot():
                                        if self._cancel_event.is_set():
                                            status = "cancelled"
                                            break
                                        vecs = encoder.encode_documents(
                                            [item[1] for item in batch],
                                            batch_size=text_batch_size,
                                        )
                                        index.append_text_batch(
                                            [
                                                (item[0].id, item[0].mtime_ns, item[2])
                                                for item in batch
                                            ],
                                            vecs,
                                        )
                                    encoded_text += len(batch)
                                    text_done += len(batch)
                                    emit(
                                        "text",
                                        "indexing",
                                        f"文本建库 {text_done}/{total_files}",
                                        t_phase,
                                        encoded_text,
                                    )
                        except InterruptedError:
                            status = "cancelled"
                        finally:
                            if (
                                owns_text_encoder
                                and encoder is not None
                                and hasattr(encoder, "close")
                            ):
                                encoder.close()
                elif status != "cancelled":
                    emit("text", "indexing", f"文本索引已全部复用 ({reused_text}/{total_files})", started, 0)

            if self._cancel_event.is_set():
                status = "cancelled"

            # -- Phase 2: Audio Embeddings (CLAP2-Large/Small BF16) ---------
            if status != "cancelled" and not text_only and total_files > 0:
                emit_prepare("AI 建库准备：比对声波增量…", force=True)
                existing_audio = index.indexed_audio_coverage_map()
                audio_records, video_probe_versions = _refresh_video_audio_snapshots(
                    store, all_records
                )
                audio_total = max(1, len(audio_records))
                audio_todo: list[FileRecord] = []
                for idx_i, rec in enumerate(audio_records):
                    if (idx_i & 8191) == 0:
                        if self._wait_if_paused(
                            lambda: emit(
                                "prepare", "paused", "AI 建库已暂停（准备阶段）", started, 0
                            )
                        ):
                            status = "cancelled"
                            break
                        if idx_i > 0:
                            prep_pct = int(round((idx_i / audio_total) * 100.0))
                            emit_prepare(f"AI 建库准备：比对声波增量 {prep_pct}%…")
                    if rec.sample_rate <= 0 or rec.channels <= 0 or rec.duration_sec <= 0:
                        skipped_audio += 1
                        continue
                    prev = existing_audio.get(rec.id)
                    if (
                        prev is not None
                        and prev[0] == rec.mtime_ns
                        and not _needs_video_audio_reindex(
                            rec,
                            prev[1],
                            prev[2],
                            probe_version=video_probe_versions.get(rec.id, 0),
                        )
                    ):
                        reused_audio += 1
                    else:
                        audio_todo.append(rec)
                audio_done = reused_audio + skipped_audio

                if status != "cancelled" and audio_todo:
                    if self._wait_if_paused(
                        lambda: emit("audio", "paused", "AI 建库已暂停（声波阶段）", started, 0)
                    ):
                        status = "cancelled"
                    else:
                        t_phase = time.perf_counter()
                        a_encoder: Any = None
                        owns_audio_encoder = False
                        prev_threads: int | None = None
                        executor: ThreadPoolExecutor | None = None
                        try:
                            emit(
                                "audio",
                                "indexing",
                                f"正在加载音频模型 {prof.audio_model_id}…",
                                t_phase,
                                0,
                            )
                            if self._yield_if_fg_waiting():
                                status = "cancelled"
                            else:
                                with self._bg_slot():
                                    if self._cancel_event.is_set():
                                        status = "cancelled"
                                    elif self._injected_audio is not None:
                                        a_encoder = self._injected_audio
                                        a_encoder.load()
                                    elif self._coordinator is not None:
                                        a_encoder = self._coordinator.acquire_audio_encoder(
                                            model_id=prof.audio_model_id,
                                            cache_root=self.hf_cache_root,
                                            factory=lambda: Clap2Encoder(
                                                Clap2EncoderConfig(
                                                    model_id=prof.audio_model_id,
                                                    revision="latest",
                                                    precision="auto",
                                                    batch_size=audio_window_batch_size,
                                                    cache_root=self.hf_cache_root,
                                                )
                                            ),
                                        )
                                    else:
                                        owns_audio_encoder = True
                                        a_encoder = Clap2Encoder(
                                            Clap2EncoderConfig(
                                                model_id=prof.audio_model_id,
                                                revision="latest",
                                                precision="auto",
                                                batch_size=audio_window_batch_size,
                                                cache_root=self.hf_cache_root,
                                            )
                                        )
                                        a_encoder.load()

                            if status != "cancelled" and a_encoder is not None:
                                workers = max(
                                    1,
                                    int(prefetch_workers)
                                    if prefetch_workers
                                    else min(8, max(2, (os.cpu_count() or 4) - 4)),
                                )
                                use_prepared = hasattr(
                                    a_encoder, "prepare_audio_item"
                                ) and hasattr(a_encoder, "encode_prepared")
                                if use_prepared:
                                    try:
                                        import torch

                                        prev_threads = torch.get_num_threads()
                                        torch.set_num_threads(
                                            max(1, (os.cpu_count() or 4) // workers)
                                        )
                                    except ImportError:
                                        prev_threads = None
                                executor = ThreadPoolExecutor(
                                    max_workers=workers,
                                    thread_name_prefix="ai-audio-prefetch",
                                )

                                def load_one(rec: FileRecord) -> tuple[Any, ...]:
                                    """Worker: decode + CPU front end, off the GPU thread."""
                                    if self._cancel_event.is_set():
                                        return rec, None, None
                                    wins = plan_audio_windows(rec.duration_sec)
                                    if not wins:
                                        return rec, None, None
                                    try:
                                        if self._cancel_event.is_set():
                                            return rec, None, None
                                        segs, sr = decode_audio_windows_mono(rec.full_path, wins)
                                        if not segs or len(segs) != len(wins):
                                            return rec, None, None
                                        if use_prepared:
                                            items: list[Any] = []
                                            for w in segs:
                                                if self._cancel_event.is_set():
                                                    return rec, None, None
                                                items.append(a_encoder.prepare_audio_item(w, sr))
                                        else:
                                            items = [(w, sr) for w in segs]
                                    except Exception:
                                        return rec, None, None
                                    return rec, wins, items

                                pending_files: list[tuple[int, int]] = []
                                pending_spans: list[tuple[int, int, float, float]] = []
                                pending_items: list[Any] = []
                                pending_decode_versions: dict[int, int] = {}
                                last_flush = [time.perf_counter()]

                                def flush_audio() -> bool:
                                    nonlocal encoded_audio, audio_done, windows_added, status
                                    if not pending_spans:
                                        return True
                                    if self._yield_if_fg_waiting():
                                        status = "cancelled"
                                        return False
                                    with self._bg_slot():
                                        if self._cancel_event.is_set():
                                            status = "cancelled"
                                            return False
                                        if use_prepared:
                                            vecs = a_encoder.encode_prepared(
                                                pending_items,
                                                batch_size=audio_window_batch_size,
                                            )
                                        else:
                                            vecs = a_encoder.encode_audio_items(
                                                pending_items,
                                                batch_size=audio_window_batch_size,
                                            )
                                        last_flush[0] = time.perf_counter()
                                        assert index is not None
                                        index.append_audio_batch(
                                            pending_files,
                                            pending_spans,
                                            vecs,
                                            decode_versions=pending_decode_versions,
                                        )
                                    encoded_audio += len(pending_files)
                                    audio_done += len(pending_files)
                                    windows_added += len(pending_spans)
                                    pending_files.clear()
                                    pending_spans.clear()
                                    pending_items.clear()
                                    pending_decode_versions.clear()
                                    emit(
                                        "audio",
                                        "indexing",
                                        f"声波建库 {audio_done}/{total_files}",
                                        t_phase,
                                        encoded_audio,
                                    )
                                    return True

                                todo_iter = iter(audio_todo)
                                inflight: deque[Future[tuple[Any, ...]]] = deque()
                                max_inflight = workers * 4

                                def submit_more() -> None:
                                    assert executor is not None
                                    while len(inflight) < max_inflight:
                                        if self._cancel_event.is_set():
                                            return
                                        nxt = next(todo_iter, None)
                                        if nxt is None:
                                            return
                                        inflight.append(executor.submit(load_one, nxt))

                                submit_more()
                                while inflight:
                                    cur_encoded_audio = encoded_audio
                                    if self._wait_if_paused(
                                        lambda cnt=cur_encoded_audio: emit(
                                            "audio",
                                            "paused",
                                            "AI 建库已暂停（声波阶段）",
                                            t_phase,
                                            cnt,
                                        )
                                    ):
                                        status = "cancelled"
                                        break
                                    rec, wins, items = inflight.popleft().result()
                                    if self._cancel_event.is_set():
                                        status = "cancelled"
                                        break
                                    submit_more()
                                    if wins is None or items is None:
                                        failed += 1
                                        continue
                                    pending_files.append((rec.id, rec.mtime_ns))
                                    if is_video_ext(rec.ext):
                                        pending_decode_versions[rec.id] = (
                                            _target_video_decode_version(
                                                video_probe_versions.get(rec.id, 0)
                                            )
                                        )
                                    for (s0, s1), item in zip(wins, items, strict=True):
                                        pending_spans.append((rec.id, rec.mtime_ns, s0, s1))
                                        pending_items.append(item)
                                    if (
                                        len(pending_items) >= audio_window_batch_size
                                        or time.perf_counter() - last_flush[0] >= 2.0
                                    ):
                                        if not flush_audio():
                                            break

                                if status != "cancelled":
                                    flush_audio()
                        except InterruptedError:
                            status = "cancelled"
                        finally:
                            if executor is not None:
                                executor.shutdown(wait=True, cancel_futures=True)
                            if prev_threads is not None:
                                try:
                                    import torch

                                    torch.set_num_threads(prev_threads)
                                except ImportError:
                                    pass
                            if (
                                owns_audio_encoder
                                and a_encoder is not None
                                and hasattr(a_encoder, "close")
                            ):
                                a_encoder.close()
                elif status != "cancelled":
                    msg = (
                        f"声波索引已完成 ({audio_done}/{total_files}，"
                        f"跳过 {skipped_audio} 个无音轨/空音频)"
                        if skipped_audio > 0
                        else f"声波索引已全部复用 ({reused_audio}/{total_files})"
                    )
                    emit("audio", "indexing", msg, started, 0)

            elapsed = time.perf_counter() - started
            if on_progress is not None:
                on_progress(
                    IndexProgress(
                        phase="done" if status == "done" else status,
                        status=status,
                        total_files=total_files,
                        text_done=text_done,
                        audio_done=audio_done,
                        encoded_text=encoded_text,
                        encoded_audio=encoded_audio,
                        reused=reused_text + reused_audio,
                        failed=failed,
                        items_per_sec=(encoded_text + encoded_audio) / max(0.001, elapsed),
                        message="AI 建库完成" if status == "done" else "AI 建库已取消",
                    )
                )
            return IndexReport(
                profile=self.profile,
                status=status,
                total_files=total_files,
                encoded_text=encoded_text,
                encoded_audio=encoded_audio,
                reused_text=reused_text,
                reused_audio=reused_audio,
                audio_windows_added=windows_added,
                failed=failed,
                elapsed_seconds=round(elapsed, 3),
                pruned_text=pruned_text,
                pruned_audio=pruned_audio,
                skipped_audio=skipped_audio,
            )
        finally:
            if index is not None:
                index.close()
            if store is not None:
                store.close()


__all__ = [
    "HOP_SECONDS",
    "MAX_WINDOWS_PER_FILE",
    "WINDOW_SECONDS",
    "IndexProgress",
    "IndexReport",
    "VectorIndexer",
    "build_file_meta_text",
    "decode_audio_windows_mono",
    "plan_audio_windows",
    "resolve_hf_cache_root",
    "text_input_hash",
]
