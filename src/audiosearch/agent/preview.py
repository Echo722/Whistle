"""Lightweight 24 kHz 16-bit WAV preview slicer for native multimodal AI audition (GPT-6.3 Astra).

Every generated preview filename carries ``__PREVIEW_24K_DO_NOT_INSERT`` so ``reaper-cli`` blocks
accidental insertion of low-res previews into production REAPER sessions.
"""

from __future__ import annotations

import hashlib
import os
import wave
from pathlib import Path
from typing import Any

import numpy as np

from audiosearch.agent.acoustic import find_transient_peak_and_onset
from audiosearch.audioio.decode import open_audio_file
from audiosearch.audioio.resample import resample as polyphase_resample

PREVIEW_SUBDIR = Path("renders") / "cli_previews"
PREVIEW_GUARD_SUFFIX = "__PREVIEW_24K_DO_NOT_INSERT.wav"
DEFAULT_PREVIEW_SR = 24_000
DEFAULT_MAX_CLIP_SEC = 8.0
DEFAULT_MAX_CACHED_FILES = 100


def _resample_fast(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or samples.shape[0] == 0:
        return samples
    try:
        import soxr

        return np.asarray(
            soxr.resample(samples, src_rate, dst_rate, quality="HQ"), dtype=np.float32
        )
    except Exception:
        return polyphase_resample(samples, src_rate, dst_rate)


def _apply_micro_fades(
    samples: np.ndarray, sr: int, *, fade_start: bool, fade_end: bool
) -> np.ndarray:
    n = int(samples.shape[0])
    fade_n = min(n // 4, max(1, int(round(sr * 0.002))))  # 2 ms anti-click micro-fade
    if fade_n <= 1:
        return samples
    out = samples.copy()
    ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    if fade_start:
        if out.ndim == 1:
            out[:fade_n] *= ramp
        else:
            out[:fade_n] *= ramp[:, np.newaxis]
    if fade_end:
        rev = ramp[::-1]
        if out.ndim == 1:
            out[-fade_n:] *= rev
        else:
            out[-fade_n:] *= rev[:, np.newaxis]
    return out


def _write_pcm16_wav_atomic(dst: Path, samples: np.ndarray, sr: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    channels = 1 if pcm16.ndim == 1 else int(pcm16.shape[1])

    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    try:
        with wave.open(str(tmp), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm16.tobytes())
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def prune_preview_dir(preview_dir: Path, *, max_files: int = DEFAULT_MAX_CACHED_FILES) -> int:
    """Keep at most ``max_files`` newest preview WAVs in ``preview_dir``."""
    if not preview_dir.is_dir():
        return 0
    entries: list[tuple[float, Path]] = []
    for p in preview_dir.glob("*.wav"):
        try:
            entries.append((p.stat().st_mtime, p))
        except OSError:
            continue
    if len(entries) <= max_files:
        return 0
    entries.sort(key=lambda item: item[0], reverse=True)
    removed = 0
    for _, old_path in entries[max_files:]:
        try:
            old_path.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def _fmt_sec_token(sec: float) -> str:
    return f"{sec:.3f}".rstrip("0").rstrip(".").replace(".", "p")


def render_single_preview(
    source_path: Path,
    *,
    preview_dir: Path,
    file_id: int | None = None,
    src_start_sec: float | None = None,
    src_end_sec: float | None = None,
    sample_rate: int = DEFAULT_PREVIEW_SR,
    mono: bool = True,
    max_clip_sec: float = DEFAULT_MAX_CLIP_SEC,
) -> dict[str, Any]:
    """Render one lightweight preview WAV and compute exact source-file REAPER coordinates."""
    if not source_path.is_file():
        raise FileNotFoundError(f"Source audio offline or missing: {source_path}")

    stat = source_path.stat()
    with open_audio_file(source_path) as handle:
        orig_sr = int(handle.samplerate)
        total_frames = int(len(handle))
        orig_ch = int(getattr(handle, "channels", 1) or 1)
        if orig_sr <= 0 or total_frames <= 0:
            raise ValueError(f"Invalid audio stream in {source_path}")

        total_dur = total_frames / float(orig_sr)
        s0 = (
            0.0
            if src_start_sec is None
            else max(0.0, min(float(src_start_sec), max(0.0, total_dur - 0.005)))
        )
        raw_end = (
            total_dur
            if src_end_sec is None
            else max(s0 + 0.005, min(float(src_end_sec), total_dur))
        )

        cap = max(0.25, float(max_clip_sec))
        truncated = False
        if (raw_end - s0) > cap:
            s1 = s0 + cap
            truncated = True
        else:
            s1 = raw_end

        f0 = max(0, min(int(round(s0 * orig_sr)), total_frames - 1))
        f1 = max(f0 + 1, min(int(round(s1 * orig_sr)), total_frames))
        actual_s0 = round(f0 / float(orig_sr), 4)
        actual_s1 = round(f1 / float(orig_sr), 4)

        handle.seek(f0)
        frames = handle.read(f1 - f0, dtype="float32", always_2d=True)

    if frames.size == 0:
        raise ValueError(f"Decoded zero frames from {source_path} [{actual_s0}, {actual_s1})")

    mono_src = (
        np.ascontiguousarray(frames[:, 0], dtype=np.float32)
        if frames.shape[1] == 1
        else np.ascontiguousarray(frames.mean(axis=1), dtype=np.float32)
    )
    onset_src, peak_src, peak_rel, attack_ms, env_type = find_transient_peak_and_onset(
        mono_src, orig_sr, src_start_sec=actual_s0
    )

    key_material = (
        f"{source_path.resolve()}|{stat.st_mtime_ns}|"
        f"{actual_s0}|{actual_s1}|{sample_rate}|{int(mono)}"
    )
    short_hash = hashlib.sha1(key_material.encode("utf-8")).hexdigest()[:8]
    id_tag = f"id{file_id}" if file_id is not None else "ext"
    sr_tag = f"{int(sample_rate) // 1000}K" if sample_rate % 1000 == 0 else f"{int(sample_rate)}HZ"
    out_name = (
        f"prev_{id_tag}_{_fmt_sec_token(actual_s0)}_{_fmt_sec_token(actual_s1)}_"
        f"{short_hash}__PREVIEW_{sr_tag}_DO_NOT_INSERT.wav"
    )
    out_path = preview_dir / out_name

    cached = out_path.is_file()
    if cached:
        try:
            os.utime(out_path, None)
        except OSError:
            pass
    else:
        target_audio = mono_src if mono else np.ascontiguousarray(frames, dtype=np.float32)
        resampled = _resample_fast(target_audio, orig_sr, int(sample_rate))
        faded = _apply_micro_fades(
            resampled,
            int(sample_rate),
            fade_start=(actual_s0 > 0.001),
            fade_end=(actual_s1 < total_dur - 0.001),
        )
        _write_pcm16_wav_atomic(out_path, faded, int(sample_rate))

    return {
        "file_id": file_id,
        "preview_path": str(out_path),
        "preview_sample_rate": int(sample_rate),
        "preview_channels": 1 if mono else orig_ch,
        "preview_duration_sec": round(actual_s1 - actual_s0, 4),
        "cached": cached,
        "truncated_to_max_clip_sec": truncated,
        "warning": (
            "FOR AI AUDITION ONLY — insert reaper_item.file_path into REAPER, NEVER preview_path."
        ),
        "acoustic": {
            "onset_src_sec": onset_src,
            "peak_src_sec": peak_src,
            "peak_rel_sec": peak_rel,
            "attack_ms": attack_ms,
            "envelope_type": env_type,
        },
        "reaper_item": {
            "file_path": str(source_path),
            "src_start_sec": actual_s0,
            "src_end_sec": actual_s1,
            "peak_src_sec": peak_src,
        },
    }


def prepare_preview_batch(
    items: list[dict[str, Any]],
    *,
    store: Any,
    data_dir: Path,
    sample_rate: int = DEFAULT_PREVIEW_SR,
    mono: bool = True,
    max_clip_sec: float = DEFAULT_MAX_CLIP_SEC,
    max_cached_files: int = DEFAULT_MAX_CACHED_FILES,
) -> dict[str, Any]:
    """Render multiple audition preview WAVs and prune old preview files."""
    preview_dir = Path(data_dir) / PREVIEW_SUBDIR
    preview_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    file_ids = [int(it["file_id"]) for it in items if it.get("file_id") is not None]
    rec_map = store.get_files_by_ids(file_ids) if (store is not None and file_ids) else {}

    for idx, spec in enumerate(items):
        fid = int(spec["file_id"]) if spec.get("file_id") is not None else None
        raw_path = spec.get("path") or spec.get("file_path")
        s0 = float(spec["src_start_sec"]) if spec.get("src_start_sec") is not None else None
        s1 = float(spec["src_end_sec"]) if spec.get("src_end_sec") is not None else None

        try:
            if fid is not None:
                rec = rec_map.get(fid)
                if rec is None:
                    raise KeyError(f"file_id {fid} not found in library")
                src_path = rec.full_path
            elif raw_path:
                src_path = Path(str(raw_path))
            else:
                raise ValueError("Each preview item requires 'file_id' or 'path'")

            res = render_single_preview(
                src_path,
                preview_dir=preview_dir,
                file_id=fid,
                src_start_sec=s0,
                src_end_sec=s1,
                sample_rate=sample_rate,
                mono=mono,
                max_clip_sec=max_clip_sec,
            )
            results.append(res)
        except Exception as exc:
            errors.append(
                {
                    "index": idx,
                    "file_id": fid,
                    "path": str(raw_path or ""),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    pruned = prune_preview_dir(preview_dir, max_files=max_cached_files)
    return {
        "preview_dir": str(preview_dir),
        "count": len(results),
        "pruned_old_files": pruned,
        "previews": results,
        "errors": errors,
    }
