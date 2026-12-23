"""Lightweight 24 kHz 16-bit WAV preview slicer & loudness-matched audition strip builder.

Every generated preview/audition filename carries ``__PREVIEW_24K_DO_NOT_INSERT`` so ``reaper-cli``
blocks accidental insertion of low-res previews into production REAPER sessions.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import time
import uuid
import wave
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from audiosearch.agent.acoustic import (
    AcousticCriteria,
    analyze_segment,
    compute_2ms_smoothed_envelope,
    find_transient_peak_and_onset,
    screen_file_acoustics,
)
from audiosearch.audioio.decode import open_audio_file
from audiosearch.audioio.resample import resample as polyphase_resample
from audiosearch.fs_paths import (
    safe_is_dir as _fs_safe_is_dir,
)
from audiosearch.fs_paths import (
    safe_is_file as _fs_safe_is_file,
)
from audiosearch.fs_paths import (
    safe_stat,
)

PREVIEW_SUBDIR = Path("renders") / "cli_previews"
PREVIEW_GUARD_SUFFIX = "__PREVIEW_24K_DO_NOT_INSERT.wav"
DEFAULT_PREVIEW_SR = 24_000
DEFAULT_MAX_CLIP_SEC = 8.0
DEFAULT_MAX_CACHED_FILES = 500

DEFAULT_AUDITION_CLIP_SEC = 3.5
DEFAULT_AUDITION_GAP_SEC = 0.35
DEFAULT_TARGET_RMS_DBFS = -18.0
DEFAULT_MAX_BOOST_DB = 28.0
DEFAULT_PEAK_CEILING_DBFS = -1.0

_PASSTHROUGH_META_KEYS = ("item_id", "candidate_id", "cue_id", "layer_id", "label")
_SAFE_TAG_RE = re.compile(r"[^A-Za-z0-9_\-]+")


def _lin_to_db(val: float) -> float:
    v = float(val)
    if not math.isfinite(v):
        v = 0.0
    return round(20.0 * math.log10(max(v, 1e-7)), 2)


def _safe_is_file(path: Path) -> bool:
    return _fs_safe_is_file(path)


def _safe_is_dir(path: Path) -> bool:
    return _fs_safe_is_dir(path)


def _sanitize_audio(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.size == 0 or np.all(np.isfinite(a)):
        return a
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0, copy=True)


def _validate_selection_bounds(
    src_start_sec: float | None,
    src_end_sec: float | None,
    total_dur: float,
) -> tuple[float, float]:
    if src_start_sec is not None:
        s0 = float(src_start_sec)
        if not math.isfinite(s0) or s0 < 0.0:
            raise ValueError(f"src_start_sec must be finite and >= 0, got {src_start_sec!r}")
        if s0 >= total_dur:
            raise ValueError(
                f"src_start_sec ({s0}) is out of bounds for duration {total_dur:.4f}s"
            )
    else:
        s0 = 0.0
    if src_end_sec is not None:
        s1 = float(src_end_sec)
        if not math.isfinite(s1) or s1 <= 0.0:
            raise ValueError(f"src_end_sec must be finite and > 0, got {src_end_sec!r}")
        if s1 <= s0:
            raise ValueError(
                f"Selection requires src_start_sec < src_end_sec, got [{s0}, {s1})"
            )
        raw_end = min(s1, total_dur)
        if raw_end <= s0:
            raise ValueError(
                f"Selection [{s0}, {s1}) is empty for duration {total_dur:.4f}s"
            )
    else:
        raw_end = total_dur
    return s0, raw_end


def _parse_int_id(raw: Any, label: str = "file_id") -> int:
    if isinstance(raw, bool):
        raise ValueError(f"{label} must be an integer, got bool")
    return int(raw)


def _sanitize_tag(raw: str, fallback: str = "batch") -> str:
    cleaned = _SAFE_TAG_RE.sub("_", (raw or "").strip()).strip("_")
    return cleaned[:32] if cleaned else fallback


def _copy_passthrough_meta(spec: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in _PASSTHROUGH_META_KEYS:
        if spec.get(k) is not None and str(spec.get(k)) != "":
            out[k] = spec[k]
    return out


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
    dst_sr = int(sr)
    if dst_sr <= 0:
        raise ValueError(f"sample_rate must be positive, got {sr!r}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_audio(samples)
    clipped = np.clip(clean, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    channels = 1 if pcm16.ndim == 1 else int(pcm16.shape[1])

    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with wave.open(str(tmp), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(dst_sr)
            wf.writeframes(pcm16.tobytes())
        for attempt in range(5):
            try:
                os.replace(tmp, dst)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def prune_preview_dir(
    preview_dir: Path,
    *,
    max_files: int = DEFAULT_MAX_CACHED_FILES,
    keep_paths: Iterable[str | Path] | None = None,
) -> int:
    """Keep at most ``max_files`` newest preview WAVs while never deleting ``keep_paths``."""
    max_n = int(max_files)
    if max_n < 0:
        raise ValueError(f"max_files must be >= 0, got {max_files!r}")
    if not _safe_is_dir(preview_dir):
        return 0
    protected: set[str] = set()
    if keep_paths:
        for kp in keep_paths:
            if not kp:
                continue
            try:
                protected.add(os.path.normcase(str(Path(kp).resolve())))
            except OSError:
                protected.add(os.path.normcase(str(kp)))
    entries: list[tuple[float, Path]] = []
    for p in preview_dir.glob("*.wav"):
        try:
            entries.append((p.stat().st_mtime, p))
        except OSError:
            continue
    if len(entries) <= max_n:
        return 0
    entries.sort(key=lambda item: item[0], reverse=True)
    non_prot_quota = max(0, max_n - len(protected))
    kept_non_prot = 0
    removed = 0
    for _, old_path in entries:
        try:
            key = os.path.normcase(str(old_path.resolve()))
        except OSError:
            key = os.path.normcase(str(old_path))
        if key in protected:
            continue
        if kept_non_prot < non_prot_quota:
            kept_non_prot += 1
            continue
        try:
            old_path.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def _fmt_sec_token(sec: float) -> str:
    return f"{sec:.3f}".rstrip("0").rstrip(".").replace(".", "p")


def _scan_tail_peak_and_recompute(
    handle: Any,
    *,
    orig_sr: int,
    full_f0: int,
    full_f1: int,
    scan_start_frame: int,
    head_mono: np.ndarray,
    head_result: tuple[float, float, float, float, str],
    max_extra_sec: float = 120.0,
    stream_at_start: bool = False,
) -> tuple[float, float, float, float, str]:
    """Stream-scan frames beyond preview cap sequentially with a ``win``-frame overlap buffer.

    Single-sample digital clicks in the tail are suppressed by the 2ms moving-average kernel;
    avoiding backward seeks inside the loop prevents keyframe re-decode thrashing on video/VBR.
    """
    capped_end = min(full_f1, scan_start_frame + int(round(max_extra_sec * orig_sr)))
    if capped_end <= scan_start_frame or orig_sr <= 0:
        return head_result

    clean_head = _sanitize_audio(head_mono)
    head_env, win = compute_2ms_smoothed_envelope(clean_head, orig_sr)
    head_peak_env = float(np.max(head_env)) if head_env.size > 0 else 0.0

    best_tail_env = head_peak_env
    best_tail_frame: int | None = None
    chunk_frames = 65_536

    if not stream_at_start:
        tell_fn = getattr(handle, "tell", None)
        need_seek = True
        if callable(tell_fn):
            try:
                need_seek = int(tell_fn()) != scan_start_frame
            except Exception:
                need_seek = True
        if need_seek:
            handle.seek(scan_start_frame)

    buf = (
        clean_head[-win:].copy()
        if win > 0 and clean_head.size > 0
        else np.zeros(0, dtype=np.float32)
    )
    buf_start = scan_start_frame - int(buf.shape[0])
    scored_until = scan_start_frame
    cursor = scan_start_frame

    while cursor < capped_end:
        step = min(chunk_frames, capped_end - cursor)
        block = handle.read(step, dtype="float32", always_2d=True)
        if block.size == 0:
            break
        block = _sanitize_audio(block)
        mono_blk = (
            np.ascontiguousarray(block[:, 0], dtype=np.float32)
            if block.shape[1] == 1
            else np.ascontiguousarray(block.mean(axis=1), dtype=np.float32)
        )
        got = int(mono_blk.shape[0])
        cursor += got
        buf = np.concatenate((buf, mono_blk)) if buf.size > 0 else mono_blk
        reached_end = (got < step) or (cursor >= capped_end)
        eval_end = cursor if reached_end else max(scored_until, cursor - win)
        if eval_end > scored_until:
            blk_env, _ = compute_2ms_smoothed_envelope(buf, orig_sr)
            lo = max(0, scored_until - buf_start)
            hi = min(int(blk_env.shape[0]), eval_end - buf_start)
            if hi > lo:
                sub_env = blk_env[lo:hi]
                sub_max = float(np.max(sub_env))
                if sub_max > best_tail_env:
                    best_tail_env = sub_max
                    best_tail_frame = scored_until + int(np.argmax(sub_env))
            scored_until = eval_end
            keep_from = max(buf_start, scored_until - win)
            trim = keep_from - buf_start
            if trim > 0:
                buf = buf[trim:]
                buf_start = keep_from
        if got < step:
            break

    # Flush any deferred tail frames if the stream hit EOF before reaching capped_end.
    if scored_until < cursor and buf.size > 0:
        blk_env, _ = compute_2ms_smoothed_envelope(buf, orig_sr)
        lo = max(0, scored_until - buf_start)
        hi = min(int(blk_env.shape[0]), cursor - buf_start)
        if hi > lo:
            sub_env = blk_env[lo:hi]
            sub_max = float(np.max(sub_env))
            if sub_max > best_tail_env:
                best_tail_env = sub_max
                best_tail_frame = scored_until + int(np.argmax(sub_env))

    if best_tail_frame is None:
        return head_result

    # Recompute consistent onset_src_sec, peak_src_sec, attack_ms around the true late peak
    # (15.0s lookback covers long cinematic risers without clipping attack_ms).
    ctx_f0 = max(full_f0, best_tail_frame - int(round(15.0 * orig_sr)))
    ctx_f1 = min(full_f1, best_tail_frame + int(round(0.6 * orig_sr)))
    handle.seek(ctx_f0)
    ctx_raw = handle.read(ctx_f1 - ctx_f0, dtype="float32", always_2d=True)
    if ctx_raw.size == 0:
        return head_result
    ctx_raw = _sanitize_audio(ctx_raw)
    ctx_mono = (
        np.ascontiguousarray(ctx_raw[:, 0], dtype=np.float32)
        if ctx_raw.shape[1] == 1
        else np.ascontiguousarray(ctx_raw.mean(axis=1), dtype=np.float32)
    )
    ctx_s0 = ctx_f0 / float(orig_sr)
    full_s0 = full_f0 / float(orig_sr)
    new_onset, new_peak, _rel, new_atk, new_env = find_transient_peak_and_onset(
        ctx_mono, orig_sr, src_start_sec=ctx_s0
    )
    new_peak_rel = round(max(0.0, new_peak - full_s0), 4)
    return new_onset, new_peak, new_peak_rel, new_atk, new_env


def _apply_bs1770_k_weighting(mono_samples: np.ndarray, sr: int) -> np.ndarray:
    """Apply ITU-R BS.1770-4 K-weighting (high-shelf + RLB high-pass) via zero-padded FFT."""
    clean = _sanitize_audio(mono_samples)
    n = int(clean.shape[0])
    if n == 0 or sr <= 0:
        return clean

    fs = float(sr)
    # Fixed IIR impulse-response tail padding (>=80 ms, >=256 samples) avoids circular wrap-around.
    pad_n = max(256, int(round(fs * 0.08)))
    n_fft = 1 << int(math.ceil(math.log2(max(512, n + pad_n))))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    w = (2.0 * math.pi / fs) * freqs
    z1 = np.exp(-1j * w)
    z2 = z1 * z1

    # Stage 1: Acoustic head-diffraction high-shelf (+4 dB above ~1.68 kHz)
    f0_s = 1681.974450955533
    if f0_s < 0.47 * fs:
        g_s = 3.999843853973347
        q_s = 0.7071752369554196
        k_s = math.tan(math.pi * f0_s / fs)
        vh = 10.0 ** (g_s / 20.0)
        vb = vh**0.4996667741545416
        a0_s = 1.0 + k_s / q_s + k_s * k_s
        b0_s = (vh + vb * k_s / q_s + k_s * k_s) / a0_s
        b1_s = 2.0 * (k_s * k_s - vh) / a0_s
        b2_s = (vh - vb * k_s / q_s + k_s * k_s) / a0_s
        a1_s = 2.0 * (k_s * k_s - 1.0) / a0_s
        a2_s = (1.0 - k_s / q_s + k_s * k_s) / a0_s
        h_shelf = (b0_s + b1_s * z1 + b2_s * z2) / (1.0 + a1_s * z1 + a2_s * z2)
    else:
        h_shelf = 1.0

    # Stage 2: RLB 2nd-order low-frequency roll-off (~38.1 Hz)
    f0_r = 38.13547087602444
    if f0_r < 0.47 * fs:
        q_r = 0.5003270373238773
        k_r = math.tan(math.pi * f0_r / fs)
        a0_r = 1.0 + k_r / q_r + k_r * k_r
        b0_r = 1.0 / a0_r
        b1_r = -2.0 / a0_r
        b2_r = 1.0 / a0_r
        a1_r = 2.0 * (k_r * k_r - 1.0) / a0_r
        a2_r = (1.0 - k_r / q_r + k_r * k_r) / a0_r
        h_rlb = (b0_r + b1_r * z1 + b2_r * z2) / (1.0 + a1_r * z1 + a2_r * z2)
    else:
        h_rlb = 1.0

    spec = np.fft.rfft(clean.astype(np.float64, copy=False), n=n_fft)
    y = np.fft.irfft(spec * (h_shelf * h_rlb), n=n_fft)[:n]
    return _sanitize_audio(y)


def compute_gated_loudness_gain_db(
    mono_samples: np.ndarray,
    sr: int,
    *,
    target_rms_dbfs: float = DEFAULT_TARGET_RMS_DBFS,
    max_boost_db: float = DEFAULT_MAX_BOOST_DB,
    peak_ceiling_dbfs: float = DEFAULT_PEAK_CEILING_DBFS,
    k_weighted: bool = True,
) -> tuple[float, float, float]:
    """Compute linear audition gain (dB) matching K-weighted 20ms-gated loudness without clipping.

    Returns ``(applied_gain_db, source_k_weighted_db, peak_dbfs)``.
    """
    clean = _sanitize_audio(mono_samples)
    n = int(clean.shape[0])
    if n == 0 or sr <= 0:
        return 0.0, -120.0, -120.0

    peak_lin = float(np.max(np.abs(clean)))
    if not math.isfinite(peak_lin) or peak_lin <= 1e-6:
        return 0.0, -120.0, -120.0
    peak_db = _lin_to_db(peak_lin)

    weighted = _apply_bs1770_k_weighting(clean, sr) if k_weighted else clean
    w64 = weighted.astype(np.float64, copy=False)

    hop = max(1, int(round(sr * 0.020)))  # 20 ms energy blocks
    n_full = n // hop
    rem = n - (n_full * hop)
    total_blocks = n_full + (1 if rem > 0 else 0)
    if total_blocks >= 2:
        ms_parts: list[np.ndarray] = []
        w_parts: list[np.ndarray] = []
        if n_full > 0:
            blocks = w64[: n_full * hop].reshape(n_full, hop)
            ms_parts.append(np.mean(blocks * blocks, axis=1))
            w_parts.append(np.full(n_full, float(hop), dtype=np.float64))
        if rem > 0:
            tail = w64[n_full * hop :]
            ms_parts.append(np.asarray([float(np.mean(tail * tail))], dtype=np.float64))
            w_parts.append(np.asarray([float(rem)], dtype=np.float64))
        blk_ms = np.concatenate(ms_parts)
        blk_w = np.concatenate(w_parts)
        max_ms = float(np.max(blk_ms))
        # Relative -20 dB gate (0.01 in power) prevents long silent tails from inflating boost.
        gate_ms = max(max_ms * 0.01, 1e-10)
        mask = blk_ms >= gate_ms
        if np.any(mask):
            mean_sq = float(np.sum(blk_ms[mask] * blk_w[mask]) / np.sum(blk_w[mask]))
        else:
            mean_sq = max_ms
    else:
        mean_sq = float(np.mean(w64 * w64))

    if k_weighted:
        gated_loudness_db = round(-0.691 + 10.0 * math.log10(max(mean_sq, 1e-14)), 2)
    else:
        gated_loudness_db = _lin_to_db(math.sqrt(max(mean_sq, 1e-14)))

    eff_max_boost = min(float(max_boost_db), 12.0) if peak_db < -60.0 else float(max_boost_db)
    desired_db = max(-24.0, min(eff_max_boost, float(target_rms_dbfs) - gated_loudness_db))
    max_allowed_by_peak = float(peak_ceiling_dbfs) - peak_db
    applied_db = round(min(desired_db, max_allowed_by_peak), 2)
    return applied_db, gated_loudness_db, peak_db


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
    """Render one lightweight preview WAV while preserving full un-truncated REAPER bounds."""
    dst_sr = int(sample_rate)
    if dst_sr <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate!r}")
    if not _safe_is_file(source_path):
        raise FileNotFoundError(f"Source audio offline or missing: {source_path}")

    stat = safe_stat(source_path)
    with open_audio_file(source_path) as handle:
        orig_sr = int(handle.samplerate)
        total_frames = int(len(handle))
        orig_ch = int(getattr(handle, "channels", 1) or 1)
        if orig_sr <= 0 or total_frames <= 0:
            raise ValueError(f"Invalid audio stream in {source_path}")

        total_dur = total_frames / float(orig_sr)
        s0, raw_end = _validate_selection_bounds(src_start_sec, src_end_sec, total_dur)

        # Full requested source selection bounds (for REAPER insertion — NEVER truncated by 8s cap).
        f0 = max(0, min(int(round(s0 * orig_sr)), total_frames - 1))
        full_f1 = max(f0 + 1, min(int(round(raw_end * orig_sr)), total_frames))
        full_s0 = round(f0 / float(orig_sr), 4)
        full_s1 = round(full_f1 / float(orig_sr), 4)

        cap = max(0.25, float(max_clip_sec))
        truncated = False
        if (raw_end - s0) > cap:
            prev_end = s0 + cap
            truncated = True
        else:
            prev_end = raw_end

        prev_f1 = max(f0 + 1, min(int(round(prev_end * orig_sr)), full_f1))
        req_frames = prev_f1 - f0

        handle.seek(f0)
        frames = handle.read(req_frames, dtype="float32", always_2d=True)

        if frames.size == 0:
            req_s1 = round(prev_f1 / float(orig_sr), 4)
            raise ValueError(f"Decoded zero frames from {source_path} [{full_s0}, {req_s1})")

        frames = _sanitize_audio(frames)
        actual_decoded = int(frames.shape[0])
        actual_prev_f1 = f0 + actual_decoded
        prev_s1 = round(actual_prev_f1 / float(orig_sr), 4)
        preview_dur_sec = round(actual_decoded / float(orig_sr), 4)

        mono_src = (
            np.ascontiguousarray(frames[:, 0], dtype=np.float32)
            if frames.shape[1] == 1
            else np.ascontiguousarray(frames.mean(axis=1), dtype=np.float32)
        )
        onset_src, peak_src, peak_rel, attack_ms, env_type = find_transient_peak_and_onset(
            mono_src, orig_sr, src_start_sec=full_s0
        )

        if truncated and full_f1 > prev_f1 and actual_decoded >= req_frames:
            onset_src, peak_src, peak_rel, attack_ms, env_type = _scan_tail_peak_and_recompute(
                handle,
                orig_sr=orig_sr,
                full_f0=f0,
                full_f1=full_f1,
                scan_start_frame=actual_prev_f1,
                head_mono=mono_src,
                head_result=(onset_src, peak_src, peak_rel, attack_ms, env_type),
                stream_at_start=True,
            )

    # Ensure sync peak always lies within [full_s0, full_s1].
    peak_src = round(min(full_s1, max(full_s0, peak_src)), 4)

    key_material = (
        f"{source_path.resolve()}|{stat.st_mtime_ns}|{full_s0}|{prev_s1}|{dst_sr}|{int(mono)}"
    )
    short_hash = hashlib.sha1(key_material.encode("utf-8")).hexdigest()[:8]
    id_tag = f"id{file_id}" if file_id is not None else "ext"
    sr_tag = f"{dst_sr // 1000}K" if dst_sr % 1000 == 0 else f"{dst_sr}HZ"
    out_name = (
        f"prev_{id_tag}_{_fmt_sec_token(full_s0)}_{_fmt_sec_token(prev_s1)}_"
        f"{short_hash}__PREVIEW_{sr_tag}_DO_NOT_INSERT.wav"
    )
    out_path = preview_dir / out_name

    cached = _safe_is_file(out_path)
    if cached:
        try:
            os.utime(out_path, None)
        except OSError:
            pass
    else:
        target_audio = mono_src if mono else np.ascontiguousarray(frames, dtype=np.float32)
        resampled = _resample_fast(target_audio, orig_sr, dst_sr)
        faded = _apply_micro_fades(
            resampled,
            dst_sr,
            fade_start=(full_s0 > 0.001),
            fade_end=(prev_s1 < total_dur - 0.001 and actual_decoded >= req_frames),
        )
        _write_pcm16_wav_atomic(out_path, faded, dst_sr)

    return {
        "file_id": file_id,
        "preview_path": str(out_path),
        "preview_sample_rate": dst_sr,
        "preview_channels": 1 if mono else orig_ch,
        "preview_window": [full_s0, prev_s1],
        "preview_duration_sec": preview_dur_sec,
        "source_window": [full_s0, full_s1],
        "source_duration_sec": round(full_s1 - full_s0, 4),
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
            "src_start_sec": full_s0,
            "src_end_sec": full_s1,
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
    """Render multiple audition preview WAVs with 1:1 ``input_index`` alignment & pruning."""
    dst_sr = int(sample_rate)
    if dst_sr <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate!r}")
    max_cached = int(max_cached_files)
    if max_cached < 0:
        raise ValueError(f"max_cached_files must be >= 0, got {max_cached_files!r}")

    preview_dir = Path(data_dir) / PREVIEW_SUBDIR
    preview_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []

    file_ids: list[int] = []
    for it in items:
        if isinstance(it, dict) and it.get("file_id") is not None:
            try:
                file_ids.append(_parse_int_id(it["file_id"]))
            except (TypeError, ValueError):
                continue
    rec_map = store.get_files_by_ids(file_ids) if (store is not None and file_ids) else {}

    for idx, spec in enumerate(items):
        fid: int | None = None
        raw_path: Any = None
        meta: dict[str, Any] = {}
        try:
            if not isinstance(spec, dict):
                raise ValueError(
                    f"Preview item at index {idx} must be a dict, got {type(spec).__name__}"
                )
            meta = _copy_passthrough_meta(spec)
            raw_path = spec.get("path") or spec.get("file_path")
            if spec.get("file_id") is not None:
                fid = _parse_int_id(spec["file_id"])
            s0 = float(spec["src_start_sec"]) if spec.get("src_start_sec") is not None else None
            s1 = float(spec["src_end_sec"]) if spec.get("src_end_sec") is not None else None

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
                sample_rate=dst_sr,
                mono=mono,
                max_clip_sec=max_clip_sec,
            )
            item_out = {"input_index": idx, "status": "ok", **meta, **res}
            results.append(item_out)
            entries.append(item_out)
        except Exception as exc:
            err_entry = {
                "index": idx,
                "input_index": idx,
                "status": "error",
                **meta,
                "file_id": fid,
                "path": str(raw_path or ""),
                "error": f"{type(exc).__name__}: {exc}",
            }
            errors.append(err_entry)
            entries.append(err_entry)

    keep_paths = [Path(r["preview_path"]) for r in results if r.get("preview_path")]
    pruned = prune_preview_dir(preview_dir, max_files=max_cached, keep_paths=keep_paths)
    return {
        "preview_dir": str(preview_dir),
        "requested_count": len(items),
        "count": len(results),
        "error_count": len(errors),
        "partial_failure": bool(errors and results),
        "pruned_old_files": pruned,
        "entries": entries,
        "previews": results,
        "errors": errors,
    }


def _render_one_audition_slot(
    source_path: Path,
    *,
    file_id: int | None,
    filename: str,
    package: str,
    src_start_sec: float | None,
    src_end_sec: float | None,
    hit_window: tuple[float, float] | None,
    criteria: AcousticCriteria | None,
    excluded_ranges: list[tuple[float, float]],
    precomputed_take: dict[str, Any] | None = None,
    precomputed_sub_take_count: int | None = None,
    dst_sr: int,
    clip_max_sec: float,
    match_loudness: bool,
    target_rms_dbfs: float,
    max_boost_db: float,
    peak_ceiling_dbfs: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select representative sub-take, decode audition clip, and compute untouched reaper_item."""
    if int(dst_sr) <= 0:
        raise ValueError(f"sample_rate must be positive, got {dst_sr!r}")
    if not _safe_is_file(source_path):
        raise FileNotFoundError(f"Source audio offline or missing: {source_path}")

    sub_take_index: int | None = None
    sub_take_count = int(precomputed_sub_take_count or 1)
    take_metrics: dict[str, Any] | None = None

    if precomputed_take is not None:
        take_metrics = dict(precomputed_take)
        if take_metrics.get("index") is not None:
            sub_take_index = int(take_metrics["index"])
        req_s0: float | None = (
            float(src_start_sec)
            if src_start_sec is not None
            else float(take_metrics["src_start_sec"])
        )
        req_s1: float | None = (
            float(src_end_sec) if src_end_sec is not None else float(take_metrics["src_end_sec"])
        )
    elif src_start_sec is None and src_end_sec is None:
        # Auto-pick representative sub-take (hits in-memory inspect LRU cache if already screened!).
        screened = screen_file_acoustics(
            source_path,
            file_id=file_id,
            hit_window=hit_window,
            criteria=criteria,
            excluded_ranges=excluded_ranges,
            max_analyze_sec=45.0,
        )
        if screened is None:
            raise ValueError(
                f"No valid sub-take in {source_path.name} matched criteria / survived exclusions"
            )
        take_metrics = screened["best_sub_take"]
        sub_take_index = int(take_metrics["index"])
        sub_take_count = int(screened["sub_take_count"])
        req_s0 = float(take_metrics["src_start_sec"])
        req_s1 = float(take_metrics["src_end_sec"])
    else:
        req_s0 = src_start_sec
        req_s1 = src_end_sec

    with open_audio_file(source_path) as handle:
        orig_sr = int(handle.samplerate)
        total_frames = int(len(handle))
        if orig_sr <= 0 or total_frames <= 0:
            raise ValueError(f"Invalid audio stream in {source_path}")
        total_dur = total_frames / float(orig_sr)

        s0, s1_raw = _validate_selection_bounds(req_s0, req_s1, total_dur)
        full_f0 = max(0, min(int(round(s0 * orig_sr)), total_frames - 1))
        full_f1 = max(full_f0 + 1, min(int(round(s1_raw * orig_sr)), total_frames))
        full_s0 = round(full_f0 / float(orig_sr), 4)
        full_s1 = round(full_f1 / float(orig_sr), 4)

        if take_metrics is None:
            # Explicit bounds passed: decode bounded window (up to 30s) to measure exact acoustics.
            ana_f1 = min(full_f1, full_f0 + int(round(30.0 * orig_sr)))
            ana_req = ana_f1 - full_f0
            handle.seek(full_f0)
            ana_raw = handle.read(ana_req, dtype="float32", always_2d=True)
            if ana_raw.size == 0:
                raise ValueError(
                    f"Decoded zero frames from {source_path} [{full_s0}, {full_s1})"
                )
            ana_raw = _sanitize_audio(ana_raw)
            ana_decoded = int(ana_raw.shape[0])
            ana_mono = (
                np.ascontiguousarray(ana_raw[:, 0], dtype=np.float32)
                if ana_raw.shape[1] == 1
                else np.ascontiguousarray(ana_raw.mean(axis=1), dtype=np.float32)
            )
            take_metrics = analyze_segment(
                ana_mono,
                orig_sr,
                index=1,
                slice_offset_sec=full_s0,
                src_start_sec=full_s0,
                src_end_sec=round((full_f0 + ana_decoded) / float(orig_sr), 4),
            ).to_dict()
            peak_src = float(take_metrics["peak_src_sec"])
            if full_f1 > ana_f1 and ana_decoded >= ana_req:
                new_onset, peak_src, new_rel, new_atk, new_env = _scan_tail_peak_and_recompute(
                    handle,
                    orig_sr=orig_sr,
                    full_f0=full_f0,
                    full_f1=full_f1,
                    scan_start_frame=full_f0 + ana_decoded,
                    head_mono=ana_mono,
                    head_result=(
                        float(take_metrics["onset_src_sec"]),
                        peak_src,
                        float(take_metrics["peak_rel_sec"]),
                        float(take_metrics["attack_ms"]),
                        str(take_metrics["envelope_type"]),
                    ),
                    stream_at_start=True,
                )
                take_metrics["onset_src_sec"] = new_onset
                take_metrics["peak_src_sec"] = peak_src
                take_metrics["peak_rel_sec"] = new_rel
                take_metrics["attack_ms"] = new_atk
                take_metrics["envelope_type"] = new_env
        else:
            peak_src = float(take_metrics["peak_src_sec"])

        peak_src = round(min(full_s1, max(full_s0, peak_src)), 4)

        # Choose audition window (<= clip_max_sec), centered to cover peak if peak occurs late.
        cap = max(0.35, float(clip_max_sec))
        full_span = full_s1 - full_s0
        truncated = full_span > cap
        if not truncated:
            prev_s0 = full_s0
            prev_s1 = full_s1
        elif (peak_src - full_s0) <= cap * 0.80:
            prev_s0 = full_s0
            prev_s1 = full_s0 + cap
        else:
            prev_s0 = max(full_s0, min(peak_src - cap * 0.55, full_s1 - cap))
            prev_s1 = min(full_s1, prev_s0 + cap)

        pf0 = max(full_f0, min(int(round(prev_s0 * orig_sr)), full_f1 - 1))
        pf1 = max(pf0 + 1, min(int(round(prev_s1 * orig_sr)), full_f1))
        actual_prev_s0 = round(pf0 / float(orig_sr), 4)

        handle.seek(pf0)
        p_raw = handle.read(pf1 - pf0, dtype="float32", always_2d=True)
        if p_raw.size == 0:
            req_prev_s1 = round(pf1 / float(orig_sr), 4)
            raise ValueError(
                f"Decoded zero frames from {source_path} [{actual_prev_s0}, {req_prev_s1})"
            )
        p_raw = _sanitize_audio(p_raw)
        actual_prev_s1 = round((pf0 + int(p_raw.shape[0])) / float(orig_sr), 4)
        mono_clip = (
            np.ascontiguousarray(p_raw[:, 0], dtype=np.float32)
            if p_raw.shape[1] == 1
            else np.ascontiguousarray(p_raw.mean(axis=1), dtype=np.float32)
        )

    resampled = _resample_fast(mono_clip, orig_sr, dst_sr)
    if resampled.shape[0] == 0:
        raise ValueError(f"Resampled zero frames from {source_path}")
    if match_loudness:
        gain_db, src_rms_db, src_peak_db = compute_gated_loudness_gain_db(
            resampled,
            dst_sr,
            target_rms_dbfs=target_rms_dbfs,
            max_boost_db=max_boost_db,
            peak_ceiling_dbfs=peak_ceiling_dbfs,
        )
        scale = float(10.0 ** (gain_db / 20.0))
        leveled = resampled * scale
    else:
        _, src_rms_db, src_peak_db = compute_gated_loudness_gain_db(resampled, dst_sr)
        gain_db = 0.0
        leveled = resampled

    faded = _apply_micro_fades(leveled, dst_sr, fade_start=True, fade_end=True)

    slot_info = {
        "file_id": file_id,
        "filename": filename or source_path.name,
        "package": package,
        "sub_take_index": sub_take_index,
        "sub_take_count": sub_take_count,
        "source_window": [full_s0, full_s1],
        "source_duration_sec": round(full_s1 - full_s0, 4),
        "preview_window": [actual_prev_s0, actual_prev_s1],
        "preview_duration_sec": round(faded.shape[0] / float(dst_sr), 4),
        "truncated_to_max_clip_sec": truncated,
        "audition_gain_db": gain_db,
        "loudness_weighting": "BS.1770-K_20ms_gated",
        "source_k_weighted_db": src_rms_db,
        "source_peak_dbfs": src_peak_db,
        "acoustic": {
            "onset_src_sec": take_metrics["onset_src_sec"],
            "peak_src_sec": peak_src,
            "attack_ms": take_metrics["attack_ms"],
            "envelope_type": take_metrics["envelope_type"],
            "decay_type": take_metrics["decay_type"],
            "is_tonal": take_metrics["is_tonal"],
            "tonality_score": take_metrics["tonality_score"],
            "has_tonal_tail": take_metrics["has_tonal_tail"],
            "pitch_note": take_metrics["pitch_note"],
            "midi_note": take_metrics["midi_note"],
            "pitch_source": take_metrics.get("pitch_source"),
            "centroid_hz": take_metrics["centroid_hz"],
            "band_energy_pct": take_metrics["band_energy_pct"],
        },
        "reaper_item": {
            "file_path": str(source_path),
            "src_start_sec": full_s0,
            "src_end_sec": full_s1,
            "peak_src_sec": peak_src,
        },
    }
    return faded, slot_info


def render_audition_strip(
    items: list[dict[str, Any]],
    *,
    store: Any,
    preview_dir: Path,
    layer_id: str = "candidates",
    cue_id: str | None = None,
    criteria: AcousticCriteria | None = None,
    excluded_slices_by_fid: dict[int, list[tuple[float, float]]] | None = None,
    sample_rate: int = DEFAULT_PREVIEW_SR,
    clip_max_sec: float = DEFAULT_AUDITION_CLIP_SEC,
    gap_sec: float = DEFAULT_AUDITION_GAP_SEC,
    match_loudness: bool = True,
    target_rms_dbfs: float = DEFAULT_TARGET_RMS_DBFS,
    max_boost_db: float = DEFAULT_MAX_BOOST_DB,
    peak_ceiling_dbfs: float = DEFAULT_PEAK_CEILING_DBFS,
) -> dict[str, Any]:
    """Concatenate candidate takes for one layer into a single loudness-matched audition WAV."""
    dst_sr = int(sample_rate)
    if dst_sr <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate!r}")
    eff_gap_sec = max(0.05, float(gap_sec))
    gap_samples = np.zeros(int(round(eff_gap_sec * dst_sr)), dtype=np.float32)

    file_ids: list[int] = []
    for it in items:
        if isinstance(it, dict) and it.get("file_id") is not None:
            try:
                file_ids.append(_parse_int_id(it["file_id"]))
            except (TypeError, ValueError):
                continue
    rec_map = store.get_files_by_ids(file_ids) if (store is not None and file_ids) else {}

    audio_parts: list[np.ndarray] = []
    slots: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    cursor_frames = 0
    hash_parts: list[str] = [
        f"sr={dst_sr}|gap={eff_gap_sec}|ml={int(match_loudness)}|trms={target_rms_dbfs}"
    ]

    for idx, spec in enumerate(items):
        orig_idx = idx
        if isinstance(spec, dict) and spec.get("input_index") is not None:
            try:
                orig_idx = _parse_int_id(spec["input_index"], "input_index")
            except (TypeError, ValueError):
                orig_idx = idx
        fid: int | None = None
        raw_path: Any = None
        meta: dict[str, Any] = {}
        try:
            if not isinstance(spec, dict):
                raise ValueError(
                    f"Audition item at index {idx} must be a dict, got {type(spec).__name__}"
                )
            meta = _copy_passthrough_meta(spec)
            raw_path = spec.get("path") or spec.get("file_path")
            if spec.get("file_id") is not None:
                fid = _parse_int_id(spec["file_id"])
            s0 = float(spec["src_start_sec"]) if spec.get("src_start_sec") is not None else None
            s1 = float(spec["src_end_sec"]) if spec.get("src_end_sec") is not None else None
            hw_raw = spec.get("hit_window")
            hit_win: tuple[float, float] | None = None
            if isinstance(hw_raw, list | tuple) and len(hw_raw) == 2 and hw_raw[0] is not None:
                if hw_raw[1] is None:
                    raise ValueError(f"hit_window end must not be None, got {hw_raw!r}")
                hit_win = (float(hw_raw[0]), float(hw_raw[1]))

            filename = str(spec.get("filename") or "")
            package = str(spec.get("package") or "")
            if fid is not None:
                rec = rec_map.get(fid)
                if rec is None:
                    raise KeyError(f"file_id {fid} not found in library")
                src_path = rec.full_path
                filename = filename or rec.filename
                package = package or rec.package
            elif raw_path:
                src_path = Path(str(raw_path))
                filename = filename or src_path.name
            else:
                raise ValueError("Each audition candidate requires 'file_id' or 'path'")

            ex_ranges = (excluded_slices_by_fid or {}).get(fid, []) if fid is not None else []
            pre_take = (
                spec["matched_sub_take"] if isinstance(spec.get("matched_sub_take"), dict) else None
            )
            pre_cnt = (
                _parse_int_id(spec["sub_take_count"], "sub_take_count")
                if spec.get("sub_take_count") is not None
                else None
            )
            clip_pcm, slot_info = _render_one_audition_slot(
                src_path,
                file_id=fid,
                filename=filename,
                package=package,
                src_start_sec=s0,
                src_end_sec=s1,
                hit_window=hit_win,
                criteria=criteria,
                excluded_ranges=ex_ranges,
                precomputed_take=pre_take,
                precomputed_sub_take_count=pre_cnt,
                dst_sr=dst_sr,
                clip_max_sec=clip_max_sec,
                match_loudness=match_loudness,
                target_rms_dbfs=target_rms_dbfs,
                max_boost_db=max_boost_db,
                peak_ceiling_dbfs=peak_ceiling_dbfs,
            )

            # Complete all filesystem stat/resolve calls BEFORE mutating strip audio/entries!
            st_mtime = safe_stat(src_path).st_mtime_ns
            resolved_src = src_path.resolve()

            if audio_parts:
                audio_parts.append(gap_samples)
                cursor_frames += int(gap_samples.shape[0])

            slot_num = len(slots) + 1
            strip_s0 = round(cursor_frames / float(dst_sr), 4)
            cursor_frames += int(clip_pcm.shape[0])
            strip_s1 = round(cursor_frames / float(dst_sr), 4)
            audio_parts.append(clip_pcm)

            cand_id = str(
                meta.get("candidate_id") or meta.get("item_id") or f"{layer_id}#{slot_num:02d}"
            )
            slot_entry = {
                "slot_number": slot_num,
                "candidate_id": cand_id,
                "input_index": orig_idx,
                "status": "ok",
                **meta,
                "strip_start_sec": strip_s0,
                "strip_end_sec": strip_s1,
                **slot_info,
            }
            slots.append(slot_entry)
            entries.append(slot_entry)
            pw = slot_info["preview_window"]
            hash_parts.append(
                f"{resolved_src}:{st_mtime}:{pw[0]}:{pw[1]}:{slot_info['audition_gain_db']}"
            )
        except Exception as exc:
            err_entry = {
                "index": orig_idx,
                "input_index": orig_idx,
                "status": "error",
                **meta,
                "file_id": fid,
                "path": str(raw_path or ""),
                "error": f"{type(exc).__name__}: {exc}",
            }
            errors.append(err_entry)
            entries.append(err_entry)

    audition_path_str: str | None = None
    cached = False
    total_dur_sec = round(cursor_frames / float(dst_sr), 4)

    if audio_parts:
        full_pcm = np.concatenate(audio_parts)
        short_hash = hashlib.sha1("|".join(hash_parts).encode("utf-8")).hexdigest()[:8]
        tag_base = f"{cue_id}_{layer_id}" if cue_id else layer_id
        safe_tag = _sanitize_tag(tag_base, fallback="candidates")
        sr_tag = f"{dst_sr // 1000}K" if dst_sr % 1000 == 0 else f"{dst_sr}HZ"
        out_name = (
            f"audition_{safe_tag}_{len(slots)}x_{short_hash}__PREVIEW_{sr_tag}_DO_NOT_INSERT.wav"
        )
        out_path = preview_dir / out_name
        cached = _safe_is_file(out_path)
        if cached:
            try:
                os.utime(out_path, None)
            except OSError:
                pass
        else:
            _write_pcm16_wav_atomic(out_path, full_pcm, dst_sr)
        audition_path_str = str(out_path)

    return {
        "cue_id": cue_id,
        "layer_id": layer_id,
        "audition_path": audition_path_str,
        "sample_rate": dst_sr,
        "channels": 1,
        "match_loudness": match_loudness,
        "target_rms_dbfs": target_rms_dbfs if match_loudness else None,
        "gap_sec": eff_gap_sec,
        "total_duration_sec": total_dur_sec,
        "cached": cached,
        "requested_count": len(items),
        "slot_count": len(slots),
        "error_count": len(errors),
        "warning": (
            "FOR AI/HUMAN AUDITION ONLY — loudness gain is applied to audition_path only; "
            "insert slots[].reaper_item into REAPER."
        ),
        "slots": slots,
        "entries": entries,
        "errors": errors,
    }
