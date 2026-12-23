"""Render a source range to a real WAV file on disk across all soundfile formats."""

from __future__ import annotations

import hashlib
import math
import os
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from audiosearch.audioio.decode import open_audio_file
from audiosearch.audition.stream import FractionalResampler

RENDER_DIR_NAME = "renders"
_MAX_TARGET_NAME_CHARS = 240
_HIGH_BIT_SUBTYPES = frozenset(
    {"PCM_24", "PCM_32", "FLOAT", "DOUBLE", "INT24", "INT32", "FLOAT32", "FLOAT64"}
)


def _utf16_code_units(text: str) -> int:
    """Return UTF-16 code-unit length (NTFS filename component length metric)."""
    return sum(2 if ord(ch) > 0xFFFF else 1 for ch in text)


def _truncate_utf16(text: str, max_units: int) -> str:
    """Truncate ``text`` at whole code-point boundaries within ``max_units`` UTF-16 units."""
    if max_units <= 0 or not text:
        return ""
    used = 0
    chars: list[str] = []
    for ch in text:
        cost = 2 if ord(ch) > 0xFFFF else 1
        if used + cost > max_units:
            break
        chars.append(ch)
        used += cost
    return "".join(chars)


def _fit_target_filename(stem: str, suffix_tail: str) -> str:
    """Trim ``stem`` so ``stem + suffix_tail`` stays safely under filesystem limits."""
    suffix_units = _utf16_code_units(suffix_tail)
    max_stem_units = max(1, _MAX_TARGET_NAME_CHARS - suffix_units)
    if _utf16_code_units(stem) > max_stem_units:
        fitted = _truncate_utf16(stem, max_stem_units).rstrip(" .")
    else:
        fitted = stem
    if not fitted:
        fitted = _truncate_utf16("clip", max_stem_units) or "c"
    if os.name != "nt":
        suffix_bytes = len(suffix_tail.encode("utf-8", errors="surrogateescape"))
        budget = max(1, _MAX_TARGET_NAME_CHARS - suffix_bytes)
        while fitted and len(fitted.encode("utf-8", errors="surrogateescape")) > budget:
            fitted = fitted[:-1]
        fitted = fitted.rstrip(" .") or (_truncate_utf16("clip", budget) or "c")
    return f"{fitted}{suffix_tail}"


def render_range(
    source: Path,
    *,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    out_dir: Path,
    fade_ms: float = 0.0,
    pitch_semitones: float = 0.0,
    rate: float = 1.0,
    preserve_pitch: bool = False,
) -> Path:
    """Write ``[start_seconds, end_seconds)`` (or full file) of ``source`` as WAV under ``out_dir``.

    Supports WAV, AIF/AIFF, FLAC, OGG, MP3, and OPUS via libsndfile. Optionally bakes
    varispeed or Rubber Band pitch/rate changes and linear boundary fades.
    """
    if not (
        math.isfinite(start_seconds)
        and (end_seconds is None or math.isfinite(end_seconds))
        and math.isfinite(fade_ms)
        and math.isfinite(pitch_semitones)
        and math.isfinite(rate)
    ):
        raise ValueError("渲染参数包含非有限数值")
    if fade_ms < 0:
        raise ValueError(f"无效淡入淡出时长：{fade_ms}")
    if start_seconds < 0 or (end_seconds is not None and end_seconds <= start_seconds):
        raise ValueError(f"无效选区：[{start_seconds}, {end_seconds})")

    pitch_clamped = max(-24.0, min(float(pitch_semitones), 24.0))
    rate_clamped = max(0.25, min(float(rate), 4.0))

    out_dir.mkdir(parents=True, exist_ok=True)
    with open_audio_file(source) as reader:
        sr = int(reader.samplerate)
        total_frames = int(reader.frames)
        if sr <= 0 or total_frames <= 0:
            raise ValueError("音频没有可播放的采样")
        duration = total_frames / sr
        eff_end_seconds = duration if end_seconds is None else min(float(end_seconds), duration)
        first = min(max(int(round(start_seconds * sr)), 0), total_frames)
        last = min(max(int(round(eff_end_seconds * sr)), first), total_frames)
        count = last - first
        if count <= 0:
            raise ValueError("选区不包含任何有效采样帧")
        reader.seek(first)
        block = reader.read(frames=count, dtype="float32", always_2d=True)
        if block.shape[0] <= 0:
            raise ValueError("选区不包含任何有效采样帧")
        raw_subtype = str(getattr(reader, "subtype", "") or "").strip().upper()
        subtype = "PCM_24" if raw_subtype in _HIGH_BIT_SUBTYPES else "PCM_16"

    if not np.all(np.isfinite(block)):
        block = np.nan_to_num(block, nan=0.0, posinf=1.0, neginf=-1.0)

    actual_start_sec = first / sr
    actual_end_sec = min(last, first + int(block.shape[0])) / sr

    has_tone_change = abs(pitch_clamped) > 1e-4 or abs(rate_clamped - 1.0) > 1e-4
    if has_tone_change:
        if preserve_pitch:
            import pedalboard

            hq = block.shape[0] <= 48000 * 10
            stretched = pedalboard.time_stretch(
                np.ascontiguousarray(block.T, dtype=np.float32),
                float(sr),
                stretch_factor=rate_clamped,
                pitch_shift_in_semitones=pitch_clamped,
                high_quality=hq,
                preserve_formants=False,
            )
            block = np.ascontiguousarray(stretched.T, dtype=np.float32)
        else:
            speed = rate_clamped * (2.0 ** (pitch_clamped / 12.0))
            block = FractionalResampler(sr, sr, block.shape[1], speed=speed).process(
                block, eof=True
            )

    if block.shape[0] <= 0:
        raise ValueError("渲染后的音频不包含任何有效采样帧")

    if not np.all(np.isfinite(block)):
        block = np.nan_to_num(block, nan=0.0, posinf=1.0, neginf=-1.0)

    if fade_ms > 0 and block.shape[0] > 1:
        fade_frames = min(int(round((fade_ms / 1000.0) * sr)), block.shape[0] // 2)
        if fade_frames > 0:
            ramp_in = np.linspace(0.0, 1.0, fade_frames, dtype=np.float32)[:, np.newaxis]
            ramp_out = np.linspace(1.0, 0.0, fade_frames, dtype=np.float32)[:, np.newaxis]
            block[:fade_frames] *= ramp_in
            block[-fade_frames:] *= ramp_out

    block = np.clip(block, -1.0, 1.0)
    start_ms = int(round(actual_start_sec * 1000))
    end_ms = int(round(actual_end_sec * 1000))
    tone_suffix = ""
    if has_tone_change:
        pp = "_pp" if preserve_pitch else ""
        tone_suffix = f"_p{pitch_clamped:+.1f}_r{rate_clamped:.2f}{pp}"
    fade_suffix = f"_{fade_ms:g}ms_fade" if fade_ms > 0 else ""

    from audiosearch.fs_paths import safe_stat

    resolved_src = source.resolve()
    try:
        mtime_ns = safe_stat(resolved_src).st_mtime_ns
    except OSError:
        mtime_ns = 0
    src_hash = hashlib.blake2b(
        f"{resolved_src}|{mtime_ns}".encode("utf-8", errors="surrogateescape"),
        digest_size=4,
    ).hexdigest()
    suffix_tail = f"_{src_hash}_{start_ms}-{end_ms}{tone_suffix}{fade_suffix}.wav"
    target = out_dir / _fit_target_filename(source.stem, suffix_tail)
    tmp_path = out_dir / f".w_{os.getpid()}_{uuid.uuid4().hex[:8]}.tmp.wav"
    try:
        sf.write(str(tmp_path), block, sr, subtype=subtype, format="WAV")
        for attempt in range(5):
            try:
                os.replace(tmp_path, target)
                break
            except PermissionError:
                if attempt >= 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def prune_render_dir(out_dir: Path, *, max_files: int = 50) -> int:
    """Remove oldest rendered WAV files beyond ``max_files``."""
    if not out_dir.exists() or max_files < 0:
        return 0
    stamped: list[tuple[int, Path]] = []
    for p in out_dir.iterdir():
        try:
            if p.is_file() and p.suffix.lower() == ".wav":
                stamped.append((p.stat().st_mtime_ns, p))
        except OSError:
            continue
    if len(stamped) <= max_files:
        return 0
    stamped.sort(key=lambda item: item[0])
    removed = 0
    for _mtime, old in stamped[: len(stamped) - max_files]:
        try:
            old.unlink()
            removed += 1
        except OSError:
            pass
    return removed


__all__ = ["RENDER_DIR_NAME", "prune_render_dir", "render_range"]
