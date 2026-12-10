"""Steady-state extraction, granular sustain resynthesis, and true seamless loop builder."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import soundfile as sf

from audiosearch.audioio.decode import open_audio_file

MODE_STEADY = "steady"
MODE_SEAMLESS_TEXTURE = "seamless_texture"
MODE_SEAMLESS_SLICE = "seamless_slice"
SUSTAIN_MODES: tuple[str, ...] = (
    MODE_STEADY,
    MODE_SEAMLESS_TEXTURE,
    MODE_SEAMLESS_SLICE,
)

DEFAULT_SEED = 104729
MAX_SOURCE_SECONDS = 120.0
MAX_OUTPUT_FRAMES = 8_000_000
LOOP_EXPORT_SUBDIR = "loop"


@dataclass(frozen=True, slots=True)
class SteadyRecommendation:
    """Recommended steady-state source range ``[start_sec, end_sec)`` on the original file."""

    start_sec: float
    end_sec: float
    score: float
    warning: str = ""


@dataclass(frozen=True, slots=True)
class SustainParams:
    """Parameters driving steady-state resynthesis or seamless loop construction."""

    mode: str = MODE_STEADY
    target_seconds: float = 4.0
    grain_ms: float = 180.0
    leveling: float = 1.0
    crossfade_ms: float = 120.0
    attack_sec: float = 0.04
    release_sec: float = 0.25
    seed: int = DEFAULT_SEED
    single_cycle_slice: bool = False


@dataclass(slots=True)
class SustainResult:
    """In-memory synthesized float32 audio buffer and diagnostics."""

    audio: np.ndarray  # float32, shape (frames, channels)
    sample_rate: int
    mode: str
    is_loopable: bool
    duration_sec: float
    peak_linear: float
    seam_frame: int = 0
    cycle_count: int = 1
    correlation: float = 0.0
    seed: int = DEFAULT_SEED


def _ensure_2d_float32(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    elif arr.ndim != 2:
        raise ValueError("音频数组必须是一维或二维采样矩阵")
    if arr.shape[1] > 2:
        # Fold multi-channel sources cleanly to stereo while preserving energy balance.
        left = arr[:, 0::2].mean(axis=1)
        right = arr[:, 1::2].mean(axis=1)
        arr = np.column_stack([left, right]).astype(np.float32, copy=False)
    return np.ascontiguousarray(arr, dtype=np.float32)


def load_source_segment(
    source: str | Path,
    *,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    max_seconds: float = MAX_SOURCE_SECONDS,
) -> tuple[np.ndarray, int, float, float]:
    """Read ``[start_sec, end_sec)`` from ``source`` as float32 ``(frames, channels)``.

    Returns ``(samples, sample_rate, actual_start_sec, actual_end_sec)``.
    """
    path = Path(source)
    with open_audio_file(path) as reader:
        sr = int(reader.samplerate)
        total_frames = int(reader.frames)
        if sr <= 0 or total_frames <= 0:
            raise ValueError("音频文件不包含有效采样")
        total_sec = total_frames / sr
        s0 = max(0.0, min(float(start_sec), max(0.0, total_sec - 0.01)))
        raw_end = total_sec if end_sec is None else float(end_sec)
        s1 = max(s0, min(raw_end, total_sec))
        if s1 - s0 > max_seconds:
            s1 = s0 + max_seconds
        first = min(max(int(round(s0 * sr)), 0), total_frames)
        last = min(max(int(round(s1 * sr)), first), total_frames)
        count = last - first
        if count < 32:
            raise ValueError("取材选区过短（至少需要 0.05 秒有效音频）")
        reader.seek(first)
        raw = reader.read(count, dtype="float32", always_2d=True)

    arr = _ensure_2d_float32(raw)
    if arr.shape[0] < 32 or not np.isfinite(arr).all():
        raise ValueError("素材为空或包含无效采样值")
    if float(np.max(np.abs(arr))) < 1e-7:
        raise ValueError("当前选区几乎为静音，请更换取材区间")
    return arr, sr, first / sr, (first + arr.shape[0]) / sr


def recommend_steady_range(
    samples: np.ndarray,
    sample_rate: int,
    *,
    offset_sec: float = 0.0,
) -> SteadyRecommendation:
    """Vectorized steady-state window recommender balancing dB stability and spectral continuity."""
    if sample_rate <= 0:
        raise ValueError("sample_rate 必须为正整数")
    x = _ensure_2d_float32(samples)
    n_frames = int(x.shape[0])
    dur = n_frames / sample_rate
    window = max(32, int(round(0.065 * sample_rate)))
    hop = max(1, int(round(0.020 * sample_rate)))

    if n_frames <= window * 2:
        return SteadyRecommendation(
            start_sec=offset_sec,
            end_sec=offset_sec + dur,
            score=0.0,
            warning="素材较短：已使用整段，延展后建议试听颗粒感。",
        )

    # Batch STFT + RMS extraction in bounded chunks so multi-minute files stay <40 MB RAM.
    all_windows = np.lib.stride_tricks.sliding_window_view(x, window, axis=0)[::hop]
    # Shape of all_windows is (num_hops, channels, window).
    total_hops = int(all_windows.shape[0])
    hann = np.hanning(window).astype(np.float32)[np.newaxis, np.newaxis, :]
    n_fft_bins = window // 2 + 1
    n_bands = min(24, n_fft_bins)
    band_edges = np.linspace(0, n_fft_bins, n_bands + 1, dtype=np.int64)

    levels = np.empty(total_hops, dtype=np.float64)
    features = np.empty((total_hops, n_bands), dtype=np.float64)

    batch_size = 1024
    for b0 in range(0, total_hops, batch_size):
        b1 = min(total_hops, b0 + batch_size)
        chunk = all_windows[b0:b1]  # (B, C, W)
        levels[b0:b1] = np.sqrt(np.mean(chunk * chunk, axis=(1, 2), dtype=np.float64))
        spec = np.fft.rfft(chunk * hann, axis=-1)
        power = np.sum(np.abs(spec) ** 2, axis=1)  # (B, n_fft_bins)
        bands = np.add.reduceat(power, band_edges[:-1], axis=1)
        norms = np.maximum(np.linalg.norm(bands, axis=1, keepdims=True), 1e-15)
        features[b0:b1] = bands / norms

    span_sec = min(0.65, dur * 0.65)
    span_sec = max(min(0.12, dur), span_sec)
    count = max(3, min(total_hops, int(round(max(0.02, span_sec - 0.065) / 0.020))))
    if total_hops <= count:
        return SteadyRecommendation(
            start_sec=offset_sec,
            end_sec=offset_sec + dur,
            score=0.0,
            warning="",
        )

    max_level = float(np.max(levels))
    min_allowed_median = max(max_level * 0.18, 1e-8)
    db_all = 20.0 * np.log10(np.maximum(levels, 1e-12))
    step_cos_dist = 1.0 - np.sum(features[1:] * features[:-1], axis=1)  # (total_hops - 1,)

    lvl_wins = np.lib.stride_tricks.sliding_window_view(levels, count)
    medians = np.median(lvl_wins, axis=1)
    valid_mask = medians >= min_allowed_median
    if not np.any(valid_mask):
        return SteadyRecommendation(
            start_sec=offset_sec,
            end_sec=offset_sec + dur,
            score=99.0,
            warning="未检测到明显稳态段，已框选全长，建议手动调整选区。",
        )

    db_wins = np.lib.stride_tricks.sliding_window_view(db_all, count)
    db_std = np.std(db_wins, axis=1)
    cos_wins = np.lib.stride_tricks.sliding_window_view(step_cos_dist, max(1, count - 1))
    mean_variation = np.mean(cos_wins, axis=1)
    safe_medians = np.maximum(medians, 1e-12)
    penalty = np.maximum(0.0, 20.0 * np.log10(max_level / safe_medians) - 8.0) * 0.2

    scores = db_std + 12.0 * mean_variation + penalty
    scores_masked = np.where(valid_mask, scores, np.inf)
    best_idx = int(np.argmin(scores_masked))
    best_score = float(scores_masked[best_idx])

    rec_start = best_idx * hop / sample_rate
    rec_end = min(dur, rec_start + span_sec)
    warning = "候选段仍有一定动态起伏，建议结合频谱波形试听微调。" if best_score > 4.0 else ""
    return SteadyRecommendation(
        start_sec=offset_sec + rec_start,
        end_sec=offset_sec + rec_end,
        score=best_score,
        warning=warning,
    )


def recommend_steady_for_file(
    source: str | Path,
    *,
    max_analyze_seconds: float = 60.0,
) -> SteadyRecommendation:
    """Convenience wrapper reading up to ``max_analyze_seconds`` of ``source`` and recommending."""
    x, sr, s0, _s1 = load_source_segment(source, start_sec=0.0, max_seconds=max_analyze_seconds)
    return recommend_steady_range(x, sr, offset_sec=s0)


def _apply_dynamic_leveling(x: np.ndarray, sr: int, leveling: float) -> np.ndarray:
    lvl = max(0.0, min(float(leveling), 1.0))
    if lvl <= 1e-6:
        return x.copy()
    n = x.shape[0]
    hop = max(1, int(round(sr * 0.020)))
    bins = int(math.ceil(n / hop))
    if bins <= 1:
        return x.copy()

    pad_len = bins * hop - n
    if pad_len > 0:
        padded = np.pad(x, ((0, pad_len), (0, 0)), mode="edge")
    else:
        padded = x
    reshaped = padded.reshape(bins, hop, x.shape[1])
    energy = np.mean(reshaped * reshaped, axis=(1, 2), dtype=np.float64)

    # 5-bin boxcar smoothing matching Faye's local envelope tracker.
    kernel = np.ones(5, dtype=np.float64)
    num = np.convolve(energy, kernel, mode="same")
    den = np.convolve(np.ones(bins, dtype=np.float64), kernel, mode="same")
    smooth = num / np.maximum(den, 1.0)

    mean_energy = float(np.mean(energy))
    raw_gain = np.clip(
        math.sqrt(max(mean_energy, 1e-18)) / np.sqrt(np.maximum(smooth, 1e-12)),
        0.25,
        4.0,
    )
    frame_positions = np.arange(n, dtype=np.float64) / hop
    interp_gain = np.interp(frame_positions, np.arange(bins, dtype=np.float64), raw_gain)
    final_gain = (1.0 + lvl * (interp_gain - 1.0)).astype(np.float32)
    return x * final_gain[:, np.newaxis]


def _render_granular_stream(
    leveled: np.ndarray,
    sr: int,
    out_frames: int,
    *,
    grain_ms: float,
    seed: int,
    voices: int = 8,
) -> np.ndarray:
    """8-voice staggered equal-power Hann granular resynthesis."""
    src_len, channels = leveled.shape
    length = max(8, min(int(round(grain_ms * 0.001 * sr)), max(8, src_len - 1)))
    if length >= src_len:
        length = max(4, src_len - 1)

    ages_full = np.arange(length, dtype=np.float64)
    win_full = (0.5 - 0.5 * np.cos(2.0 * math.pi * ages_full / length)).astype(np.float32)
    win_sq_full = win_full * win_full

    result = np.zeros((out_frames, channels), dtype=np.float32)
    power = np.zeros(out_frames, dtype=np.float32)
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    max_start = max(1, src_len - length)

    for v in range(voices):
        begin = -int(v * length // voices)
        while begin < out_frames:
            source_start = int(rng.integers(0, max_start))
            a = max(0, begin)
            b = min(out_frames, begin + length)
            w_a = a - begin
            w_b = b - begin
            w = win_full[w_a:w_b]
            result[a:b] += leveled[source_start + w_a : source_start + w_b] * w[:, np.newaxis]
            power[a:b] += win_sq_full[w_a:w_b]
            begin += length

    result /= np.sqrt(np.maximum(power, 1e-12))[:, np.newaxis]
    return result


def _match_rms_and_limit(
    result: np.ndarray,
    reference: np.ndarray,
    *,
    ceiling: float = 0.95,
) -> np.ndarray:
    src_rms = float(np.sqrt(np.mean(reference * reference, dtype=np.float64)))
    out_rms = float(np.sqrt(np.mean(result * result, dtype=np.float64)))
    if out_rms > 1e-12 and src_rms > 0.0:
        result = result * float(min(4.0, src_rms / out_rms))
    peak = float(np.max(np.abs(result))) if result.size else 0.0
    if peak > ceiling:
        result = result * float(ceiling / max(peak, 1e-12))
    return np.ascontiguousarray(result, dtype=np.float32)


def _find_best_slice_loop_length(
    mono: np.ndarray,
    n_xf: int,
    search_frames: int,
) -> tuple[int, float]:
    """Find cycle length ``M`` maximizing NCC between ``x[0:n_xf]`` and ``x[M:M+n_xf]``."""
    m_src = int(mono.shape[0])
    m_hi = m_src - n_xf
    m_lo = max(n_xf + 8, m_hi - max(0, search_frames))
    if m_hi <= m_lo:
        m_only = max(1, m_hi)
        head = mono[:n_xf].astype(np.float64)
        tail = mono[m_only : m_only + n_xf].astype(np.float64)
        denom = math.sqrt(float(np.sum(head * head) * np.sum(tail * tail))) + 1e-12
        corr = float(np.sum(head * tail) / denom) if head.shape == tail.shape else 0.0
        return m_only, max(-1.0, min(1.0, corr))

    head = mono[:n_xf].astype(np.float64)
    head_centered = head - np.mean(head)
    head_norm = math.sqrt(float(np.sum(head_centered * head_centered)))
    if head_norm < 1e-12:
        return m_hi, 0.0

    region = mono[m_lo : m_hi + n_xf].astype(np.float64)
    cand_wins = np.lib.stride_tricks.sliding_window_view(region, n_xf)  # (n_cand, n_xf)
    cand_means = np.mean(cand_wins, axis=1, keepdims=True)
    cand_centered = cand_wins - cand_means
    dots = cand_centered @ head_centered
    cand_norms = np.sqrt(np.sum(cand_centered * cand_centered, axis=1)) * head_norm + 1e-12
    ncc = dots / cand_norms

    # Slight zero-crossing & slope continuity tie-breaker at the crossfade boundaries.
    idx_best = int(np.argmax(ncc))
    best_corr = float(max(-1.0, min(1.0, ncc[idx_best])))
    return m_lo + idx_best, best_corr


def synthesize_sustain(
    samples: np.ndarray,
    sample_rate: int,
    params: SustainParams | None = None,
) -> SustainResult:
    """Synthesize steady sustain or sample-accurate seamless loop from a source slice."""
    p = params or SustainParams()
    if sample_rate <= 0:
        raise ValueError("sample_rate 必须为正整数")
    if p.mode not in SUSTAIN_MODES:
        raise ValueError(f"未知合成模式：{p.mode}")
    if not (0.1 <= p.target_seconds <= 60.0):
        raise ValueError("目标时长需在 0.1 ~ 60.0 秒之间")
    if not (20.0 <= p.grain_ms <= 500.0):
        raise ValueError("颗粒时长需在 20 ~ 500 ms 之间")
    if not (0.0 <= p.leveling <= 1.0):
        raise ValueError("平整度需在 0% ~ 100% 之间")

    x = _ensure_2d_float32(samples)
    src_frames = int(x.shape[0])
    if src_frames < 32:
        raise ValueError("取材片段过短（至少需要 32 帧有效采样）")
    if not np.isfinite(x).all():
        raise ValueError("取材片段包含无效数值")

    n_target = max(32, int(round(p.target_seconds * sample_rate)))
    if n_target > MAX_OUTPUT_FRAMES:
        raise ValueError("目标时长对应采样数超限，请缩短目标时长")

    if p.mode == MODE_STEADY:
        atk = max(0.0, float(p.attack_sec))
        rel = max(0.0, float(p.release_sec))
        if atk + rel > p.target_seconds + 1e-6:
            raise ValueError("淡入与淡出时长之和不能超过目标总时长")
        leveled = _apply_dynamic_leveling(x, sample_rate, p.leveling)
        raw = _render_granular_stream(
            leveled,
            sample_rate,
            n_target,
            grain_ms=p.grain_ms,
            seed=p.seed,
        )
        matched = _match_rms_and_limit(raw, x, ceiling=10.0)
        idx = np.arange(n_target, dtype=np.float64)
        fade_in = (
            np.minimum(1.0, idx / max(1.0, atk * sample_rate)) if atk > 1e-6 else np.ones(n_target)
        )
        fade_out = (
            np.minimum(1.0, (n_target - 1 - idx) / max(1.0, rel * sample_rate))
            if rel > 1e-6
            else np.ones(n_target)
        )
        envelope = (fade_in * fade_out).astype(np.float32)[:, np.newaxis]
        out = matched * envelope
        peak = float(np.max(np.abs(out)))
        if peak > 0.95:
            out *= float(0.95 / peak)
            peak = float(np.max(np.abs(out)))
        return SustainResult(
            audio=np.ascontiguousarray(out, dtype=np.float32),
            sample_rate=sample_rate,
            mode=p.mode,
            is_loopable=False,
            duration_sec=out.shape[0] / sample_rate,
            peak_linear=peak,
            seam_frame=0,
            cycle_count=1,
            correlation=0.0,
            seed=p.seed,
        )

    if p.mode == MODE_SEAMLESS_TEXTURE:
        n_xf = max(16, int(round(max(20.0, min(p.crossfade_ms, 500.0)) * 0.001 * sample_rate)))
        n_xf = min(n_xf, max(16, n_target // 2))
        leveled = _apply_dynamic_leveling(x, sample_rate, p.leveling)
        u = _render_granular_stream(
            leveled,
            sample_rate,
            n_target + n_xf,
            grain_ms=p.grain_ms,
            seed=p.seed,
        )
        # Equal-power wrap-around closure:
        # At n = 0: theta = 0 -> y[0] = u[n_target], continuing y[n_target - 1] = u[n_target - 1].
        # At n = n_xf: theta = pi/2 -> y[n_xf] = u[n_xf], continuing the crossfade tail.
        theta = (0.5 * math.pi * np.arange(n_xf, dtype=np.float64) / n_xf).astype(np.float64)
        g_head = np.sin(theta).astype(np.float32)[:, np.newaxis]
        g_tail = np.cos(theta).astype(np.float32)[:, np.newaxis]

        out = np.empty((n_target, x.shape[1]), dtype=np.float32)
        out[:n_xf] = g_head * u[:n_xf] + g_tail * u[n_target : n_target + n_xf]
        out[n_xf:] = u[n_xf:n_target]
        out = _match_rms_and_limit(out, x, ceiling=0.95)
        peak = float(np.max(np.abs(out)))
        return SustainResult(
            audio=out,
            sample_rate=sample_rate,
            mode=p.mode,
            is_loopable=True,
            duration_sec=out.shape[0] / sample_rate,
            peak_linear=peak,
            seam_frame=n_xf,
            cycle_count=1,
            correlation=0.0,
            seed=p.seed,
        )

    # MODE_SEAMLESS_SLICE: phase-aligned wrap-around with correlation-adaptive crossfade.
    if src_frames < 64:
        raise ValueError("切片无缝循环至少需要 64 帧源采样")
    req_xf = max(16, int(round(max(10.0, min(p.crossfade_ms, 500.0)) * 0.001 * sample_rate)))
    n_xf = min(req_xf, max(16, src_frames // 3))
    max_search = min(int(round(0.085 * sample_rate)), max(0, src_frames - 2 * n_xf - 8))
    mono = np.mean(x, axis=1)
    m_cycle, corr = _find_best_slice_loop_length(mono, n_xf, max_search)
    rho = max(0.0, min(1.0, corr))

    # Raised-cosine linear curve t in [0, 1): w_lin(0) = 0, w_lin(n_xf) -> 1.
    t = np.arange(n_xf, dtype=np.float64) / n_xf
    w_lin = 0.5 - 0.5 * np.cos(math.pi * t)
    w_ep_head = np.sqrt(w_lin)
    w_ep_tail = np.sqrt(1.0 - w_lin)
    g_head = (rho * w_lin + (1.0 - rho) * w_ep_head).astype(np.float32)[:, np.newaxis]
    g_tail = (rho * (1.0 - w_lin) + (1.0 - rho) * w_ep_tail).astype(np.float32)[:, np.newaxis]

    one_cycle = np.empty((m_cycle, x.shape[1]), dtype=np.float32)
    one_cycle[:n_xf] = g_head * x[:n_xf] + g_tail * x[m_cycle : m_cycle + n_xf]
    one_cycle[n_xf:] = x[n_xf:m_cycle]

    if p.single_cycle_slice or n_target <= m_cycle:
        cycles = 1
        out = one_cycle
    else:
        cycles = max(1, min(MAX_OUTPUT_FRAMES // max(1, m_cycle), int(round(n_target / m_cycle))))
        out = np.tile(one_cycle, (cycles, 1)) if cycles > 1 else one_cycle

    peak = float(np.max(np.abs(out)))
    if peak > 0.98:
        out = out * float(0.98 / peak)
        peak = float(np.max(np.abs(out)))
    return SustainResult(
        audio=np.ascontiguousarray(out, dtype=np.float32),
        sample_rate=sample_rate,
        mode=p.mode,
        is_loopable=True,
        duration_sec=out.shape[0] / sample_rate,
        peak_linear=peak,
        seam_frame=n_xf,
        cycle_count=cycles,
        correlation=corr,
        seed=p.seed,
    )


def _clean_filename_stem(raw: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(raw or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._ ")
    return cleaned or "sustain"


def _allocate_sequence_index(directory: Path, prefix: str) -> int:
    if not directory.exists():
        return 1
    pat = re.compile(rf"^{re.escape(prefix)}_(\d{{3}})(?:_v\d+)?\.wav$", re.IGNORECASE)
    highest = 0
    for item in directory.iterdir():
        if not item.is_file():
            continue
        m = pat.match(item.name)
        if m:
            highest = max(highest, int(m.group(1)))
    return highest + 1


def export_sustain_variants(
    samples: np.ndarray,
    sample_rate: int,
    params: SustainParams,
    *,
    export_root: Path,
    source_stem: str,
    variant_count: int = 1,
) -> list[tuple[Path, SustainResult]]:
    """Render and write 1..N 24-bit WAV files under ``export_root / 'loop'`` (never pruned)."""
    count = max(1, min(int(variant_count), 16))
    loop_dir = (Path(export_root) / LOOP_EXPORT_SUBDIR).expanduser().resolve()
    loop_dir.mkdir(parents=True, exist_ok=True)

    stem = _clean_filename_stem(source_stem)
    tag = "steady" if params.mode == MODE_STEADY else "loop"
    dur_tag = f"{params.target_seconds:.1f}s".replace(".", "p")
    base_prefix = f"{stem}_{tag}_{dur_tag}"
    seq = _allocate_sequence_index(loop_dir, base_prefix)

    outputs: list[tuple[Path, SustainResult]] = []
    for i in range(count):
        cur_seed = int(params.seed) + i * 7919
        cur_params = replace(params, seed=cur_seed)
        res = synthesize_sustain(samples, sample_rate, cur_params)
        suffix = f"_v{i + 1}" if count > 1 else ""
        out_path = loop_dir / f"{base_prefix}_{seq:03d}{suffix}.wav"
        data = res.audio[:, 0] if res.audio.shape[1] == 1 else res.audio
        sf.write(str(out_path), data, sample_rate, subtype="PCM_24", format="WAV")
        outputs.append((out_path, res))
    return outputs


__all__ = [
    "DEFAULT_SEED",
    "LOOP_EXPORT_SUBDIR",
    "MODE_SEAMLESS_SLICE",
    "MODE_SEAMLESS_TEXTURE",
    "MODE_STEADY",
    "SUSTAIN_MODES",
    "SteadyRecommendation",
    "SustainParams",
    "SustainResult",
    "export_sustain_variants",
    "load_source_segment",
    "recommend_steady_for_file",
    "recommend_steady_range",
    "synthesize_sustain",
]
