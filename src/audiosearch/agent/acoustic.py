"""Fast, deterministic acoustic micro-feature inspector for REAPER item alignment & pitch tuning.

All timestamps follow Whistle's original-file seconds ``[src_start_sec, src_end_sec)`` convention
so ``reaper-cli call insert_audio_items`` aligns transients via ``peak_src_sec`` without drift.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from audiosearch.audioio.decode import open_audio_file

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_EPS = 1e-9


@dataclass(frozen=True, slots=True)
class SubTakeMetrics:
    index: int
    src_start_sec: float
    src_end_sec: float
    span_src_sec: float
    onset_src_sec: float
    peak_src_sec: float
    peak_rel_sec: float
    attack_ms: float
    envelope_type: str
    peak_dbfs: float
    rms_dbfs: float
    is_tonal: bool
    tonality_conf: float
    pitch_hz: float | None
    midi_note: float | None
    pitch_note: str | None
    pitch_cents: int | None
    centroid_hz: float
    band_energy_pct: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "src_start_sec": self.src_start_sec,
            "src_end_sec": self.src_end_sec,
            "span_src_sec": self.span_src_sec,
            "onset_src_sec": self.onset_src_sec,
            "peak_src_sec": self.peak_src_sec,
            "peak_rel_sec": self.peak_rel_sec,
            "attack_ms": self.attack_ms,
            "envelope_type": self.envelope_type,
            "peak_dbfs": self.peak_dbfs,
            "rms_dbfs": self.rms_dbfs,
            "is_tonal": self.is_tonal,
            "tonality_conf": self.tonality_conf,
            "pitch_hz": self.pitch_hz,
            "midi_note": self.midi_note,
            "pitch_note": self.pitch_note,
            "pitch_cents": self.pitch_cents,
            "centroid_hz": self.centroid_hz,
            "band_energy_pct": self.band_energy_pct,
        }


def _lin_to_db(val: float) -> float:
    return round(20.0 * math.log10(max(float(val), 1e-7)), 2)


def _hz_to_note_info(freq_hz: float) -> tuple[float, str, int]:
    midi = 69.0 + 12.0 * math.log2(max(freq_hz, 1.0) / 440.0)
    nearest = int(round(midi))
    cents = int(round((midi - nearest) * 100.0))
    octave = (nearest // 12) - 1
    note_name = f"{_NOTE_NAMES[nearest % 12]}{octave}"
    return round(midi, 2), note_name, cents


def decode_mono_slice(
    path: Path,
    *,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    max_analyze_sec: float = 120.0,
) -> tuple[np.ndarray, int, int, float, str, float, float, bool]:
    """Decode ``[eff_start, eff_end)`` into mono float32 along with stream metadata."""
    with open_audio_file(path) as handle:
        sr = int(handle.samplerate)
        total_frames = int(len(handle))
        channels = int(getattr(handle, "channels", 1) or 1)
        subtype = str(getattr(handle, "subtype", "PCM") or "PCM")
        if sr <= 0 or total_frames <= 0:
            return np.zeros(0, dtype=np.float32), sr, channels, 0.0, subtype, 0.0, 0.0, False

        total_dur = total_frames / float(sr)
        s0 = max(0.0, min(float(start_sec), total_dur))
        req_end = total_dur if end_sec is None else max(s0, min(float(end_sec), total_dur))
        truncated = False
        if (req_end - s0) > max_analyze_sec:
            req_end = s0 + max_analyze_sec
            truncated = True

        f0 = max(0, min(int(round(s0 * sr)), total_frames))
        f1 = max(f0, min(int(round(req_end * sr)), total_frames))
        if f1 <= f0:
            return (
                np.zeros(0, dtype=np.float32),
                sr,
                channels,
                round(total_dur, 4),
                subtype,
                round(s0, 4),
                round(req_end, 4),
                truncated,
            )

        handle.seek(f0)
        raw = handle.read(f1 - f0, dtype="float32", always_2d=True)
        if raw.size == 0:
            mono = np.zeros(0, dtype=np.float32)
        elif raw.shape[1] == 1:
            mono = np.ascontiguousarray(raw[:, 0], dtype=np.float32)
        else:
            mono = np.ascontiguousarray(raw.mean(axis=1), dtype=np.float32)

        actual_s0 = f0 / float(sr)
        actual_s1 = (f0 + mono.shape[0]) / float(sr)
        return (
            mono,
            sr,
            channels,
            round(total_dur, 4),
            subtype,
            round(actual_s0, 4),
            round(actual_s1, 4),
            truncated,
        )


def detect_sub_take_bounds(
    mono: np.ndarray,
    sr: int,
    *,
    offset_sec: float = 0.0,
    min_silence_sec: float = 0.12,
    min_take_sec: float = 0.035,
) -> list[tuple[float, float]]:
    """Split a mono waveform into ``(src_start_sec, src_end_sec)`` active takes by silence."""
    n = int(mono.shape[0])
    if n == 0 or sr <= 0:
        return []
    total_slice_sec = n / float(sr)

    hop = max(1, int(round(sr * 0.005)))  # 5 ms envelope frames
    n_frames = (n + hop - 1) // hop
    padded_len = n_frames * hop
    if padded_len > n:
        buf = np.zeros(padded_len, dtype=np.float32)
        buf[:n] = mono
    else:
        buf = mono
    frames = buf.reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-14)
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-7))

    peak_db = float(np.max(rms_db))
    if peak_db <= -65.0:
        return [(round(offset_sec, 4), round(offset_sec + total_slice_sec, 4))]

    noise_floor_db = float(np.percentile(rms_db, 15))
    gate_db = max(
        -56.0,
        min(peak_db - 26.0, max(noise_floor_db + 12.0, peak_db - 40.0)),
    )

    active = rms_db >= gate_db
    if not np.any(active):
        return [(round(offset_sec, 4), round(offset_sec + total_slice_sec, 4))]

    # Bridge gaps shorter than min_silence_sec.
    min_gap_frames = max(1, int(round(min_silence_sec / 0.005)))
    min_take_frames = max(1, int(round(min_take_sec / 0.005)))

    idx = np.flatnonzero(active)
    runs: list[list[int]] = [[int(idx[0]), int(idx[0]) + 1]]
    for k in idx[1:]:
        ki = int(k)
        if ki - runs[-1][1] < min_gap_frames:
            runs[-1][1] = ki + 1
        else:
            runs.append([ki, ki + 1])

    valid_runs = [r for r in runs if (r[1] - r[0]) >= min_take_frames]
    if not valid_runs:
        valid_runs = [max(runs, key=lambda r: r[1] - r[0])]

    if len(valid_runs) == 1:
        # Single take: trim leading/trailing dead digital silence while leaving natural air/tail.
        r0, r1 = valid_runs[0]
        pre_frames = 2  # 10 ms pre-roll
        post_frames = 6  # 30 ms release margin
        s_frame = max(0, r0 - pre_frames)
        e_frame = min(n_frames, r1 + post_frames)
        # If trim removes very little (<80 ms total), keep original slice bounds untouched.
        s_sec = (s_frame * hop) / float(sr)
        e_sec = min(total_slice_sec, (e_frame * hop) / float(sr))
        if s_sec < 0.04 and (total_slice_sec - e_sec) < 0.06:
            return [(round(offset_sec, 4), round(offset_sec + total_slice_sec, 4))]
        return [(round(offset_sec + s_sec, 4), round(offset_sec + max(s_sec + 0.005, e_sec), 4))]

    # Multi-take sausage file: add pre-roll & tail margin without overlapping adjacent takes.
    pre_frames = 2  # 10 ms
    post_frames = 5  # 25 ms
    bounds: list[tuple[float, float]] = []
    for i, (r0, r1) in enumerate(valid_runs):
        prev_end = valid_runs[i - 1][1] if i > 0 else 0
        next_start = valid_runs[i + 1][0] if (i + 1) < len(valid_runs) else n_frames
        s_frame = max(prev_end, r0 - pre_frames)
        e_frame = min(next_start, r1 + post_frames)
        s_sec = offset_sec + (s_frame * hop) / float(sr)
        e_sec = offset_sec + min(total_slice_sec, (e_frame * hop) / float(sr))
        if e_sec > s_sec + 0.002:
            bounds.append((round(s_sec, 4), round(e_sec, 4)))
    return bounds or [(round(offset_sec, 4), round(offset_sec + total_slice_sec, 4))]


def find_transient_peak_and_onset(
    seg: np.ndarray,
    sr: int,
    *,
    src_start_sec: float,
) -> tuple[float, float, float, float, str]:
    """Return ``(onset_src_sec, peak_src_sec, peak_rel_sec, attack_ms, envelope_type)``."""
    n = int(seg.shape[0])
    if n == 0 or sr <= 0:
        return round(src_start_sec, 4), round(src_start_sec, 4), 0.0, 0.0, "one_shot"

    win = max(
        1, int(round(sr * 0.002))
    )  # 2 ms smoothing prevents 1-sample phase spikes from dominating
    abs_x = np.abs(seg)
    if n >= win and win > 1:
        kernel = np.ones(win, dtype=np.float32) / float(win)
        env = np.convolve(abs_x, kernel, mode="same")
    else:
        env = abs_x

    coarse_idx = int(np.argmax(env))
    # Refine to exact sample peak inside the +-2ms neighborhood around the smoothed energy peak.
    lo = max(0, coarse_idx - win)
    hi = min(n, coarse_idx + win + 1)
    peak_idx = lo + int(np.argmax(abs_x[lo:hi]))

    peak_env = float(env[coarse_idx])
    if peak_env <= 1e-7:
        return round(src_start_sec, 4), round(src_start_sec, 4), 0.0, 0.0, "one_shot"

    # Onset: earliest sample reaching -24 dB relative to peak envelope (above floor).
    onset_thresh = max(peak_env * 0.063, 1e-4)  # -24 dB ~= 0.063
    above = np.flatnonzero(env[: coarse_idx + 1] >= onset_thresh)
    onset_idx = int(above[0]) if above.size > 0 else 0

    peak_rel = peak_idx / float(sr)
    onset_rel = onset_idx / float(sr)
    peak_src = src_start_sec + peak_rel
    onset_src = src_start_sec + onset_rel
    attack_ms = max(0.0, (peak_rel - onset_rel) * 1000.0)
    span_sec = n / float(sr)

    rms_val = float(np.sqrt(np.mean(seg * seg) + 1e-14))
    crest_db = 20.0 * math.log10(max(float(np.max(abs_x)), 1e-7) / max(rms_val, 1e-7))

    if attack_ms >= 75.0 and peak_rel >= 0.10:
        env_type = "whoosh_swell"
    elif attack_ms <= 22.0 and (crest_db >= 11.0 or span_sec <= 0.6):
        env_type = "transient"
    elif span_sec >= 1.2 and crest_db < 10.5:
        env_type = "sustained"
    else:
        env_type = "one_shot"

    return (
        round(onset_src, 4),
        round(peak_src, 4),
        round(peak_rel, 4),
        round(attack_ms, 1),
        env_type,
    )


def estimate_pitch_yin(
    seg: np.ndarray,
    sr: int,
    *,
    peak_rel_sec: float = 0.0,
    fmin_hz: float = 55.0,
    fmax_hz: float = 3500.0,
) -> tuple[bool, float, float | None, float | None, str | None, int | None]:
    """FFT-accelerated YIN fundamental pitch estimator."""
    n = int(seg.shape[0])
    if n < int(sr * 0.025) or sr <= 0:
        return False, 0.0, None, None, None, None

    # Decimate high sample rates (e.g. 96k/192k -> <=48k) for fast, clean YIN analysis.
    work = seg
    work_sr = sr
    while work_sr > 48000 and work.shape[0] >= 64:
        # Simple 2-tap anti-alias average before 2x decimation (fmax 3.5 kHz << 24 kHz Nyquist).
        even_n = (work.shape[0] // 2) * 2
        work = 0.5 * (work[:even_n:2] + work[1:even_n:2])
        work_sr //= 2

    # Select up to ~100 ms tonal core just after initial broadband mallet/click transient.
    peak_sample = int(round(peak_rel_sec * work_sr))
    skip = int(round(0.006 * work_sr)) if work.shape[0] > int(0.08 * work_sr) else 0
    win_len = min(work.shape[0], int(round(0.11 * work_sr)))
    start = min(max(0, peak_sample + skip), max(0, work.shape[0] - win_len))
    frame = np.asarray(work[start : start + win_len], dtype=np.float64)
    frame = frame - float(np.mean(frame))
    energy = float(np.dot(frame, frame))
    if energy <= 1e-9:
        return False, 0.0, None, None, None, None

    m = frame.shape[0]
    tau_min = max(2, int(math.floor(work_sr / fmax_hz)))
    tau_max = min(m // 2, int(math.ceil(work_sr / fmin_hz)))
    if tau_max <= tau_min + 2:
        return False, 0.0, None, None, None, None

    # Difference function d(tau) = sum_{j=0}^{W-1} (x_j - x_{j+tau})^2 via FFT cross-correlation.
    w = m - tau_max
    if w < tau_max:
        w = m // 2
        tau_max = min(tau_max, m - w)
    if tau_max <= tau_min + 2 or w <= 8:
        return False, 0.0, None, None, None, None

    fft_size = 1 << int(math.ceil(math.log2(m + w)))
    x_head = frame[:w]
    f_full = np.fft.rfft(frame, n=fft_size)
    f_head = np.fft.rfft(x_head, n=fft_size)
    corr = np.fft.irfft(f_full * np.conj(f_head), n=fft_size)[: tau_max + 1]

    sq = frame * frame
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    term1 = csum[w]
    taus = np.arange(tau_max + 1, dtype=np.int64)
    term2 = csum[taus + w] - csum[taus]
    diff = np.maximum(0.0, term1 + term2 - 2.0 * corr)

    # Cumulative mean normalized difference function d'(tau).
    cmnd = np.ones(tau_max + 1, dtype=np.float64)
    running = np.cumsum(diff[1:])
    idx = np.arange(1, tau_max + 1, dtype=np.float64)
    valid = running > 1e-15
    cmnd[1:][valid] = diff[1:][valid] * idx[valid] / running[valid]
    cmnd[1:][~valid] = 0.0

    # Pick first local minimum below threshold 0.22, else global minimum in [tau_min, tau_max].
    yin_thresh = 0.22
    chosen_tau: int | None = None
    tau = tau_min
    while tau < tau_max:
        if cmnd[tau] < yin_thresh:
            while (tau + 1) <= tau_max and cmnd[tau + 1] < cmnd[tau]:
                tau += 1
            chosen_tau = tau
            break
        tau += 1

    if chosen_tau is None:
        sub = cmnd[tau_min : tau_max + 1]
        chosen_tau = tau_min + int(np.argmin(sub))

    min_val = float(cmnd[chosen_tau])
    conf = round(max(0.0, min(1.0, 1.0 - min_val)), 3)

    # Parabolic refinement around chosen_tau.
    refined_tau = float(chosen_tau)
    if 1 <= chosen_tau < tau_max:
        y0, y1, y2 = (
            float(cmnd[chosen_tau - 1]),
            float(cmnd[chosen_tau]),
            float(cmnd[chosen_tau + 1]),
        )
        denom = 2.0 * (2.0 * y1 - y2 - y0)
        if abs(denom) > 1e-12:
            delta = (y2 - y0) / denom
            if -1.0 <= delta <= 1.0:
                refined_tau = chosen_tau + delta

    if conf < 0.62 or refined_tau <= 0.0:
        return False, conf, None, None, None, None

    freq_hz = round(work_sr / refined_tau, 2)
    if not (fmin_hz * 0.9 <= freq_hz <= fmax_hz * 1.1):
        return False, conf, None, None, None, None

    midi_note, note_name, cents = _hz_to_note_info(freq_hz)
    return True, conf, freq_hz, midi_note, note_name, cents


def compute_spectral_profile(seg: np.ndarray, sr: int) -> tuple[float, dict[str, float]]:
    """Return ``(centroid_hz, band_energy_pct)`` across Low (<200Hz), Mid (200-4k), High (>4k)."""
    n = int(seg.shape[0])
    if n < 16 or sr <= 0:
        return 0.0, {"low_lt_200hz": 0.0, "mid_200_4khz": 0.0, "high_gt_4khz": 0.0}

    # Cap FFT length to ~262k samples (~5.4s @ 48kHz) centered on highest energy for speed.
    max_n = 262_144
    if n > max_n:
        peak_i = int(np.argmax(np.abs(seg)))
        s0 = max(0, min(peak_i - max_n // 4, n - max_n))
        work = seg[s0 : s0 + max_n].astype(np.float64, copy=False)
    else:
        work = seg.astype(np.float64, copy=False)

    win = np.hanning(work.shape[0])
    spec = np.fft.rfft(work * win)
    power = (spec.real * spec.real) + (spec.imag * spec.imag)
    total_power = float(np.sum(power))
    if total_power <= _EPS:
        return 0.0, {"low_lt_200hz": 0.0, "mid_200_4khz": 0.0, "high_gt_4khz": 0.0}

    freqs = np.fft.rfftfreq(work.shape[0], d=1.0 / float(sr))
    centroid = float(np.sum(freqs * power) / total_power)

    low_mask = freqs < 200.0
    mid_mask = (freqs >= 200.0) & (freqs <= 4000.0)
    high_mask = freqs > 4000.0

    low_pct = round(float(np.sum(power[low_mask])) * 100.0 / total_power, 1)
    mid_pct = round(float(np.sum(power[mid_mask])) * 100.0 / total_power, 1)
    high_pct = round(max(0.0, 100.0 - low_pct - mid_pct) if np.any(high_mask) else 0.0, 1)

    return round(centroid, 1), {
        "low_lt_200hz": low_pct,
        "mid_200_4khz": mid_pct,
        "high_gt_4khz": high_pct,
    }


def analyze_segment(
    mono_slice: np.ndarray,
    sr: int,
    *,
    index: int,
    slice_offset_sec: float,
    src_start_sec: float,
    src_end_sec: float,
) -> SubTakeMetrics:
    """Compute transient, loudness, pitch, and spectral metrics for one ``[start, end)`` take."""
    i0 = max(0, int(round((src_start_sec - slice_offset_sec) * sr)))
    i1 = min(
        int(mono_slice.shape[0]), max(i0 + 1, int(round((src_end_sec - slice_offset_sec) * sr)))
    )
    seg = mono_slice[i0:i1]
    span = round(max(0.0, src_end_sec - src_start_sec), 4)

    if seg.size == 0:
        return SubTakeMetrics(
            index=index,
            src_start_sec=round(src_start_sec, 4),
            src_end_sec=round(src_end_sec, 4),
            span_src_sec=span,
            onset_src_sec=round(src_start_sec, 4),
            peak_src_sec=round(src_start_sec, 4),
            peak_rel_sec=0.0,
            attack_ms=0.0,
            envelope_type="one_shot",
            peak_dbfs=-120.0,
            rms_dbfs=-120.0,
            is_tonal=False,
            tonality_conf=0.0,
            pitch_hz=None,
            midi_note=None,
            pitch_note=None,
            pitch_cents=None,
            centroid_hz=0.0,
            band_energy_pct={"low_lt_200hz": 0.0, "mid_200_4khz": 0.0, "high_gt_4khz": 0.0},
        )

    onset_src, peak_src, peak_rel, attack_ms, env_type = find_transient_peak_and_onset(
        seg, sr, src_start_sec=src_start_sec
    )
    peak_lin = float(np.max(np.abs(seg)))
    rms_lin = float(np.sqrt(np.mean(seg * seg) + 1e-14))
    is_tonal, t_conf, pitch_hz, midi_note, pitch_note, pitch_cents = estimate_pitch_yin(
        seg, sr, peak_rel_sec=peak_rel
    )
    centroid_hz, bands = compute_spectral_profile(seg, sr)

    return SubTakeMetrics(
        index=index,
        src_start_sec=round(src_start_sec, 4),
        src_end_sec=round(src_end_sec, 4),
        span_src_sec=span,
        onset_src_sec=onset_src,
        peak_src_sec=peak_src,
        peak_rel_sec=peak_rel,
        attack_ms=attack_ms,
        envelope_type=env_type,
        peak_dbfs=_lin_to_db(peak_lin),
        rms_dbfs=_lin_to_db(rms_lin),
        is_tonal=is_tonal,
        tonality_conf=t_conf,
        pitch_hz=pitch_hz,
        midi_note=midi_note,
        pitch_note=pitch_note,
        pitch_cents=pitch_cents,
        centroid_hz=centroid_hz,
        band_energy_pct=bands,
    )


def inspect_audio_file(
    path: str | Path,
    *,
    file_id: int | None = None,
    window: tuple[float, float | None] | None = None,
    split_sub_takes: bool = True,
    min_silence_sec: float = 0.12,
    min_take_sec: float = 0.035,
    max_sub_takes: int = 24,
    max_analyze_sec: float = 120.0,
) -> dict[str, Any]:
    """Inspect an audio file (or sub-window) and return REAPER-ready alignment & pitch telemetry."""
    file_path = Path(path)
    w0 = 0.0 if window is None else max(0.0, float(window[0]))
    w1 = None if (window is None or window[1] is None) else float(window[1])

    mono, sr, channels, total_dur, subtype, actual_s0, actual_s1, truncated = decode_mono_slice(
        file_path,
        start_sec=w0,
        end_sec=w1,
        max_analyze_sec=max_analyze_sec,
    )

    if split_sub_takes and mono.size > 0:
        bounds = detect_sub_take_bounds(
            mono,
            sr,
            offset_sec=actual_s0,
            min_silence_sec=min_silence_sec,
            min_take_sec=min_take_sec,
        )
    else:
        bounds = [(actual_s0, actual_s1)] if actual_s1 > actual_s0 else []

    total_detected = len(bounds)
    capped_bounds = bounds[: max(1, int(max_sub_takes))]
    sub_takes = [
        analyze_segment(
            mono,
            sr,
            index=idx,
            slice_offset_sec=actual_s0,
            src_start_sec=b0,
            src_end_sec=b1,
        ).to_dict()
        for idx, (b0, b1) in enumerate(capped_bounds, start=1)
    ]

    overall = analyze_segment(
        mono,
        sr,
        index=0,
        slice_offset_sec=actual_s0,
        src_start_sec=actual_s0,
        src_end_sec=actual_s1,
    ).to_dict()
    overall.pop("index", None)

    notes: list[str] = []
    if truncated:
        notes.append(
            f"analyzed first {max_analyze_sec:.0f}s (pass --window start:end for later sections)"
        )
    if total_detected > len(capped_bounds):
        notes.append(f"detected {total_detected} sub-takes; showing first {len(capped_bounds)}")

    return {
        "file_id": file_id,
        "file_path": str(file_path),
        "filename": file_path.name,
        "duration_sec": total_dur,
        "sample_rate": sr,
        "channels": channels,
        "subtype": subtype,
        "analyzed_window": [actual_s0, actual_s1],
        "is_multi_take": total_detected > 1,
        "sub_take_count": total_detected,
        "summary": overall,
        "sub_takes": sub_takes,
        "note": " | ".join(notes) if notes else "",
    }
