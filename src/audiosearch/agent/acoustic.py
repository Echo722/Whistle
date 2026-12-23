"""Fast, deterministic acoustic micro-feature inspector for REAPER item alignment & pitch tuning.

All timestamps follow Whistle's original-file seconds ``[src_start_sec, src_end_sec)`` convention
so ``reaper-cli call insert_audio_items`` aligns transients via ``peak_src_sec`` without drift.
"""

from __future__ import annotations

import copy
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from audiosearch.audioio.decode import open_audio_file
from audiosearch.audioio.resample import resample as polyphase_resample
from audiosearch.fs_paths import safe_is_file as _fs_safe_is_file
from audiosearch.fs_paths import safe_stat

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_EPS = 1e-9
_INSPECT_CACHE_MAX = 512
_INSPECT_CACHE_LOCK = threading.Lock()
_INSPECT_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()


def _safe_is_file(path: Path) -> bool:
    return _fs_safe_is_file(path)


def _sanitize_audio(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.size == 0 or np.all(np.isfinite(a)):
        return a
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0, copy=True)


def _decimate_for_analysis(
    seg: np.ndarray, sr: int, *, max_sr: int = 48_000
) -> tuple[np.ndarray, int]:
    """Band-limited polyphase decimation to ``<= max_sr`` without ultrasonic aliasing."""
    if sr <= max_sr or seg.shape[0] < 64:
        return seg, sr
    target_sr = sr
    while target_sr > max_sr and target_sr % 2 == 0:
        target_sr //= 2
    if target_sr > max_sr:
        target_sr = max_sr
    out = polyphase_resample(seg, sr, target_sr)
    return np.ascontiguousarray(out, dtype=np.float32), target_sr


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
    decay_type: str
    peak_dbfs: float
    rms_dbfs: float
    is_tonal: bool
    tonality_conf: float
    tonality_score: float
    has_tonal_tail: bool
    pitch_hz: float | None
    midi_note: float | None
    pitch_note: str | None
    pitch_cents: int | None
    pitch_source: str | None
    centroid_hz: float
    spectral_flatness: float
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
            "decay_type": self.decay_type,
            "peak_dbfs": self.peak_dbfs,
            "rms_dbfs": self.rms_dbfs,
            "is_tonal": self.is_tonal,
            "tonality_conf": self.tonality_conf,
            "tonality_score": self.tonality_score,
            "has_tonal_tail": self.has_tonal_tail,
            "pitch_hz": self.pitch_hz,
            "midi_note": self.midi_note,
            "pitch_note": self.pitch_note,
            "pitch_cents": self.pitch_cents,
            "pitch_source": self.pitch_source,
            "centroid_hz": self.centroid_hz,
            "spectral_flatness": self.spectral_flatness,
            "band_energy_pct": self.band_energy_pct,
        }


def _lin_to_db(val: float) -> float:
    v = float(val)
    if not math.isfinite(v):
        v = 0.0
    return round(20.0 * math.log10(max(v, 1e-7)), 2)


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
    req_s0 = float(start_sec)
    if not math.isfinite(req_s0) or req_s0 < 0.0:
        raise ValueError(f"start_sec must be finite and >= 0, got {start_sec!r}")
    if end_sec is not None:
        req_s1_check = float(end_sec)
        if not math.isfinite(req_s1_check) or req_s1_check <= req_s0:
            raise ValueError(
                f"Slice requires start_sec < end_sec, got ({req_s0}, {req_s1_check})"
            )
    with open_audio_file(path) as handle:
        sr = int(handle.samplerate)
        total_frames = int(len(handle))
        channels = int(getattr(handle, "channels", 1) or 1)
        subtype = str(getattr(handle, "subtype", "PCM") or "PCM")
        if sr <= 0 or total_frames <= 0:
            return np.zeros(0, dtype=np.float32), sr, channels, 0.0, subtype, 0.0, 0.0, False

        total_dur = total_frames / float(sr)
        s0 = max(0.0, min(req_s0, total_dur))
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
        else:
            raw = _sanitize_audio(raw)
            if raw.shape[1] == 1:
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
    mono = _sanitize_audio(mono)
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
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-18)
    peak_rms = float(np.max(rms))
    if peak_rms <= 1e-6:
        return [(round(offset_sec, 4), round(offset_sec + total_slice_sec, 4))]

    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    peak_db = float(np.max(rms_db))
    noise_floor_db = float(np.percentile(rms_db, 15))
    min_floor_db = min(-56.0, peak_db - 20.0)
    gate_db = max(
        min_floor_db,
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
    prev_e_frame = 0
    bounds: list[tuple[float, float]] = []
    for i, (r0, r1) in enumerate(valid_runs):
        s_frame = max(prev_e_frame, r0 - pre_frames)
        if (i + 1) < len(valid_runs):
            next_start = valid_runs[i + 1][0]
            if (r1 + post_frames) <= (next_start - pre_frames):
                e_frame = r1 + post_frames
            else:
                e_frame = min(next_start, max(r1, (r1 + next_start) // 2))
        else:
            e_frame = min(n_frames, r1 + post_frames)
        e_frame = max(s_frame, e_frame)
        prev_e_frame = e_frame
        s_sec = offset_sec + (s_frame * hop) / float(sr)
        e_sec = offset_sec + min(total_slice_sec, (e_frame * hop) / float(sr))
        if e_sec > s_sec + 0.002:
            bounds.append((round(s_sec, 4), round(e_sec, 4)))
    return bounds or [(round(offset_sec, 4), round(offset_sec + total_slice_sec, 4))]


def compute_2ms_smoothed_envelope(seg: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """Return ``(smoothed_abs_env, win_samples)`` using a 2 ms moving-average anti-click kernel."""
    seg = _sanitize_audio(seg)
    win = max(1, int(round(max(1, sr) * 0.002)))
    abs_x = np.abs(seg)
    if int(seg.shape[0]) >= win and win > 1:
        kernel = np.ones(win, dtype=np.float32) / float(win)
        env = np.convolve(abs_x, kernel, mode="same")
    else:
        env = abs_x
    return env, win


def find_transient_peak_and_onset(
    seg: np.ndarray,
    sr: int,
    *,
    src_start_sec: float,
) -> tuple[float, float, float, float, str]:
    """Return ``(onset_src_sec, peak_src_sec, peak_rel_sec, attack_ms, envelope_type)``."""
    seg = _sanitize_audio(seg)
    n = int(seg.shape[0])
    if n == 0 or sr <= 0:
        return round(src_start_sec, 4), round(src_start_sec, 4), 0.0, 0.0, "one_shot"

    abs_x = np.abs(seg)
    env, win = compute_2ms_smoothed_envelope(seg, sr)

    coarse_idx = int(np.argmax(env))
    # Refine to exact sample peak inside the +-2ms neighborhood around the smoothed energy peak.
    lo = max(0, coarse_idx - win)
    hi = min(n, coarse_idx + win + 1)
    peak_idx = lo + int(np.argmax(abs_x[lo:hi]))

    peak_env = float(env[coarse_idx])
    if peak_env <= 1e-7:
        return round(src_start_sec, 4), round(src_start_sec, 4), 0.0, 0.0, "one_shot"

    # Onset: earliest sample reaching -24 dB relative to peak envelope (scaled floor for 24-bit).
    onset_floor = min(1e-4, peak_env * 0.25)
    onset_thresh = max(peak_env * 0.063, onset_floor)  # -24 dB ~= 0.063
    above = np.flatnonzero(env[: coarse_idx + 1] >= onset_thresh)
    onset_idx = int(above[0]) if above.size > 0 else 0

    peak_rel = peak_idx / float(sr)
    onset_rel = onset_idx / float(sr)
    peak_src = src_start_sec + peak_rel
    onset_src = src_start_sec + onset_rel
    attack_ms = max(0.0, (peak_rel - onset_rel) * 1000.0)
    span_sec = n / float(sr)

    rms_val = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-16))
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
    seg = _sanitize_audio(seg)
    n = int(seg.shape[0])
    if n < int(sr * 0.025) or sr <= 0:
        return False, 0.0, None, None, None, None

    # Band-limited polyphase decimation (e.g. 96k/192k -> <=48k) to avoid ultrasonic aliasing.
    decimated = sr > 48_000 and n >= 64
    orig_rms = 0.0
    if decimated:
        total_dur = n / float(sr)
        skip_sec = 0.006 if total_dur > 0.08 else 0.0
        win_sec = min(total_dur, 0.11)
        start_sec = min(max(0.0, peak_rel_sec + skip_sec), max(0.0, total_dur - win_sec))
        pad_sec = 0.025
        c0 = max(0, int(math.floor((start_sec - pad_sec) * sr)))
        c1 = min(n, int(math.ceil((start_sec + win_sec + pad_sec) * sr)))
        crop = seg[c0:c1]
        orig_rms = float(np.sqrt(np.mean(crop.astype(np.float64) ** 2) + 1e-18))
        work, work_sr = _decimate_for_analysis(crop, sr, max_sr=48_000)
        eff_peak_rel = max(0.0, peak_rel_sec - (c0 / float(sr)))
    else:
        work = seg
        work_sr = sr
        eff_peak_rel = peak_rel_sec

    # Select up to ~100 ms tonal core just after initial broadband mallet/click transient.
    peak_sample = int(round(eff_peak_rel * work_sr))
    skip = int(round(0.006 * work_sr)) if work.shape[0] > int(0.08 * work_sr) else 0
    win_len = min(work.shape[0], int(round(0.11 * work_sr)))
    start = min(max(0, peak_sample + skip), max(0, work.shape[0] - win_len))
    frame = np.asarray(work[start : start + win_len], dtype=np.float64)
    frame = frame - float(np.mean(frame))
    energy = float(np.dot(frame, frame))
    if not math.isfinite(energy) or energy <= 1e-12:
        return False, 0.0, None, None, None, None
    if decimated:
        # Reject pure stopband leakage when >=99.9999% (-60 dB) of energy was ultrasonic.
        frame_rms = math.sqrt(energy / max(1, frame.shape[0]))
        if frame_rms < orig_rms * 1e-3:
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
    valid = np.isfinite(running) & (running > 1e-15) & np.isfinite(diff[1:])
    cmnd[1:][valid] = diff[1:][valid] * idx[valid] / running[valid]
    cmnd[1:][~valid] = 1.0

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


def compute_spectral_profile(seg: np.ndarray, sr: int) -> tuple[float, float, dict[str, float]]:
    """Return ``(centroid_hz, spectral_flatness, band_energy_pct)`` across Low/Mid/High bands."""
    seg = _sanitize_audio(seg)
    n = int(seg.shape[0])
    if n < 16 or sr <= 0:
        return 0.0, 1.0, {"low_lt_200hz": 0.0, "mid_200_4khz": 0.0, "high_gt_4khz": 0.0}

    # Cap FFT length to ~262k samples (~5.4s @ 48kHz) centered on highest energy for speed.
    max_n = 262_144
    if n > max_n:
        peak_i = int(np.argmax(np.abs(seg)))
        s0 = max(0, min(peak_i - max_n // 4, n - max_n))
        work = seg[s0 : s0 + max_n].astype(np.float64, copy=True)
    else:
        work = seg.astype(np.float64, copy=True)

    # Remove DC offset so pure DC or biased signals never pollute <200 Hz / centroid.
    work -= float(np.mean(work))
    win = np.hanning(work.shape[0])
    spec = np.fft.rfft(work * win)
    power = (spec.real * spec.real) + (spec.imag * spec.imag)
    total_power = float(np.sum(power))
    if not math.isfinite(total_power) or total_power <= _EPS:
        return 0.0, 1.0, {"low_lt_200hz": 0.0, "mid_200_4khz": 0.0, "high_gt_4khz": 0.0}

    freqs = np.fft.rfftfreq(work.shape[0], d=1.0 / float(sr))
    centroid = float(np.sum(freqs * power) / total_power)

    flat_mask = (freqs >= 160.0) & (freqs <= min(6000.0, 0.45 * float(sr)))
    if np.any(flat_mask):
        band_p = np.maximum(power[flat_mask], 1e-18)
        geo_mean = float(np.exp(np.mean(np.log(band_p))))
        arith_mean = float(np.mean(band_p))
        flatness = round(min(1.0, max(0.0, geo_mean / max(arith_mean, 1e-18))), 3)
    else:
        flatness = 1.0

    low_mask = freqs < 200.0
    mid_mask = (freqs >= 200.0) & (freqs <= 4000.0)
    high_mask = freqs > 4000.0

    low_pct = round(float(np.sum(power[low_mask])) * 100.0 / total_power, 1)
    mid_pct = round(float(np.sum(power[mid_mask])) * 100.0 / total_power, 1)
    high_pct = round(max(0.0, 100.0 - low_pct - mid_pct) if np.any(high_mask) else 0.0, 1)

    return (
        round(centroid, 1),
        flatness,
        {
            "low_lt_200hz": low_pct,
            "mid_200_4khz": mid_pct,
            "high_gt_4khz": high_pct,
        },
    )


def _frame_harmonic_prominence(frame: np.ndarray, sr: int) -> float:
    """Detect narrowband harmonic spikes (monophonic or polyphonic chords) invariant to EQ tilt."""
    frame = _sanitize_audio(frame)
    n = int(frame.shape[0])
    if n < 128 or sr <= 0:
        return 0.0
    win = np.hanning(n)
    work = frame.astype(np.float64, copy=True)
    work -= float(np.mean(work))
    spec = np.fft.rfft(work * win)
    power = (spec.real * spec.real) + (spec.imag * spec.imag)
    if float(np.sum(power)) <= 1e-12:
        return 0.0

    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    mask = (freqs >= 110.0) & (freqs <= min(4800.0, 0.45 * float(sr)))
    band_p = power[mask]
    if band_p.size < 24:
        return 0.0

    df = float(sr) / float(n)
    k = max(9, int(round(360.0 / max(df, 1.0))) | 1)
    k = min(k, (band_p.size // 2) * 2 - 1)
    if k < 5:
        return 0.0

    log_db = 10.0 * np.log10(band_p + 1e-16)
    pad = k // 2
    padded = np.pad(log_db, pad, mode="edge")
    kernel = np.ones(k, dtype=np.float64) / float(k)
    local_base = np.convolve(padded, kernel, mode="valid")[: log_db.size]
    prom_db = log_db - local_base

    # Pick up to 3 local maxima separated by >= 3 bins so single Hann mainlobes don't triple-count.
    order = np.argsort(-prom_db)
    picked: list[int] = []
    vals: list[float] = []
    for idx_i in order:
        ii = int(idx_i)
        if prom_db[ii] <= 0.0:
            break
        if all(abs(ii - p) >= 3 for p in picked):
            picked.append(ii)
            vals.append(float(prom_db[ii]))
            if len(vals) >= 3:
                break
    if not vals:
        return 0.0
    mean_top_db = float(np.mean(vals))
    return min(1.0, max(0.0, (mean_top_db - 12.0) / 13.0))


def analyze_sustained_tonality_and_decay(
    seg: np.ndarray,
    sr: int,
    *,
    peak_rel_sec: float,
    env_type: str,
    base_is_tonal: bool,
    base_conf: float,
) -> tuple[
    float,
    bool,
    str,
    tuple[bool, float, float | None, float | None, str | None, int | None] | None,
]:
    """Evaluate multi-frame tonal/chord prominence, tonal tail presence, and decay morphology."""
    seg = _sanitize_audio(seg)
    n = int(seg.shape[0])
    if n < int(sr * 0.03) or sr <= 0:
        score = round(base_conf if base_is_tonal else 0.0, 3)
        return score, False, "short", None

    # 1. Decay morphology from 10 ms RMS trajectory after transient peak.
    hop_10ms = max(1, int(round(sr * 0.010)))
    peak_idx = min(n - 1, max(0, int(round(peak_rel_sec * sr))))
    post = seg[peak_idx:]
    n_post_frames = post.shape[0] // hop_10ms
    if env_type == "sustained":
        decay_type = "sustained"
    elif n_post_frames <= 2:
        decay_type = "short"
    else:
        post_frames = post[: n_post_frames * hop_10ms].reshape(n_post_frames, hop_10ms)
        post_rms = np.sqrt(np.mean(post_frames.astype(np.float64) ** 2, axis=1) + 1e-18)
        if float(np.max(post_rms)) <= 1e-6:
            decay_type = "short"
        else:
            post_db = 20.0 * np.log10(np.maximum(post_rms, 1e-8))
            ref_db = float(np.max(post_db[: min(4, n_post_frames)]))
            min_decay_floor = min(-60.0, ref_db - 20.0)
            thresh_db = max(min_decay_floor, ref_db - 26.0)
            active_post = np.flatnonzero(post_db >= thresh_db)
            tail_span_sec = ((int(active_post[-1]) + 1) * 0.010) if active_post.size > 0 else 0.0
            if tail_span_sec <= 0.18:
                decay_type = "short"
            elif tail_span_sec >= 0.65:
                decay_type = "long_tail"
            else:
                decay_type = "medium"

    # 2. Multi-window harmonic/chord check across body and tail (anti-aliased <=48 kHz).
    decimated = sr > 48_000 and n >= 128
    orig_seg_rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-18))
    if decimated:
        work, work_sr = _decimate_for_analysis(seg, sr, max_sr=48_000)
    else:
        work = seg
        work_sr = sr

    win_len = min(work.shape[0], int(round(0.085 * work_sr)))
    if win_len < 128:
        score = round(base_conf if base_is_tonal else 0.0, 3)
        return score, False, decay_type, None

    max_start = max(0, work.shape[0] - win_len)
    if max_start == 0:
        starts = [0]
    else:
        n_wins = min(6, max(2, int(round(work.shape[0] / max(win_len * 0.8, 1)))))
        starts = sorted({int(round(x)) for x in np.linspace(0, max_start, num=n_wins)})

    frame_rms_list: list[float] = []
    frames_list: list[tuple[int, np.ndarray]] = []
    for st in starts:
        fr = work[st : st + win_len]
        r_val = float(np.sqrt(np.mean(fr.astype(np.float64) ** 2) + 1e-18))
        frame_rms_list.append(r_val)
        frames_list.append((st, fr))

    max_fr_rms = max(frame_rms_list) if frame_rms_list else 0.0
    if max_fr_rms <= 1e-6 or (decimated and max_fr_rms < orig_seg_rms * 1e-3):
        return 0.0, False, decay_type, None

    rms_floor = max(max_fr_rms * 0.025, min(1e-5, max_fr_rms * 0.1))
    tail_boundary = max(
        int(round((peak_rel_sec + 0.16) * work_sr)),
        int(round(0.35 * work.shape[0])),
    )

    all_harms: list[float] = []
    tail_harms: list[float] = []
    best_tail_frame: tuple[float, int] | None = None
    for (st, fr), r_val in zip(frames_list, frame_rms_list, strict=True):
        if r_val < rms_floor:
            continue
        h_val = _frame_harmonic_prominence(fr, work_sr)
        all_harms.append(h_val)
        if st >= tail_boundary and work.shape[0] >= int(0.24 * work_sr):
            tail_harms.append(h_val)
            if best_tail_frame is None or r_val > best_tail_frame[0]:
                best_tail_frame = (r_val, st)

    tail_pitch_override = None
    tail_yin_tonal = False
    tail_yin_conf = 0.0
    if best_tail_frame is not None:
        tail_sec = best_tail_frame[1] / float(work_sr)
        t_tonal, t_cf, t_hz, t_midi, t_note, t_cents = estimate_pitch_yin(
            work, work_sr, peak_rel_sec=tail_sec
        )
        if t_tonal and t_cf >= 0.68:
            tail_yin_tonal = True
            tail_yin_conf = t_cf
            if not base_is_tonal:
                tail_pitch_override = (True, t_cf, t_hz, t_midi, t_note, t_cents)

    mean_harm = float(np.mean(all_harms)) if all_harms else 0.0
    max_harm = float(np.max(all_harms)) if all_harms else 0.0
    tail_harm = float(np.mean(tail_harms)) if tail_harms else 0.0

    has_tonal_tail = bool(tail_yin_tonal or (tail_harms and tail_harm >= 0.46))
    yin_component = (
        base_conf
        if base_is_tonal
        else (tail_yin_conf if tail_yin_tonal else max(0.0, (base_conf - 0.50) * 0.8))
    )
    harm_component = 0.65 * mean_harm + 0.35 * max_harm
    tonality_score = round(
        min(1.0, max(yin_component, harm_component, 0.90 * tail_harm)),
        3,
    )
    return tonality_score, has_tonal_tail, decay_type, tail_pitch_override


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
    seg = _sanitize_audio(mono_slice[i0:i1])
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
            decay_type="short",
            peak_dbfs=-120.0,
            rms_dbfs=-120.0,
            is_tonal=False,
            tonality_conf=0.0,
            tonality_score=0.0,
            has_tonal_tail=False,
            pitch_hz=None,
            midi_note=None,
            pitch_note=None,
            pitch_cents=None,
            pitch_source=None,
            centroid_hz=0.0,
            spectral_flatness=1.0,
            band_energy_pct={"low_lt_200hz": 0.0, "mid_200_4khz": 0.0, "high_gt_4khz": 0.0},
        )

    onset_src, peak_src, peak_rel, attack_ms, env_type = find_transient_peak_and_onset(
        seg, sr, src_start_sec=src_start_sec
    )
    peak_lin = float(np.max(np.abs(seg)))
    rms_lin = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-16))
    is_tonal, t_conf, pitch_hz, midi_note, pitch_note, pitch_cents = estimate_pitch_yin(
        seg, sr, peak_rel_sec=peak_rel
    )
    pitch_source: str | None = "attack" if is_tonal else None
    tonality_score, has_tonal_tail, decay_type, tail_override = (
        analyze_sustained_tonality_and_decay(
            seg,
            sr,
            peak_rel_sec=peak_rel,
            env_type=env_type,
            base_is_tonal=is_tonal,
            base_conf=t_conf,
        )
    )
    if tail_override is not None:
        is_tonal, t_conf, pitch_hz, midi_note, pitch_note, pitch_cents = tail_override
        pitch_source = "tail"

    centroid_hz, flatness, bands = compute_spectral_profile(seg, sr)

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
        decay_type=decay_type,
        peak_dbfs=_lin_to_db(peak_lin),
        rms_dbfs=_lin_to_db(rms_lin),
        is_tonal=is_tonal,
        tonality_conf=t_conf,
        tonality_score=tonality_score,
        has_tonal_tail=has_tonal_tail,
        pitch_hz=pitch_hz,
        midi_note=midi_note,
        pitch_note=pitch_note,
        pitch_cents=pitch_cents,
        pitch_source=pitch_source,
        centroid_hz=centroid_hz,
        spectral_flatness=flatness,
        band_energy_pct=bands,
    )


def _cache_get_inspect(key: tuple[Any, ...]) -> dict[str, Any] | None:
    with _INSPECT_CACHE_LOCK:
        hit = _INSPECT_CACHE.get(key)
        if hit is None:
            return None
        _INSPECT_CACHE.move_to_end(key)
        return copy.deepcopy(hit)


def _cache_put_inspect(key: tuple[Any, ...], value: dict[str, Any]) -> None:
    snap = copy.deepcopy(value)
    with _INSPECT_CACHE_LOCK:
        _INSPECT_CACHE[key] = snap
        _INSPECT_CACHE.move_to_end(key)
        while len(_INSPECT_CACHE) > _INSPECT_CACHE_MAX:
            _INSPECT_CACHE.popitem(last=False)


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
    use_cache: bool = True,
) -> dict[str, Any]:
    """Inspect an audio file (or sub-window) and return REAPER-ready alignment & pitch telemetry."""
    file_path = Path(path)
    if window is None:
        w0 = 0.0
        w1: float | None = None
    else:
        w0 = float(window[0])
        if not math.isfinite(w0) or w0 < 0.0:
            raise ValueError(f"window start must be finite and >= 0, got {window[0]!r}")
        w1 = None if window[1] is None else float(window[1])
        if w1 is not None and (not math.isfinite(w1) or w1 <= w0):
            raise ValueError(f"window requires start < end, got ({w0}, {w1})")

    base_cache_prefix: tuple[Any, ...] | None = None
    if use_cache and _safe_is_file(file_path):
        try:
            st = safe_stat(file_path)
            base_cache_prefix = (
                str(file_path.resolve()),
                int(st.st_mtime_ns),
                int(st.st_size),
                round(w0, 4),
                None if w1 is None else round(w1, 4),
                bool(split_sub_takes),
                round(float(min_silence_sec), 4),
                round(float(min_take_sec), 4),
                int(max_sub_takes),
            )
            for cap_tok in (-1.0, round(float(max_analyze_sec), 2)):
                cached = _cache_get_inspect((*base_cache_prefix, cap_tok))
                if cached is not None:
                    cached["file_id"] = file_id
                    cached["file_path"] = str(file_path)
                    return cached
        except OSError:
            base_cache_prefix = None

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

    result = {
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
    if base_cache_prefix is not None:
        _cache_put_inspect((*base_cache_prefix, round(float(max_analyze_sec), 2)), result)
        if not truncated:
            _cache_put_inspect((*base_cache_prefix, -1.0), result)
    return result


@dataclass(frozen=True, slots=True)
class AcousticCriteria:
    tonality: str | None = None
    attack: str | None = None
    envelope: str | None = None
    decay: str | None = None
    low_energy: str | None = None
    texture: str | None = None
    subtake_min_dur: float | None = None
    subtake_max_dur: float | None = None
    emit_reaper_item: bool = False

    def has_filters(self) -> bool:
        return any(
            v is not None
            for v in (
                self.tonality,
                self.attack,
                self.envelope,
                self.decay,
                self.low_energy,
                self.texture,
                self.subtake_min_dur,
                self.subtake_max_dur,
            )
        )

    @property
    def active(self) -> bool:
        return self.has_filters() or self.emit_reaper_item


def _norm_choice(raw: Any, allowed: set[str], label: str) -> str | None:
    if raw is None:
        return None
    val = str(raw).strip().lower()
    if not val or val == "any":
        return None
    if val not in allowed:
        raise ValueError(f"Unsupported {label}={raw!r}; expected one of {sorted(allowed)}")
    return val


def parse_acoustic_criteria(spec: dict[str, Any]) -> AcousticCriteria:
    """Parse optional acoustic/sub-take filter fields from a search/similar payload."""
    tonality = _norm_choice(
        spec.get("tonality"),
        {"low", "unpitched", "noise", "medium", "high", "tonal", "pitched"},
        "tonality",
    )
    attack = _norm_choice(
        spec.get("attack"),
        {"fast", "sharp", "medium", "slow", "swell"},
        "attack",
    )
    envelope = _norm_choice(
        spec.get("envelope"),
        {"transient", "one_shot", "whoosh_swell", "swell", "sustained"},
        "envelope",
    )
    if envelope == "swell":
        envelope = "whoosh_swell"
    decay = _norm_choice(
        spec.get("decay"),
        {"short", "tight", "medium", "long", "long_tail", "tail", "sustained"},
        "decay",
    )
    low_energy = _norm_choice(
        spec.get("low_energy"),
        {"low", "thin", "medium", "high", "heavy"},
        "low_energy",
    )
    texture = _norm_choice(
        spec.get("texture"),
        {"noisy", "crisp", "bright", "high", "balanced", "smooth", "warm", "dark", "low"},
        "texture",
    )

    match_subtake = bool(spec.get("match_subtake", False))
    st_min = (
        float(spec["subtake_min_dur"])
        if spec.get("subtake_min_dur") is not None
        else (float(spec["min_dur"]) if match_subtake and spec.get("min_dur") is not None else None)
    )
    st_max = (
        float(spec["subtake_max_dur"])
        if spec.get("subtake_max_dur") is not None
        else (float(spec["max_dur"]) if match_subtake and spec.get("max_dur") is not None else None)
    )
    emit_ri = bool(spec.get("with_reaper_item", False)) or match_subtake

    return AcousticCriteria(
        tonality=tonality,
        attack=attack,
        envelope=envelope,
        decay=decay,
        low_energy=low_energy,
        texture=texture,
        subtake_min_dur=st_min,
        subtake_max_dur=st_max,
        emit_reaper_item=emit_ri,
    )


def slice_overlaps_excluded(
    s0: float,
    s1: float,
    excluded_ranges: list[tuple[float, float]] | tuple[tuple[float, float], ...],
    *,
    min_overlap_ratio: float = 0.45,
) -> bool:
    """Return True if ``[s0, s1)`` substantially overlaps any rejected sub-take range."""
    a0, a1 = float(s0), float(s1)
    if not (math.isfinite(a0) and math.isfinite(a1)):
        raise ValueError(f"Slice range must be finite, got ({s0!r}, {s1!r})")
    if a0 >= a1:
        raise ValueError(f"Slice range requires start < end, got ({a0}, {a1})")
    span = max(1e-4, a1 - a0)
    for raw_ex0, raw_ex1 in excluded_ranges:
        ex0, ex1 = float(raw_ex0), float(raw_ex1)
        if not (math.isfinite(ex0) and math.isfinite(ex1)):
            raise ValueError(f"Excluded range must be finite, got ({raw_ex0!r}, {raw_ex1!r})")
        if ex0 >= ex1:
            raise ValueError(f"Excluded range requires start < end, got ({ex0}, {ex1})")
        inter = max(0.0, min(a1, ex1) - max(a0, ex0))
        if inter <= 0.0:
            continue
        ex_span = max(1e-4, ex1 - ex0)
        if (inter / min(span, ex_span)) >= min_overlap_ratio:
            return True
    return False


def evaluate_subtake_against_criteria(
    take: dict[str, Any], criteria: AcousticCriteria
) -> tuple[bool, float]:
    """Return ``(passed, quality_bonus_in_0_1)`` for one sub-take dictionary."""
    if take["rms_dbfs"] <= -72.0:
        return False, 0.0

    span = float(take["span_src_sec"])
    if criteria.subtake_min_dur is not None and span < float(criteria.subtake_min_dur):
        return False, 0.0
    if criteria.subtake_max_dur is not None and span > float(criteria.subtake_max_dur):
        return False, 0.0

    t_score = float(take["tonality_score"])
    is_tonal = bool(take["is_tonal"])
    tonal_tail = bool(take["has_tonal_tail"])
    attack_ms = float(take["attack_ms"])
    env_type = str(take["envelope_type"])
    decay_type = str(take["decay_type"])
    bands = take["band_energy_pct"]
    low_pct = float(bands["low_lt_200hz"])
    high_pct = float(bands["high_gt_4khz"])
    flatness = float(take["spectral_flatness"])
    centroid = float(take["centroid_hz"])

    bonuses: list[float] = []

    if criteria.tonality in ("low", "unpitched", "noise"):
        if is_tonal or tonal_tail or t_score >= 0.45:
            return False, 0.0
        bonuses.append(max(0.0, 1.0 - t_score / 0.45))
    elif criteria.tonality in ("high", "tonal", "pitched"):
        if not (is_tonal or tonal_tail or t_score >= 0.45):
            return False, 0.0
        bonuses.append(min(1.0, t_score))
    elif criteria.tonality == "medium":
        if not (0.20 <= t_score <= 0.72):
            return False, 0.0
        bonuses.append(1.0 - abs(t_score - 0.45) / 0.30)

    if criteria.attack == "sharp":
        if attack_ms > 22.0:
            return False, 0.0
        bonuses.append(max(0.0, 1.0 - attack_ms / 22.0))
    elif criteria.attack == "fast":
        if attack_ms > 55.0:
            return False, 0.0
        bonuses.append(max(0.0, 1.0 - attack_ms / 55.0))
    elif criteria.attack == "medium":
        if not (20.0 <= attack_ms <= 130.0):
            return False, 0.0
        bonuses.append(0.8)
    elif criteria.attack in ("slow", "swell"):
        if attack_ms < 75.0:
            return False, 0.0
        bonuses.append(min(1.0, (attack_ms - 75.0) / 150.0 + 0.3))

    if criteria.envelope is not None:
        if env_type != criteria.envelope:
            return False, 0.0
        bonuses.append(1.0)

    if criteria.decay in ("short", "tight"):
        if decay_type != "short":
            return False, 0.0
        bonuses.append(1.0)
    elif criteria.decay == "medium":
        if decay_type != "medium":
            return False, 0.0
        bonuses.append(0.8)
    elif criteria.decay in ("long", "long_tail", "tail"):
        if decay_type not in ("long_tail", "sustained"):
            return False, 0.0
        bonuses.append(1.0)
    elif criteria.decay == "sustained":
        if decay_type != "sustained":
            return False, 0.0
        bonuses.append(1.0)

    if criteria.low_energy in ("high", "heavy"):
        if low_pct < 20.0:
            return False, 0.0
        bonuses.append(min(1.0, low_pct / 55.0))
    elif criteria.low_energy == "medium":
        if not (8.0 <= low_pct <= 45.0):
            return False, 0.0
        bonuses.append(0.75)
    elif criteria.low_energy in ("low", "thin"):
        if low_pct > 16.0:
            return False, 0.0
        bonuses.append(max(0.0, 1.0 - low_pct / 16.0))

    if criteria.texture in ("noisy", "crisp", "bright", "high"):
        if not (high_pct >= 10.0 or (not is_tonal and flatness >= 0.08 and centroid >= 1300.0)):
            return False, 0.0
        bonuses.append(min(1.0, (high_pct / 35.0) * 0.7 + flatness * 0.6))
    elif criteria.texture == "balanced":
        if high_pct > 50.0 or low_pct > 75.0:
            return False, 0.0
        bonuses.append(0.75)
    elif criteria.texture in ("smooth", "warm", "dark", "low"):
        if high_pct > 14.0 or centroid > 2400.0:
            return False, 0.0
        bonuses.append(max(0.0, 1.0 - high_pct / 14.0))

    # Slight preference for energetic, well-defined sub-takes among valid takes in the same file.
    energy_norm = min(1.0, max(0.0, (float(take["rms_dbfs"]) + 42.0) / 30.0))
    fit_score = (0.75 * float(np.mean(bonuses)) + 0.25 * energy_norm) if bonuses else energy_norm
    return True, round(fit_score, 4)


def screen_file_acoustics(
    path: str | Path,
    *,
    file_id: int | None = None,
    hit_window: tuple[float, float] | None = None,
    criteria: AcousticCriteria | None = None,
    excluded_ranges: list[tuple[float, float]] | tuple[tuple[float, float], ...] = (),
    max_analyze_sec: float = 16.0,
    max_sub_takes: int = 24,
) -> dict[str, Any] | None:
    """Fast bounded-window inspection selecting the best valid sub-take for ``criteria``.

    Returns ``None`` if no sub-take survives ``excluded_ranges`` and ``criteria``.
    """
    eff_criteria = criteria or AcousticCriteria(emit_reaper_item=True)
    win: tuple[float, float | None] | None = None
    if hit_window is not None:
        hw0, hw1 = float(hit_window[0]), float(hit_window[1])
        if not (math.isfinite(hw0) and math.isfinite(hw1)) or hw0 < 0.0 or hw1 <= hw0:
            raise ValueError(f"hit_window requires 0 <= start < end, got {hit_window!r}")
        win = (hw0, hw1)
    info = inspect_audio_file(
        path,
        file_id=file_id,
        window=win,
        split_sub_takes=True,
        max_sub_takes=max_sub_takes,
        max_analyze_sec=max_analyze_sec,
    )
    takes = info.get("sub_takes") or []
    if not takes:
        return None

    best_take: dict[str, Any] | None = None
    best_bonus = -1.0
    for take in takes:
        if excluded_ranges and slice_overlaps_excluded(
            take["src_start_sec"], take["src_end_sec"], excluded_ranges
        ):
            continue
        passed, bonus = evaluate_subtake_against_criteria(take, eff_criteria)
        if not passed:
            continue
        if bonus > best_bonus:
            best_bonus = bonus
            best_take = take

    if best_take is None:
        return None

    return {
        "best_sub_take": best_take,
        "sub_take_count": info["sub_take_count"],
        "is_multi_take": info["is_multi_take"],
        "acoustic_fit": best_bonus,
        "reaper_item": {
            "file_path": str(Path(path)),
            "src_start_sec": best_take["src_start_sec"],
            "src_end_sec": best_take["src_end_sec"],
            "peak_src_sec": best_take["peak_src_sec"],
        },
    }
