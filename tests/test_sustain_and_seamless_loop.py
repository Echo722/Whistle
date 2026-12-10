"""Behavioral tests for steady-state recommendation and seamless loop resynthesis."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audiosearch.audition.sustain import (
    MODE_SEAMLESS_SLICE,
    MODE_SEAMLESS_TEXTURE,
    MODE_STEADY,
    SustainParams,
    export_sustain_variants,
    load_source_segment,
    recommend_steady_range,
    synthesize_sustain,
)


def _make_attack_steady_decay(sr: int = 48000) -> np.ndarray:
    """Build 2.2s clip: 0..0.35s harsh transient, 0.35..1.45s steady texture, 1.45..2.2s decay."""
    rng = np.random.default_rng(42)
    t_atk = np.arange(int(0.35 * sr)) / sr
    # Sweeping high-amplitude burst with erratic amplitude jumps
    atk = (
        0.9
        * np.sin(2.0 * math.pi * (120.0 + 3500.0 * t_atk) * t_atk)
        * (0.2 + 0.8 * ((np.arange(t_atk.size) // 600) % 2))
    )

    n_steady = int(1.10 * sr)
    t_std = np.arange(n_steady) / sr
    steady = (
        0.25 * np.sin(2.0 * math.pi * 220.0 * t_std)
        + 0.15 * np.sin(2.0 * math.pi * 440.0 * t_std)
        + 0.08 * rng.standard_normal(n_steady)
    )

    n_tail = int(0.75 * sr)
    tail = steady[:n_tail] * np.exp(-np.linspace(2.5, 9.0, n_tail))

    mono = np.concatenate([atk, steady, tail]).astype(np.float32)
    return np.column_stack([mono, mono * 0.95])


def test_recommend_steady_range_avoids_attack_transient_and_silent_tail() -> None:
    sr = 48000
    clip = _make_attack_steady_decay(sr)
    rec = recommend_steady_range(clip, sr)

    assert rec.start_sec >= 0.30
    assert rec.end_sec <= 1.55
    assert rec.end_sec - rec.start_sec >= 0.40


def test_steady_sustain_matches_duration_fades_and_rms_ballpark() -> None:
    sr = 48000
    rng = np.random.default_rng(7)
    t = np.arange(int(0.8 * sr)) / sr
    src = (0.22 * np.sin(2.0 * math.pi * 310.0 * t) + 0.12 * rng.standard_normal(t.size)).astype(
        np.float32
    )
    stereo = np.column_stack([src, src])

    res = synthesize_sustain(
        stereo,
        sr,
        SustainParams(
            mode=MODE_STEADY,
            target_seconds=3.5,
            grain_ms=140.0,
            leveling=1.0,
            attack_sec=0.10,
            release_sec=0.20,
            seed=104729,
        ),
    )

    assert not res.is_loopable
    assert res.audio.shape == (int(3.5 * sr), 2)
    assert res.peak_linear <= 0.951
    # Boundaries should be faded near zero.
    assert float(np.max(np.abs(res.audio[0]))) < 1e-4
    assert float(np.max(np.abs(res.audio[-1]))) < 1e-3

    # Body RMS (excluding fades) should track original RMS closely without sudden boosting.
    src_rms = float(np.sqrt(np.mean(stereo * stereo)))
    body = res.audio[int(0.2 * sr) : int(3.1 * sr)]
    body_rms = float(np.sqrt(np.mean(body * body)))
    assert 0.7 * src_rms <= body_rms <= 1.35 * src_rms


def test_seamless_texture_loop_wraps_with_zero_boundary_click() -> None:
    sr = 48000
    rng = np.random.default_rng(99)
    # Filtered broadband wind-like noise
    raw = rng.standard_normal((int(0.9 * sr), 2)).astype(np.float32) * 0.18
    kernel = np.hanning(31).astype(np.float32)
    kernel /= np.sum(kernel)
    smooth = np.column_stack(
        [np.convolve(raw[:, 0], kernel, mode="same"), np.convolve(raw[:, 1], kernel, mode="same")]
    ).astype(np.float32)

    res = synthesize_sustain(
        smooth,
        sr,
        SustainParams(
            mode=MODE_SEAMLESS_TEXTURE,
            target_seconds=2.4,
            grain_ms=160.0,
            crossfade_ms=120.0,
            seed=2026,
        ),
    )

    assert res.is_loopable
    assert res.audio.shape == (int(2.4 * sr), 2)

    # Interior step distribution vs wrap-around step y[-1] -> y[0]
    interior_steps = np.abs(np.diff(res.audio, axis=0))
    p999_step = float(np.percentile(interior_steps, 99.9))
    wrap_step = float(np.max(np.abs(res.audio[0] - res.audio[-1])))
    seam_step = float(np.max(np.abs(res.audio[res.seam_frame] - res.audio[res.seam_frame - 1])))

    assert wrap_step <= p999_step * 1.25
    assert seam_step <= p999_step * 1.25

    # Crossfade head RMS should stay flat relative to body RMS (no -3dB fade dip).
    xf_rms = float(np.sqrt(np.mean(res.audio[: res.seam_frame] ** 2)))
    mid_rms = float(np.sqrt(np.mean(res.audio[res.seam_frame :] ** 2)))
    assert 0.80 * mid_rms <= xf_rms <= 1.20 * mid_rms


def test_seamless_slice_loop_aligns_periodic_drone_without_bulge_or_click() -> None:
    sr = 48000
    # 137 Hz harmonic drone with non-integer duration so naive looping would click badly.
    t = np.arange(int(0.837 * sr)) / sr
    drone = (
        0.45 * np.sin(2.0 * math.pi * 137.0 * t + 0.4)
        + 0.20 * np.sin(2.0 * math.pi * 274.0 * t + 1.1)
    ).astype(np.float32)
    stereo = np.column_stack([drone, drone])

    res = synthesize_sustain(
        stereo,
        sr,
        SustainParams(
            mode=MODE_SEAMLESS_SLICE,
            target_seconds=2.5,
            crossfade_ms=80.0,
        ),
    )

    assert res.is_loopable
    assert res.correlation > 0.92
    assert res.cycle_count >= 2

    # Check outer wrap continuity and flatness of envelope across crossfade (no +3 dB bulge).
    max_interior_diff = float(np.max(np.abs(np.diff(res.audio, axis=0))))
    wrap_diff = float(np.max(np.abs(res.audio[0] - res.audio[-1])))
    assert wrap_diff <= max_interior_diff * 1.15

    src_peak = float(np.max(np.abs(stereo)))
    assert 0.92 * src_peak <= res.peak_linear <= 1.06 * src_peak


def test_export_sustain_variants_persists_distinct_seeds_and_loads_back(tmp_path: Path) -> None:
    sr = 24000
    rng = np.random.default_rng(123)
    src = (rng.standard_normal((int(0.7 * sr), 2)) * 0.15).astype(np.float32)
    src_file = tmp_path / "fire torch.wav"
    sf.write(str(src_file), src, sr, subtype="PCM_24")

    loaded, loaded_sr, s0, s1 = load_source_segment(src_file, start_sec=0.05, end_sec=0.65)
    assert loaded_sr == sr
    assert pytest.approx(s1 - s0, abs=1e-3) == 0.60

    exported = export_sustain_variants(
        loaded,
        loaded_sr,
        SustainParams(mode=MODE_SEAMLESS_TEXTURE, target_seconds=1.5, seed=500),
        export_root=tmp_path / "exports",
        source_stem=src_file.stem,
        variant_count=3,
    )

    assert len(exported) == 3
    paths = [p for p, _ in exported]
    assert all(p.exists() and p.parent.name == "loop" for p in paths)
    assert len({p.name for p in paths}) == 3
    # Variant waveforms should differ because each receives a distinct deterministic seed.
    a0, _ = sf.read(str(paths[0]), always_2d=True, dtype="float32")
    a1, _ = sf.read(str(paths[1]), always_2d=True, dtype="float32")
    assert a0.shape == a1.shape == (int(1.5 * sr), 2)
    assert not np.allclose(a0, a1)
