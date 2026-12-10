"""Behavioral tests for XY Pad kinematics, 4 playback engines, FX rack, and aligned stem export."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf

from audiosearch.audition.sustain import (
    MODE_SEAMLESS_TEXTURE,
    SustainParams,
    synthesize_sustain,
)
from audiosearch.pad import (
    ENGINE_GRANULAR,
    ENGINE_PURE_ONESHOT,
    ENGINE_SCRUB,
    ENGINE_VARISPEED_LOOP,
    LAYER_MODE_POOL,
    MOD_SPEED,
    MOD_Y,
    ModRoute,
    PadMixer,
    TrajectoryPoint,
    bounce_trajectory_raw,
    make_pad_clip_from_buffer,
    write_pad_export_bundle,
)


def _sine_clip(sr: int, freq_hz: float, dur_sec: float, name: str):
    t = np.arange(int(dur_sec * sr)) / sr
    sig = (0.35 * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    stereo = np.column_stack([sig, sig * 0.9])
    return make_pad_clip_from_buffer(stereo, sr, sr, name=name, from_sustain=True)


def test_asymmetric_velocity_envelope_fast_attack_and_slow_release() -> None:
    mixer = PadMixer(48000)
    k = mixer.kinematics
    k.update_pointer(0.1, 0.1, pressed=True, timestamp_sec=0.0)
    k.next_block(256)
    # Fast whip across diagonal in 25 ms
    k.update_pointer(0.9, 0.9, pressed=True, timestamp_sec=0.025)
    b_fast = k.next_block(512)
    peak_spd = float(np.max(b_fast.speed))
    assert peak_spd > 0.55

    # Stop moving cursor while still holding button: release should decay gradually, not in 10ms.
    b_hold1 = k.next_block(512)
    assert 0.15 < float(np.mean(b_hold1.speed)) < peak_spd

    # After ~750 ms (>3x 220ms release tau) idle, speed decays cleanly below 5%.
    for _ in range(70):
        b_idle = k.next_block(512)
    assert float(np.max(b_idle.speed)) < 0.05


def test_four_engines_and_scrub_parked_silence() -> None:
    sr = 48000
    mixer = PadMixer(sr)
    clip = _sine_clip(sr, 260.0, 0.6, "blade.wav")
    mixer.set_layer_clip(0, clip)

    # 1. Varispeed loop produces continuous audio across multiple blocks without NaNs.
    mixer.global_engine = ENGINE_VARISPEED_LOOP
    mixer.kinematics.update_pointer(0.75, 0.85, pressed=True, timestamp_sec=0.0)
    chunks = [mixer.pull_audio(512) for _ in range(80)]
    varispeed_out = np.concatenate(chunks, axis=0)
    assert np.isfinite(varispeed_out).all()
    assert float(np.sqrt(np.mean(varispeed_out * varispeed_out))) > 0.05

    # 2. Bi-directional Scrub produces audio while moving (including reverse) and mutes when parked.
    mixer.global_engine = ENGINE_SCRUB
    mixer.kinematics.update_pointer(0.1, 0.8, pressed=True, timestamp_sec=1.0)
    mixer.pull_audio(512)
    # Sweep right then sweep left (reverse scrub)
    active_blocks = []
    for i in range(1, 16):
        x_pos = 0.1 + 0.05 * i if i <= 8 else 0.9 - 0.08 * (i - 8)
        mixer.kinematics.update_pointer(x_pos, 0.8, pressed=True, timestamp_sec=1.0 + i * 0.012)
        active_blocks.append(mixer.pull_audio(512))
    scrub_moving = np.concatenate(active_blocks, axis=0)
    assert float(np.max(np.abs(scrub_moving))) > 0.08

    # Park cursor at fixed X: spring settles and velocity gate fades to silence.
    for _ in range(60):
        parked = mixer.pull_audio(512)
    assert float(np.max(np.abs(parked))) < 1e-4

    # 3. Granular Cloud sustains even when cursor is parked!
    mixer.global_engine = ENGINE_GRANULAR
    mixer.kinematics.update_pointer(0.5, 0.8, z=0.8, pressed=True, timestamp_sec=3.0)
    gran_out = np.concatenate([mixer.pull_audio(512) for _ in range(30)], axis=0)
    assert float(np.sqrt(np.mean(gran_out * gran_out))) > 0.03


def test_single_random_pool_round_robin_and_sustain_to_pad_pipe() -> None:
    sr = 24000
    rng = np.random.default_rng(11)
    raw_noise = (rng.standard_normal((int(0.4 * sr), 2)) * 0.2).astype(np.float32)
    sustain_res = synthesize_sustain(
        raw_noise,
        sr,
        SustainParams(mode=MODE_SEAMLESS_TEXTURE, target_seconds=1.6, grain_ms=100.0),
    )
    seamless_clip = make_pad_clip_from_buffer(
        sustain_res.audio,
        sustain_res.sample_rate,
        sr,
        name="wind_seamless",
        from_sustain=True,
    )
    assert seamless_clip.from_sustain
    assert seamless_clip.frames == int(1.6 * sr)

    mixer = PadMixer(sr)
    mixer.layer_mode = LAYER_MODE_POOL
    c1 = _sine_clip(sr, 220.0, 0.25, "stone1.wav")
    c2 = _sine_clip(sr, 440.0, 0.25, "stone2.wav")
    c3 = _sine_clip(sr, 660.0, 0.25, "stone3.wav")
    mixer.add_pool_clips([c1, c2, c3], replace_all=True)

    mixer.kinematics.update_pointer(0.2, 0.7, pressed=True, timestamp_sec=0.0)
    out1 = mixer.pull_audio(512)
    # Move across stride distance to spawn additional polyphonic voices
    mixer.kinematics.update_pointer(0.8, 0.7, pressed=True, timestamp_sec=0.03)
    out2 = mixer.pull_audio(512)
    assert float(np.max(np.abs(out1))) > 0.05
    assert float(np.max(np.abs(out2))) > 0.05


def test_trajectory_bounce_and_stems_are_100_percent_frame_aligned(tmp_path: Path) -> None:
    sr = 48000
    mixer = PadMixer(sr)

    # Layer 1: Pure One-Shot transient punch (0.20s)
    l1_clip = _sine_clip(sr, 110.0, 0.20, "impact_punch.wav")
    # Layer 2: Delayed-onset wind clip (first 0.30s silent, then 0.50s tone!)
    # Unified Auto-Trim MUST NOT strip Layer 2's leading 0.30s relative to Layer 1!
    t2 = np.arange(int(0.80 * sr)) / sr
    delayed_sig = np.zeros_like(t2, dtype=np.float32)
    onset_frame = int(0.30 * sr)
    delayed_sig[onset_frame:] = (0.30 * np.sin(2.0 * math.pi * 520.0 * t2[onset_frame:])).astype(
        np.float32
    )
    l2_clip = make_pad_clip_from_buffer(
        np.column_stack([delayed_sig, delayed_sig]),
        sr,
        sr,
        name="late_whoosh.wav",
        from_sustain=True,
    )

    mixer.set_layer_clip(0, l1_clip)
    mixer.layers[0].engine_mode = ENGINE_PURE_ONESHOT
    mixer.set_layer_clip(1, l2_clip)
    mixer.layers[1].engine_mode = ENGINE_VARISPEED_LOOP

    # Enable Filter (Y->Cutoff), Tremolo, Clipper (Speed->Drive), and Mono fold on Master
    mixer.fx_rack.slots[0].enabled = True
    mixer.fx_rack.slots[0].mod1 = ModRoute(MOD_Y, "cutoff", 0.8)
    mixer.fx_rack.slots[1].enabled = True
    mixer.fx_rack.slots[2].enabled = True
    mixer.fx_rack.slots[2].mod1 = ModRoute(MOD_SPEED, "drive", 0.7)
    mixer.fx_rack.mono_fold = True

    traj = [
        TrajectoryPoint(
            0.00, 0.30, 0.25, 0.5, False
        ),  # leading idle silence (should be trimmed equally)
        TrajectoryPoint(0.15, 0.30, 0.25, 0.5, True),  # trigger starts at 0.15s!
        TrajectoryPoint(0.45, 0.75, 0.90, 0.6, True),
        TrajectoryPoint(0.85, 0.50, 0.60, 0.5, True),
        TrajectoryPoint(0.95, 0.50, 0.60, 0.5, False),
    ]

    snap = mixer.snapshot_config()
    raw = bounce_trajectory_raw(snap, traj, loops=1, capture_stems=True)
    bundle = write_pad_export_bundle(
        raw,
        export_root=tmp_path / "exports",
        prefix="sword fire",
        export_stems=True,
        auto_trim=True,
    )

    assert bundle.master_path.exists()
    assert bundle.master_path.name == "sword_fire_001.wav"
    assert len(bundle.stem_paths) == 2

    m_info = sf.info(str(bundle.master_path))
    assert m_info.channels == 1  # mono_fold=True writes true mono master WAV!

    s1_path = bundle.stem_paths[0][1]
    s2_path = bundle.stem_paths[1][1]
    s1_audio, _ = sf.read(str(s1_path), always_2d=True, dtype="float32")
    s2_audio, _ = sf.read(str(s2_path), always_2d=True, dtype="float32")

    # CRITICAL: Master and every Stem must have 100% identical frame counts!
    assert m_info.frames == s1_audio.shape[0] == s2_audio.shape[0] == bundle.frame_count

    # And Layer 2's relative delay (~0.30s after Layer 1's onset) MUST be preserved intact!
    s1_first = int(np.flatnonzero(np.max(np.abs(s1_audio), axis=1) > 0.02)[0])
    s2_first = int(np.flatnonzero(np.max(np.abs(s2_audio), axis=1) > 0.02)[0])
    assert (s2_first - s1_first) >= int(0.18 * sr)


def test_live_capture_exports_aligned_master_and_stems(tmp_path: Path) -> None:
    sr = 24000
    mixer = PadMixer(sr)
    mixer.set_layer_clip(0, _sine_clip(sr, 300.0, 0.5, "layerA.wav"))
    mixer.set_layer_clip(2, _sine_clip(sr, 500.0, 0.5, "layerC.wav"))

    mixer.start_live_capture(capture_stems=True)
    mixer.kinematics.update_pointer(0.5, 0.8, pressed=True, timestamp_sec=0.0)
    for i in range(20):
        mixer.kinematics.update_pointer(0.5 + 0.01 * i, 0.8, pressed=True, timestamp_sec=i * 0.02)
        mixer.pull_audio(512)
    raw = mixer.stop_live_capture()
    assert raw is not None

    bundle = write_pad_export_bundle(
        raw,
        export_root=tmp_path / "exports",
        prefix="live_whoosh",
        export_stems=True,
        auto_trim=True,
    )
    assert len(bundle.stem_paths) == 2
    for _label, sp in bundle.stem_paths:
        assert sf.info(str(sp)).frames == sf.info(str(bundle.master_path)).frames


def test_master_matches_single_stem_when_fx_bypassed_and_limits_hot_peaks() -> None:
    """When all FX slots are bypassed, Master and a single 0 dB stem must be unity-identical."""
    sr = 24000
    mixer = PadMixer(sr)
    for slot in mixer.fx_rack.slots:
        slot.enabled = False
    mixer.set_layer_clip(0, _sine_clip(sr, 360.0, 0.6, "clean.wav"))

    mixer.kinematics.update_pointer(0.5, 0.5, pressed=True, timestamp_sec=0.0)
    master_blk, stems = mixer.process_block(1024)
    stem_blk = next(iter(stems.values()))
    assert np.allclose(master_blk, stem_blk, atol=1e-6)

    # Hot +12 dB layer signal exceeding -0.3 dBFS is transparently clamped to <= -0.3 dBFS
    mixer.layers[0].gain_db = 12.0
    hot_master, _ = mixer.process_block(1024)
    assert float(np.max(np.abs(hot_master))) <= float(10.0 ** (-0.3 / 20.0)) + 1e-4


def test_post_fx_stems_match_master_for_single_and_multilayer_with_all_fx(
    tmp_path: Path,
) -> None:
    """Post-FX stems must carry gesture FX so 1-layer === Master and N-layer sum ~= Master."""
    sr = 24000
    pts = [
        TrajectoryPoint(0.0, 0.2, 0.15, 0.5, True),
        TrajectoryPoint(0.25, 0.85, 0.92, 0.8, True),
        TrajectoryPoint(0.50, 0.4, 0.30, 0.4, False),
    ]

    # Case A: 1 Layer with ALL 4 FX slots enabled (Filter + Tremolo + Clipper + Space)
    m1 = PadMixer(sr)
    m1.set_layer_clip(0, _sine_clip(sr, 280.0, 0.7, "solo_layer.wav"))
    for slot in m1.fx_rack.slots:
        slot.enabled = True
    raw1 = bounce_trajectory_raw(m1.snapshot_config(), pts, loops=1, capture_stems=True)
    b1 = write_pad_export_bundle(
        raw1,
        export_root=tmp_path / "exp1",
        prefix="solo_fx",
        export_stems=True,
        auto_trim=True,
    )
    master1, _ = sf.read(str(b1.master_path), always_2d=True, dtype="float32")
    stem1, _ = sf.read(str(b1.stem_paths[0][1]), always_2d=True, dtype="float32")
    assert master1.shape == stem1.shape
    assert float(np.max(np.abs(master1 - stem1))) < 1e-4

    # Case B: 2 Layers with Tremolo + +12dB Clipper + Space + Limiter -> exact algebraic null!
    m2 = PadMixer(sr)
    m2.set_layer_clip(0, _sine_clip(sr, 220.0, 0.7, "low.wav"))
    m2.set_layer_clip(1, _sine_clip(sr, 550.0, 0.7, "high.wav"))
    m2.layers[0].gain_db = 4.0
    m2.layers[1].gain_db = 4.0
    for slot in m2.fx_rack.slots:
        slot.enabled = slot.kind in ("tremolo", "clipper", "space")
        if slot.kind == "clipper":
            slot.params["drive"] = 0.5  # +12 dB drive
    raw2 = bounce_trajectory_raw(m2.snapshot_config(), pts, loops=1, capture_stems=True)
    b2 = write_pad_export_bundle(
        raw2,
        export_root=tmp_path / "exp2",
        prefix="multi_nonlinear",
        export_stems=True,
        auto_trim=True,
    )
    master2, _ = sf.read(str(b2.master_path), always_2d=True, dtype="float32")
    s2_a, _ = sf.read(str(b2.stem_paths[0][1]), always_2d=True, dtype="float32")
    s2_b, _ = sf.read(str(b2.stem_paths[1][1]), always_2d=True, dtype="float32")
    assert float(np.max(np.abs(master2 - (s2_a + s2_b)))) < 1e-4

    # Case C: 2 Layers Live Capture with ALL 4 FX enabled (including LadderFilter Y sweep)
    m3 = PadMixer(sr)
    m3.set_layer_clip(0, _sine_clip(sr, 240.0, 0.7, "l1.wav"))
    m3.set_layer_clip(1, _sine_clip(sr, 480.0, 0.7, "l2.wav"))
    for slot in m3.fx_rack.slots:
        slot.enabled = True
    m3.start_live_capture(capture_stems=True)
    for i in range(18):
        u = i / 17.0
        m3.kinematics.update_pointer(
            0.2 + 0.6 * u, 0.1 + 0.85 * u, pressed=True, timestamp_sec=i * 0.02
        )
        m3.pull_audio(512)
    raw3 = m3.stop_live_capture()
    assert raw3 is not None
    sum_stems3 = raw3.stems[0][1] + raw3.stems[1][1]
    corr = float(np.corrcoef(raw3.master[:, 0], sum_stems3[:, 0])[0, 1])
    assert corr > 0.995
