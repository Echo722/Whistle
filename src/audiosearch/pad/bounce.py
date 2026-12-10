"""Offline trajectory bounce, unified frame-accurate auto-trim, and Master + Stem WAV export."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import soundfile as sf

from audiosearch.pad.kinematics import TrajectoryLooper
from audiosearch.pad.mixer import PadMixer, PadPatchSnapshot, RawMultiTrackCapture
from audiosearch.pad.models import (
    LAYER_MODE_POOL,
    PAD_EXPORT_SUBDIR,
    PadExportBundle,
    TrajectoryPoint,
)

BOUNCE_BLOCK_FRAMES = 128


def _clean_stem(raw: str, fallback: str = "pad") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(raw or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._ ")
    return cleaned[:48] if cleaned else fallback


def _allocate_pad_sequence(pad_dir: Path, prefix: str) -> int:
    if not pad_dir.exists():
        return 1
    pat = re.compile(rf"^{re.escape(prefix)}_(\d{{3}})(?:_.*)?\.wav$", re.IGNORECASE)
    highest = 0
    for item in pad_dir.iterdir():
        if not item.is_file():
            continue
        m = pat.match(item.name)
        if m:
            highest = max(highest, int(m.group(1)))
    return highest + 1


def unified_auto_trim(
    master: np.ndarray,
    stems: list[tuple[str, np.ndarray]],
    sample_rate: int,
    *,
    threshold_db: float = -60.0,
) -> tuple[np.ndarray, list[tuple[str, np.ndarray]]]:
    """Trim leading/trailing silence using ONE shared ``[start, end)`` across Master and Stems."""
    n = int(master.shape[0])
    if n <= 64:
        return master, stems

    thresh = float(10.0 ** (threshold_db / 20.0))
    joint_env = np.max(np.abs(master), axis=1)
    for _tag, s_arr in stems:
        if s_arr.shape[0] == n:
            joint_env = np.maximum(joint_env, np.max(np.abs(s_arr), axis=1))

    active = np.flatnonzero(joint_env >= thresh)
    if active.size == 0:
        # Keep a tiny valid silent clip rather than writing a 0-byte WAV.
        keep = min(n, max(64, int(round(0.05 * sample_rate))))
        return master[:keep], [(t, s[:keep]) for t, s in stems]

    pre_roll = max(4, int(round(0.002 * sample_rate)))
    post_roll = max(16, int(round(0.008 * sample_rate)))
    t0 = max(0, int(active[0]) - pre_roll)
    t1 = min(n, int(active[-1]) + 1 + post_roll)
    if t1 - t0 < 32:
        t1 = min(n, t0 + 32)

    fade_len = min(max(4, int(round(0.005 * sample_rate))), (t1 - t0) // 4)
    tail_ramp = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)[:, np.newaxis]

    def _slice_and_fade(arr: np.ndarray) -> np.ndarray:
        sliced = np.ascontiguousarray(arr[t0:t1].copy(), dtype=np.float32)
        if fade_len > 1 and sliced.shape[0] >= fade_len:
            sliced[-fade_len:] *= tail_ramp
        return sliced

    trimmed_master = _slice_and_fade(master)
    trimmed_stems = [(tag, _slice_and_fade(s_arr)) for tag, s_arr in stems]
    return trimmed_master, trimmed_stems


def bounce_trajectory_raw(
    snapshot: PadPatchSnapshot,
    points: list[TrajectoryPoint],
    *,
    loops: int = 1,
    capture_stems: bool = True,
) -> RawMultiTrackCapture:
    """Deterministically render ``loops`` passes of ``points`` offline in 128-frame steps."""
    looper = TrajectoryLooper()
    looper.load_points(points)
    if not looper.has_trajectory:
        raise ValueError("尚未录制有效手势轨迹（请先录制一段轨迹，或使用实时内录）")

    mixer = PadMixer(snapshot.sample_rate)
    mixer.apply_snapshot(snapshot)
    sr = snapshot.sample_rate

    pass_count = max(1, min(int(loops), 8))
    traj_dur = looper.duration_sec * pass_count
    # Add tail drain if Space reverb/delay is enabled, else short gate-release drain.
    space_on = any(s.kind == "space" and s.enabled and s.wet > 0.01 for s in snapshot.fx_slots)
    tail_sec = 0.85 if space_on else 0.08
    total_frames = max(BOUNCE_BLOCK_FRAMES, int(round((traj_dur + tail_sec) * sr)))

    stem_order: list[str] = []
    if capture_stems:
        if snapshot.layer_mode == LAYER_MODE_POOL:
            if snapshot.pool_clips:
                stem_order.append("Pool")
        else:
            for idx in mixer.active_layer_indices():
                clip = snapshot.layers[idx].clip
                stem_name = Path(clip.name).stem if clip is not None else f"Layer{idx + 1}"
                stem_order.append(f"L{idx + 1:02d}_{stem_name}")

    master_chunks: list[np.ndarray] = []
    stem_chunks: dict[str, list[np.ndarray]] = {tag: [] for tag in stem_order}

    single_dur = looper.duration_sec
    rendered = 0
    while rendered < total_frames:
        block_n = min(BOUNCE_BLOCK_FRAMES, total_frames - rendered)
        t_cur = rendered / sr
        if t_cur < traj_dur:
            sample_t = (t_cur % single_dur) if pass_count > 1 else min(t_cur, single_dur)
            pt = looper.sample_at(sample_t)
            ext_pt = TrajectoryPoint(t_sec=t_cur, x=pt.x, y=pt.y, z=pt.z, gate=pt.gate)
        else:
            last = looper.points[-1]
            ext_pt = TrajectoryPoint(t_sec=t_cur, x=last.x, y=last.y, z=last.z, gate=False)

        m_blk, taps = mixer.process_block(
            block_n,
            external_point=ext_pt,
            render_post_fx_stems=capture_stems,
        )
        master_chunks.append(m_blk)
        if capture_stems:
            for tag in stem_order:
                tap = taps.get(tag)
                if tap is not None:
                    stem_chunks[tag].append(tap)
                else:
                    stem_chunks[tag].append(np.zeros((block_n, 2), dtype=np.float32))
        rendered += block_n

    master_full = np.concatenate(master_chunks, axis=0)
    stems_full = [(tag, np.concatenate(stem_chunks[tag], axis=0)) for tag in stem_order]
    return RawMultiTrackCapture(
        master=master_full,
        stems=stems_full,
        sample_rate=sr,
        mono_fold=snapshot.mono_fold,
    )


def write_pad_export_bundle(
    capture: RawMultiTrackCapture,
    *,
    export_root: Path,
    prefix: str,
    export_stems: bool = True,
    auto_trim: bool = True,
) -> PadExportBundle:
    """Write 24-bit Master WAV + optional aligned Layer Stem WAVs under ``export_root / 'pad'``."""
    sr = int(capture.sample_rate)
    master = capture.master
    stems = list(capture.stems) if export_stems else []

    if auto_trim:
        master, stems = unified_auto_trim(master, stems, sr)

    pad_dir = (Path(export_root) / PAD_EXPORT_SUBDIR).expanduser().resolve()
    pad_dir.mkdir(parents=True, exist_ok=True)
    clean_prefix = _clean_stem(prefix, fallback="pad_take")
    seq = _allocate_pad_sequence(pad_dir, clean_prefix)
    base_name = f"{clean_prefix}_{seq:03d}"

    master_path = pad_dir / f"{base_name}.wav"
    if capture.mono_fold:
        master_to_write = np.ascontiguousarray(
            0.5 * (master[:, 0] + master[:, 1]), dtype=np.float32
        )
    else:
        master_to_write = master
    sf.write(str(master_path), master_to_write, sr, subtype="PCM_24", format="WAV")

    written_stems: list[tuple[str, Path]] = []
    for raw_tag, stem_audio in stems:
        clean_tag = _clean_stem(raw_tag, fallback="stem")
        stem_path = pad_dir / f"{base_name}_{clean_tag}.wav"
        if capture.mono_fold:
            stem_to_write = np.ascontiguousarray(
                0.5 * (stem_audio[:, 0] + stem_audio[:, 1]), dtype=np.float32
            )
        else:
            stem_to_write = stem_audio
        stem_clipped = np.clip(stem_to_write, -0.995, 0.995)
        sf.write(str(stem_path), stem_clipped, sr, subtype="PCM_24", format="WAV")
        written_stems.append((clean_tag, stem_path))

    peak = float(np.max(np.abs(master))) if master.size else 0.0
    return PadExportBundle(
        master_path=master_path,
        stem_paths=written_stems,
        duration_sec=master.shape[0] / max(1, sr),
        sample_rate=sr,
        frame_count=int(master.shape[0]),
        peak_linear=peak,
        mono_master=bool(capture.mono_fold),
        master_preview=master,
    )
