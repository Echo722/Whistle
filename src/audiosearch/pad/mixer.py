"""8-layer / random-pool real-time mixer with stem taps and live capture."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from audiosearch.pad.engines import LayerEngineState, SinglePoolEngine
from audiosearch.pad.fx_rack import PadFxRack, clone_fx_configs
from audiosearch.pad.kinematics import KinematicsTracker, TrajectoryLooper
from audiosearch.pad.models import (
    ENGINE_FOLLOW,
    ENGINE_VARISPEED_LOOP,
    LAYER_MODE_POOL,
    LAYER_MODE_STACK,
    MAX_PAD_LAYERS,
    LayerSlotConfig,
    PadSampleClip,
    TrajectoryPoint,
)

MAX_LIVE_CAPTURE_SECONDS = 60.0


@dataclass(slots=True)
class PadPatchSnapshot:
    """Thread-safe immutable-audio snapshot of the entire Pad Lab state for offline bounce."""

    sample_rate: int
    global_engine: str
    layer_mode: str
    trigger_mode: str
    pitch_range_st: float
    scrub_inertia: float
    grain_density: float
    grain_size_ms: float
    grain_spray: float
    pool_polyphony: int
    pool_reverse: bool
    layers: list[LayerSlotConfig]
    pool_clips: list[PadSampleClip]
    fx_slots: list
    mono_fold: bool
    master_gain_db: float


@dataclass(slots=True)
class RawMultiTrackCapture:
    """Raw in-memory Master + frame-aligned active Layer Stems before unified auto-trim."""

    master: np.ndarray  # (frames, 2) float32
    stems: list[tuple[str, np.ndarray]]  # [(stem_tag, (frames, 2) float32), ...]
    sample_rate: int
    mono_fold: bool


class PadMixer:
    """Real-time multi-layer gesture mixer and live stem-tap recorder."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self._lock = threading.RLock()
        self.sample_rate = max(8000, int(sample_rate))
        self.global_engine: str = ENGINE_VARISPEED_LOOP
        self.layer_mode: str = LAYER_MODE_STACK
        self.pitch_range_st: float = 12.0
        self.scrub_inertia: float = 0.35
        self.grain_density: float = 24.0
        self.grain_size_ms: float = 85.0
        self.grain_spray: float = 0.12
        self.pool_polyphony: int = 16
        self.pool_reverse: bool = False

        self.kinematics = KinematicsTracker(self.sample_rate)
        self.looper = TrajectoryLooper()
        self.fx_rack = PadFxRack(self.sample_rate)

        self.layers: list[LayerSlotConfig] = [
            LayerSlotConfig(index=i) for i in range(MAX_PAD_LAYERS)
        ]
        self._layer_engines: list[LayerEngineState] = [
            LayerEngineState(self.sample_rate, seed=2026 + i * 31) for i in range(MAX_PAD_LAYERS)
        ]
        self.pool_clips: list[PadSampleClip] = []
        self._pool_engine = SinglePoolEngine(self.sample_rate)

        self._last_peak = 0.0

        # Live capture state
        self._capturing = False
        self._capture_stems = True
        self._cap_frames = 0
        self._cap_max_frames = int(MAX_LIVE_CAPTURE_SECONDS * self.sample_rate)
        self._cap_master_chunks: list[np.ndarray] = []
        self._cap_stem_chunks: dict[str, list[np.ndarray]] = {}
        self._cap_stem_order: list[str] = []

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def last_peak(self) -> float:
        return self._last_peak

    @property
    def is_capturing(self) -> bool:
        return self._capturing

    @property
    def captured_seconds(self) -> float:
        return self._cap_frames / max(1, self.sample_rate)

    def has_loaded_audio(self) -> bool:
        with self._lock:
            if self.layer_mode == LAYER_MODE_POOL:
                return bool(self.pool_clips)
            return any(slot.clip is not None for slot in self.layers)

    def active_layer_indices(self) -> list[int]:
        """Return indices of non-empty layers passing Mute / Solo rules."""
        any_solo = any(s.solo and s.clip is not None for s in self.layers)
        active: list[int] = []
        for idx, slot in enumerate(self.layers):
            if slot.clip is None:
                continue
            if any_solo:
                if slot.solo:
                    active.append(idx)
            elif not slot.muted:
                active.append(idx)
        return active

    def set_sample_rate(self, sr: int) -> None:
        new_sr = max(8000, int(sr))
        with self._lock:
            if new_sr == self.sample_rate:
                return
            self.sample_rate = new_sr
            self.kinematics.set_sample_rate(new_sr)
            self.fx_rack.set_sample_rate(new_sr)
            for eng in self._layer_engines:
                eng.set_sample_rate(new_sr)
            self._pool_engine.set_sample_rate(new_sr)
            self._cap_max_frames = int(MAX_LIVE_CAPTURE_SECONDS * new_sr)

    def set_layer_clip(self, index: int, clip: PadSampleClip | None) -> None:
        if not (0 <= index < MAX_PAD_LAYERS):
            return
        with self._lock:
            self.layers[index].clip = clip
            self._layer_engines[index].reset()

    def add_pool_clips(self, clips: list[PadSampleClip], *, replace_all: bool = False) -> None:
        with self._lock:
            if replace_all:
                self.pool_clips = list(clips[:32])
            else:
                remaining = max(0, 32 - len(self.pool_clips))
                self.pool_clips.extend(clips[:remaining])
            self._pool_engine.reset()

    def remove_pool_clip(self, index: int) -> None:
        with self._lock:
            if 0 <= index < len(self.pool_clips):
                self.pool_clips.pop(index)
                self._pool_engine.reset()

    def clear_pool_clips(self) -> None:
        with self._lock:
            self.pool_clips.clear()
            self._pool_engine.reset()

    def visual_telemetry(
        self,
    ) -> tuple[list[tuple[float, tuple[float, ...]]], dict[int, float], int, int]:
        """Return ``(layer_visuals, pool_clip_positions, last_pool_idx, pool_trigger_seq)``."""
        with self._lock:
            layer_vis = [eng.visual_state for eng in self._layer_engines]
            pool_pos = self._pool_engine.active_clip_positions()
            return (
                layer_vis,
                pool_pos,
                self._pool_engine.last_triggered_idx,
                self._pool_engine.trigger_seq,
            )

    def silence_immediately(self) -> None:
        with self._lock:
            self.looper.set_playing(False)
            self.kinematics.reset_state()
            for eng in self._layer_engines:
                eng.reset()
            self._pool_engine.reset()
            self.fx_rack.reset()
            self._last_peak = 0.0

    def snapshot_config(self) -> PadPatchSnapshot:
        with self._lock:
            copied_layers = [
                LayerSlotConfig(
                    index=s.index,
                    clip=s.clip,
                    engine_mode=s.engine_mode,
                    gain_db=float(s.gain_db),
                    pan=float(s.pan),
                    pitch_semitones=float(s.pitch_semitones),
                    reverse=bool(s.reverse),
                    muted=bool(s.muted),
                    solo=bool(s.solo),
                )
                for s in self.layers
            ]
            return PadPatchSnapshot(
                sample_rate=self.sample_rate,
                global_engine=self.global_engine,
                layer_mode=self.layer_mode,
                trigger_mode=self.kinematics.trigger_mode,
                pitch_range_st=float(self.pitch_range_st),
                scrub_inertia=float(self.scrub_inertia),
                grain_density=float(self.grain_density),
                grain_size_ms=float(self.grain_size_ms),
                grain_spray=float(self.grain_spray),
                pool_polyphony=int(self.pool_polyphony),
                pool_reverse=bool(self.pool_reverse),
                layers=copied_layers,
                pool_clips=list(self.pool_clips),
                fx_slots=clone_fx_configs(self.fx_rack.slots),
                mono_fold=bool(self.fx_rack.mono_fold),
                master_gain_db=float(self.fx_rack.master_gain_db),
            )

    def apply_snapshot(self, snap: PadPatchSnapshot) -> None:
        with self._lock:
            self.set_sample_rate(snap.sample_rate)
            self.global_engine = snap.global_engine
            self.layer_mode = snap.layer_mode
            self.kinematics.set_trigger_mode(snap.trigger_mode)
            self.pitch_range_st = snap.pitch_range_st
            self.scrub_inertia = snap.scrub_inertia
            self.grain_density = snap.grain_density
            self.grain_size_ms = snap.grain_size_ms
            self.grain_spray = snap.grain_spray
            self.pool_polyphony = snap.pool_polyphony
            self.pool_reverse = snap.pool_reverse
            self.layers = [
                LayerSlotConfig(
                    index=s.index,
                    clip=s.clip,
                    engine_mode=s.engine_mode,
                    gain_db=s.gain_db,
                    pan=s.pan,
                    pitch_semitones=s.pitch_semitones,
                    reverse=s.reverse,
                    muted=s.muted,
                    solo=s.solo,
                )
                for s in snap.layers
            ]
            self.pool_clips = list(snap.pool_clips)
            self.fx_rack.slots = clone_fx_configs(snap.fx_slots)
            self.fx_rack.mono_fold = snap.mono_fold
            self.fx_rack.master_gain_db = snap.master_gain_db

    # ----------------------------------------------------------------- Live capture
    def start_live_capture(self, *, capture_stems: bool = True) -> None:
        with self._lock:
            self._cap_master_chunks.clear()
            self._cap_stem_chunks.clear()
            self._cap_stem_order.clear()
            self._cap_frames = 0
            self._capture_stems = bool(capture_stems)
            self.fx_rack._stem_dsps.clear()
            if self._capture_stems:
                if self.layer_mode == LAYER_MODE_POOL:
                    if self.pool_clips:
                        self._cap_stem_order = ["Pool"]
                        self._cap_stem_chunks["Pool"] = []
                else:
                    for idx in self.active_layer_indices():
                        clip = self.layers[idx].clip
                        stem_name = Path(clip.name).stem if clip is not None else f"Layer{idx + 1}"
                        tag = f"L{idx + 1:02d}_{stem_name}"
                        self._cap_stem_order.append(tag)
                        self._cap_stem_chunks[tag] = []
            self._capturing = True

    def stop_live_capture(self) -> RawMultiTrackCapture | None:
        with self._lock:
            if not self._capturing and not self._cap_master_chunks:
                return None
            self._capturing = False
            if not self._cap_master_chunks or self._cap_frames <= 0:
                return None
            master = np.concatenate(self._cap_master_chunks, axis=0)
            stems: list[tuple[str, np.ndarray]] = []
            for tag in self._cap_stem_order:
                chunks = self._cap_stem_chunks.get(tag)
                if chunks:
                    stem_arr = np.concatenate(chunks, axis=0)
                    stems.append((tag, stem_arr))
            self._cap_master_chunks.clear()
            self._cap_stem_chunks.clear()
            self._cap_stem_order.clear()
            self._cap_frames = 0
            return RawMultiTrackCapture(
                master=master,
                stems=stems,
                sample_rate=self.sample_rate,
                mono_fold=bool(self.fx_rack.mono_fold),
            )

    # ----------------------------------------------------------------- Audio callback
    def process_block(
        self,
        frames: int,
        *,
        external_point: TrajectoryPoint | None = None,
        render_post_fx_stems: bool = False,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Render ``frames`` stereo samples and return ``(master_block, post_fx_stems_by_tag)``."""
        n = max(1, int(frames))
        with self._lock:
            dt_sec = n / self.sample_rate
            if external_point is not None:
                self.kinematics.update_pointer(
                    external_point.x,
                    external_point.y,
                    z=external_point.z,
                    pressed=external_point.gate,
                    timestamp_sec=external_point.t_sec,
                )
            elif self.looper.is_playing:
                pt = self.looper.advance(dt_sec)
                if pt is not None:
                    self.kinematics.update_pointer(
                        pt.x,
                        pt.y,
                        z=pt.z,
                        pressed=pt.gate,
                        timestamp_sec=pt.t_sec,
                    )

            ctrl = self.kinematics.next_block(n)
            dry_sum = np.zeros((n, 2), dtype=np.float32)
            stem_taps: dict[str, np.ndarray] = {}

            if self.layer_mode == LAYER_MODE_POOL:
                for eng in self._layer_engines:
                    eng.clear_visual_state()
                if self.pool_clips:
                    pool_audio = self._pool_engine.render_block(
                        self.pool_clips,
                        ctrl,
                        pitch_range_st=self.pitch_range_st,
                        reverse=self.pool_reverse,
                        polyphony=self.pool_polyphony,
                    )
                    dry_sum += pool_audio
                    stem_taps["Pool"] = pool_audio
            else:
                active_set = set(self.active_layer_indices())
                for idx, slot in enumerate(self.layers):
                    clip = slot.clip
                    if clip is None or idx not in active_set:
                        self._layer_engines[idx].clear_visual_state()
                        continue
                    eff_mode = (
                        self.global_engine
                        if slot.engine_mode == ENGINE_FOLLOW
                        else slot.engine_mode
                    )
                    buf = clip.audio[::-1] if slot.reverse else clip.audio
                    layer_raw = self._layer_engines[idx].render_block(
                        buf,
                        ctrl,
                        mode=eff_mode,
                        pitch_offset_st=slot.pitch_semitones,
                        pitch_range_st=self.pitch_range_st,
                        scrub_inertia=self.scrub_inertia,
                        grain_density=self.grain_density,
                        grain_size_ms=self.grain_size_ms,
                        grain_spray=self.grain_spray,
                    )
                    gain = 0.0 if slot.gain_db <= -48.0 else float(10.0 ** (slot.gain_db / 20.0))
                    pan = max(-1.0, min(float(slot.pan), 1.0))
                    ang = (pan + 1.0) * 0.25 * math.pi
                    gl = float(gain * math.cos(ang)) * math.sqrt(2.0)
                    gr = float(gain * math.sin(ang)) * math.sqrt(2.0)
                    layer_post = np.empty_like(layer_raw)
                    layer_post[:, 0] = layer_raw[:, 0] * gl
                    layer_post[:, 1] = layer_raw[:, 1] * gr

                    dry_sum += layer_post
                    tag = f"L{idx + 1:02d}_{Path(clip.name).stem}"
                    stem_taps[tag] = layer_post

            need_post_stems = bool(
                render_post_fx_stems or (self._capturing and self._capture_stems)
            )
            if need_post_stems:
                stem_inputs = dict(stem_taps)
                if self._capturing and self._capture_stems:
                    for tag in self._cap_stem_order:
                        if tag not in stem_inputs:
                            stem_inputs[tag] = np.zeros((n, 2), dtype=np.float32)
                master, out_stems = self.fx_rack.process_block_with_stems(
                    dry_sum, stem_inputs, ctrl
                )
            else:
                master = self.fx_rack.process_block(dry_sum, ctrl)
                out_stems = stem_taps

            self._last_peak = float(np.max(np.abs(master))) if master.size else 0.0

            if self._capturing:
                rem = self._cap_max_frames - self._cap_frames
                if rem > 0:
                    take_n = min(n, rem)
                    self._cap_master_chunks.append(master[:take_n].copy())
                    if self._capture_stems:
                        for tag in self._cap_stem_order:
                            tap = out_stems.get(tag)
                            if tap is not None:
                                self._cap_stem_chunks[tag].append(tap[:take_n].copy())
                            else:
                                self._cap_stem_chunks[tag].append(
                                    np.zeros((take_n, 2), dtype=np.float32)
                                )
                    self._cap_frames += take_n
                    if self._cap_frames >= self._cap_max_frames:
                        self._capturing = False

            return master, out_stems

    def pull_audio(self, frames: int) -> np.ndarray:
        """PortAudio callback adapter returning only the stereo master block."""
        master, _ = self.process_block(frames)
        return master
