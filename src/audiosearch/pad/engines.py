"""Four vectorized sample-playback engines and the 16-voice Round-Robin pool engine."""

from __future__ import annotations

import math

import numpy as np

from audiosearch.pad.kinematics import ControlBlock
from audiosearch.pad.models import (
    ENGINE_GRANULAR,
    ENGINE_PURE_ONESHOT,
    ENGINE_SCRUB,
    ENGINE_VARISPEED_LOOP,
    ENGINE_VARISPEED_SINGLE,
    PadSampleClip,
)


def catmull_rom_read(buf: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Vectorized 4-point Catmull-Rom cubic interpolation on stereo float32 ``(N, 2)``."""
    n_src = int(buf.shape[0])
    if n_src == 0 or positions.size == 0:
        return np.zeros((positions.size, 2), dtype=np.float32)
    if n_src < 4:
        idx_clamped = np.clip(np.round(positions).astype(np.int64), 0, n_src - 1)
        return np.ascontiguousarray(buf[idx_clamped], dtype=np.float32)

    pos = np.clip(positions, 0.0, float(n_src - 1.000001))
    idx1 = np.floor(pos).astype(np.int64)
    t = (pos - idx1).astype(np.float32)[:, np.newaxis]
    t2 = t * t
    t3 = t2 * t

    idx0 = np.maximum(idx1 - 1, 0)
    idx2 = np.minimum(idx1 + 1, n_src - 1)
    idx3 = np.minimum(idx1 + 2, n_src - 1)

    p0 = buf[idx0]
    p1 = buf[idx1]
    p2 = buf[idx2]
    p3 = buf[idx3]

    out = 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )
    return np.ascontiguousarray(out, dtype=np.float32)


class LayerEngineState:
    """Per-layer stateful multi-mode playback processor (zero file I/O, lock-free inside block)."""

    MAX_GRAINS = 32

    def __init__(self, sample_rate: int = 48000, *, seed: int = 2026) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self._rng = np.random.default_rng(seed)

        # Shared single/loop playhead
        self._pos = 0.0
        self._oneshot_playing = False

        # Spring scrub kinematics
        self._scrub_pos = 0.0
        self._scrub_vel = 0.0
        self._scrub_seeded = False

        # Pre-allocated granular pool state
        self._g_active = np.zeros(self.MAX_GRAINS, dtype=bool)
        self._g_pos = np.zeros(self.MAX_GRAINS, dtype=np.float64)
        self._g_step = np.ones(self.MAX_GRAINS, dtype=np.float64)
        self._g_age = np.zeros(self.MAX_GRAINS, dtype=np.int64)
        self._g_len = np.ones(self.MAX_GRAINS, dtype=np.int64)
        self._g_pan_l = np.ones(self.MAX_GRAINS, dtype=np.float32)
        self._g_pan_r = np.ones(self.MAX_GRAINS, dtype=np.float32)
        self._g_spawn_acc = 0.0

        self._last_mode = ""
        self._vis_norm_pos: float = -1.0
        self._vis_grains: tuple[float, ...] = ()

    def clear_visual_state(self) -> None:
        self._vis_norm_pos = -1.0
        self._vis_grains = ()

    @property
    def visual_state(self) -> tuple[float, tuple[float, ...]]:
        return self._vis_norm_pos, self._vis_grains

    def reset(self) -> None:
        self._pos = 0.0
        self._oneshot_playing = False
        self._scrub_pos = 0.0
        self._scrub_vel = 0.0
        self._scrub_seeded = False
        self._g_active.fill(False)
        self._g_spawn_acc = 0.0
        self.clear_visual_state()

    def set_sample_rate(self, sr: int) -> None:
        self.sample_rate = max(8000, int(sr))
        self.reset()

    def render_block(
        self,
        buf: np.ndarray,
        ctrl: ControlBlock,
        *,
        mode: str,
        pitch_offset_st: float = 0.0,
        pitch_range_st: float = 12.0,
        scrub_inertia: float = 0.35,
        grain_density: float = 24.0,
        grain_size_ms: float = 85.0,
        grain_spray: float = 0.12,
    ) -> np.ndarray:
        """Render ``len(ctrl.x)`` stereo float32 frames for ``buf`` under ``mode``."""
        n_out = int(ctrl.x.size)
        n_src = int(buf.shape[0])
        if n_src < 4 or n_out <= 0:
            return np.zeros((n_out, 2), dtype=np.float32)

        if mode != self._last_mode:
            self.reset()
            self._last_mode = mode

        if not ctrl.gate_active and not self._oneshot_playing:
            self._scrub_seeded = False
            self._g_active.fill(False)
            self.clear_visual_state()
            return np.zeros((n_out, 2), dtype=np.float32)

        base_ratio = 2.0 ** (float(pitch_offset_st) / 12.0)

        if mode == ENGINE_PURE_ONESHOT:
            out = self._render_oneshot(buf, ctrl, np.full(n_out, base_ratio, dtype=np.float64))
            return out

        if mode == ENGINE_VARISPEED_SINGLE:
            semi = (2.0 * ctrl.x.astype(np.float64) - 1.0) * float(pitch_range_st) + float(
                pitch_offset_st
            )
            steps = np.power(2.0, semi / 12.0)
            out = self._render_oneshot(buf, ctrl, steps)
            return out

        if mode == ENGINE_VARISPEED_LOOP:
            semi = (2.0 * ctrl.x.astype(np.float64) - 1.0) * float(pitch_range_st) + float(
                pitch_offset_st
            )
            steps = np.power(2.0, semi / 12.0)
            out = self._render_varispeed_loop(buf, ctrl, steps)
            return out * ctrl.gate_env[:, np.newaxis]

        if mode == ENGINE_SCRUB:
            out = self._render_spring_scrub(
                buf, ctrl, pitch_ratio=base_ratio, inertia=scrub_inertia
            )
            return out * ctrl.gate_env[:, np.newaxis]

        if mode == ENGINE_GRANULAR:
            out = self._render_granular(
                buf,
                ctrl,
                base_ratio=base_ratio,
                pitch_range_st=pitch_range_st,
                density=grain_density,
                grain_ms=grain_size_ms,
                spray=grain_spray,
            )
            return out * ctrl.gate_env[:, np.newaxis]

        return np.zeros((n_out, 2), dtype=np.float32)

    def _render_oneshot(
        self,
        buf: np.ndarray,
        ctrl: ControlBlock,
        steps: np.ndarray,
    ) -> np.ndarray:
        n_out = int(steps.size)
        n_src = int(buf.shape[0])
        if ctrl.gate_trigger:
            self._pos = 0.0
            self._oneshot_playing = True
        if not self._oneshot_playing:
            return np.zeros((n_out, 2), dtype=np.float32)

        cum = self._pos + np.cumsum(steps) - steps[0]
        self._pos = float(cum[-1] + steps[-1])

        valid_mask = cum < (n_src - 1)
        if not np.any(valid_mask):
            self._oneshot_playing = False
            self.clear_visual_state()
            return np.zeros((n_out, 2), dtype=np.float32)

        out = catmull_rom_read(buf, np.minimum(cum, float(n_src - 1.0001)))
        # Smooth 5 ms tail fade approaching end of clip to avoid cut clicks.
        tail_frames = max(8.0, min(0.005 * self.sample_rate, n_src * 0.25))
        rem = (n_src - 1.0) - cum
        tail_env = np.clip(rem / tail_frames, 0.0, 1.0).astype(np.float32)
        out *= (tail_env * ctrl.gate_env)[:, np.newaxis]
        if not bool(valid_mask[-1]):
            self._oneshot_playing = False
            self.clear_visual_state()
        else:
            self._vis_norm_pos = max(0.0, min(1.0, float(cum[-1]) / max(1, n_src - 1)))
            self._vis_grains = ()
        return out

    def _render_varispeed_loop(
        self,
        buf: np.ndarray,
        ctrl: ControlBlock,
        steps: np.ndarray,
    ) -> np.ndarray:
        n_src = int(buf.shape[0])
        if ctrl.gate_trigger:
            self._pos = 0.0

        # Dual-pointer equal-power boundary crossfade over n_xf samples:
        # Cycle span is L = n_src - n_xf, advancing through [n_xf, n_src).
        n_xf = min(max(16, int(round(0.012 * self.sample_rate))), n_src // 4)
        if n_xf < 8 or n_src < 32:
            raw_pos = (self._pos + np.cumsum(steps) - steps[0]) % max(1, n_src - 1)
            self._pos = float((raw_pos[-1] + steps[-1]) % max(1, n_src - 1))
            self._vis_norm_pos = max(0.0, min(1.0, self._pos / max(1, n_src - 1)))
            self._vis_grains = ()
            return catmull_rom_read(buf, raw_pos)

        cycle_span = float(n_src - n_xf)
        if self._pos < n_xf:
            phase = self._pos
            cum_raw = phase + np.cumsum(steps) - steps[0]
            # Initial pre-roll before entering steady cycle [n_xf, n_src)
            first_pass = cum_raw < n_src
            wrapped = n_xf + np.mod(np.maximum(0.0, cum_raw - n_xf), cycle_span)
            pos = np.where(first_pass, cum_raw, wrapped)
            next_raw = float(cum_raw[-1] + steps[-1])
            self._pos = (
                next_raw
                if next_raw < n_src
                else float(n_xf + math.fmod(next_raw - n_xf, cycle_span))
            )
        else:
            offset = self._pos - n_xf
            cum_off = offset + np.cumsum(steps) - steps[0]
            pos = n_xf + np.mod(cum_off, cycle_span)
            self._pos = float(n_xf + math.fmod(float(cum_off[-1] + steps[-1]), cycle_span))

        self._vis_norm_pos = max(0.0, min(1.0, float(pos[-1]) / max(1, n_src - 1)))
        self._vis_grains = ()
        primary = catmull_rom_read(buf, pos)
        xf_start = float(n_src - n_xf)
        in_xf = pos >= xf_start
        if not np.any(in_xf):
            return primary

        u = np.clip((pos - xf_start) / n_xf, 0.0, 1.0)
        theta = (0.5 * math.pi * u).astype(np.float32)[:, np.newaxis]
        secondary_pos = np.maximum(0.0, pos - cycle_span)
        secondary = catmull_rom_read(buf, secondary_pos)
        blended = np.cos(theta) * primary + np.sin(theta) * secondary
        return np.where(in_xf[:, np.newaxis], blended, primary).astype(np.float32, copy=False)

    def _render_spring_scrub(
        self,
        buf: np.ndarray,
        ctrl: ControlBlock,
        *,
        pitch_ratio: float,
        inertia: float,
    ) -> np.ndarray:
        n_out = int(ctrl.x.size)
        n_src = int(buf.shape[0])
        max_idx = float(n_src - 1)
        targets = ctrl.x.astype(np.float64) * max_idx

        if ctrl.gate_trigger or not self._scrub_seeded:
            self._scrub_pos = float(targets[0])
            self._scrub_vel = 0.0
            self._scrub_seeded = True

        # Critically damped spring: higher inertia -> lower natural frequency omega.
        norm_inertia = max(0.0, min(float(inertia), 1.0))
        omega = (92.0 * ((18.0 / 92.0) ** norm_inertia)) * max(0.5, min(pitch_ratio, 2.0))
        damp = 2.0 * omega

        # Sub-step integration every 16 samples (~0.33 ms at 48 kHz) then linearly interpolate.
        stride = 16
        n_steps = int(math.ceil(n_out / stride))
        dt_sub = stride / self.sample_rate
        p = self._scrub_pos
        v = self._scrub_vel

        positions = np.empty(n_out, dtype=np.float64)
        speeds = np.empty(n_out, dtype=np.float64)

        for s in range(n_steps):
            i0 = s * stride
            i1 = min(n_out, i0 + stride)
            span = i1 - i0
            dt = span / self.sample_rate if span != stride else dt_sub
            tgt = float(targets[i1 - 1])
            acc = (omega * omega) * (tgt - p) - damp * v
            v_next = v + acc * dt
            p_next = max(0.0, min(max_idx, p + v_next * dt))
            if p_next <= 0.0 or p_next >= max_idx:
                v_next = 0.0
            positions[i0:i1] = np.linspace(p, p_next, span, endpoint=True)
            speeds[i0:i1] = np.linspace(abs(v), abs(v_next), span, endpoint=True)
            p = p_next
            v = v_next

        self._scrub_pos = p
        self._scrub_vel = v
        self._vis_norm_pos = max(0.0, min(1.0, p / max(1.0, max_idx)))
        self._vis_grains = ()

        audio = catmull_rom_read(buf, positions)
        # Smooth velocity mute gate so stopping the cursor fades cleanly to digital silence.
        # Normal 1.0x playback speed equals `self.sample_rate` samples/sec.
        rel_rate = speeds / max(1.0, float(self.sample_rate))
        vel_gain = np.clip((rel_rate - 0.012) / 0.065, 0.0, 1.0).astype(np.float32)
        return audio * vel_gain[:, np.newaxis]

    def _render_granular(
        self,
        buf: np.ndarray,
        ctrl: ControlBlock,
        *,
        base_ratio: float,
        pitch_range_st: float,
        density: float,
        grain_ms: float,
        spray: float,
    ) -> np.ndarray:
        n_out = int(ctrl.x.size)
        n_src = int(buf.shape[0])
        eff_density = max(4.0, min(80.0, float(density) * (0.65 + 0.85 * float(np.mean(ctrl.z)))))
        g_frames = max(64, min(int(round(grain_ms * 0.001 * self.sample_rate)), max(64, n_src - 2)))
        if g_frames >= n_src:
            g_frames = max(16, n_src - 2)

        # Spawn grains uniformly across the block according to density.
        expected_spawns = (n_out / self.sample_rate) * eff_density + self._g_spawn_acc
        n_spawns = int(math.floor(expected_spawns))
        self._g_spawn_acc = expected_spawns - n_spawns

        if ctrl.gate_trigger and not np.any(self._g_active):
            n_spawns = max(1, n_spawns)

        center_norm = float(np.mean(ctrl.x))
        y_mean = float(np.mean(ctrl.y))
        for _ in range(min(n_spawns, 8)):
            free_slots = np.flatnonzero(~self._g_active)
            if free_slots.size == 0:
                break
            slot = int(free_slots[0])
            jitter = float(self._rng.uniform(-spray, spray))
            start_norm = max(0.0, min(1.0, center_norm + jitter))
            max_start = max(1, n_src - g_frames - 2)
            self._g_active[slot] = True
            self._g_pos[slot] = start_norm * max_start
            # Subtle pitch micro-detune + Y tilt for organic cloud width
            detune_st = float(self._rng.uniform(-0.35, 0.35)) + (y_mean - 0.5) * min(
                4.0, pitch_range_st * 0.25
            )
            self._g_step[slot] = base_ratio * (2.0 ** (detune_st / 12.0))
            self._g_age[slot] = 0
            self._g_len[slot] = g_frames
            pan = float(self._rng.uniform(-0.45, 0.45))
            angle = (pan + 1.0) * 0.25 * math.pi
            self._g_pan_l[slot] = float(math.cos(angle))
            self._g_pan_r[slot] = float(math.sin(angle))

        active_indices = np.flatnonzero(self._g_active)
        if active_indices.size == 0:
            self.clear_visual_state()
            return np.zeros((n_out, 2), dtype=np.float32)

        out = np.zeros((n_out, 2), dtype=np.float32)
        for slot in active_indices:
            rem_grain = int(self._g_len[slot] - self._g_age[slot])
            count = min(n_out, rem_grain)
            if count <= 0:
                self._g_active[slot] = False
                continue
            idx_local = np.arange(count, dtype=np.float64)
            pos = self._g_pos[slot] + idx_local * self._g_step[slot]
            if pos[0] >= n_src - 1:
                self._g_active[slot] = False
                continue
            samples = catmull_rom_read(buf, pos)
            ages = (self._g_age[slot] + idx_local) / max(1, int(self._g_len[slot]))
            win = (0.5 - 0.5 * np.cos(2.0 * math.pi * ages)).astype(np.float32)
            samples[:, 0] *= win * self._g_pan_l[slot]
            samples[:, 1] *= win * self._g_pan_r[slot]
            out[:count] += samples

            self._g_pos[slot] = float(pos[-1] + self._g_step[slot])
            self._g_age[slot] += count
            if self._g_age[slot] >= self._g_len[slot] or self._g_pos[slot] >= n_src - 1:
                self._g_active[slot] = False

        rem_active = np.flatnonzero(self._g_active)
        if rem_active.size > 0:
            denom = float(max(1, n_src - 1))
            self._vis_grains = tuple(
                max(0.0, min(1.0, float(self._g_pos[i]) / denom)) for i in rem_active[:8]
            )
            self._vis_norm_pos = center_norm
        else:
            self.clear_visual_state()
        norm_gain = 1.0 / math.sqrt(max(1.0, active_indices.size * 0.5))
        out *= float(norm_gain)
        return out


class SinglePoolEngine:
    """16-voice polyphonic Round-Robin pool triggered on press and cursor travel distance."""

    MAX_VOICES = 16

    def __init__(self, sample_rate: int = 48000, *, seed: int = 77) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self._rng = np.random.default_rng(seed)
        self._last_clip_idx = -1
        self._travel_acc = 0.0
        self._prev_xy: tuple[float, float] | None = None
        self.stride_distance = 0.14

        # Voice slots: [clip_ref, pos_float, step_float, gain_l, gain_r, clip_idx]
        self._voices: list[list[object]] = []
        self._trigger_seq: int = 0

    @property
    def last_triggered_idx(self) -> int:
        return self._last_clip_idx

    @property
    def trigger_seq(self) -> int:
        return self._trigger_seq

    def active_clip_positions(self) -> dict[int, float]:
        out: dict[int, float] = {}
        for voice in self._voices:
            v_buf = voice[0]
            if isinstance(v_buf, np.ndarray) and v_buf.shape[0] > 1:
                c_idx = int(voice[5])  # type: ignore[arg-type]
                pos = float(voice[1])  # type: ignore[arg-type]
                out[c_idx] = max(0.0, min(1.0, pos / float(v_buf.shape[0] - 1)))
        return out

    def reset(self) -> None:
        self._voices.clear()
        self._travel_acc = 0.0
        self._prev_xy = None

    def set_sample_rate(self, sr: int) -> None:
        self.sample_rate = max(8000, int(sr))
        self.reset()

    def _spawn_voice(
        self,
        clips: list[PadSampleClip],
        x_norm: float,
        speed_norm: float,
        *,
        pitch_range_st: float,
        reverse: bool,
    ) -> None:
        if not clips:
            return
        if len(clips) == 1:
            idx = 0
        else:
            candidates = [i for i in range(len(clips)) if i != self._last_clip_idx]
            idx = int(candidates[int(self._rng.integers(0, len(candidates)))])
        self._last_clip_idx = idx
        clip = clips[idx]
        buf = clip.audio[::-1] if reverse else clip.audio

        semi = (2.0 * x_norm - 1.0) * pitch_range_st + float(self._rng.uniform(-0.6, 0.6))
        step = 2.0 ** (semi / 12.0)
        vel_scale = 0.65 + 0.45 * speed_norm
        pan = float(self._rng.uniform(-0.35, 0.35))
        ang = (pan + 1.0) * 0.25 * math.pi
        gl = float(vel_scale * math.cos(ang))
        gr = float(vel_scale * math.sin(ang))

        if len(self._voices) >= self.MAX_VOICES:
            self._voices.pop(0)
        self._voices.append([buf, 0.0, step, gl, gr, idx])
        self._trigger_seq += 1

    def render_block(
        self,
        clips: list[PadSampleClip],
        ctrl: ControlBlock,
        *,
        pitch_range_st: float = 12.0,
        reverse: bool = False,
        polyphony: int = 16,
    ) -> np.ndarray:
        n_out = int(ctrl.x.size)
        if not clips or n_out <= 0:
            self._voices.clear()
            return np.zeros((n_out, 2), dtype=np.float32)

        max_poly = max(1, min(int(polyphony), self.MAX_VOICES))
        x_end = float(ctrl.x[-1])
        y_end = float(ctrl.y[-1])
        spd_mean = float(np.mean(ctrl.speed))

        if ctrl.gate_trigger:
            self._travel_acc = 0.0
            self._prev_xy = (x_end, y_end)
            self._spawn_voice(
                clips, x_end, max(0.35, spd_mean), pitch_range_st=pitch_range_st, reverse=reverse
            )
        elif ctrl.gate_active and self._prev_xy is not None:
            dist = math.hypot(x_end - self._prev_xy[0], y_end - self._prev_xy[1])
            self._prev_xy = (x_end, y_end)
            self._travel_acc += dist
            while self._travel_acc >= self.stride_distance:
                self._travel_acc -= self.stride_distance
                self._spawn_voice(
                    clips, x_end, spd_mean, pitch_range_st=pitch_range_st, reverse=reverse
                )
        elif not ctrl.gate_active:
            self._prev_xy = None
            self._travel_acc = 0.0

        while len(self._voices) > max_poly:
            self._voices.pop(0)

        if not self._voices:
            return np.zeros((n_out, 2), dtype=np.float32)

        out = np.zeros((n_out, 2), dtype=np.float32)
        survivors: list[list[object]] = []
        idx_arr = np.arange(n_out, dtype=np.float64)
        for voice in self._voices:
            v_buf = voice[0]
            assert isinstance(v_buf, np.ndarray)
            pos0 = float(voice[1])  # type: ignore[arg-type]
            step = float(voice[2])  # type: ignore[arg-type]
            gl = float(voice[3])  # type: ignore[arg-type]
            gr = float(voice[4])  # type: ignore[arg-type]
            n_src = int(v_buf.shape[0])

            positions = pos0 + idx_arr * step
            valid = positions < (n_src - 1)
            if not np.any(valid):
                continue
            count = int(np.count_nonzero(valid))
            chunk = catmull_rom_read(v_buf, positions[:count])
            tail_frames = max(8.0, min(0.005 * self.sample_rate, n_src * 0.25))
            tail_env = np.clip(((n_src - 1.0) - positions[:count]) / tail_frames, 0.0, 1.0).astype(
                np.float32
            )
            chunk[:, 0] *= tail_env * gl
            chunk[:, 1] *= tail_env * gr
            out[:count] += chunk
            next_pos = pos0 + n_out * step
            if count == n_out and next_pos < (n_src - 1):
                voice[1] = next_pos
                survivors.append(voice)

        self._voices = survivors
        return out
