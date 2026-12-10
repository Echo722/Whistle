"""Gesture kinematics, asymmetric velocity envelope, and trajectory looper."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from audiosearch.pad.models import (
    MOD_NONE,
    MOD_SPEED,
    MOD_X,
    MOD_Y,
    MOD_Z,
    TRIGGER_GATE,
    TRIGGER_HOVER,
    TRIGGER_LATCH,
    TrajectoryPoint,
)


@dataclass(slots=True)
class ControlBlock:
    """Sample-accurate smoothed control curves for one audio callback block."""

    x: np.ndarray  # float32 (frames,)
    y: np.ndarray  # float32 (frames,)
    z: np.ndarray  # float32 (frames,)
    speed: np.ndarray  # float32 (frames,)
    gate_env: np.ndarray  # float32 (frames,)
    gate_trigger: bool  # True when gate transitioned False -> True entering this block
    gate_active: bool  # True while gate is held or release envelope > 0

    def mod_curve(self, source: str) -> np.ndarray | None:
        if source == MOD_X:
            return self.x
        if source == MOD_Y:
            return self.y
        if source == MOD_Z:
            return self.z
        if source == MOD_SPEED:
            return self.speed
        return None

    def mod_scalar(self, source: str) -> float:
        if source == MOD_NONE:
            return 0.0
        curve = self.mod_curve(source)
        if curve is None or curve.size == 0:
            return 0.0
        return float(np.mean(curve))


class KinematicsTracker:
    """Convert raw pointer updates into smoothed X/Y/Z, fast-attack/slow-release Speed, and Gate."""

    def __init__(
        self,
        sample_rate: int = 48000,
        *,
        ref_velocity: float = 2.4,
        speed_attack_sec: float = 0.008,
        speed_release_sec: float = 0.220,
        gate_attack_sec: float = 0.005,
        gate_release_sec: float = 0.035,
    ) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self.ref_velocity = max(0.2, float(ref_velocity))
        self.speed_attack_sec = max(0.001, float(speed_attack_sec))
        self.speed_release_sec = max(0.010, float(speed_release_sec))
        self.gate_attack_sec = max(0.001, float(gate_attack_sec))
        self.gate_release_sec = max(0.005, float(gate_release_sec))
        self.trigger_mode: str = TRIGGER_GATE

        self._target_x = 0.5
        self._target_y = 0.5
        self._target_z = 0.5
        self._raw_speed = 0.0
        self._has_fresh_move = False
        self._pointer_down = False
        self._hover_inside = False
        self._latched = False

        self._cur_x = 0.5
        self._cur_y = 0.5
        self._cur_z = 0.5
        self._cur_speed = 0.0
        self._cur_gate_env = 0.0
        self._prev_effective_gate = False
        self._pending_retrigger = False
        self._last_input_t: float | None = None

    def reset_state(self) -> None:
        self._raw_speed = 0.0
        self._has_fresh_move = False
        self._cur_speed = 0.0
        self._cur_gate_env = 0.0
        self._pointer_down = False
        self._hover_inside = False
        self._latched = False
        self._prev_effective_gate = False
        self._pending_retrigger = False
        self._last_input_t = None

    def set_sample_rate(self, sample_rate: int) -> None:
        self.sample_rate = max(8000, int(sample_rate))

    def set_trigger_mode(self, mode: str) -> None:
        self.trigger_mode = mode
        if mode != TRIGGER_LATCH:
            self._latched = False

    def release_latch(self) -> None:
        self._latched = False
        self._pointer_down = False
        self._hover_inside = False
        self._raw_speed = 0.0

    @property
    def current_readout(self) -> tuple[float, float, float, float, bool]:
        return (
            self._cur_x,
            self._cur_y,
            self._cur_z,
            self._cur_speed,
            self.effective_gate,
        )

    @property
    def effective_gate(self) -> bool:
        if self.trigger_mode == TRIGGER_LATCH:
            return self._pointer_down or self._latched
        if self.trigger_mode == TRIGGER_HOVER:
            return self._pointer_down or self._hover_inside
        return self._pointer_down

    def update_pointer(
        self,
        x: float,
        y: float,
        *,
        z: float | None = None,
        pressed: bool | None = None,
        hover_inside: bool | None = None,
        timestamp_sec: float | None = None,
    ) -> None:
        nx = max(0.0, min(float(x), 1.0))
        ny = max(0.0, min(float(y), 1.0))
        if z is not None:
            self._target_z = max(0.0, min(float(z), 1.0))

        was_gate = self.effective_gate
        if pressed is not None:
            if pressed and not self._pointer_down:
                self._latched = True
                # Snap position immediately on fresh touch so there is no sweep from old corner.
                self._cur_x = nx
                self._cur_y = ny
                self._last_input_t = timestamp_sec
                self._raw_speed = 0.0
            self._pointer_down = bool(pressed)
        if hover_inside is not None:
            if hover_inside and not self._hover_inside and not self._pointer_down:
                self._cur_x = nx
                self._cur_y = ny
                self._last_input_t = timestamp_sec
            self._hover_inside = bool(hover_inside)

        if timestamp_sec is not None and self._last_input_t is not None:
            dt = timestamp_sec - self._last_input_t
            if 1e-4 < dt < 0.25:
                dist = float(np.hypot(nx - self._target_x, ny - self._target_y))
                inst_v = min(1.0, (dist / dt) / self.ref_velocity)
                self._raw_speed = inst_v
                self._has_fresh_move = dist > 1e-6
            elif dt >= 0.25:
                self._raw_speed = 0.0
                self._has_fresh_move = False
        self._last_input_t = timestamp_sec

        self._target_x = nx
        self._target_y = ny
        now_gate = self.effective_gate
        if now_gate and not was_gate:
            self._pending_retrigger = True

    def set_z(self, z: float) -> None:
        self._target_z = max(0.0, min(float(z), 1.0))

    def decay_idle_speed(self) -> None:
        """Decay raw pointer velocity when the mouse stops emitting move events."""
        self._raw_speed *= 0.65
        if self._raw_speed < 1e-3:
            self._raw_speed = 0.0

    def next_block(self, frames: int) -> ControlBlock:
        """Advance smoothing filters by ``frames`` samples and emit control arrays."""
        n = max(1, int(frames))
        dt_block = n / self.sample_rate

        # Coordinate smoothing (~8 ms time constant eliminates mouse 60Hz stepping).
        coord_alpha = 1.0 - float(np.exp(-dt_block / 0.008))
        next_x = self._cur_x + coord_alpha * (self._target_x - self._cur_x)
        next_y = self._cur_y + coord_alpha * (self._target_y - self._cur_y)
        next_z = self._cur_z + coord_alpha * (self._target_z - self._cur_z)

        # Asymmetric speed follower: fast attack on active move, slow 220ms release otherwise.
        target_spd = (
            (self._raw_speed if self._has_fresh_move else 0.0) if self.effective_gate else 0.0
        )
        self._has_fresh_move = False
        tau_spd = self.speed_attack_sec if target_spd > self._cur_speed else self.speed_release_sec
        spd_alpha = 1.0 - float(np.exp(-dt_block / tau_spd))
        next_spd = self._cur_speed + spd_alpha * (target_spd - self._cur_speed)

        gate_now = self.effective_gate
        gate_trig = self._pending_retrigger or (gate_now and not self._prev_effective_gate)
        self._pending_retrigger = False
        self._prev_effective_gate = gate_now

        # Sample-accurate linear ramp for gate envelope to prevent click on press/release.
        g_arr = np.empty(n, dtype=np.float32)
        if gate_now:
            step = 1.0 / max(1.0, self.gate_attack_sec * self.sample_rate)
            end_g = min(1.0, self._cur_gate_env + n * step)
            if self._cur_gate_env >= 0.9999:
                g_arr.fill(1.0)
                end_g = 1.0
            else:
                ramp = self._cur_gate_env + np.arange(1, n + 1, dtype=np.float32) * step
                np.clip(ramp, 0.0, 1.0, out=g_arr)
        else:
            step = 1.0 / max(1.0, self.gate_release_sec * self.sample_rate)
            end_g = max(0.0, self._cur_gate_env - n * step)
            if self._cur_gate_env <= 1e-5:
                g_arr.fill(0.0)
                end_g = 0.0
            else:
                ramp = self._cur_gate_env - np.arange(1, n + 1, dtype=np.float32) * step
                np.clip(ramp, 0.0, 1.0, out=g_arr)

        x_arr = np.linspace(self._cur_x, next_x, n, dtype=np.float32)
        y_arr = np.linspace(self._cur_y, next_y, n, dtype=np.float32)
        z_arr = np.linspace(self._cur_z, next_z, n, dtype=np.float32)
        s_arr = np.linspace(self._cur_speed, next_spd, n, dtype=np.float32)

        self._cur_x = next_x
        self._cur_y = next_y
        self._cur_z = next_z
        self._cur_speed = next_spd
        self._cur_gate_env = float(end_g)

        return ControlBlock(
            x=x_arr,
            y=y_arr,
            z=z_arr,
            speed=s_arr,
            gate_env=g_arr,
            gate_trigger=gate_trig,
            gate_active=bool(gate_now or self._cur_gate_env > 1e-5),
        )


class TrajectoryLooper:
    """Record, store, and sample timestamped XY gesture trajectories."""

    def __init__(self) -> None:
        self._points: list[TrajectoryPoint] = []
        self._recording = False
        self._playing = False
        self._loop = True
        self._record_t0: float | None = None
        self._play_pos_sec = 0.0

    @property
    def points(self) -> list[TrajectoryPoint]:
        return list(self._points)

    @property
    def has_trajectory(self) -> bool:
        return len(self._points) >= 2 and self.duration_sec > 0.02

    @property
    def duration_sec(self) -> float:
        if len(self._points) < 2:
            return 0.0
        return max(0.0, float(self._points[-1].t_sec - self._points[0].t_sec))

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def loop_enabled(self) -> bool:
        return self._loop

    def set_loop(self, enabled: bool) -> None:
        self._loop = bool(enabled)

    def start_recording(self, now_sec: float | None = None) -> None:
        self._points.clear()
        self._recording = True
        self._playing = False
        self._record_t0 = now_sec
        self._play_pos_sec = 0.0

    def record_point(
        self,
        now_sec: float,
        x: float,
        y: float,
        z: float,
        gate: bool = True,
    ) -> None:
        if not self._recording:
            return
        if self._record_t0 is None:
            self._record_t0 = now_sec
        rel_t = max(0.0, float(now_sec - self._record_t0))
        if self._points and rel_t < self._points[-1].t_sec:
            rel_t = self._points[-1].t_sec
        self._points.append(
            TrajectoryPoint(
                t_sec=rel_t,
                x=max(0.0, min(float(x), 1.0)),
                y=max(0.0, min(float(y), 1.0)),
                z=max(0.0, min(float(z), 1.0)),
                gate=bool(gate),
            )
        )

    def stop_recording(self, *, auto_play: bool = True) -> bool:
        self._recording = False
        if len(self._points) >= 2 and self._points[0].t_sec > 0.0:
            t0 = self._points[0].t_sec
            self._points = [
                TrajectoryPoint(p.t_sec - t0, p.x, p.y, p.z, p.gate) for p in self._points
            ]
        ok = self.has_trajectory
        self._play_pos_sec = 0.0
        self._playing = bool(ok and auto_play)
        return ok

    def load_points(self, points: list[TrajectoryPoint]) -> None:
        self._recording = False
        self._points = sorted(points, key=lambda p: p.t_sec)
        if len(self._points) >= 2 and self._points[0].t_sec > 0.0:
            t0 = self._points[0].t_sec
            self._points = [
                TrajectoryPoint(p.t_sec - t0, p.x, p.y, p.z, p.gate) for p in self._points
            ]
        self._play_pos_sec = 0.0

    def clear(self) -> None:
        self._recording = False
        self._playing = False
        self._points.clear()
        self._play_pos_sec = 0.0

    def set_playing(self, playing: bool) -> None:
        if playing and not self.has_trajectory:
            self._playing = False
            return
        if playing and not self._playing:
            self._play_pos_sec = 0.0
        self._playing = bool(playing)

    def sample_at(self, t_sec: float) -> TrajectoryPoint:
        """Linearly interpolate ``(x, y, z, gate)`` at ``t_sec`` along the trajectory."""
        pts = self._points
        if not pts:
            return TrajectoryPoint(0.0, 0.5, 0.5, 0.5, False)
        if len(pts) == 1 or t_sec <= pts[0].t_sec:
            p0 = pts[0]
            return TrajectoryPoint(t_sec, p0.x, p0.y, p0.z, p0.gate)
        if t_sec >= pts[-1].t_sec:
            p1 = pts[-1]
            return TrajectoryPoint(t_sec, p1.x, p1.y, p1.z, p1.gate)

        # Binary search for bounding segment.
        lo = 0
        hi = len(pts) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if pts[mid].t_sec <= t_sec:
                lo = mid
            else:
                hi = mid
        a = pts[lo]
        b = pts[hi]
        span = b.t_sec - a.t_sec
        u = 0.0 if span <= 1e-9 else max(0.0, min((t_sec - a.t_sec) / span, 1.0))
        return TrajectoryPoint(
            t_sec=t_sec,
            x=a.x + u * (b.x - a.x),
            y=a.y + u * (b.y - a.y),
            z=a.z + u * (b.z - a.z),
            gate=a.gate if u < 0.98 else b.gate,
        )

    def advance(self, dt_sec: float) -> TrajectoryPoint | None:
        """Advance playback cursor by ``dt_sec`` and return interpolated gesture state."""
        if not self._playing or not self.has_trajectory:
            return None
        dur = self.duration_sec
        cur_t = self._play_pos_sec
        if cur_t >= dur:
            if self._loop:
                cur_t = cur_t % dur
            else:
                self._playing = False
                end_pt = self._points[-1]
                return TrajectoryPoint(dur, end_pt.x, end_pt.y, end_pt.z, False)
        pt = self.sample_at(cur_t)
        self._play_pos_sec = cur_t + max(0.0, float(dt_sec))
        return pt
