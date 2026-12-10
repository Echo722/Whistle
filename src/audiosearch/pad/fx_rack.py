"""Hybrid zero-zipper FX rack combining 128-frame C++ Pedalboard and sample-accurate NumPy DSP."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import pedalboard as pb

from audiosearch.pad.kinematics import ControlBlock
from audiosearch.pad.models import (
    MOD_NONE,
    MOD_SPEED,
    MOD_Y,
    MOD_Z,
    FxSlotConfig,
    ModRoute,
)

SUB_BLOCK_FRAMES = 128


@dataclass(frozen=True, slots=True)
class FxParamSpec:
    """UI & DSP metadata for a normalized [0, 1] FX parameter."""

    key: str
    label: str
    default_norm: float


FX_SLOT_KINDS: tuple[str, ...] = ("filter", "tremolo", "clipper", "space")

FX_SLOT_TITLES: dict[str, str] = {
    "filter": "01 Filter · 动态滤波",
    "tremolo": "02 Tremolo · 律动颤音",
    "clipper": "03 Clipper · 削波驱动",
    "space": "04 Space · 空间混响/延迟",
}

FX_PARAM_SPECS: dict[str, tuple[FxParamSpec, ...]] = {
    "filter": (
        FxParamSpec("cutoff", "频率 Cutoff", 0.78),
        FxParamSpec("resonance", "共振 Reso", 0.18),
    ),
    "tremolo": (
        FxParamSpec("rate", "速率 Rate", 0.32),
        FxParamSpec("depth", "深度 Depth", 0.65),
        FxParamSpec("stereo", "立体声相位", 0.25),
    ),
    "clipper": (
        FxParamSpec("drive", "驱动 Drive", 0.25),
        FxParamSpec("hardness", "硬度 Hard", 0.40),
        FxParamSpec("output", "输出 Gain", 0.50),
    ),
    "space": (
        FxParamSpec("room", "房间大小", 0.48),
        FxParamSpec("damping", "高频阻尼", 0.50),
        FxParamSpec("delay", "延迟混合", 0.00),
    ),
}


def format_fx_param_value(kind: str, key: str, norm: float) -> str:
    """Human-readable parameter readout for UI sliders."""
    u = max(0.0, min(float(norm), 1.0))
    if key == "wet":
        return f"{int(round(u * 100))}%"
    if kind == "filter":
        if key == "cutoff":
            hz = 55.0 * ((19500.0 / 55.0) ** u)
            return f"{hz / 1000:.1f} kHz" if hz >= 1000.0 else f"{int(round(hz))} Hz"
        if key == "resonance":
            return f"{int(round(u * 85))}%"
    elif kind == "tremolo":
        if key == "rate":
            hz = 0.5 * ((28.0 / 0.5) ** u)
            return f"{hz:.1f} Hz"
        if key == "depth":
            return f"{int(round(u * 100))}%"
        if key == "stereo":
            return f"{int(round(u * 180))}°"
    elif kind == "clipper":
        if key == "drive":
            return f"+{u * 24.0:.1f} dB"
        if key == "hardness":
            return f"{int(round(u * 100))}%"
        if key == "output":
            db = -12.0 + 24.0 * u
            return f"{db:+.1f} dB"
    elif kind == "space":
        return f"{int(round(u * 100))}%"
    return f"{u:.2f}"


_FX_INPUT_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?|\.\d+)\s*([a-zA-Z%°]*)\s*$")


def format_fx_param_edit(kind: str, key: str, norm: float) -> str:
    """Return pre-filled physical numeric string (unambiguous unit) for inline manual entry."""
    u = max(0.0, min(float(norm), 1.0))
    if key == "wet":
        return f"{int(round(u * 100))}"
    if kind == "filter":
        if key == "cutoff":
            hz = 55.0 * ((19500.0 / 55.0) ** u)
            return f"{int(round(hz))}"
        if key == "resonance":
            return f"{int(round(u * 85))}"
    elif kind == "tremolo":
        if key == "rate":
            hz = 0.5 * ((28.0 / 0.5) ** u)
            return f"{hz:.2f}"
        if key == "depth":
            return f"{int(round(u * 100))}"
        if key == "stereo":
            return f"{int(round(u * 180))}"
    elif kind == "clipper":
        if key == "drive":
            return f"{u * 24.0:.1f}"
        if key == "hardness":
            return f"{int(round(u * 100))}"
        if key == "output":
            db = -12.0 + 24.0 * u
            return f"{db:.1f}"
    elif kind == "space":
        return f"{int(round(u * 100))}"
    return f"{u:.3f}"


def parse_fx_param_input(kind: str, key: str, text: str) -> float | None:
    """Parse user-entered physical value (Hz/kHz, dB, %, deg) into normalized ``[0, 1]``."""
    m = _FX_INPUT_RE.match(str(text or "").strip())
    if not m:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    unit = m.group(2).lower()

    if key == "wet":
        return max(0.0, min(1.0, val / 100.0))
    if kind == "filter":
        if key == "cutoff":
            if unit in ("k", "khz"):
                val *= 1000.0
            hz = max(55.0, min(19500.0, val))
            return max(0.0, min(1.0, math.log(hz / 55.0) / math.log(19500.0 / 55.0)))
        if key == "resonance":
            return max(0.0, min(1.0, val / 85.0))
    elif kind == "tremolo":
        if key == "rate":
            hz = max(0.5, min(28.0, val))
            return max(0.0, min(1.0, math.log(hz / 0.5) / math.log(56.0)))
        if key == "depth":
            return max(0.0, min(1.0, val / 100.0))
        if key == "stereo":
            return max(0.0, min(1.0, val / 180.0))
    elif kind == "clipper":
        if key == "drive":
            return max(0.0, min(1.0, val / 24.0))
        if key == "hardness":
            return max(0.0, min(1.0, val / 100.0))
        if key == "output":
            return max(0.0, min(1.0, (val + 12.0) / 24.0))
    elif kind == "space":
        return max(0.0, min(1.0, val / 100.0))
    return max(0.0, min(1.0, val))


def make_default_fx_configs() -> list[FxSlotConfig]:
    """Create the default 4-slot FX chain configuration."""
    return [
        FxSlotConfig(
            kind="filter",
            enabled=True,
            wet=1.0,
            params={"mode": 0.0, "cutoff": 0.78, "resonance": 0.18},
            mod1=ModRoute(MOD_Y, "cutoff", 0.75),
            mod2=ModRoute(MOD_NONE, "resonance", 0.0),
        ),
        FxSlotConfig(
            kind="tremolo",
            enabled=False,
            wet=1.0,
            params={"rate": 0.32, "depth": 0.65, "stereo": 0.25},
            mod1=ModRoute(MOD_Y, "rate", 0.55),
            mod2=ModRoute(MOD_SPEED, "depth", 0.40),
        ),
        FxSlotConfig(
            kind="clipper",
            enabled=False,
            wet=1.0,
            params={"drive": 0.25, "hardness": 0.40, "output": 0.50},
            mod1=ModRoute(MOD_SPEED, "drive", 0.65),
            mod2=ModRoute(MOD_NONE, "output", 0.0),
        ),
        FxSlotConfig(
            kind="space",
            enabled=False,
            wet=0.28,
            params={"room": 0.48, "damping": 0.50, "delay": 0.00},
            mod1=ModRoute(MOD_Z, "wet", 0.45),
            mod2=ModRoute(MOD_NONE, "room", 0.0),
        ),
    ]


def clone_fx_configs(slots: list[FxSlotConfig]) -> list[FxSlotConfig]:
    return [
        FxSlotConfig(
            kind=s.kind,
            enabled=bool(s.enabled),
            wet=float(s.wet),
            params=dict(s.params),
            mod1=ModRoute(s.mod1.source, s.mod1.param_key, float(s.mod1.depth)),
            mod2=ModRoute(s.mod2.source, s.mod2.param_key, float(s.mod2.depth)),
        )
        for s in slots
    ]


def _modulated_curve(
    base_val: float,
    param_key: str,
    slot: FxSlotConfig,
    ctrl: ControlBlock,
    n_frames: int,
) -> np.ndarray:
    """Compute sample-accurate modulated normalized curve in ``[0, 1]``."""
    acc = np.full(n_frames, float(base_val), dtype=np.float32)
    for route in (slot.mod1, slot.mod2):
        if route.source == MOD_NONE or route.param_key != param_key or abs(route.depth) < 1e-6:
            continue
        src_curve = ctrl.mod_curve(route.source)
        if src_curve is not None:
            # X and Y center around 0.5 for intuitive bipolar sweeps; Speed and Z act unipolar
            # [0..1] unless negative depth is chosen.
            if route.source in ("x", "y"):
                delta = (src_curve - 0.5) * 2.0 * float(route.depth) * 0.5
            else:
                delta = src_curve * float(route.depth)
            acc = acc + delta
    np.clip(acc, 0.0, 1.0, out=acc)
    return acc


class PadFxRack:
    """Stateful zero-zipper audio effects chain + Mono fold + zero-latency output limiter."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self.slots: list[FxSlotConfig] = make_default_fx_configs()
        self.mono_fold: bool = False
        self.master_gain_db: float = 0.0

        self._ladder = pb.LadderFilter(
            mode=pb.LadderFilter.Mode.LPF24, cutoff_hz=5000.0, resonance=0.18
        )
        self._reverb = pb.Reverb(
            room_size=0.48, damping=0.50, wet_level=1.0, dry_level=0.0, width=1.0
        )
        self._delay = pb.Delay(delay_seconds=0.22, feedback=0.32, mix=1.0)
        self._lim_ceiling = float(10.0 ** (-0.3 / 20.0))  # -0.3 dBFS (~0.96605)
        self._lim_gain = 1.0
        self._trem_phase = 0.0
        self._stem_dsps: dict[str, tuple[pb.LadderFilter, pb.Reverb, pb.Delay]] = {}

    def reset(self) -> None:
        self._ladder.reset()
        self._reverb.reset()
        self._delay.reset()
        self._lim_gain = 1.0
        self._trem_phase = 0.0
        self._stem_dsps.clear()

    def _get_stem_dsp(self, tag: str) -> tuple[pb.LadderFilter, pb.Reverb, pb.Delay]:
        dsp = self._stem_dsps.get(tag)
        if dsp is None:
            dsp = (
                pb.LadderFilter(
                    mode=pb.LadderFilter.Mode.LPF24, cutoff_hz=5000.0, resonance=0.18
                ),
                pb.Reverb(
                    room_size=0.48, damping=0.50, wet_level=1.0, dry_level=0.0, width=1.0
                ),
                pb.Delay(delay_seconds=0.22, feedback=0.32, mix=1.0),
            )
            self._stem_dsps[tag] = dsp
        return dsp

    def set_sample_rate(self, sr: int) -> None:
        self.sample_rate = max(8000, int(sr))
        self.reset()

    def process_block(self, dry_bus: np.ndarray, ctrl: ControlBlock) -> np.ndarray:
        """Process ``(frames, 2)`` float32 audio through active FX slots and master bus."""
        master, _ = self.process_block_with_stems(dry_bus, None, ctrl)
        return master

    def process_block_with_stems(
        self,
        dry_bus: np.ndarray,
        dry_stems: dict[str, np.ndarray] | None,
        ctrl: ControlBlock,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Process Master bus and optional Post-FX Layer Stems so sum(stems) ~= Master."""
        x = np.ascontiguousarray(dry_bus, dtype=np.float32)
        n = int(x.shape[0])
        stems: dict[str, np.ndarray] = (
            {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in dry_stems.items()}
            if dry_stems
            else {}
        )
        if n == 0:
            return x, stems

        for slot in self.slots:
            if not slot.enabled:
                continue
            wet_curve = _modulated_curve(slot.wet, "wet", slot, ctrl, n)[:, np.newaxis]
            if float(np.max(wet_curve)) <= 1e-5:
                continue
            dry_curve = 1.0 - wet_curve

            if slot.kind == "filter":
                proc_m = self._process_filter_instance(self._ladder, x, slot, ctrl)
                x = x * dry_curve + proc_m * wet_curve
                for tag, s_buf in list(stems.items()):
                    s_lad, _, _ = self._get_stem_dsp(tag)
                    proc_s = self._process_filter_instance(s_lad, s_buf, slot, ctrl)
                    stems[tag] = s_buf * dry_curve + proc_s * wet_curve
            elif slot.kind == "tremolo":
                gain_lr = self._compute_tremolo_gains(slot, ctrl, n)
                x = x * dry_curve + (x * gain_lr) * wet_curve
                for tag, s_buf in list(stems.items()):
                    stems[tag] = s_buf * dry_curve + (s_buf * gain_lr) * wet_curve
            elif slot.kind == "clipper":
                # Bus-referenced waveshaper transfer gain ensures sum(stems) === Clipper(Master)!
                g_clip = self._compute_clipper_gain_matrix(x, slot, ctrl)
                x = x * dry_curve + (x * g_clip) * wet_curve
                for tag, s_buf in list(stems.items()):
                    stems[tag] = s_buf * dry_curve + (s_buf * g_clip) * wet_curve
            elif slot.kind == "space":
                proc_m = self._process_space_instance(self._reverb, self._delay, x, slot, ctrl)
                x = x * dry_curve + proc_m * wet_curve
                for tag, s_buf in list(stems.items()):
                    _, s_rev, s_dly = self._get_stem_dsp(tag)
                    proc_s = self._process_space_instance(s_rev, s_dly, s_buf, slot, ctrl)
                    stems[tag] = s_buf * dry_curve + proc_s * wet_curve

        if abs(self.master_gain_db) > 1e-4:
            g_lin = float(10.0 ** (self.master_gain_db / 20.0))
            x = x * g_lin
            for tag in list(stems.keys()):
                stems[tag] = stems[tag] * g_lin

        if self.mono_fold:
            mono = 0.5 * (x[:, 0] + x[:, 1])
            x = np.column_stack([mono, mono])
            for tag, s_buf in list(stems.items()):
                s_mono = 0.5 * (s_buf[:, 0] + s_buf[:, 1])
                stems[tag] = np.column_stack([s_mono, s_mono])

        lim_gains = self._compute_limiter_gains(x, stems)
        ceiling = self._lim_ceiling
        if lim_gains is not None:
            g_col = lim_gains[:, np.newaxis]
            x = np.clip(x * g_col, -ceiling, ceiling)
            for tag, s_buf in list(stems.items()):
                stems[tag] = np.ascontiguousarray(
                    np.clip(s_buf * g_col, -ceiling, ceiling), dtype=np.float32
                )
        else:
            for tag, s_buf in list(stems.items()):
                stems[tag] = np.ascontiguousarray(s_buf, dtype=np.float32)

        return np.ascontiguousarray(x, dtype=np.float32), stems

    def _compute_limiter_gains(
        self,
        x: np.ndarray,
        stems: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray | None:
        """Return per-frame unity-gain ceiling envelope across Master (and active Stems)."""
        ceiling = self._lim_ceiling
        inst_peak = np.max(np.abs(x), axis=1) if x.size else np.zeros(0, dtype=np.float32)
        if stems:
            for s_buf in stems.values():
                if s_buf.shape[0] == inst_peak.shape[0]:
                    inst_peak = np.maximum(inst_peak, np.max(np.abs(s_buf), axis=1))
        peak = float(np.max(inst_peak)) if inst_peak.size else 0.0
        if peak <= ceiling and self._lim_gain >= 0.99999:
            self._lim_gain = 1.0
            return None

        rel_coeff = math.exp(-1.0 / max(1.0, 0.060 * self.sample_rate))
        g = self._lim_gain
        gains = np.empty(x.shape[0], dtype=np.float32)
        for i in range(x.shape[0]):
            pk = float(inst_peak[i])
            target = (ceiling / pk) if pk > ceiling else 1.0
            if target < g:
                g = target
            else:
                g = target + rel_coeff * (g - target)
            gains[i] = g
        self._lim_gain = float(g)
        return gains

    def _process_filter_instance(
        self,
        ladder: pb.LadderFilter,
        x: np.ndarray,
        slot: FxSlotConfig,
        ctrl: ControlBlock,
    ) -> np.ndarray:
        n = int(x.shape[0])
        mode_idx = int(round(slot.params.get("mode", 0.0)))
        if mode_idx == 1:
            ladder.mode = pb.LadderFilter.Mode.HPF24
        elif mode_idx == 2:
            ladder.mode = pb.LadderFilter.Mode.BPF12
        else:
            ladder.mode = pb.LadderFilter.Mode.LPF24

        cut_curve = _modulated_curve(slot.params.get("cutoff", 0.78), "cutoff", slot, ctrl, n)
        res_curve = _modulated_curve(slot.params.get("resonance", 0.18), "resonance", slot, ctrl, n)

        out = np.empty_like(x)
        sr_f = float(self.sample_rate)
        for i0 in range(0, n, SUB_BLOCK_FRAMES):
            i1 = min(n, i0 + SUB_BLOCK_FRAMES)
            u_cut = float(np.mean(cut_curve[i0:i1]))
            u_res = float(np.mean(res_curve[i0:i1]))
            ladder.cutoff_hz = float(
                min(sr_f * 0.46, max(40.0, 55.0 * ((19500.0 / 55.0) ** u_cut)))
            )
            ladder.resonance = float(max(0.0, min(0.88, u_res * 0.85)))
            sub_cf = np.ascontiguousarray(x[i0:i1].T, dtype=np.float32)
            out[i0:i1] = ladder.process(sub_cf, sr_f, reset=False).T
        return out

    def _compute_tremolo_gains(
        self, slot: FxSlotConfig, ctrl: ControlBlock, n: int
    ) -> np.ndarray:
        rate_u = _modulated_curve(slot.params.get("rate", 0.32), "rate", slot, ctrl, n)
        depth_u = _modulated_curve(slot.params.get("depth", 0.65), "depth", slot, ctrl, n)
        stereo_u = _modulated_curve(slot.params.get("stereo", 0.25), "stereo", slot, ctrl, n)

        hz_curve = 0.5 * np.power(56.0, rate_u.astype(np.float64))
        dphase = (2.0 * math.pi * hz_curve) / self.sample_rate
        phases = self._trem_phase + np.cumsum(dphase)
        self._trem_phase = float(math.fmod(phases[-1], 2.0 * math.pi))

        phase_offset = stereo_u.astype(np.float64) * math.pi
        lfo_l = 0.5 + 0.5 * np.sin(phases)
        lfo_r = 0.5 + 0.5 * np.sin(phases + phase_offset)
        gain_l = (1.0 - depth_u) + depth_u * lfo_l.astype(np.float32)
        gain_r = (1.0 - depth_u) + depth_u * lfo_r.astype(np.float32)
        return np.column_stack([gain_l, gain_r]).astype(np.float32, copy=False)

    def _compute_clipper_gain_matrix(
        self, x_ref: np.ndarray, slot: FxSlotConfig, ctrl: ControlBlock
    ) -> np.ndarray:
        n = int(x_ref.shape[0])
        drive_u = _modulated_curve(slot.params.get("drive", 0.25), "drive", slot, ctrl, n)
        hard_u = _modulated_curve(slot.params.get("hardness", 0.40), "hardness", slot, ctrl, n)
        out_u = _modulated_curve(slot.params.get("output", 0.50), "output", slot, ctrl, n)

        drive_db = drive_u * 24.0
        pre_gain = np.power(10.0, drive_db / 20.0).astype(np.float32)[:, np.newaxis]
        # Partial auto-compensation so +24dB drive adds punch & loudness without exploding +24dB.
        comp_gain = np.power(10.0, (-0.38 * drive_db + (-12.0 + 24.0 * out_u)) / 20.0).astype(
            np.float32
        )[:, np.newaxis]
        hard = hard_u[:, np.newaxis]

        driven = x_ref * pre_gain
        abs_z = np.abs(driven)
        phi_soft = np.where(
            abs_z > 1e-4,
            np.tanh(abs_z) / np.maximum(abs_z, 1e-4),
            1.0 - (abs_z * abs_z) / 3.0,
        ).astype(np.float32)
        phi_hard = np.minimum(1.0, 1.0 / np.maximum(abs_z, 1e-9)).astype(np.float32)
        ratio = phi_soft * (1.0 - hard) + phi_hard * hard
        return (pre_gain * comp_gain * ratio).astype(np.float32, copy=False)

    def _process_space_instance(
        self,
        reverb: pb.Reverb,
        delay: pb.Delay,
        x: np.ndarray,
        slot: FxSlotConfig,
        ctrl: ControlBlock,
    ) -> np.ndarray:
        n = int(x.shape[0])
        room_u = float(
            np.mean(_modulated_curve(slot.params.get("room", 0.48), "room", slot, ctrl, n))
        )
        damp_u = float(
            np.mean(_modulated_curve(slot.params.get("damping", 0.50), "damping", slot, ctrl, n))
        )
        dly_u = float(
            np.mean(_modulated_curve(slot.params.get("delay", 0.00), "delay", slot, ctrl, n))
        )

        reverb.room_size = max(0.02, min(0.96, 0.05 + 0.90 * room_u))
        reverb.damping = max(0.0, min(1.0, damp_u))
        sr_f = float(self.sample_rate)
        cf = np.ascontiguousarray(x.T, dtype=np.float32)
        rev_out = reverb.process(cf, sr_f, reset=False).T

        if dly_u > 0.02:
            delay.delay_seconds = 0.06 + 0.36 * dly_u
            delay.feedback = min(0.65, 0.18 + 0.42 * dly_u)
            dly_out = delay.process(cf, sr_f, reset=False).T
            mix_d = min(0.65, dly_u * 0.65)
            return (rev_out * (1.0 - 0.35 * mix_d) + dly_out * mix_d).astype(np.float32, copy=False)
        return np.ascontiguousarray(rev_out, dtype=np.float32)
