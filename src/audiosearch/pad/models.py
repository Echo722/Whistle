"""Data models and sample clip pre-decoding helpers for the XY Pad Lab."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from audiosearch.audioio.decode import open_audio_file
from audiosearch.audioio.resample import resample as resample_polyphase

ENGINE_FOLLOW = "follow"
ENGINE_PURE_ONESHOT = "pure_oneshot"
ENGINE_VARISPEED_SINGLE = "varispeed_single"
ENGINE_VARISPEED_LOOP = "varispeed_loop"
ENGINE_SCRUB = "scrub"
ENGINE_GRANULAR = "granular"

GLOBAL_ENGINES: tuple[str, ...] = (
    ENGINE_VARISPEED_LOOP,
    ENGINE_VARISPEED_SINGLE,
    ENGINE_SCRUB,
    ENGINE_GRANULAR,
    ENGINE_PURE_ONESHOT,
)
LAYER_ENGINES: tuple[str, ...] = (ENGINE_FOLLOW, *GLOBAL_ENGINES)

ENGINE_LABELS: dict[str, str] = {
    ENGINE_FOLLOW: "跟随全局",
    ENGINE_VARISPEED_LOOP: "变速循环 (Varispeed Loop)",
    ENGINE_VARISPEED_SINGLE: "变速单次 (Varispeed Single)",
    ENGINE_SCRUB: "双向搓盘 (Bi-Dir Scrub)",
    ENGINE_GRANULAR: "颗粒云 (Granular Cloud)",
    ENGINE_PURE_ONESHOT: "原声单次 (Pure One-Shot)",
}

TRIGGER_GATE = "gate"
TRIGGER_HOVER = "hover"
TRIGGER_LATCH = "latch"
TRIGGER_MODES: tuple[str, ...] = (TRIGGER_GATE, TRIGGER_HOVER, TRIGGER_LATCH)

LAYER_MODE_STACK = "stack"
LAYER_MODE_POOL = "pool"

MOD_NONE = "none"
MOD_X = "x"
MOD_Y = "y"
MOD_Z = "z"
MOD_SPEED = "speed"
MOD_SOURCES: tuple[str, ...] = (MOD_NONE, MOD_X, MOD_Y, MOD_Z, MOD_SPEED)

MOD_SOURCE_LABELS: dict[str, str] = {
    MOD_NONE: "关闭",
    MOD_X: "X 轴",
    MOD_Y: "Y 轴",
    MOD_Z: "Z 滚轮",
    MOD_SPEED: "移动速度",
}

MAX_PAD_LAYERS = 8
MAX_CLIP_SECONDS = 30.0
PAD_EXPORT_SUBDIR = "pad"


@dataclass(slots=True)
class PadSampleClip:
    """Pre-decoded stereo float32 clip aligned to the active Pad engine sample rate."""

    name: str
    audio: np.ndarray  # contiguous float32, shape (frames, 2)
    sample_rate: int
    source_path: Path | None = None
    file_id: int | None = None
    start_sec: float = 0.0
    end_sec: float = 0.0
    from_sustain: bool = False

    @property
    def frames(self) -> int:
        return int(self.audio.shape[0])

    @property
    def duration_sec(self) -> float:
        return self.frames / max(1, self.sample_rate)


def _to_stereo_float32(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    if arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        left = arr[:, 0::2].mean(axis=1)
        right = arr[:, 1::2].mean(axis=1)
        arr = np.column_stack([left, right])
    return np.ascontiguousarray(arr, dtype=np.float32)


def make_pad_clip_from_buffer(
    samples: np.ndarray,
    src_rate: int,
    target_rate: int,
    *,
    name: str,
    source_path: Path | None = None,
    file_id: int | None = None,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    from_sustain: bool = False,
) -> PadSampleClip:
    """Convert an in-memory audio buffer into a stereo ``PadSampleClip`` at ``target_rate``."""
    if src_rate <= 0 or target_rate <= 0:
        raise ValueError("采样率必须为正整数")
    stereo = _to_stereo_float32(samples)
    if stereo.shape[0] < 8:
        raise ValueError("音频片段过短，无法装入画板层")
    src_dur = stereo.shape[0] / src_rate
    if src_rate != target_rate:
        stereo = np.ascontiguousarray(
            resample_polyphase(stereo, src_rate, target_rate), dtype=np.float32
        )
    # Tiny 2 ms edge micro-fade prevents DC clicks from arbitrary user cuts unless already loopable.
    if not from_sustain and stereo.shape[0] >= 32:
        edge = min(max(4, int(round(0.002 * target_rate))), stereo.shape[0] // 4)
        ramp = np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, np.newaxis]
        stereo = stereo.copy()
        stereo[:edge] *= ramp
        stereo[-edge:] *= ramp[::-1]

    eff_end = (start_sec + src_dur) if end_sec is None else float(end_sec)
    return PadSampleClip(
        name=str(name or "clip"),
        audio=stereo,
        sample_rate=target_rate,
        source_path=source_path,
        file_id=file_id,
        start_sec=float(start_sec),
        end_sec=eff_end,
        from_sustain=from_sustain,
    )


def load_pad_clip_from_file(
    path: str | Path,
    target_rate: int,
    *,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    max_seconds: float = MAX_CLIP_SECONDS,
    file_id: int | None = None,
) -> PadSampleClip:
    """Decode ``[start_sec, end_sec)`` from disk and resample to ``target_rate``."""
    file_path = Path(path)
    with open_audio_file(file_path) as reader:
        sr = int(reader.samplerate)
        total_frames = int(reader.frames)
        if sr <= 0 or total_frames <= 0:
            raise ValueError("音频没有可解码的采样")
        total_sec = total_frames / sr
        s0 = max(0.0, min(float(start_sec), max(0.0, total_sec - 0.005)))
        s1_raw = total_sec if end_sec is None else float(end_sec)
        s1 = max(s0, min(s1_raw, total_sec))
        if s1 - s0 > max_seconds:
            s1 = s0 + max_seconds
        first = min(max(int(round(s0 * sr)), 0), total_frames)
        last = min(max(int(round(s1 * sr)), first), total_frames)
        if last - first < 8:
            raise ValueError("选区过短，无法装入画板层")
        reader.seek(first)
        raw = reader.read(last - first, dtype="float32", always_2d=True)

    return make_pad_clip_from_buffer(
        raw,
        sr,
        target_rate,
        name=file_path.name,
        source_path=file_path,
        file_id=file_id,
        start_sec=first / sr,
        end_sec=last / sr,
        from_sustain=False,
    )


@dataclass(slots=True)
class LayerSlotConfig:
    """Configuration of one of the 8 mixer layers."""

    index: int
    clip: PadSampleClip | None = None
    engine_mode: str = ENGINE_FOLLOW
    gain_db: float = 0.0
    pan: float = 0.0
    pitch_semitones: float = 0.0
    reverse: bool = False
    muted: bool = False
    solo: bool = False


@dataclass(frozen=True, slots=True)
class ModRoute:
    """Macro modulation binding ``source -> parameter`` with signed depth ``[-1.0, +1.0]``."""

    source: str = MOD_NONE
    param_key: str = ""
    depth: float = 0.0


@dataclass(slots=True)
class FxSlotConfig:
    """User-adjustable state for one FX rack module."""

    kind: str  # filter | tremolo | clipper | space
    enabled: bool = False
    wet: float = 1.0
    params: dict[str, float] = field(default_factory=dict)
    mod1: ModRoute = field(default_factory=ModRoute)
    mod2: ModRoute = field(default_factory=ModRoute)


@dataclass(frozen=True, slots=True)
class TrajectoryPoint:
    """Timestamped gesture control sample for trajectory recording & deterministic bounce."""

    t_sec: float
    x: float
    y: float
    z: float
    gate: bool = True


@dataclass(slots=True)
class PadExportBundle:
    """Exported Master WAV and optional frame-aligned Layer Stem WAVs."""

    master_path: Path
    stem_paths: list[tuple[str, Path]]  # [(stem_label, wav_path), ...]
    duration_sec: float
    sample_rate: int
    frame_count: int
    peak_linear: float
    mono_master: bool = False
    master_preview: np.ndarray | None = None

    @property
    def all_paths(self) -> list[Path]:
        return [self.master_path, *(p for _, p in self.stem_paths)]
