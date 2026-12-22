"""Phase 4B behavioral tests: acoustics, BS.1770 loudness, preview/audition, CLI & syntax."""

from __future__ import annotations

import io
import json
import math
import os
import sqlite3
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from whistle_cli import sqlite_fast as sqlite_fast_mod
from whistle_cli.cli import (
    _parse_preview_items_spec,
    _parse_whole_int_list,
    _parse_window_arg,
)
from whistle_cli.cli import main as cli_main
from whistle_cli.sqlite_fast import (
    _build_me_where,
    _sqlite_readonly_uri,
    query_status_ro,
    search_keyword_ro,
)

from audiosearch.agent import acoustic as acoustic_mod
from audiosearch.agent import preview as preview_mod
from audiosearch.agent.acoustic import (
    analyze_segment,
    analyze_sustained_tonality_and_decay,
    compute_spectral_profile,
    detect_sub_take_bounds,
    estimate_pitch_yin,
    find_transient_peak_and_onset,
    inspect_audio_file,
    slice_overlaps_excluded,
)
from audiosearch.agent.preview import (
    _apply_bs1770_k_weighting,
    _render_one_audition_slot,
    _scan_tail_peak_and_recompute,
    _write_pcm16_wav_atomic,
    compute_gated_loudness_gain_db,
    prepare_preview_batch,
    prune_preview_dir,
    render_audition_strip,
    render_single_preview,
)
from audiosearch.agent.search_service import (
    WhistleAgentService,
    parse_exclusion_specs,
)
from audiosearch.ai.search_engine import AiSearchEngine
from audiosearch.ai.vector_store import LibraryVectorIndex, vector_dir_for_db
from audiosearch.library.scanner import LibraryScanner
from audiosearch.library.schema import ensure_schema, open_connection
from audiosearch.library.search_syntax import (
    build_where_clause,
    filter_records_by_me_query,
)
from audiosearch.library.store import LibraryStore


def _write_wav(path: Path, samples: np.ndarray, sr: int = 48_000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float32)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    channels = 1 if pcm16.ndim == 1 else int(pcm16.shape[1])
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return path


def _burst(dur_sec: float, sr: int = 48_000, *, amp: float = 0.85, seed: int = 11) -> np.ndarray:
    n = int(round(dur_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n).astype(np.float32)
    noise /= max(float(np.max(np.abs(noise))), 1e-6)
    env = np.exp(-t * 24.0)
    atk = max(2, int(round(0.003 * sr)))
    env[:atk] *= np.linspace(0.0, 1.0, atk, dtype=np.float32)
    return (amp * noise * env).astype(np.float32)


def _tone(
    freq_hz: float, dur_sec: float, sr: int = 48_000, *, amp: float = 0.7
) -> np.ndarray:
    n = int(round(dur_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    return (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        rc = cli_main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Acoustics & YIN (AGT-7, AGT-21, AGT-22, AGT-23, AGT-24, AGT-26, AGT-29, R2-AGT-12)
# ---------------------------------------------------------------------------


def test_yin_silence_spike_and_nan_never_false_positive_pitch() -> None:
    sr = 48_000
    # AGT-7: Leading silence followed by a 10-sample impulse spike must NOT report A#7 / 3692 Hz.
    spike = np.zeros(int(0.20 * sr), dtype=np.float32)
    spike[-10:] = 0.8
    is_tonal, conf, hz, midi, note, cents = estimate_pitch_yin(spike, sr, peak_rel_sec=0.0)
    assert is_tonal is False
    assert hz is None and note is None and midi is None and cents is None
    assert conf < 0.62

    # Leading silence + 4 ms broadband noise at the tail of the analysis window.
    rng = np.random.default_rng(7)
    short_noise = np.zeros(int(0.11 * sr), dtype=np.float32)
    n4ms = int(0.004 * sr)
    short_noise[-n4ms:] = 0.5 * rng.standard_normal(n4ms).astype(np.float32)
    res_noise = estimate_pitch_yin(short_noise, sr, peak_rel_sec=0.0)
    assert res_noise[0] is False
    assert res_noise[2] is None

    # AGT-21: Single NaN / Inf sample must not lock transient peak or emit non-standard JSON NaN.
    sig = np.zeros(int(0.50 * sr), dtype=np.float32)
    sig[int(0.30 * sr) : int(0.35 * sr)] = _burst(0.05, sr, amp=0.6)
    sig[100] = float("nan")
    sig[200] = float("inf")
    sig[300] = float("-inf")

    onset, peak_src, peak_rel, attack_ms, _env = find_transient_peak_and_onset(
        sig, sr, src_start_sec=0.0
    )
    assert 0.29 <= peak_src <= 0.35
    assert math.isfinite(onset) and math.isfinite(peak_rel) and math.isfinite(attack_ms)

    metrics = analyze_segment(
        sig, sr, index=1, slice_offset_sec=0.0, src_start_sec=0.0, src_end_sec=0.5
    ).to_dict()
    encoded = json.dumps(metrics, allow_nan=False)
    assert "NaN" not in encoded
    assert metrics["is_tonal"] is False
    assert metrics["pitch_note"] is None


def test_quiet_24bit_signals_onset_subtakes_and_decay_floors() -> None:
    sr = 48_000
    # AGT-22(a): -86 dBFS transient at 2.0 s must report fast attack, not 2000 ms whoosh_swell.
    amp_m86 = 10.0 ** (-86.0 / 20.0)
    sig_m86 = np.zeros(int(2.4 * sr), dtype=np.float32)
    b = _burst(0.12, sr, amp=amp_m86, seed=19)
    st = int(2.0 * sr)
    sig_m86[st : st + b.shape[0]] = b
    onset, peak_src, _peak_rel, attack_ms, env_type = find_transient_peak_and_onset(
        sig_m86, sr, src_start_sec=0.0
    )
    assert 1.99 <= onset <= 2.02
    assert 1.99 <= peak_src <= 2.03
    assert attack_ms <= 25.0
    assert env_type == "transient"

    # AGT-22(b): -58 dBFS 2-take signal splits cleanly into 2 takes.
    amp_m58 = 10.0 ** (-58.0 / 20.0)
    two_quiet = np.zeros(int(1.2 * sr), dtype=np.float32)
    t1 = _burst(0.12, sr, amp=amp_m58, seed=21)
    t2 = _burst(0.12, sr, amp=amp_m58, seed=22)
    two_quiet[int(0.15 * sr) : int(0.15 * sr) + t1.shape[0]] = t1
    two_quiet[int(0.75 * sr) : int(0.75 * sr) + t2.shape[0]] = t2
    bounds = detect_sub_take_bounds(two_quiet, sr)
    assert len(bounds) == 2
    assert bounds[0][1] < bounds[1][0]

    # AGT-22(c): -62 dBFS 1.5 s decaying tail classifies as long_tail, not short.
    amp_m62 = 10.0 ** (-62.0 / 20.0)
    n_tail = int(1.8 * sr)
    tt = np.arange(n_tail, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(23)
    tail_noise = rng.standard_normal(n_tail).astype(np.float32)
    tail_noise /= max(float(np.max(np.abs(tail_noise))), 1e-6)
    quiet_tail = (amp_m62 * tail_noise * np.exp(-tt * 1.1)).astype(np.float32)
    _score, _has_tail, decay_type, _override = analyze_sustained_tonality_and_decay(
        quiet_tail,
        sr,
        peak_rel_sec=0.01,
        env_type="one_shot",
        base_is_tonal=False,
        base_conf=0.0,
    )
    assert decay_type == "long_tail"

    # Pure digital silence remains safely detected as single silent slice / short decay.
    zeros = np.zeros(int(0.8 * sr), dtype=np.float32)
    assert detect_sub_take_bounds(zeros, sr) == [(0.0, 0.8)]
    z_score, z_tail, z_decay, _ = analyze_sustained_tonality_and_decay(
        zeros, sr, peak_rel_sec=0.0, env_type="one_shot", base_is_tonal=False, base_conf=0.0
    )
    assert z_score == 0.0 and z_tail is False and z_decay == "short"


def test_96khz_ultrasonic_46khz_antialias_and_dc_offset_removal() -> None:
    sr96 = 96_000
    # AGT-23: Pure 46 kHz ultrasound at 96 kHz must NOT alias into 2 kHz (B6 / tonality=1.0).
    ultra = _tone(46_000.0, 0.50, sr=sr96, amp=0.9)
    is_tonal, _conf, hz, _midi, note, _cents = estimate_pitch_yin(ultra, sr96, peak_rel_sec=0.02)
    assert is_tonal is False
    assert hz is None and note is None

    t_score, has_tail, _decay, tail_override = analyze_sustained_tonality_and_decay(
        ultra,
        sr96,
        peak_rel_sec=0.02,
        env_type="sustained",
        base_is_tonal=False,
        base_conf=0.0,
    )
    assert t_score < 0.2
    assert has_tail is False
    assert tail_override is None

    # Audible C5 chime mixed with 46 kHz ultrasound still detects C5 cleanly.
    chime_plus_ultra = _tone(523.2511, 0.40, sr=sr96, amp=0.4) + _tone(
        46_000.0, 0.40, sr=sr96, amp=0.5
    )
    c_tonal, _c_conf, _c_hz, c_midi, c_note, _ = estimate_pitch_yin(
        chime_plus_ultra, sr96, peak_rel_sec=0.01
    )
    assert c_tonal is True
    assert c_note == "C5"
    assert c_midi is not None and abs(c_midi - 72.0) < 0.25

    # AGT-29: Pure DC returns 0 centroid / 0 low energy; 1 kHz sine + DC removes DC before FFT.
    pure_dc = np.full(8192, 0.5, dtype=np.float32)
    c_dc, _f_dc, b_dc = compute_spectral_profile(pure_dc, 48_000)
    assert c_dc == 0.0
    assert b_dc["low_lt_200hz"] == 0.0

    biased_1k = _tone(1000.0, 0.25, sr=48_000, amp=0.3) + 0.5
    c_1k, _f_1k, b_1k = compute_spectral_profile(biased_1k, 48_000)
    assert 950.0 <= c_1k <= 1050.0
    assert b_1k["mid_200_4khz"] >= 95.0
    assert b_1k["low_lt_200hz"] <= 2.0


def test_sub_take_short_silence_no_overlap_and_range_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sr = 48_000
    # R2-AGT-12: Two takes separated by 30 ms gap with min_silence_sec=0.03 must not overlap.
    sig = np.zeros(int(0.40 * sr), dtype=np.float32)
    sig[int(0.10 * sr) : int(0.15 * sr)] = _tone(440.0, 0.05, sr, amp=0.8)
    sig[int(0.18 * sr) : int(0.23 * sr)] = _tone(440.0, 0.05, sr, amp=0.8)
    bounds = detect_sub_take_bounds(sig, sr, min_silence_sec=0.03, min_take_sec=0.03)
    assert len(bounds) == 2
    assert bounds[0][1] <= bounds[1][0]

    # AGT-24: Reversed or zero-width ranges raise ValueError across slice & CLI parsers.
    with pytest.raises(ValueError, match="start < end"):
        slice_overlaps_excluded(0.12, 0.58, [(0.58, 0.12)])
    with pytest.raises(ValueError, match="start < end"):
        slice_overlaps_excluded(0.58, 0.12, [(0.12, 0.58)])
    with pytest.raises(ValueError):
        parse_exclusion_specs({"exclude_ids": ["10:0.58-0.12"]})
    with pytest.raises(ValueError):
        parse_exclusion_specs(
            {"exclude_slices": [{"file_id": 10, "src_start_sec": 0.5, "src_end_sec": 0.5}]}
        )
    with pytest.raises(ValueError):
        _parse_window_arg("1.0:0.2")
    with pytest.raises(ValueError):
        _parse_preview_items_spec("10:0.8-0.2")

    wav_p = _write_wav(tmp_path / "valid.wav", _burst(0.4, sr), sr=sr)
    with pytest.raises(ValueError):
        inspect_audio_file(wav_p, window=(0.3, 0.1))

    # AGT-26: OSError in Path.is_file during inspect_audio_file cache check does not crash.
    orig_is_file = Path.is_file

    def _flaky_is_file(self: Path) -> bool:
        if self == wav_p:
            raise OSError("network share hiccup")
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", _flaky_is_file)
    info = inspect_audio_file(wav_p, use_cache=True)
    assert info["sample_rate"] == sr
    assert acoustic_mod._safe_is_file(wav_p) is False


# ---------------------------------------------------------------------------
# 2. BS.1770 loudness, preview, audition strips (R2-AGT-4, 9, 10, 12, AGT-21, 24, 25, 26, 30)
# ---------------------------------------------------------------------------


def test_bs1770_short_clip_loudness_continuity_no_wraparound_and_nan_safety(
    tmp_path: Path,
) -> None:
    # R2-AGT-4(a): 59 ms vs 60 ms @ 24 kHz (40 ms silence + 19 ms/20 ms -6 dBFS 1 kHz sine).
    sr24 = 24_000
    amp_m6 = 10.0 ** (-6.0 / 20.0)
    s59 = np.zeros(int(round(0.059 * sr24)), dtype=np.float32)
    s60 = np.zeros(int(round(0.060 * sr24)), dtype=np.float32)
    sil_n = int(round(0.040 * sr24))
    s59[sil_n:] = _tone(1000.0, (s59.shape[0] - sil_n) / sr24, sr=sr24, amp=amp_m6)
    s60[sil_n:] = _tone(1000.0, (s60.shape[0] - sil_n) / sr24, sr=sr24, amp=amp_m6)

    g59, lk59, _p59 = compute_gated_loudness_gain_db(s59, sr24)
    g60, lk60, _p60 = compute_gated_loudness_gain_db(s60, sr24)
    assert abs(lk59 - lk60) < 0.5
    assert abs(g59 - g60) < 0.5

    # R2-AGT-4(b): 2 ms @ 24 kHz and 10 ms @ 48 kHz step at tail -> zero circular pre-ringing.
    step2 = np.zeros(48, dtype=np.float32)
    step2[24:] = 0.8
    y2 = _apply_bs1770_k_weighting(step2, 24_000)
    assert float(np.max(np.abs(y2[:20]))) < 1e-4

    step10 = np.zeros(480, dtype=np.float32)
    step10[240:] = 0.8
    y10 = _apply_bs1770_k_weighting(step10, 48_000)
    assert float(np.max(np.abs(y10[:200]))) < 1e-4

    # AGT-21: NaN in loudness computation & atomic PCM16 writer never produce +28 dB or -32768.
    nan_sig = _tone(1000.0, 0.1, sr=sr24, amp=0.2)
    nan_sig[10] = float("nan")
    nan_sig[20] = float("inf")
    g_nan, lk_nan, pk_nan = compute_gated_loudness_gain_db(nan_sig, sr24)
    assert math.isfinite(g_nan) and math.isfinite(lk_nan) and math.isfinite(pk_nan)
    assert g_nan < 20.0

    out_wav = tmp_path / "sanitized.wav"
    _write_pcm16_wav_atomic(out_wav, nan_sig, sr24)
    with wave.open(str(out_wav), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
    assert pcm[10] == 0
    assert pcm[20] == 0

    # R2-AGT-12: sample_rate <= 0 raises ValueError instead of ZeroDivisionError.
    clean_wav = _write_wav(tmp_path / "ok.wav", _burst(0.3, 48_000))
    for bad_sr in (0, -24000):
        with pytest.raises(ValueError, match="sample_rate"):
            render_single_preview(clean_wav, preview_dir=tmp_path / "p", sample_rate=bad_sr)
        with pytest.raises(ValueError, match="sample_rate"):
            render_audition_strip(
                [{"path": str(clean_wav)}],
                store=None,
                preview_dir=tmp_path / "p",
                sample_rate=bad_sr,
            )


def test_preview_short_decode_streaming_tail_scan_and_batch_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sr = 48_000

    # R2-AGT-9(a): Stream whose header claims 2.0s but only decodes 0.4267s reports actual duration.
    class _ShortDecodeHandle:
        samplerate = sr
        channels = 1
        subtype = "AAC"

        def __init__(self, real_frames: int, claimed_frames: int) -> None:
            if real_frames <= 0:
                self._data = np.zeros((0, 1), dtype=np.float32)
            else:
                self._data = _burst(real_frames / float(sr), sr, amp=0.5).reshape(-1, 1)
            self._claimed = claimed_frames
            self._pos = 0

        def __len__(self) -> int:
            return self._claimed

        def seek(self, frame: int) -> int:
            self._pos = max(0, int(frame))
            return self._pos

        def read(self, frames: int, dtype: str = "float32", always_2d: bool = True) -> np.ndarray:
            if self._pos >= self._data.shape[0]:
                return np.zeros((0, 1), dtype=np.float32)
            end = min(self._data.shape[0], self._pos + int(frames))
            out = self._data[self._pos : end]
            self._pos = end
            return out.astype(dtype, copy=False)

        def __enter__(self) -> _ShortDecodeHandle:
            return self

        def __exit__(self, *_a: Any) -> None:
            pass

    fake_vid = tmp_path / "short_audio.mp4"
    fake_vid.write_bytes(b"stub")
    monkeypatch.setattr(
        preview_mod,
        "open_audio_file",
        lambda _p: _ShortDecodeHandle(real_frames=20_480, claimed_frames=96_000),
    )
    prev_res = render_single_preview(fake_vid, preview_dir=tmp_path / "prev")
    expected_dur = round(20_480 / float(sr), 4)
    assert prev_res["preview_duration_sec"] == expected_dur
    assert prev_res["preview_window"] == [0.0, expected_dur]

    # AGT-30: Zero-frame decode in _render_one_audition_slot raises ValueError cleanly.
    monkeypatch.setattr(
        preview_mod,
        "open_audio_file",
        lambda _p: _ShortDecodeHandle(real_frames=0, claimed_frames=48_000),
    )
    with pytest.raises(ValueError, match="Decoded zero frames"):
        _render_one_audition_slot(
            fake_vid,
            file_id=None,
            filename="short_audio.mp4",
            package="",
            src_start_sec=0.0,
            src_end_sec=0.5,
            hit_window=None,
            criteria=None,
            excluded_ranges=[],
            dst_sr=24_000,
            clip_max_sec=3.5,
            match_loudness=True,
            target_rms_dbfs=-18.0,
            max_boost_db=28.0,
            peak_ceiling_dbfs=-1.0,
        )
    monkeypatch.undo()

    # R2-AGT-9(b): Streaming tail scan uses ZERO seeks during chunk traversal.
    class _CountingHandle:
        def __init__(self, mono: np.ndarray, sample_rate: int) -> None:
            self._data = mono.reshape(-1, 1)
            self.samplerate = sample_rate
            self.channels = 1
            self._pos = 0
            self.seek_positions: list[int] = []

        def __len__(self) -> int:
            return int(self._data.shape[0])

        def seek(self, frame: int) -> int:
            self.seek_positions.append(int(frame))
            self._pos = max(0, min(int(frame), int(self._data.shape[0])))
            return self._pos

        def read(self, frames: int, dtype: str = "float32", always_2d: bool = True) -> np.ndarray:
            end = min(int(self._data.shape[0]), self._pos + int(frames))
            chunk = self._data[self._pos : end]
            self._pos = end
            return chunk.astype(dtype, copy=False)

    n12 = int(12.0 * sr)
    long_sig = np.zeros(n12, dtype=np.float32)
    long_sig[int(1.0 * sr) : int(1.1 * sr)] = _burst(0.1, sr, amp=0.3)
    late_b = _burst(0.12, sr, amp=0.95, seed=99)
    long_sig[int(10.4 * sr) : int(10.4 * sr) + late_b.shape[0]] = late_b
    h = _CountingHandle(long_sig, sr)
    head_n = int(8.0 * sr)
    head = h.read(head_n)[:, 0]
    head_res = find_transient_peak_and_onset(head, sr, src_start_sec=0.0)
    _on, pk, _rel, _atk, _env = _scan_tail_peak_and_recompute(
        h,
        orig_sr=sr,
        full_f0=0,
        full_f1=n12,
        scan_start_frame=head_n,
        head_mono=head,
        head_result=head_res,
        stream_at_start=True,
    )
    assert 10.38 <= pk <= 10.48
    # Only the single context-recompute seek after finding the late peak (0 seeks in scan loop!).
    assert len(h.seek_positions) == 1

    # AGT-24: Reversed & out-of-bounds selections raise ValueError in preview & audition slot.
    wav1 = _write_wav(tmp_path / "one_sec.wav", _burst(1.0, sr), sr=sr)
    with pytest.raises(ValueError, match="src_start_sec < src_end_sec"):
        render_single_preview(wav1, preview_dir=tmp_path / "p2", src_start_sec=0.8, src_end_sec=0.2)
    with pytest.raises(ValueError, match="out of bounds"):
        render_single_preview(wav1, preview_dir=tmp_path / "p2", src_start_sec=5.0, src_end_sec=6.0)

    # AGT-25: stat() failure in render_audition_strip does not duplicate ok+error entries.
    wav_ok = _write_wav(tmp_path / "ok_slot.wav", _burst(0.4, sr), sr=sr)
    wav_gone = _write_wav(tmp_path / "vanish_slot.wav", _burst(0.4, sr), sr=sr)
    real_stat = Path.stat
    stat_calls = {"n": 0}

    def _fail_post_decode_stat(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == wav_gone:
            stat_calls["n"] += 1
            # Fail only on render_audition_strip's post-render stat (after decode finishes).
            if stat_calls["n"] >= 2:
                raise OSError("disk unplugged mid-strip")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", _fail_post_decode_stat)
    strip = render_audition_strip(
        [{"path": str(wav_ok)}, {"path": str(wav_gone)}],
        store=None,
        preview_dir=tmp_path / "aud_stat",
    )
    monkeypatch.undo()
    assert strip["slot_count"] == 1
    assert strip["error_count"] == 1
    assert [e["input_index"] for e in strip["entries"]] == [0, 1]
    assert [e["status"] for e in strip["entries"]] == ["ok", "error"]

    # R2-AGT-10: Bad item type in batch does not crash valid siblings; keep_paths protects batch.
    wavs = [
        _write_wav(tmp_path / f"batch_{i}.wav", _burst(0.25, sr, seed=30 + i), sr=sr)
        for i in range(4)
    ]
    old_prev = tmp_path / "data" / "renders" / "cli_previews" / "stale_old.wav"
    old_prev.parent.mkdir(parents=True, exist_ok=True)
    old_prev.write_bytes(b"old")
    os.utime(old_prev, (1_000_000, 1_000_000))

    batch_res = prepare_preview_batch(
        [
            {"path": str(wavs[0])},
            {"file_id": "not_an_int"},
            {"path": str(wavs[1]), "src_start_sec": "bad_float"},
            {"path": str(wavs[2])},
            {"path": str(wavs[3])},
        ],
        store=None,
        data_dir=tmp_path / "data",
        max_cached_files=2,
    )
    assert batch_res["count"] == 3
    assert batch_res["error_count"] == 2
    assert batch_res["partial_failure"] is True
    # All 3 newly returned preview files survive pruning even though max_cached_files=2!
    for p in batch_res["previews"]:
        assert Path(p["preview_path"]).is_file()
    assert not old_prev.exists()

    with pytest.raises(ValueError, match="max_files"):
        prune_preview_dir(tmp_path / "data", max_files=-1)

    # AGT-30: _write_pcm16_wav_atomic retries transient PermissionError on os.replace.
    orig_replace = os.replace
    attempts = {"n": 0}

    def _flaky_replace(src: Any, dst: Any) -> None:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise PermissionError("Windows AV lock")
        orig_replace(src, dst)

    monkeypatch.setattr(preview_mod.os, "replace", _flaky_replace)
    retry_dst = tmp_path / "retry_ok.wav"
    _write_pcm16_wav_atomic(retry_dst, _burst(0.1, 24_000), 24_000)
    assert retry_dst.is_file()
    assert attempts["n"] == 2


# ---------------------------------------------------------------------------
# 3. Service layer, --match-subtake 45s, exclusions, audition layers, CLI (AGT-6, 13, 15, 31, 33)
# ---------------------------------------------------------------------------


def test_service_exclusions_45s_sausage_subtake_count_and_audition_layers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sr = 48_000
    data_dir = tmp_path / "data"
    db_path = data_dir / "library.sqlite3"
    main_root = tmp_path / "main_sfx"
    export_root = tmp_path / "exports"

    # AGT-6: parse_exclusion_specs splits comma strings inside list values.
    fids, _slices, roots = parse_exclusion_specs({"exclude_roots": ["5,6", 7, None]})
    assert fids == set()
    assert roots == {5, 6, 7}

    # Build a 30s sausage WAV: takes at 1.0s & 12.0s are tonal (rejected by --tonality low),
    # take #3 at 26.0s (past the old 16s cap!) is a crisp 0.25s unpitched crack.
    sausage30 = np.zeros(int(30.0 * sr), dtype=np.float32)
    sausage30[int(1.0 * sr) : int(1.4 * sr)] = _tone(440.0, 0.4, sr, amp=0.8)
    sausage30[int(12.0 * sr) : int(12.4 * sr)] = _tone(523.25, 0.4, sr, amp=0.8)
    crack = _burst(0.24, sr, amp=0.9, seed=77)
    sausage30[int(26.0 * sr) : int(26.0 * sr) + crack.shape[0]] = crack
    _write_wav(main_root / "PackA" / "Thunder_Sausage_30s.wav", sausage30, sr=sr)
    _write_wav(main_root / "PackB" / "Thunder_Short_Hit.wav", _burst(0.3, sr, seed=78), sr=sr)
    _write_wav(export_root / "Out" / "Thunder_Export_Mix.wav", _burst(0.3, sr, seed=79), sr=sr)

    store = LibraryStore(db_path)
    r_main = store.add_root(main_root, label="Main")
    r_exp = store.add_root(export_root, label="Exports")
    scanner = LibraryScanner(db_path)
    scanner.scan_root(r_main.id)
    scanner.scan_root(r_exp.id)
    by_name = {r.filename: r for r in store.query_page(offset=0, limit=20)}
    sausage_id = by_name["Thunder_Sausage_30s.wav"].id
    short_id = by_name["Thunder_Short_Hit.wav"].id
    exp_id = by_name["Thunder_Export_Mix.wav"].id

    service = WhistleAgentService(db_path, store=store, owner="desktop")
    try:
        # AGT-31(a) & R2-AGT-5: --match-subtake finds take #3 at 26s and preserves sub_take_count=3!
        srch = service.search(
            {
                "query": "Thunder_Sausage_30s",
                "mode": "keyword",
                "max_dur": 0.45,
                "match_subtake": True,
                "tonality": "low",
                "limit": 5,
            }
        )
        assert srch["count"] == 1
        hit = srch["hits"][0]
        assert hit["sub_take_count"] == 3
        assert hit["matched_sub_take"]["index"] == 3
        assert 25.8 <= hit["reaper_item"]["src_start_sec"] <= 26.1

        # Inline audition preserves sub_take_count=3 (R2-AGT-5) and supports comma exclude_roots.
        aud_inline = service.prepare_audition(
            {
                "query": "Thunder_Sausage_30s",
                "mode": "keyword",
                "max_dur": 0.45,
                "match_subtake": True,
                "tonality": "low",
                "exclude_roots": [f"{r_exp.id},999"],
            }
        )
        slot0 = aud_inline["strips"][0]["slots"][0]
        assert slot0["sub_take_index"] == 3
        assert slot0["sub_take_count"] == 3

        # R2-AGT-6: Explicit items obey exclude_roots; per-layer audition params respected.
        aud_layers = service.prepare_audition(
            {
                "match_loudness": True,
                "gap_sec": 0.35,
                "exclude_roots": [r_exp.id],
                "layers": [
                    {
                        "layer_id": "raw_layer",
                        "items": [{"file_id": short_id}, {"file_id": exp_id}],
                        "match_loudness": False,
                        "gap_sec": 0.15,
                    }
                ],
            }
        )
        l_strip = aud_layers["strips"][0]
        assert l_strip["match_loudness"] is False
        assert l_strip["gap_sec"] == 0.15
        assert [s["file_id"] for s in l_strip["slots"]] == [short_id]

        # R2-AGT-6: Combining top-level items with layers raises ValueError.
        with pytest.raises(ValueError, match="both top-level 'items' and 'layers'"):
            service.prepare_audition(
                {
                    "items": [{"file_id": short_id}],
                    "layers": [{"layer_id": "a", "items": [{"file_id": short_id}]}],
                }
            )

        # R2-AGT-15 & AGT-15: inspect_items honors per-item slices, max_sub_takes & JSON null.
        insp = service.inspect_items(
            {
                "items": [
                    {
                        "file_id": sausage_id,
                        "src_start_sec": 25.5,
                        "src_end_sec": 27.0,
                    },
                    "not_a_dict",
                ],
                "min_silence_sec": None,
                "min_take_sec": None,
                "max_sub_takes": 1,
                "max_analyze_sec": 45.0,
            }
        )
        assert insp["count"] == 1
        assert insp["error_count"] == 1
        assert insp["items"][0]["analyzed_window"] == [25.5, 27.0]
        assert len(insp["items"][0]["sub_takes"]) == 1

        # CLI-level checks: AGT-6, AGT-33, R2-AGT-14
        monkeypatch.setenv("WHISTLE_CLI_DATA_DIR", str(data_dir))
        layers_json = tmp_path / "layers_ex.json"
        layers_json.write_text(
            json.dumps(
                {
                    "mode": "keyword",
                    "exclude_roots": [998],
                    "layers": [{"layer_id": "l1", "query": "Thunder", "limit": 10}],
                }
            ),
            encoding="utf-8",
        )
        rc, out_s, err_s = _run_cli(
            [
                "search",
                "--args-file",
                str(layers_json),
                "--exclude-roots",
                f"{r_exp.id},999",
                "--json",
            ]
        )
        assert rc == 0, err_s
        parsed = json.loads(out_s)
        layer_ids = {h["file_id"] for h in parsed["layers"][0]["hits"]}
        assert exp_id not in layer_ids
        assert short_id in layer_ids

        # R2-AGT-14: _parse_whole_int_list skips None; preview --concat --stereo errors cleanly.
        assert _parse_whole_int_list([123, None, "4,5"]) == [4, 5, 123]
        rc_ps, _, err_ps = _run_cli(
            ["preview", "--items", str(short_id), "--concat", "--stereo"]
        )
        assert rc_ps == 1
        assert "--stereo" in err_ps

        # R2-AGT-14: inspect with {"file_ids": null} + --ids parses cleanly (mock call_worker).
        null_insp = tmp_path / "null_insp.json"
        null_insp.write_text(json.dumps({"file_ids": None, "paths": None}), encoding="utf-8")
        captured_payload: dict[str, Any] = {}

        def _fake_call_worker(action: str, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            captured_payload.update(payload)
            return service.inspect_items(payload)

        monkeypatch.setattr("whistle_cli.cli.call_worker", _fake_call_worker)
        rc_ni, out_ni, err_ni = _run_cli(
            ["inspect", "--args-file", str(null_insp), "--ids", str(short_id), "--json"]
        )
        assert rc_ni == 0, err_ni
        assert captured_payload["file_ids"] == [short_id]
        assert json.loads(out_ni)["count"] == 1

        # AGT-33: non-dict layer element & fast-path sqlite3.Error caught in main() without trace.
        bad_layers = tmp_path / "bad_layers.json"
        bad_layers.write_text(
            json.dumps({"mode": "keyword", "layers": ["not-a-dict"]}), encoding="utf-8"
        )
        rc_bl, _, err_bl = _run_cli(["search", "--args-file", str(bad_layers)])
        assert rc_bl == 1
        assert "JSON object" in err_bl

        corrupt_db = tmp_path / "corrupt.sqlite3"
        corrupt_db.write_bytes(b"not a sqlite database")
        rc_db, _, err_db = _run_cli(["status", "--db", str(corrupt_db)])
        assert rc_db == 1
        assert "error:" in err_db
    finally:
        service.close()
        store.close()


def test_similar_pushdown_external_exclude_same_package_and_one_sided_ranges(
    tmp_path: Path,
) -> None:
    sr = 48_000
    data_dir = tmp_path / "data"
    db_path = data_dir / "library.sqlite3"
    main_root = tmp_path / "main_sfx"
    export_root = tmp_path / "export_sfx"

    seed_wav = _write_wav(main_root / "PackA" / "Seed_Hit.wav", _burst(0.8, sr, seed=1), sr=sr)
    _write_wav(main_root / "PackA" / "Sibling_SameDir.wav", _burst(0.8, sr, seed=2), sr=sr)
    _write_wav(main_root / "PackB" / "OtherPack_Good.wav", _burst(0.8, sr, seed=3), sr=sr)
    for i in range(15):
        _write_wav(
            export_root / "Exp" / f"Export_Dominant_{i:02d}.wav",
            _burst(0.4, sr, seed=10 + i),
            sr=sr,
        )

    store = LibraryStore(db_path)
    r_main = store.add_root(main_root, label="Main")
    r_exp = store.add_root(export_root, label="Exports")
    scanner = LibraryScanner(db_path)
    scanner.scan_root(r_main.id)
    scanner.scan_root(r_exp.id)
    by_name = {r.filename: r for r in store.query_page(offset=0, limit=50)}

    vec_dir = vector_dir_for_db(db_path, "large")
    v_index = LibraryVectorIndex(vec_dir, profile="large")
    t_dim, a_dim = v_index.profile.text_dim, v_index.profile.audio_dim

    def _vec(dim: int, v0: float, v1: float) -> np.ndarray:
        arr = np.zeros(dim, dtype=np.float32)
        arr[0] = v0
        arr[1] = v1
        arr /= float(np.linalg.norm(arr))
        return arr

    # Give export_root higher cosine similarity than main_root so without pushdown it crowds out!
    for rec in by_name.values():
        if rec.root_id == r_exp.id:
            tv, av = _vec(t_dim, 1.0, 0.0), _vec(a_dim, 1.0, 0.0)
        elif rec.filename == "OtherPack_Good.wav":
            tv, av = _vec(t_dim, 0.85, 0.52), _vec(a_dim, 0.85, 0.52)
        else:
            tv, av = _vec(t_dim, 0.98, 0.20), _vec(a_dim, 0.98, 0.20)
        v_index.append_text_batch([(rec.id, rec.mtime_ns, f"h:{rec.id}")], tv[np.newaxis, :])
        v_index.append_audio_batch(
            [(rec.id, rec.mtime_ns)],
            [(rec.id, rec.mtime_ns, 0.0, rec.duration_sec)],
            av[np.newaxis, :],
        )

    class _ConstTextEnc:
        def load(self) -> None:
            pass

        def encode_queries(self, texts: list[str]) -> np.ndarray:
            return np.stack([_vec(t_dim, 1.0, 0.0) for _ in texts], axis=0)

    class _ConstAudioEnc:
        def __init__(self) -> None:
            self.encoded_lengths: list[int] = []

        def load(self) -> None:
            pass

        def encode_texts(self, prompts: list[str]) -> np.ndarray:
            return np.stack([_vec(a_dim, 1.0, 0.0) for _ in prompts], axis=0)

        def encode_audio_items(
            self, items: list[tuple[np.ndarray, int]], batch_size: int = 1
        ) -> np.ndarray:
            for samples, _s in items:
                self.encoded_lengths.append(int(samples.shape[0]))
            return np.stack([_vec(a_dim, 1.0, 0.0) for _ in items], axis=0)

    a_enc = _ConstAudioEnc()
    engine = AiSearchEngine(store, v_index, text_encoder=_ConstTextEnc(), audio_encoder=a_enc)
    service = WhistleAgentService(
        db_path,
        store=store,
        engine_getter=lambda: engine,
        index_getter=lambda: v_index,
        owner="desktop",
    )
    try:
        # AGT-13: search_semantic pushes down excluded_roots & excluded_fids into vector scan.
        sem_res = service.search(
            {
                "query": "impact hit",
                "mode": "semantic",
                "exclude_roots": [r_exp.id],
                "exclude_ids": [by_name["Seed_Hit.wav"].id],
                "limit": 2,
            }
        )
        sem_names = [h["filename"] for h in sem_res["hits"]]
        assert "OtherPack_Good.wav" in sem_names
        assert not any(n.startswith("Export_Dominant") for n in sem_names)
        assert "Seed_Hit.wav" not in sem_names

        # AGT-13 & AGT-15: find_similar (file_id) pushes down exclude_roots & honors min_score=0.0.
        sim_lib = service.find_similar(
            {
                "file_id": by_name["Seed_Hit.wav"].id,
                "exclude_roots": [r_exp.id],
                "min_score": 0.0,
                "limit": 2,
            }
        )
        lib_names = [h["filename"] for h in sim_lib["hits"]]
        assert "OtherPack_Good.wav" in lib_names
        assert not any(n.startswith("Export_Dominant") for n in lib_names)

        # R2-AGT-11: External --path respects --exclude-same-package (by parent dir).
        sim_ext = service.find_similar(
            {
                "path": str(seed_wav),
                "exclude_roots": [r_exp.id],
                "exclude_same_package": True,
                "min_score": 0.0,
                "limit": 5,
            }
        )
        ext_names = [h["filename"] for h in sim_ext["hits"]]
        assert ext_names == ["OtherPack_Good.wav"]
        assert "Sibling_SameDir.wav" not in ext_names

        # R2-AGT-11: One-sided --start extends to EOF; one-sided --end starts at 0.0; reversed errs.
        a_enc.encoded_lengths.clear()
        sim_start_only = service.find_similar(
            {
                "file_id": by_name["Seed_Hit.wav"].id,
                "start_sec": 0.3,
                "exclude_roots": [r_exp.id],
                "min_score": 0.0,
                "limit": 2,
            }
        )
        assert "[0:00-0:00]" in sim_start_only["seed_label"]
        assert len(a_enc.encoded_lengths) == 1
        assert abs(a_enc.encoded_lengths[0] / float(sr) - 0.5) < 0.05

        a_enc.encoded_lengths.clear()
        service.find_similar(
            {
                "file_id": by_name["Seed_Hit.wav"].id,
                "end_sec": 0.4,
                "exclude_roots": [r_exp.id],
                "min_score": 0.0,
                "limit": 2,
            }
        )
        assert len(a_enc.encoded_lengths) == 1
        assert abs(a_enc.encoded_lengths[0] / float(sr) - 0.4) < 0.05

        with pytest.raises(ValueError, match="start_sec < end_sec"):
            service.find_similar(
                {"file_id": by_name["Seed_Hit.wav"].id, "start_sec": 0.6, "end_sec": 0.2}
            )
    finally:
        service.close()
        engine.close()
        v_index.close()
        store.close()


# ---------------------------------------------------------------------------
# 4. Symmetric -"phrase", \x00 stripping, AND operator, sqlite_fast (LIB-11, R2-AGT-1, AGT-14..20)
# ---------------------------------------------------------------------------


def test_symmetric_negated_phrases_nul_strip_and_explicit_and(tmp_path: Path) -> None:
    db_path = tmp_path / "syntax.sqlite3"
    sfx_root = tmp_path / "sfx"
    sfx_root.mkdir()
    conn = open_connection(db_path)
    ensure_schema(conn)
    conn.execute("INSERT INTO roots(path, label, is_online) VALUES (?, 'SFX', 1)", (str(sfx_root),))
    rows = [
        (1, None, "Door/door_slam_hard.wav", "door_slam_hard.wav", "wav", 10, 1, 1.0, 48000, 1, 16,
         "Door", "heavy door slam hard", ""),
        (1, None, "Door/door_creak_soft.wav", "door_creak_soft.wav", "wav", 10, 1, 1.0, 48000, 1,
         16, "Door", "wooden door creak soft", ""),
        (1, None, "Magic/magic_soft_chime.wav", "magic_soft_chime.wav", "wav", 10, 1, 1.0, 48000,
         1, 16, "Magic", "magic soft chime sparkle", ""),
        (1, None, "Magic/magic_bright_chime.wav", "magic_bright_chime.wav", "wav", 10, 1, 1.0,
         48000, 1, 16, "Magic", "magic bright chime shimmer", ""),
        (1, None, "Magic/magic_spark_whoosh.wav", "magic_spark_whoosh.wav", "wav", 10, 1, 1.0,
         48000, 1, 16, "Magic", "magic arcane spark whoosh", ""),
        (1, None, "Drums/kick_snare_loop.wav", "kick_snare_loop.wav", "wav", 10, 1, 1.0, 48000, 1,
         16, "Drums", "punchy kick snare drum", ""),
        (1, None, "Misc/abcdef_test.wav", "abcdef_test.wav", "wav", 10, 1, 1.0, 48000, 1, 16,
         "Misc", "abcdef clean", ""),
    ]
    conn.executemany(
        "INSERT INTO files(root_id, folder_id, rel_path, filename, ext, size_bytes, mtime_ns, "
        "duration_sec, sample_rate, channels, bit_depth, package, description, embedded_text) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()

    # Check exact FTS5 compilation symmetry between search_syntax and sqlite_fast.
    for q in ('door -"slam hard"', 'magic -"soft chime"', "kick AND snare", "abc\x00def"):
        j1, c1, p1 = build_where_clause(q, alias="f")
        j2, c2, p2 = _build_me_where(q, alias="f")
        assert (j1, c1, p1) == (j2, c2, p2), f"mismatch for {q!r}"

    store = LibraryStore(db_path)
    try:
        all_recs = store.query_page(limit=50, offset=0, sort_column="filename", sort_asc=True)

        # LIB-11 / R2-AGT-1: door -"slam hard" excludes only slam hard.
        kw_door = search_keyword_ro(db_path, 'door -"slam hard"', sort="filename")
        assert [h["filename"] for h in kw_door["hits"]] == ["door_creak_soft.wav"]
        assert [r.filename for r in filter_records_by_me_query(all_recs, 'door -"slam hard"')] == [
            "door_creak_soft.wav"
        ]

        # R2-AGT-1 / AGT-14: magic -"soft chime" keeps bright chime AND spark (never requires chime)
        kw_magic = search_keyword_ro(db_path, 'magic -"soft chime"', sort="filename")
        assert [h["filename"] for h in kw_magic["hits"]] == [
            "magic_bright_chime.wav",
            "magic_spark_whoosh.wav",
        ]

        # Verify hybrid mode fts_q quoting does NOT invert -"soft chime" into required "chime".
        vec_dir = vector_dir_for_db(db_path, "large")
        v_index = LibraryVectorIndex(vec_dir, profile="large")
        t_dim = v_index.profile.text_dim
        dummy_v = np.zeros((1, t_dim), dtype=np.float32)
        dummy_v[0, 0] = 1.0
        # Index only one unrelated file so hybrid invokes FTS5 branch and returns FTS hits!
        misc_rec = [r for r in all_recs if r.filename == "abcdef_test.wav"][0]
        v_index.append_text_batch([(misc_rec.id, misc_rec.mtime_ns, "h:misc")], dummy_v)

        class _ZeroTextEnc:
            def load(self) -> None:
                pass

            def encode_queries(self, texts: list[str]) -> np.ndarray:
                out = np.zeros((len(texts), t_dim), dtype=np.float32)
                out[:, 1] = 1.0  # Orthogonal to dummy_v so semantic hits = []
                return out

        engine = AiSearchEngine(store, v_index, text_encoder=_ZeroTextEnc())
        service = WhistleAgentService(
            db_path, store=store, engine_getter=lambda: engine, index_getter=lambda: v_index
        )
        try:
            hyb = service.search({"query": 'magic -"soft chime"', "mode": "hybrid", "limit": 10})
            hyb_names = sorted(h["filename"] for h in hyb["hits"])
            assert hyb_names == ["magic_bright_chime.wav", "magic_spark_whoosh.wav"]
        finally:
            service.close()
            engine.close()
            v_index.close()

        # R2-LIB-8: NUL byte stripped cleanly without OperationalError.
        kw_nul = search_keyword_ro(db_path, "abc\x00def")
        assert [h["filename"] for h in kw_nul["hits"]] == ["abcdef_test.wav"]

        # R2-LIB-14: Explicit uppercase AND skipped as conjunction operator.
        kw_and = search_keyword_ro(db_path, "kick AND snare")
        assert [h["filename"] for h in kw_and["hits"]] == ["kick_snare_loop.wav"]
        assert [r.filename for r in filter_records_by_me_query(all_recs, "kick AND snare")] == [
            "kick_snare_loop.wav"
        ]
    finally:
        store.close()


def test_sqlite_fast_unc_uri_immutable_reconnect_folder_case_unicode_col_and_diversity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # AGT-16: UNC 4-slash URI & percent-encoding of #, ?, %.
    unc_uri = _sqlite_readonly_uri(Path(r"\\server\share\pack #1 100%?q\lib.sqlite3"))
    assert unc_uri == "file:////server/share/pack%20%231%20100%25%3Fq/lib.sqlite3?mode=ro"
    ext_unc_uri = _sqlite_readonly_uri(Path(r"\\?\UNC\nas01\sfx\lib.sqlite3"), immutable=True)
    assert ext_unc_uri == "file:////nas01/sfx/lib.sqlite3?mode=ro&immutable=1"

    # Real local DB inside a directory with `#` and `%` characters opens cleanly read-only.
    tricky_dir = tmp_path / "pack #1 100%"
    db_path = tricky_dir / "library.sqlite3"
    sfx_root = tmp_path / "sfx_root"
    _write_wav(sfx_root / "Impacts" / "Wood" / "Wood_Crack_01.wav", _burst(0.2, 48_000))

    store = LibraryStore(db_path)
    root = store.add_root(sfx_root, label="Main")
    LibraryScanner(db_path).scan_root(root.id)

    # AGT-20: Non-ASCII collection name ('Épée' queried as 'épée').
    col = store.create_collection("Épée")
    store.add_folder_to_collection(col.id, root.id, None, "Impacts/Wood", label="Wood")

    # AGT-18: Mark root offline in DB while directory still exists (simulates reconnected drive).
    conn_w = open_connection(db_path)
    conn_w.execute("UPDATE roots SET is_online = 0, status = 'offline' WHERE id = ?", (root.id,))
    conn_w.commit()
    conn_w.close()
    store.close()

    # Reconnected drive is reported ONLINE by query_status_ro and searchable by search_keyword_ro!
    stat = query_status_ro(db_path)
    assert stat["roots"][0]["is_online"] is True

    res_on = search_keyword_ro(db_path, "Wood_Crack")
    assert [h["filename"] for h in res_on["hits"]] == ["Wood_Crack_01.wav"]

    # AGT-19: Backslash + case-mismatched folder_rel_path on Windows matches 'Impacts/Wood'.
    if os.name == "nt":
        res_fold = search_keyword_ro(db_path, "Wood_Crack", folder_rel_path=r"impacts\wood")
    else:
        res_fold = search_keyword_ro(db_path, "Wood_Crack", folder_rel_path=r"Impacts\Wood")
    assert [h["filename"] for h in res_fold["hits"]] == ["Wood_Crack_01.wav"]

    # AGT-20: Unicode casefold collection lookup matches 'Épée' with 'épée'.
    res_col = search_keyword_ro(db_path, "Wood_Crack", collection="épée")
    assert [h["filename"] for h in res_col["hits"]] == ["Wood_Crack_01.wav"]

    # AGT-33: Invalid diversity raises ValueError in sqlite_fast.
    with pytest.raises(ValueError, match="Unsupported diversity"):
        search_keyword_ro(db_path, "Wood_Crack", diversity="extreme")

    # AGT-16: _open_ro falls back to immutable=1 when RO dir fails to create -shm (no active -wal),
    # refuses immutable=1 when a non-empty -wal exists, and always propagates lock errors.
    chk = sqlite3.connect(str(db_path))
    chk.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    chk.close()

    orig_connect = sqlite3.connect
    seen_uris: list[str] = []

    def _ro_fail_then_imm(database: str, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        seen_uris.append(database)
        if "immutable=1" not in database:
            raise sqlite3.OperationalError("attempt to write a readonly database")
        return orig_connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite_fast_mod.sqlite3, "connect", _ro_fail_then_imm)
    imm_res = search_keyword_ro(db_path, "Wood_Crack")
    assert [h["filename"] for h in imm_res["hits"]] == ["Wood_Crack_01.wav"]
    assert any("immutable=1" in u for u in seen_uris)

    # Non-empty -wal sidecar must block immutable=1 fallback so stale/empty data is never returned.
    wal_sidecar = db_path.with_name(db_path.name + "-wal")
    wal_sidecar.write_bytes(b"WAL-HEADER-NONEMPTY")
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            search_keyword_ro(db_path, "Wood_Crack")
    finally:
        wal_sidecar.unlink(missing_ok=True)

    def _locked_connect(database: str, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(sqlite_fast_mod.sqlite3, "connect", _locked_connect)
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        search_keyword_ro(db_path, "Wood_Crack")
