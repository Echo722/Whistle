# ruff: noqa: E402  (the numpy import guard must run before project imports)
"""Behavioural checks for bounded WAV decoding and header probing.

These use synthetic WAVE files written during the test run; no real library
sample is read and nothing is written outside ``tmp_path``.
"""

from __future__ import annotations

import pytest

np = pytest.importorskip(
    "numpy",
    reason="Audio numeric tests need numpy; it is an optional extra, not a shared dev dependency",
)

from wav_fixtures import tone, write_extensible_wav, write_wav

from audiosearch.audioio import (
    AssetOfflineError,
    AudioError,
    SourceRangeError,
    open_wav,
    parse_wav,
    probe,
)


def test_probe_reports_original_geometry(tmp_path):
    path = write_wav(tmp_path / "stereo24.wav", np.zeros((4800, 2)), rate=96000, bit_depth=24)
    with open_wav(path) as reader:
        info = reader.info
        assert info.sample_rate_hz == 96000
        assert info.channel_count == 2
        assert info.bit_depth == 24
        assert info.frames == 4800
        assert info.sample_format == "pcm_s24"
        assert info.duration_seconds == pytest.approx(0.05)


def test_probe_returns_header_and_leaves_no_open_handle(tmp_path):
    path = write_wav(tmp_path / "probe.wav", np.zeros((960, 2)), rate=48000, bit_depth=24)
    info = probe(path)
    assert info.frames == 960
    assert info.channel_count == 2

    # The probe is header-only and must close what it opened: on Windows an
    # open handle blocks deletion, so a successful unlink proves the release.
    path.unlink()
    assert not path.exists()


def test_probe_reports_missing_file_as_offline(tmp_path):
    with pytest.raises(AssetOfflineError):
        probe(tmp_path / "absent.wav")


def test_extra_chunks_after_data_do_not_break_the_header_scan(tmp_path):
    path = write_wav(tmp_path / "tagged.wav", np.zeros((96, 1)), rate=48000)
    # Append a LIST chunk after the audio payload, as real BWF/INFO files do.
    raw = path.read_bytes()
    body = b"INFOISFT" + b"\x08\x00\x00\x00" + b"test\x00\x00\x00\x00"
    extra = b"LIST" + (len(body)).to_bytes(4, "little") + body
    path.write_bytes(raw + extra)
    with open_wav(path) as reader:
        assert reader.info.frames == 96


def test_missing_format_is_reported_not_guessed(tmp_path):
    path = tmp_path / "broken.wav"
    path.write_bytes(
        b"RIFF"
        + (16).to_bytes(4, "little")
        + b"WAVE"
        + b"junk"
        + (4).to_bytes(4, "little")
        + b"abcd"
    )
    with pytest.raises(AudioError):
        with path.open("rb") as stream:
            parse_wav(stream)


def test_extensible_float_is_decoded(tmp_path):
    samples = tone(4800, 48000, 440.0, amplitude=0.25)[:, None]
    path = write_extensible_wav(tmp_path / "ext.wav", samples)
    with open_wav(path) as reader:
        assert reader.info.sample_format == "float32"
        decoded, _ = reader.read_range(0.0, 0.05)
    assert decoded.shape == (2400, 1)
    assert np.allclose(decoded[:, 0], samples[:2400, 0], atol=1e-6)


def test_range_maps_back_to_the_same_source_seconds(tmp_path):
    rate = 8000
    samples = tone(rate * 2, rate, 100.0, amplitude=0.5)[:, None]
    path = write_wav(tmp_path / "tone.wav", samples, rate=rate)
    with open_wav(path) as reader:
        trimmed, first_frame = reader.read_range(0.5, 1.0)
        assert first_frame == rate // 2
        assert trimmed.shape[0] == rate // 2
        # The decoded window must be the same waveform as the source slice.
        assert np.allclose(trimmed[:, 0], samples[rate // 2 : rate, 0], atol=1e-4)
        assert reader.frame_to_seconds(first_frame) == pytest.approx(0.5)


def test_range_beyond_the_payload_is_rejected_not_silently_padded(tmp_path):
    path = write_wav(tmp_path / "short.wav", np.zeros((100, 1)), rate=48000)
    with open_wav(path) as reader:
        with pytest.raises(SourceRangeError):
            reader.frame_bounds(10.0, 10.5)


def test_long_file_is_streamed_in_bounded_blocks(tmp_path):
    rate = 8000
    seconds = 60
    path = write_wav(tmp_path / "long.wav", np.zeros((rate * seconds, 2)), rate=rate)
    with open_wav(path) as reader:
        sizes = [
            block.shape[0] for block in reader.iter_frames(0, rate * seconds, block_frames=1000)
        ]
    assert max(sizes) <= 1000
    assert sum(sizes) == rate * seconds
    # Blocks stay small and independent of the total file length.
    assert len(sizes) == (rate * seconds) // 1000


def test_short_read_is_a_decode_error_not_a_silent_pad(tmp_path):
    path = write_wav(tmp_path / "trunc.wav", np.zeros((4800, 1)), rate=48000)
    raw = path.read_bytes()
    path.write_bytes(raw[: len(raw) // 2])
    with open_wav(path) as reader:
        with pytest.raises(AudioError):
            reader.read_frames(0, reader.info.frames)
