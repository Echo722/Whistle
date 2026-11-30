# ruff: noqa: E402  (the numpy import guard must run before project imports)
"""Tests for resampling, L2 normalization, and embedding-space identity contracts."""

from __future__ import annotations

import pytest

np = pytest.importorskip(
    "numpy",
    reason="Audio numeric tests need numpy; it is an optional extra, not a shared dev dependency",
)

from audiosearch.audioio.resample import resample
from audiosearch.inference.spaces import EmbeddingSpace, SpaceMismatchError, l2_normalize


def test_resample_preserves_a_sine_and_its_amplitude():
    src = 96000
    seconds = 1.0
    t = np.arange(int(src * seconds)) / src
    signal = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    out = resample(signal, src, 48000)
    assert out.shape[0] == 48000
    mid = out[1000:-1000]
    expected_rms = 0.5 / np.sqrt(2.0)
    assert float(np.sqrt((mid**2).mean())) == pytest.approx(expected_rms, rel=0.02)


def test_resample_keeps_channels_independent():
    src = 48000
    t = np.arange(src) / src
    left = (0.4 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    right = (0.7 * np.sin(2 * np.pi * 660.0 * t)).astype(np.float32)
    out = resample(np.stack([left, right], axis=1), src, 24000)
    assert out.shape == (24000, 2)
    assert float(np.sqrt((out[:, 0][500:-500] ** 2).mean())) < float(
        np.sqrt((out[:, 1][500:-500] ** 2).mean())
    )


def test_resample_identity_when_rates_match():
    signal = np.arange(100, dtype=np.float32)
    assert np.array_equal(resample(signal, 48000, 48000), signal)


def test_resample_rejects_bad_rates():
    with pytest.raises(ValueError):
        resample(np.zeros(10, dtype=np.float32), 0, 48000)


def test_normalize_raises_on_zero_vector_instead_of_returning_nan():
    with pytest.raises(ValueError, match="zero"):
        l2_normalize(np.zeros((2, 4), dtype=np.float32))


def test_space_id_changes_with_revision_tower_or_preprocessing():
    base = EmbeddingSpace("m", "a" * 40, "text", "v1", 8, True)
    same = EmbeddingSpace("m", "a" * 40, "text", "v1", 8, True)
    assert base.space_id == same.space_id
    assert base.space_id != EmbeddingSpace("m", "b" * 40, "text", "v1", 8, True).space_id
    assert base.space_id != EmbeddingSpace("m", "a" * 40, "audio", "v1", 8, True).space_id
    assert base.space_id != EmbeddingSpace("m", "a" * 40, "text", "v2", 8, True).space_id
    with pytest.raises(SpaceMismatchError):
        base.require_same(EmbeddingSpace("m", "a" * 40, "audio", "v1", 8, True))
