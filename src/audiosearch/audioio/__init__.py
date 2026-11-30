"""Audio decoding, header probing and error definitions."""

from .decode import DEFAULT_BLOCK_FRAMES, DecodedWindow, WavReader, open_wav, probe
from .errors import (
    AssetChangedError,
    AssetNotFoundError,
    AssetOfflineError,
    AudioError,
    DecodeError,
    SourceRangeError,
    UnsupportedFormatError,
)
from .wav import WavInfo, parse_wav, read_wav_info

__all__ = [
    "DEFAULT_BLOCK_FRAMES",
    "AssetChangedError",
    "AssetNotFoundError",
    "AssetOfflineError",
    "AudioError",
    "DecodeError",
    "DecodedWindow",
    "SourceRangeError",
    "UnsupportedFormatError",
    "WavInfo",
    "WavReader",
    "open_wav",
    "parse_wav",
    "probe",
    "read_wav_info",
]
