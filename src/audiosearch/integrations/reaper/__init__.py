"""Lightweight UTF-8 file-channel utilities shared with ``reaper/audiosearch_spot_bridge.lua``."""

from .channel import (
    CONFIG_NAME,
    PROTOCOL,
    FileChannel,
    atomic_write,
    decode_message,
    encode_message,
    read_config,
)

__all__ = [
    "CONFIG_NAME",
    "PROTOCOL",
    "FileChannel",
    "atomic_write",
    "decode_message",
    "encode_message",
    "read_config",
]
