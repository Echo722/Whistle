"""Human-readable formatting helpers for table cells and waveform rulers."""

from __future__ import annotations

import math


def format_duration(seconds: float) -> str:
    try:
        val = float(seconds)
    except (TypeError, ValueError):
        return "0.00s"
    if not math.isfinite(val) or val <= 0.0:
        return "0.00s"
    total_cs = int(round(val * 100.0))
    if total_cs < 6000:
        return f"{total_cs / 100.0:.2f}s"
    total_secs, cs = divmod(total_cs, 100)
    mins, rem_secs = divmod(total_secs, 60)
    if mins < 60:
        return f"{mins}:{rem_secs:02d}.{cs:02d}"
    hours, mins = divmod(mins, 60)
    return f"{hours}:{mins:02d}:{rem_secs:02d}.{cs:02d}"


def format_sample_rate(rate_hz: int) -> str:
    if rate_hz <= 0:
        return "—"
    if rate_hz % 1000 == 0:
        return f"{rate_hz // 1000}k"
    return f"{rate_hz / 1000:.1f}k"


def format_channels(channels: int) -> str:
    if channels <= 0:
        return "—"
    if channels == 1:
        return "1ch"
    if channels == 2:
        return "2ch"
    return f"{channels}ch"


def format_bit_depth(bit_depth: int) -> str:
    if bit_depth <= 0:
        return "—"
    return f"{bit_depth}bit"


def format_size(size_bytes: int) -> str:
    if size_bytes <= 0:
        return "0 B"
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    if size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    return f"{size_bytes / (1024 * 1024 * 1024):.2f} GB"


def format_axis_time(seconds: float, span: float) -> str:
    try:
        val = float(seconds)
        sp = float(span)
    except (TypeError, ValueError):
        return "0:00"
    if not math.isfinite(val) or val <= 0.0:
        val = 0.0
    if not math.isfinite(sp):
        sp = 60.0
    if sp < 10.0:
        total_ms = int(round(val * 1000.0))
        total_s, ms = divmod(total_ms, 1000)
        mins, rem_s = divmod(total_s, 60)
        return f"{mins}:{rem_s:02d}.{ms:03d}"
    if sp < 60.0:
        total_cs = int(round(val * 100.0))
        total_s, cs = divmod(total_cs, 100)
        mins, rem_s = divmod(total_s, 60)
        return f"{mins}:{rem_s:02d}.{cs:02d}"
    total_s = int(round(val))
    mins, rem_s = divmod(total_s, 60)
    return f"{mins}:{rem_s:02d}"
