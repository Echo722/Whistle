"""Lexicographically comparable natural sort keys for filenames, folder names, and paths."""

from __future__ import annotations

import functools
import re

_SPLIT_NUM_RE = re.compile(r"([0-9]+)")
_CTRL_CHARS = str.maketrans("", "", "\x00\x01\x02")


def _encode_digits(raw_digits: str) -> str:
    """Encode an ASCII digit run so binary string comparison matches numerical value."""
    stripped = raw_digits.lstrip("0")
    n = len(stripped)
    if n < 9:
        return f"{n}{stripped}"
    if n < 99:
        return f"9{n:02d}{stripped}"
    return f"999{n:06d}{stripped}"


def natural_sort_key(text: str | None) -> str:
    """Return a binary-comparable case-insensitive natural sort key for a single name.

    - Embedded non-negative integers of arbitrary length sort numerically
      (``1`` < ``2`` < ``10`` < ``100``).
    - Leading-zero variants with the same numerical value tie-break deterministically
      (``001`` < ``01`` < ``1``) via a trailing ``\\x02`` + folded text section.
    - Contains no ``\\x00`` or ``\\x01`` bytes so SQLite ``TEXT`` B-tree indexes and
      ``\\x01``-delimited path keys preserve strict segment-tuple ordering.
    """
    if not text:
        return ""
    s = str(text)
    if "\x00" in s or "\x01" in s or "\x02" in s:
        s = s.translate(_CTRL_CHARS)
        if not s:
            return ""
    folded = s.casefold()
    parts = _SPLIT_NUM_RE.split(folded)
    if len(parts) == 1:
        return folded
    for idx in range(1, len(parts), 2):
        parts[idx] = _encode_digits(parts[idx])
    return f"{''.join(parts)}\x02{folded}"


@functools.lru_cache(maxsize=8192)
def _cached_dir_natural_key(parent_dir: str) -> str:
    if "/" not in parent_dir:
        return natural_sort_key(parent_dir)
    return "\x01".join(natural_sort_key(seg) for seg in parent_dir.split("/"))


def natural_path_sort_key(path_text: str | None) -> str:
    """Return a segment-aware natural sort key for relative or slash-separated paths."""
    if not path_text:
        return ""
    norm = str(path_text).replace("\\", "/")
    slash_idx = norm.rfind("/")
    if slash_idx < 0:
        return natural_sort_key(norm)
    parent = norm[:slash_idx]
    leaf = norm[slash_idx + 1 :]
    return f"{_cached_dir_natural_key(parent)}\x01{natural_sort_key(leaf)}"


def natural_path_sort_key_with_leaf(
    path_text: str | None, leaf_nat_key: str
) -> str:
    """Fast path when ``natural_sort_key(filename)`` was already computed for the leaf."""
    if not path_text:
        return ""
    norm = str(path_text).replace("\\", "/")
    slash_idx = norm.rfind("/")
    if slash_idx < 0:
        return leaf_nat_key or natural_sort_key(norm)
    parent = norm[:slash_idx]
    return f"{_cached_dir_natural_key(parent)}\x01{leaf_nat_key}"


__all__ = [
    "natural_path_sort_key",
    "natural_path_sort_key_with_leaf",
    "natural_sort_key",
]
