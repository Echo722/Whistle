"""Foreground-priority yielding coordinator for shared PyTorch/CUDA inference.

Serializes GPU/CPU encoder access across foreground interactive searches (desktop UI,
embedded IPC, Find Similar, warmup) and background incremental vector indexing so that:
- Foreground queries never starve behind multi-hour background indexing batches.
- Background indexing yields between mini-batches whenever foreground waiters arrive.
- Encoders are shared in-process instead of loading duplicate PyTorch/CUDA weights.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def _norm_cache_key(cache_root: Path | None) -> str:
    if cache_root is None:
        return ""
    try:
        return os.path.normcase(str(Path(cache_root).expanduser().resolve()))
    except OSError:
        return os.path.normcase(str(cache_root))


class InferenceCoordinator:
    """Thread-safe, foreground-priority yielding lock and shared encoder registry."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._owner: int | None = None
        self._depth: int = 0
        self._fg_waiters: int = 0
        self._text_encoders: dict[tuple[str, int, str], Any] = {}
        self._audio_encoders: dict[tuple[str, str], Any] = {}

    @property
    def foreground_waiters(self) -> int:
        with self._cond:
            return self._fg_waiters

    @property
    def has_foreground_waiters(self) -> bool:
        with self._cond:
            return self._fg_waiters > 0

    @contextmanager
    def foreground_slot(self) -> Iterator[None]:
        """Acquire exclusive inference slot with strict priority over background tasks."""
        tid = threading.get_ident()
        with self._cond:
            if self._owner == tid:
                self._depth += 1
            else:
                self._fg_waiters += 1
                try:
                    while self._owner is not None:
                        self._cond.wait()
                finally:
                    self._fg_waiters -= 1
                self._owner = tid
                self._depth = 1
        try:
            yield
        finally:
            with self._cond:
                self._depth -= 1
                if self._depth == 0:
                    self._owner = None
                    self._cond.notify_all()

    @contextmanager
    def background_slot(
        self,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> Iterator[None]:
        """Acquire exclusive inference slot only when no foreground task is active or waiting."""
        tid = threading.get_ident()
        with self._cond:
            if self._owner == tid:
                self._depth += 1
            else:
                while self._owner is not None or self._fg_waiters > 0:
                    if cancel_check is not None and cancel_check():
                        raise InterruptedError("Background inference cancelled while yielding")
                    self._cond.wait(timeout=0.05 if cancel_check is not None else None)
                self._owner = tid
                self._depth = 1
        try:
            yield
        finally:
            with self._cond:
                self._depth -= 1
                if self._depth == 0:
                    self._owner = None
                    self._cond.notify_all()

    def wait_for_foreground(
        self,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Yield while foreground tasks are waiting or running. Returns True if cancelled."""
        tid = threading.get_ident()
        with self._cond:
            while (self._owner is not None and self._owner != tid) or self._fg_waiters > 0:
                if cancel_check is not None and cancel_check():
                    return True
                self._cond.wait(timeout=0.05 if cancel_check is not None else None)
        return bool(cancel_check and cancel_check())

    def acquire_text_encoder(
        self,
        *,
        model_id: str,
        mrl_dim: int,
        cache_root: Path | None,
        factory: Callable[[], Any],
    ) -> Any:
        """Get or lazily load a shared text encoder. Caller must hold a slot."""
        key = (str(model_id), int(mrl_dim), _norm_cache_key(cache_root))
        with self._cond:
            enc = self._text_encoders.get(key)
        if enc is not None:
            return enc
        enc = factory()
        try:
            enc.load()
        except BaseException:
            if hasattr(enc, "close"):
                try:
                    enc.close()
                except Exception:
                    pass
            raise
        with self._cond:
            self._text_encoders[key] = enc
        return enc

    def acquire_audio_encoder(
        self,
        *,
        model_id: str,
        cache_root: Path | None,
        factory: Callable[[], Any],
    ) -> Any:
        """Get or lazily load a shared audio encoder. Caller must hold a slot."""
        key = (str(model_id), _norm_cache_key(cache_root))
        with self._cond:
            enc = self._audio_encoders.get(key)
        if enc is not None:
            return enc
        enc = factory()
        try:
            enc.load()
        except BaseException:
            if hasattr(enc, "close"):
                try:
                    enc.close()
                except Exception:
                    pass
            raise
        with self._cond:
            self._audio_encoders[key] = enc
        return enc

    def loaded_towers(self) -> list[str]:
        """Pure read-only inspection of currently loaded shared encoder towers."""
        loaded: list[str] = []
        with self._cond:
            if self._text_encoders:
                loaded.append("text")
            if self._audio_encoders:
                loaded.append("audio")
        return loaded

    def close_all(self) -> None:
        """Close and release all shared encoders (safe to call on shutdown)."""
        with self._cond:
            encoders = [
                *self._text_encoders.values(),
                *self._audio_encoders.values(),
            ]
            self._text_encoders.clear()
            self._audio_encoders.clear()
        for enc in encoders:
            if hasattr(enc, "close"):
                try:
                    enc.close()
                except Exception:
                    pass


__all__ = ["InferenceCoordinator"]
