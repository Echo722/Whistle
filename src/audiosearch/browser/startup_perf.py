"""Zero-dependency startup timing profiler writing compact phase logs."""

from __future__ import annotations

import os
import threading
import time
from datetime import datetime
from pathlib import Path

STARTUP_LOG_FILENAME = "startup-perf.log"
_MAX_LOG_BYTES = 256 * 1024
_KEEP_LOG_BYTES = 128 * 1024


class StartupProfiler:
    """Record monotonic phase timings from process launch through post-show readiness."""

    def __init__(
        self,
        *,
        log_path: Path | None = None,
        t0_mono: float | None = None,
        enabled: bool | None = None,
    ) -> None:
        if t0_mono is None:
            raw_env = os.environ.get("WHISTLE_LAUNCH_MONO", "").strip()
            try:
                t0_mono = float(raw_env) if raw_env else time.perf_counter()
            except ValueError:
                t0_mono = time.perf_counter()
        self._t0 = float(t0_mono)
        self._log_path = Path(log_path) if log_path is not None else None
        if enabled is None:
            in_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))
            enabled = (self._log_path is not None) or (not in_pytest)
        self._enabled = bool(enabled)
        self._lock = threading.Lock()
        self._marks: list[tuple[str, float]] = []
        self._seen: set[str] = set()
        self._flushed = False

    def set_log_path(self, log_path: Path) -> None:
        with self._lock:
            self._log_path = Path(log_path)

    def mark(self, name: str, *, once: bool = True) -> float:
        """Record elapsed milliseconds since process launch for ``name``."""
        elapsed_ms = max(0.0, (time.perf_counter() - self._t0) * 1000.0)
        with self._lock:
            if once and name in self._seen:
                return elapsed_ms
            self._seen.add(name)
            self._marks.append((str(name), elapsed_ms))
        return elapsed_ms

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            return {name: ms for name, ms in self._marks}

    def format_line(self, *, extra: dict[str, object] | None = None) -> str:
        ts = datetime.now().isoformat(timespec="seconds")
        with self._lock:
            parts = [f"{name}={ms:.1f}ms" for name, ms in self._marks]
        if extra:
            for k, v in extra.items():
                parts.append(f"{k}={v}")
        return f"[{ts}] pid={os.getpid()} " + " ".join(parts)

    def flush(self, *, extra: dict[str, object] | None = None, force: bool = False) -> Path | None:
        """Append one summary line to ``startup-perf.log`` (rotating softly above 256 KiB)."""
        with self._lock:
            if not self._enabled or self._log_path is None:
                return None
            if self._flushed and not force:
                return self._log_path
            target = self._log_path
            self._flushed = True
        line = self.format_line(extra=extra) + "\n"
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.stat().st_size > _MAX_LOG_BYTES:
                raw = target.read_bytes()
                tail = raw[-_KEEP_LOG_BYTES:]
                nl = tail.find(b"\n")
                if nl >= 0:
                    tail = tail[nl + 1 :]
                target.write_bytes(tail)
            with target.open("a", encoding="utf-8") as fh:
                fh.write(line)
            return target
        except OSError:
            return None


__all__ = ["STARTUP_LOG_FILENAME", "StartupProfiler"]
