"""Runtime plumbing shared by the encoders: device choice, dtypes and metering.

Heavy imports (``torch``, ``transformers``) happen lazily inside functions so the
rest of the package — vectors, fusion, indexing — imports cleanly without a GPU
stack installed. Missing stacks raise ``ModelUnavailableError`` instead of
ImportError, so a service can report ``model_unavailable`` truthfully.
"""

from __future__ import annotations

import gc
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from .spaces import ModelUnavailableError


def require_torch():
    """Import torch or raise a typed model-unavailable error."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on install
        raise ModelUnavailableError(
            "PyTorch is not installed; install the inference extra before encoding"
        ) from exc
    return torch


def require_transformers():
    try:
        import transformers
    except ImportError as exc:  # pragma: no cover - depends on install
        raise ModelUnavailableError(
            "transformers is not installed; install the inference extra before encoding"
        ) from exc
    return transformers


@dataclass(frozen=True, slots=True)
class DevicePlan:
    """Where inference runs and in what precision."""

    device: str
    dtype: str
    reason: str

    @property
    def is_cuda(self) -> bool:
        return self.device.startswith("cuda")


_CUDA_PROBE_CACHE: tuple[bool, str] | None = None


def reset_cuda_probe_cache() -> None:
    """Clear the cached CUDA usability probe result (primarily for tests)."""
    global _CUDA_PROBE_CACHE
    _CUDA_PROBE_CACHE = None
    try:
        from audiosearch.ai import vector_store as _vs

        _vs._CUDA_TORCH_CACHE = None
    except Exception:
        pass


def _cuda_usable_safe(torch_mod: Any | None = None) -> bool:
    """Return True only when CUDA is actually usable according to ``probe_cuda``."""
    try:
        ok, _ = probe_cuda(torch_mod)
        return bool(ok)
    except Exception:
        return False


def probe_cuda(torch_mod: Any | None = None, *, force: bool = False) -> tuple[bool, str]:
    """Verify CUDA availability and execute a minimal kernel to catch arch/driver mismatches."""
    global _CUDA_PROBE_CACHE
    use_cache = torch_mod is None
    if use_cache and not force and _CUDA_PROBE_CACHE is not None:
        return _CUDA_PROBE_CACHE

    torch = torch_mod if torch_mod is not None else require_torch()
    try:
        available = bool(torch.cuda.is_available())
    except Exception as exc:  # pragma: no cover - broken driver
        result = (False, f"CUDA probe failed ({type(exc).__name__}: {exc})")
    else:
        if not available:
            result = (False, "no CUDA device")
        else:
            try:
                x = torch.ones((1,), dtype=torch.float32, device="cuda")
                val = float((x + x).sum().item())
                if val != 2.0:
                    raise RuntimeError(f"unexpected CUDA probe result: {val}")
                result = (True, "CUDA device available")
            except Exception as exc:
                result = (False, f"CUDA kernel probe failed ({type(exc).__name__}: {exc})")

    if use_cache:
        _CUDA_PROBE_CACHE = result
    return result


def plan_device(preference: str = "auto") -> DevicePlan:
    """Resolve ``auto``/``cpu``/``cuda`` without pretending a GPU is usable."""
    if preference == "cpu":
        return DevicePlan("cpu", "float32", "explicitly requested")
    if preference not in {"auto", "cuda"}:
        raise ValueError(f"unknown device preference: {preference}")
    ok, reason = probe_cuda()
    if ok:
        return DevicePlan("cuda", "float32", reason)
    if preference == "cuda":
        raise ModelUnavailableError(f"CUDA is unusable on this host: {reason}")
    return DevicePlan("cpu", "float32", reason)


@dataclass
class ResourceMeter:
    """Peak memory and wall-clock bookkeeping for one encoding run."""

    label: str
    started: float = field(default_factory=time.perf_counter)
    gpu_peak_bytes: int | None = None
    _peak_extra: int = 0

    def reset_gpu_peak(self) -> None:
        try:
            import torch
        except ImportError:
            return
        if not _cuda_usable_safe():
            return
        try:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        except Exception:
            pass

    def sample_gpu(self) -> int | None:
        try:
            import torch
        except ImportError:
            return None
        if not _cuda_usable_safe():
            return None
        try:
            peak = int(torch.cuda.max_memory_allocated())
        except Exception:
            return None
        self.gpu_peak_bytes = max(self.gpu_peak_bytes or 0, peak)
        return peak

    @property
    def elapsed_seconds(self) -> float:
        return time.perf_counter() - self.started

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "gpu_peak_bytes": self.gpu_peak_bytes,
        }


@contextmanager
def peak_memory():
    """Process peak RSS (Windows/Linux) plus CUDA peak while the block runs."""
    start_rss = _rss_bytes()
    try:
        import torch
    except ImportError:
        torch = None
    cuda_ok = torch is not None and _cuda_usable_safe()
    if cuda_ok and torch is not None:
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            cuda_ok = False
    try:
        yield
    finally:
        end_rss = _rss_bytes()
        gpu_peak = None
        if cuda_ok and torch is not None:
            try:
                gpu_peak = int(torch.cuda.max_memory_allocated())
            except Exception:
                gpu_peak = None
        rss_vals = [v for v in (start_rss, end_rss) if v is not None]
        _LAST_PEAK["rss_peak_bytes"] = max(rss_vals) if rss_vals else None
        _LAST_PEAK["gpu_peak_bytes"] = gpu_peak


_LAST_PEAK: dict[str, int | None] = {"rss_peak_bytes": None, "gpu_peak_bytes": None}


def last_peak() -> dict[str, int | None]:
    return dict(_LAST_PEAK)


def peak_rss_bytes() -> int | None:
    """Process peak resident set (Windows working set / POSIX ru_maxrss)."""
    return _rss_bytes()


def _rss_bytes() -> int | None:
    try:
        import resource  # POSIX only
    except ImportError:
        pass
    else:
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(usage) * (1024 if _is_linux() else 1)
    if _is_windows():
        return _windows_peak_rss()
    return None


def _is_linux() -> bool:
    import sys

    return sys.platform.startswith("linux")


def _is_windows() -> bool:
    import sys

    return sys.platform == "win32"


def _windows_peak_rss() -> int | None:
    """Peak working set via kernel32; no third-party dependency."""
    import ctypes
    import ctypes.wintypes as wintypes

    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # Without an explicit restype the pseudo-handle -1 is truncated to 32 bits.
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
        wintypes.DWORD,
    ]
    kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
    process = kernel32.GetCurrentProcess()
    if not kernel32.K32GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
        return None
    return int(counters.PeakWorkingSetSize)


def release_memory() -> None:
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if not _cuda_usable_safe():
        return
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass


__all__ = [
    "DevicePlan",
    "ResourceMeter",
    "last_peak",
    "peak_memory",
    "peak_rss_bytes",
    "plan_device",
    "probe_cuda",
    "release_memory",
    "require_torch",
    "require_transformers",
    "reset_cuda_probe_cache",
]
