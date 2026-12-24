"""Accelerator helpers shared across CUDA, Apple Silicon MPS and CPU.

Every pipeline stage and check uses the same device selection, cache clearing, synchronization,
fp64 fallback (MPS lacks float64) and memory sizing rather than branching on CUDA alone.
"""
from __future__ import annotations

import torch


def default(prefer: str = "cuda") -> str:
    """Best available accelerator (``cuda``, ``mps``, else ``cpu``); ``prefer="mps"`` checks MPS first."""
    order = ("mps", "cuda") if prefer == "mps" else ("cuda", "mps")
    for kind in order:
        if kind == "cuda" and torch.cuda.is_available():
            return "cuda"
        if kind == "mps" and torch.backends.mps.is_available():
            return "mps"
    return "cpu"


def is_accel(dev: torch.device | str) -> bool:
    """Whether ``dev`` is a GPU accelerator (CUDA or MPS)."""
    return torch.device(dev).type in ("cuda", "mps")


def f64_device(dev: torch.device | str) -> torch.device:
    """Where fp64 linear algebra runs for tensors on ``dev``: ``dev`` on CUDA, else CPU (MPS lacks fp64)."""
    d = torch.device(dev)
    return d if d.type == "cuda" else torch.device("cpu")


def enable_tf32(dev: torch.device | str) -> None:
    """Enable TF32 fp32 matmuls on CUDA (no-op on MPS and CPU)."""
    if torch.device(dev).type == "cuda":
        torch.set_float32_matmul_precision("high")


def empty_cache(dev: torch.device | str | None = None) -> None:
    """Release cached allocator blocks on CUDA or MPS."""
    t = None if dev is None else torch.device(dev).type
    if (t == "cuda" or t is None) and torch.cuda.is_available():
        torch.cuda.empty_cache()
    if (t == "mps" or t is None) and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def synchronize(dev: torch.device | str | None = None) -> None:
    """Wait for queued GPU work to finish on CUDA or MPS."""
    t = None if dev is None else torch.device(dev).type
    if (t == "cuda" or t is None) and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif (t == "mps" or t is None) and torch.backends.mps.is_available():
        torch.mps.synchronize()


def total_memory(dev: torch.device | str) -> int | None:
    """Device memory budget in bytes (VRAM on CUDA, ``recommended_max_memory`` on MPS, ``None`` on CPU)."""
    d = torch.device(dev)
    if d.type == "cuda":
        return int(torch.cuda.get_device_properties(d).total_memory)
    if d.type == "mps":
        return int(torch.mps.recommended_max_memory())
    return None


def reset_peak_memory(dev: torch.device | str) -> None:
    if torch.device(dev).type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)


def memory_report(dev: torch.device | str) -> str:
    """Compact GPU memory suffix for log lines (peak allocated on CUDA, current/driver allocated on MPS)."""
    d = torch.device(dev)
    if d.type == "cuda":
        return f", peak GPU memory {torch.cuda.max_memory_allocated(d) / 2**30:.1f} GiB"
    if d.type == "mps":
        cur = torch.mps.current_allocated_memory() / 2**30
        drv = torch.mps.driver_allocated_memory() / 2**30
        return f", MPS memory {cur:.1f} GiB ({drv:.1f} GiB driver)"
    return ""
