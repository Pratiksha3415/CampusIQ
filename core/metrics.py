"""System metrics and lightweight telemetry utilities using psutil.

Measures REAL process memory usage and wall-clock latency.
Never returns fabricated or placeholder measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional
import os
import time

import psutil


@dataclass
class MemorySnapshot:
    """Actual memory footprint captured at a point in time."""

    process_rss_mb: float
    system_used_gb: float
    system_total_gb: float
    system_percent: float


def get_memory_snapshot() -> MemorySnapshot:
    """Capture current process RSS and system RAM utilization using psutil."""
    proc = psutil.Process(os.getpid())
    rss_bytes = proc.memory_info().rss
    vm = psutil.virtual_memory()
    return MemorySnapshot(
        process_rss_mb=round(rss_bytes / (1024 * 1024), 2),
        system_used_gb=round(vm.used / (1024 ** 3), 2),
        system_total_gb=round(vm.total / (1024 ** 3), 2),
        system_percent=round(float(vm.percent), 1),
    )


def get_system_info() -> Dict[str, object]:
    """Return basic hardware details relevant to running local LLMs on 8 GB RAM."""
    vm = psutil.virtual_memory()
    return {
        "total_ram_gb": round(vm.total / (1024 ** 3), 2),
        "available_ram_gb": round(vm.available / (1024 ** 3), 2),
        "ram_percent_used": round(float(vm.percent), 1),
        "cpu_cores_physical": psutil.cpu_count(logical=False) or 0,
        "cpu_cores_logical": psutil.cpu_count(logical=True) or 0,
        "process_rss_mb": get_memory_snapshot().process_rss_mb,
    }


class LatencyTimer:
    """Simple monotonic context manager for measuring real wall-clock duration."""

    def __init__(self) -> None:
        self._start: Optional[float] = None
        self.elapsed_seconds: float = 0.0

    def __enter__(self) -> "LatencyTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._start is not None:
            self.elapsed_seconds = round(time.perf_counter() - self._start, 3)
