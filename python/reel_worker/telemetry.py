from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager
from typing import Iterator, Optional


class StageTimer:
    def __init__(self, cuda_sync: bool = False) -> None:
        self.cuda_sync = cuda_sync
        self.durations_ms: dict[str, float] = {}

    def _sync(self) -> None:
        if not self.cuda_sync:
            return
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        self._sync()
        t0 = time.monotonic()
        try:
            yield
        finally:
            self._sync()
            self.durations_ms[name] = (time.monotonic() - t0) * 1000.0


def get_peak_rss_mb() -> Optional[float]:
    if sys.platform != "win32":
        try:
            import resource

            rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return rss_kb / 1024.0
        except Exception:
            return None
    return None


def get_peak_vram_mb() -> Optional[float]:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    except Exception:
        pass
    return None
