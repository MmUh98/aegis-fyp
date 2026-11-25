from __future__ import annotations

from contextlib import contextmanager
import threading


class AnalysisBusyError(Exception):
    """Raised when bounded visual analysis capacity is unavailable."""


_slots = threading.BoundedSemaphore(2)
_local = threading.local()


@contextmanager
def analysis_slot(timeout: float | None = 30.0):
    depth = getattr(_local, "depth", 0)
    acquired = False
    if depth == 0:
        acquired = _slots.acquire() if timeout is None else _slots.acquire(timeout=timeout)
        if not acquired:
            raise AnalysisBusyError("Visual analysis capacity is busy.")
    _local.depth = depth + 1
    try:
        yield
    finally:
        _local.depth -= 1
        if acquired:
            _slots.release()
