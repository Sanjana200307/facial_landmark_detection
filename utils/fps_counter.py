"""
utils/fps_counter.py
Rolling-average FPS counter.
"""

from __future__ import annotations

import time
from collections import deque


class FPSCounter:
    """
    Tracks frames-per-second using a sliding window of timestamps.

    Parameters
    ----------
    smoothing : int
        Number of recent frame intervals to average over.
    """

    def __init__(self, smoothing: int = 30) -> None:
        self._timestamps: deque[float] = deque(maxlen=smoothing)

    def tick(self) -> None:
        """Record a new frame timestamp. Call once per processed frame."""
        self._timestamps.append(time.perf_counter())

    @property
    def fps(self) -> float:
        """Current smoothed FPS. Returns 0.0 until at least 2 ticks."""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed
