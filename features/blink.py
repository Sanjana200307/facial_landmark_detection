"""
features/blink.py
Blink detection using Eye Aspect Ratio (EAR).

EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
When eyes are open EAR ≈ 0.3; during a blink it drops below ~0.21.

Reference: Soukupová & Čech, "Real-Time Eye Blink Detection Using
Facial Landmarks", 2016.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Dict, List, Tuple

import numpy as np

from config.settings import BlinkSettings
from utils.logger import get_logger

logger = get_logger(__name__)


# MediaPipe FaceLandmarker indices (478-point model)
LEFT_EYE  = [33, 160, 158, 133, 153, 144]   # p1..p6
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


class BlinkResult:
    """Result for a single frame."""

    def __init__(
        self,
        left_ear:   float,
        right_ear:  float,
        avg_ear:    float,
        blink_detected: bool,
        total_blinks:   int,
        blinks_per_min: float,
    ) -> None:
        self.left_ear       = left_ear
        self.right_ear      = right_ear
        self.avg_ear        = avg_ear
        self.blink_detected = blink_detected
        self.total_blinks   = total_blinks
        self.blinks_per_min = blinks_per_min

    def __repr__(self) -> str:
        return (f"BlinkResult(ear={self.avg_ear:.3f}, "
                f"blinks={self.total_blinks}, "
                f"bpm={self.blinks_per_min:.1f})")


class BlinkDetector:
    """
    Stateful blink detector. Call `update()` once per frame.

    Tracks:
      - Per-eye EAR values
      - Total blink count
      - Blinks-per-minute (rolling 60-second window)
    """

    def __init__(self, settings: BlinkSettings = BlinkSettings()) -> None:
        self.cfg              = settings
        self._consec_low      = 0          # consecutive frames below threshold
        self._total_blinks    = 0
        self._in_blink        = False
        self._blink_times:    deque[float] = deque()   # timestamps of blinks
        self._start_time      = time.time()

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def update(self, norm_coords: np.ndarray) -> BlinkResult:
        """
        Process one frame's landmark array (N×3, normalised).
        Returns a BlinkResult with EAR values and blink count.
        """
        left_ear  = self._ear(norm_coords, LEFT_EYE)
        right_ear = self._ear(norm_coords, RIGHT_EYE)
        avg_ear   = (left_ear + right_ear) / 2.0

        blink_now = self._detect(avg_ear)
        bpm       = self._blinks_per_minute()

        return BlinkResult(
            left_ear=left_ear,
            right_ear=right_ear,
            avg_ear=avg_ear,
            blink_detected=blink_now,
            total_blinks=self._total_blinks,
            blinks_per_min=bpm,
        )

    def reset(self) -> None:
        self._consec_low   = 0
        self._total_blinks = 0
        self._in_blink     = False
        self._blink_times.clear()
        self._start_time   = time.time()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _ear(coords: np.ndarray, indices: List[int]) -> float:
        """Compute Eye Aspect Ratio from 6 landmark indices."""
        try:
            p = coords[indices, :2]   # (6, 2) — x,y only
            # Vertical distances
            A = np.linalg.norm(p[1] - p[5])
            B = np.linalg.norm(p[2] - p[4])
            # Horizontal distance
            C = np.linalg.norm(p[0] - p[3])
            return float((A + B) / (2.0 * C + 1e-6))
        except IndexError:
            return 0.3   # default open-eye value

    def _detect(self, avg_ear: float) -> bool:
        """State machine: returns True on the frame a blink completes."""
        blink_now = False

        if avg_ear < self.cfg.ear_threshold:
            self._consec_low += 1
            self._in_blink    = True
        else:
            if self._in_blink and self._consec_low >= self.cfg.consec_frames:
                self._total_blinks += 1
                self._blink_times.append(time.time())
                blink_now = True
                logger.debug("Blink #%d detected (consec=%d)",
                             self._total_blinks, self._consec_low)
            self._consec_low = 0
            self._in_blink   = False

        return blink_now

    def _blinks_per_minute(self) -> float:
        """Rolling blinks-per-minute over the last 60 seconds."""
        now = time.time()
        # Drop timestamps older than 60 s
        while self._blink_times and now - self._blink_times[0] > 60:
            self._blink_times.popleft()
        elapsed = min(now - self._start_time, 60.0)
        if elapsed < 1:
            return 0.0
        return len(self._blink_times) / elapsed * 60
