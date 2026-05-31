"""
features/drowsiness.py
Drowsiness / fatigue alert system.

Combines three signals:
  1. Low blink rate    (< N blinks/min)
  2. Prolonged eye closure  (EAR low for extended period)
  3. Yawning           (mouth openness ratio exceeds threshold)

Fires an alert when any combination crosses configured thresholds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import cv2
import numpy as np

from config.settings import DrowsinessSettings
from features.blink import BlinkResult
from utils.logger import get_logger

logger = get_logger(__name__)

# Mouth landmark indices for yawn detection
MOUTH_TOP = 13
MOUTH_BOT = 14
FACE_TOP  = 10    # forehead
FACE_BOT  = 152   # chin


class AlertLevel(Enum):
    NONE    = 0
    MILD    = 1   # one signal
    MODERATE= 2   # two signals
    SEVERE  = 3   # all three signals


@dataclass
class DrowsinessResult:
    alert_level:      AlertLevel
    low_blink_rate:   bool
    eyes_closing:     bool
    yawning:          bool
    mouth_ratio:      float
    blinks_per_min:   float
    avg_ear:          float
    message:          str = ""

    @property
    def is_alert(self) -> bool:
        return self.alert_level != AlertLevel.NONE

    def __repr__(self) -> str:
        return (f"DrowsinessResult(level={self.alert_level.name}, "
                f"bpm={self.blinks_per_min:.1f}, ear={self.avg_ear:.3f}, "
                f"yawn={self.yawning})")


class DrowsinessDetector:
    """
    Detects driver/operator drowsiness from blink and landmark data.

    Usage
    -----
    detector = DrowsinessDetector()
    result   = detector.update(blink_result, norm_coords)
    if result.is_alert:
        print(result.message)
    """

    # EAR below threshold for this many consecutive frames = eyes closing
    EYES_CLOSING_FRAMES = 48   # ~1.6 s at 30 fps

    def __init__(self, settings: DrowsinessSettings = DrowsinessSettings()) -> None:
        self.cfg              = settings
        self._low_ear_frames  = 0
        self._alert_start:    Optional[float] = None

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def update(
        self,
        blink_result: BlinkResult,
        norm_coords:  np.ndarray,
    ) -> DrowsinessResult:
        """Evaluate one frame and return a DrowsinessResult."""
        mouth_ratio = self._mouth_openness(norm_coords)

        # ── Signal 1: low blink rate ─────────────────────────────────
        low_blink = (
            blink_result.blinks_per_min < self.cfg.blink_rate_low
            and blink_result.total_blinks > 5   # ignore first few seconds
        )

        # ── Signal 2: prolonged eye closure ──────────────────────────
        if blink_result.avg_ear < 0.21:
            self._low_ear_frames += 1
        else:
            self._low_ear_frames = 0
        eyes_closing = self._low_ear_frames >= self.EYES_CLOSING_FRAMES

        # ── Signal 3: yawning ─────────────────────────────────────────
        yawning = mouth_ratio > self.cfg.yawn_threshold

        # ── Alert level ───────────────────────────────────────────────
        signals    = sum([low_blink, eyes_closing, yawning])
        alert_level = AlertLevel(min(signals, 3))

        message = self._build_message(alert_level, low_blink, eyes_closing, yawning,
                                      blink_result.blinks_per_min)

        if alert_level != AlertLevel.NONE:
            logger.debug("Drowsiness alert: %s", message)

        return DrowsinessResult(
            alert_level=alert_level,
            low_blink_rate=low_blink,
            eyes_closing=eyes_closing,
            yawning=yawning,
            mouth_ratio=mouth_ratio,
            blinks_per_min=blink_result.blinks_per_min,
            avg_ear=blink_result.avg_ear,
            message=message,
        )

    def draw(
        self,
        frame: np.ndarray,
        result: DrowsinessResult,
    ) -> None:
        """Render drowsiness alert overlay onto frame."""
        if not result.is_alert:
            return

        h, w = frame.shape[:2]
        colours = {
            AlertLevel.MILD:     (0,   200, 255),
            AlertLevel.MODERATE: (0,   140, 255),
            AlertLevel.SEVERE:   (0,   0,   255),
        }
        colour = colours.get(result.alert_level, (180, 180, 180))

        # Flashing border for severe
        if result.alert_level == AlertLevel.SEVERE:
            if int(time.time() * 2) % 2 == 0:
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), colour, 6)

        # Alert banner
        banner_h = 44
        overlay  = frame.copy()
        cv2.rectangle(overlay, (0, h - banner_h), (w, h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        cv2.putText(
            frame,
            f"  ⚠  {result.message}",
            (12, h - 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            colour, 1, cv2.LINE_AA,
        )

        # Signal indicators
        indicators = []
        if result.low_blink_rate:
            indicators.append(f"BLINK {result.blinks_per_min:.0f}/min")
        if result.eyes_closing:
            indicators.append("EYES CLOSING")
        if result.yawning:
            indicators.append("YAWNING")

        cv2.putText(
            frame,
            "  |  ".join(indicators),
            (12, h - banner_h - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.36,
            colour, 1, cv2.LINE_AA,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _mouth_openness(norm_coords: np.ndarray) -> float:
        """Mouth open ratio relative to face height."""
        try:
            mouth_open = abs(norm_coords[MOUTH_BOT, 1] - norm_coords[MOUTH_TOP, 1])
            face_h     = abs(norm_coords[FACE_BOT,  1] - norm_coords[FACE_TOP,  1]) + 1e-6
            return float(mouth_open / face_h)
        except IndexError:
            return 0.0

    @staticmethod
    def _build_message(
        level: AlertLevel,
        low_blink: bool,
        eyes_closing: bool,
        yawning: bool,
        bpm: float,
    ) -> str:
        if level == AlertLevel.NONE:
            return ""
        if level == AlertLevel.SEVERE:
            return "SEVERE DROWSINESS DETECTED — TAKE A BREAK"
        if level == AlertLevel.MODERATE:
            return "MODERATE FATIGUE — Stay Alert"
        if eyes_closing:
            return "Eyes closing — Wake up!"
        if yawning:
            return "Yawning detected — Fatigue warning"
        if low_blink:
            return f"Low blink rate ({bpm:.0f}/min) — Possible fatigue"
        return "Drowsiness signal detected"
