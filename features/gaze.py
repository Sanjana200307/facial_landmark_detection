"""
features/gaze.py
Gaze direction tracking using iris landmark positions.

MediaPipe FaceLandmarker (refine_landmarks=True) provides iris
landmarks 468-477. We compute the iris centre position relative
to the eye bounding box to determine gaze direction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from config.settings import GazeSettings
from utils.logger import get_logger

logger = get_logger(__name__)

# Iris landmark indices (available when refine_landmarks=True)
LEFT_IRIS  = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]

# Eye corner indices for bounding box
LEFT_EYE_CORNERS  = [33,  133]   # left, right corners
RIGHT_EYE_CORNERS = [362, 263]

# Eye vertical limits
LEFT_EYE_V  = [159, 145]   # top, bottom
RIGHT_EYE_V = [386, 374]


@dataclass
class GazeResult:
    # Normalised iris position within eye box: (0,0)=top-left (1,1)=bot-right
    left_ratio_h:  float   # 0 = far left, 1 = far right
    left_ratio_v:  float   # 0 = top, 1 = bottom
    right_ratio_h: float
    right_ratio_v: float

    direction_h: str   # "LEFT" | "CENTER" | "RIGHT"
    direction_v: str   # "UP"   | "CENTER" | "DOWN"

    @property
    def direction(self) -> str:
        parts = []
        if self.direction_v != "CENTER":
            parts.append(self.direction_v)
        if self.direction_h != "CENTER":
            parts.append(self.direction_h)
        return " ".join(parts) if parts else "CENTER"

    def __repr__(self) -> str:
        return (f"GazeResult(h={self.direction_h}, v={self.direction_v}, "
                f"L_h={self.left_ratio_h:.2f}, R_h={self.right_ratio_h:.2f})")


class GazeTracker:
    """
    Tracks gaze direction from iris landmarks.

    Requires refine_landmarks=True in FaceLandmarker (default in our detector).
    Falls back gracefully if iris landmarks are missing.
    """

    def __init__(self, settings: GazeSettings = GazeSettings()) -> None:
        self.cfg = settings

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def track(self, norm_coords: np.ndarray) -> Optional[GazeResult]:
        """
        Compute gaze from normalised landmark array (N, 3).
        Returns None if iris landmarks are unavailable.
        """
        if len(norm_coords) < 478:
            return None   # iris landmarks not present

        lh, lv = self._iris_ratio(norm_coords, LEFT_IRIS,
                                   LEFT_EYE_CORNERS, LEFT_EYE_V)
        rh, rv = self._iris_ratio(norm_coords, RIGHT_IRIS,
                                   RIGHT_EYE_CORNERS, RIGHT_EYE_V)

        avg_h = (lh + rh) / 2
        avg_v = (lv + rv) / 2

        dir_h = self._classify_h(avg_h)
        dir_v = self._classify_v(avg_v)

        return GazeResult(
            left_ratio_h=lh, left_ratio_v=lv,
            right_ratio_h=rh, right_ratio_v=rv,
            direction_h=dir_h, direction_v=dir_v,
        )

    def draw(
        self,
        frame: np.ndarray,
        norm_coords: np.ndarray,
        result: GazeResult,
        frame_w: int,
        frame_h: int,
    ) -> None:
        """Draw iris circles and gaze direction label."""
        self._draw_iris(frame, norm_coords, LEFT_IRIS,  frame_w, frame_h,
                        colour=(0, 220, 180))
        self._draw_iris(frame, norm_coords, RIGHT_IRIS, frame_w, frame_h,
                        colour=(0, 220, 180))

        # Gaze label near nose
        nose_x = int(norm_coords[4, 0] * frame_w)
        nose_y = int(norm_coords[4, 1] * frame_h)
        label  = f"GAZE: {result.direction}"
        cv2.putText(frame, label,
                    (nose_x - 60, nose_y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 220, 180), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _iris_ratio(
        self,
        coords: np.ndarray,
        iris_idx: list,
        corner_idx: list,
        vert_idx: list,
    ) -> Tuple[float, float]:
        """Return (horizontal_ratio, vertical_ratio) for one eye."""
        try:
            iris_cx = float(np.mean(coords[iris_idx, 0]))
            iris_cy = float(np.mean(coords[iris_idx, 1]))

            eye_left  = coords[corner_idx[0], 0]
            eye_right = coords[corner_idx[1], 0]
            eye_w     = eye_right - eye_left + 1e-6

            eye_top = coords[vert_idx[0], 1]
            eye_bot = coords[vert_idx[1], 1]
            eye_h   = eye_bot - eye_top + 1e-6

            ratio_h = (iris_cx - eye_left) / eye_w
            ratio_v = (iris_cy - eye_top)  / eye_h

            return float(np.clip(ratio_h, 0, 1)), float(np.clip(ratio_v, 0, 1))
        except (IndexError, ValueError):
            return 0.5, 0.5

    def _classify_h(self, ratio: float) -> str:
        t = self.cfg.horizontal_threshold
        if ratio < t:
            return "LEFT"
        if ratio > 1 - t:
            return "RIGHT"
        return "CENTER"

    def _classify_v(self, ratio: float) -> str:
        t = self.cfg.vertical_threshold
        if ratio < t:
            return "UP"
        if ratio > 1 - t:
            return "DOWN"
        return "CENTER"

    @staticmethod
    def _draw_iris(
        frame: np.ndarray,
        coords: np.ndarray,
        iris_idx: list,
        fw: int, fh: int,
        colour: tuple,
    ) -> None:
        pts = coords[iris_idx, :2]
        cx  = int(np.mean(pts[:, 0]) * fw)
        cy  = int(np.mean(pts[:, 1]) * fh)
        # Estimate iris radius from landmark spread
        r = int(np.mean([
            abs(pts[1, 0] - pts[3, 0]) * fw / 2,
            abs(pts[2, 1] - pts[4, 1]) * fh / 2,
        ]))
        cv2.circle(frame, (cx, cy), max(r, 4), colour, 1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 2,          colour, -1, cv2.LINE_AA)
