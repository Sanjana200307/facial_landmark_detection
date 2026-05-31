"""
core/renderer.py
Draws facial landmarks and HUD overlays using plain OpenCV.
(No mediapipe drawing_utils — compatible with mediapipe 0.10+)
"""

from __future__ import annotations

from typing import List

import cv2
import numpy as np

from core.detector import FaceResult
from utils.logger import get_logger

logger = get_logger(__name__)

# Colour palette (BGR)
C = {
    "mesh":     (0, 180, 100),
    "contour":  (0, 230, 160),
    "dot":      (0, 200, 120),
    "iris":     (80, 200, 255),
    "bbox":     (0, 200, 120),
    "accent":   (0, 210, 130),
    "hud_bg":   (15, 15, 15),
    "hud_txt":  (220, 255, 220),
    "api":      (30, 160, 255),
    "white":    (255, 255, 255),
}

# Face-oval contour indices (subset of 478 landmarks)
OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,
        397,365,379,378,400,377,152,148,176,149,150,136,
        172,58,132,93,234,127,162,21,54,103,67,109]

# Eye contour indices
L_EYE = [33,160,158,133,153,144]
R_EYE = [362,385,387,263,373,380]

# Lip indices
LIPS  = [61,146,91,181,84,17,314,405,321,375,291,
         308,324,318,402,317,14,87,178,88,95]


class LandmarkRenderer:
    def __init__(
        self,
        draw_mesh: bool = True,
        draw_contours: bool = True,
        draw_irises: bool = True,
        draw_bbox: bool = True,
        hud: bool = True,
    ) -> None:
        self.draw_mesh = draw_mesh
        self.draw_contours = draw_contours
        self.draw_irises = draw_irises
        self.draw_bbox = draw_bbox
        self.hud = hud

    def render(
        self,
        frame: np.ndarray,
        faces: List[FaceResult],
        fps: float = 0.0,
        frame_idx: int = 0,
    ) -> np.ndarray:
        for i, face in enumerate(faces):
            if self.draw_mesh:
                self._draw_dots(frame, face)
            if self.draw_contours:
                self._draw_poly(frame, face, OVAL,  C["contour"])
                self._draw_poly(frame, face, L_EYE, C["iris"])
                self._draw_poly(frame, face, R_EYE, C["iris"])
                self._draw_poly(frame, face, LIPS,  C["contour"])
            if self.draw_bbox:
                self._draw_bbox(frame, face, f"Face {i+1}")
            if face.api_enrichment:
                self._draw_api_badge(frame, face)
        if self.hud:
            self._draw_hud(frame, faces, fps, frame_idx)
        return frame

    # ------------------------------------------------------------------

    def _draw_dots(self, frame, face):
        for pt in face.pixel_coords:
            cv2.circle(frame, tuple(pt), 1, C["dot"], -1, cv2.LINE_AA)

    def _draw_poly(self, frame, face, indices, colour):
        pts = []
        for idx in indices:
            if idx < len(face.pixel_coords):
                pts.append(face.pixel_coords[idx])
        if len(pts) < 2:
            return
        pts = np.array(pts, dtype=np.int32)
        cv2.polylines(frame, [pts], isClosed=True,
                      color=colour, thickness=1, lineType=cv2.LINE_AA)

    def _draw_bbox(self, frame, face, label=""):
        x0, y0, x1, y1 = face.bounding_box
        tick = 12
        for px, py, dx, dy in [(x0,y0,1,1),(x1,y0,-1,1),(x0,y1,1,-1),(x1,y1,-1,-1)]:
            cv2.line(frame, (px, py), (px+dx*tick, py), C["accent"], 2)
            cv2.line(frame, (px, py), (px, py+dy*tick), C["accent"], 2)
        if label:
            cv2.putText(frame, label, (x0, y0-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, C["accent"], 1, cv2.LINE_AA)

    def _draw_api_badge(self, frame, face):
        e = face.api_enrichment or {}
        text = f"  {e.get('dominant_emotion','')}  age~{e.get('age','')}  "
        x0, y0 = face.bounding_box[0], face.bounding_box[1]
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.rectangle(frame, (x0, y0-th-20), (x0+tw+4, y0-8), C["api"], -1)
        cv2.putText(frame, text, (x0+2, y0-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, C["white"], 1, cv2.LINE_AA)

    def _draw_hud(self, frame, faces, fps, frame_idx):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0,0), (w,52), C["hud_bg"], -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
        total_lm = sum(f.num_landmarks for f in faces)
        line = (f"FPS {fps:5.1f}    FACES {len(faces)}    "
                f"LANDMARKS {total_lm}    FRAME {frame_idx:06d}")
        cv2.putText(frame, line, (12,22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, C["hud_txt"], 1, cv2.LINE_AA)
        cv2.line(frame, (0,52), (w,52), C["accent"], 1)
        wm = "MediaPipe FaceLandmarker | 478 landmarks"
        (ww,_),_ = cv2.getTextSize(wm, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.putText(frame, wm, (w-ww-10, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, C["accent"], 1, cv2.LINE_AA)
