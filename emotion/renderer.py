"""
emotion/renderer.py
Draws emotion overlays — badge, bar chart, and history graph — onto frames.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from emotion.detector import EmotionResult, EMOTIONS, EMOTION_COLOUR


class EmotionOverlay:
    """
    Renders emotion data onto a BGR frame.

    Three visual components:
      1. Badge      — dominant emotion label + confidence on face bbox
      2. Bar panel  — horizontal bar chart for all 7 emotions (top-right)
      3. History    — rolling line graph of dominant emotion confidence
    """

    PANEL_W  = 200
    PANEL_H  = 180
    GRAPH_H  = 60
    GRAPH_W  = 200
    HISTORY  = 60   # frames of history shown in graph

    def __init__(self) -> None:
        self._conf_history: deque[Tuple[str, float]] = deque(maxlen=self.HISTORY)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def draw(
        self,
        frame: np.ndarray,
        result: EmotionResult,
        bbox: Tuple[int, int, int, int],
        face_idx: int = 0,
    ) -> None:
        """Draw all emotion overlays for one face."""
        self._conf_history.append((result.dominant, result.confidence))

        self._draw_badge(frame, result, bbox)
        if face_idx == 0:   # show panel only for primary face
            self._draw_bar_panel(frame, result)
            self._draw_history_graph(frame)

    # ------------------------------------------------------------------
    # Badge (on face)
    # ------------------------------------------------------------------

    def _draw_badge(
        self,
        frame: np.ndarray,
        result: EmotionResult,
        bbox: Tuple[int, int, int, int],
    ) -> None:
        x0, y0, x1, y1 = bbox
        colour = result.colour
        label  = f"{result.dominant.upper()}  {result.confidence * 100:.0f}%"

        # Pill background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        pad = 6
        bx0, by0 = x0, y1 + 6
        bx1, by1 = x0 + tw + pad * 2, y1 + th + pad * 2 + 6

        overlay = frame.copy()
        cv2.rectangle(overlay, (bx0, by0), (bx1, by1), colour, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        cv2.putText(
            frame, label,
            (bx0 + pad, by1 - pad - 1),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (255, 255, 255), 1, cv2.LINE_AA,
        )

        # Coloured top border on bounding box
        cv2.line(frame, (x0, y0), (x1, y0), colour, 2)

    # ------------------------------------------------------------------
    # Bar panel (top-right corner)
    # ------------------------------------------------------------------

    def _draw_bar_panel(
        self,
        frame: np.ndarray,
        result: EmotionResult,
    ) -> None:
        h, w = frame.shape[:2]
        px = w - self.PANEL_W - 10
        py = 60   # below HUD

        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (px - 6, py - 4),
                      (px + self.PANEL_W + 6, py + self.PANEL_H + 4),
                      (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Title
        cv2.putText(frame, "EMOTION", (px, py + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (100, 200, 160), 1, cv2.LINE_AA)

        row_h = (self.PANEL_H - 20) // len(EMOTIONS)
        bar_max = self.PANEL_W - 60

        for i, emotion in enumerate(EMOTIONS):
            score  = result.scores.get(emotion, 0.0)
            colour = EMOTION_COLOUR[emotion]
            y      = py + 22 + i * row_h
            is_dom = (emotion == result.dominant)

            # Label
            label_colour = colour if is_dom else (120, 120, 120)
            cv2.putText(frame, emotion[:7], (px, y + 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                        label_colour, 1, cv2.LINE_AA)

            # Bar background
            bar_x = px + 58
            cv2.rectangle(frame, (bar_x, y + 1),
                          (bar_x + bar_max, y + row_h - 3),
                          (35, 35, 35), -1)

            # Bar fill
            fill_w = int(score * bar_max)
            if fill_w > 0:
                bar_colour = colour if is_dom else tuple(c // 2 for c in colour)
                cv2.rectangle(frame, (bar_x, y + 1),
                              (bar_x + fill_w, y + row_h - 3),
                              bar_colour, -1)

            # Percentage
            cv2.putText(frame, f"{score * 100:4.0f}%",
                        (bar_x + bar_max + 4, y + 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30,
                        (180, 180, 180), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # History graph (bottom-right)
    # ------------------------------------------------------------------

    def _draw_history_graph(self, frame: np.ndarray) -> None:
        if len(self._conf_history) < 2:
            return

        h, w = frame.shape[:2]
        gx = w - self.GRAPH_W - 10
        gy = h - self.GRAPH_H - 10

        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (gx - 4, gy - 16),
                      (gx + self.GRAPH_W + 4, gy + self.GRAPH_H + 4),
                      (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)

        cv2.putText(frame, "CONFIDENCE HISTORY",
                    (gx, gy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30,
                    (100, 200, 160), 1, cv2.LINE_AA)

        history = list(self._conf_history)
        n = len(history)
        step = self.GRAPH_W / max(self.HISTORY - 1, 1)

        # Grid lines at 25%, 50%, 75%
        for pct in [0.25, 0.50, 0.75]:
            y_grid = gy + self.GRAPH_H - int(pct * self.GRAPH_H)
            cv2.line(frame, (gx, y_grid), (gx + self.GRAPH_W, y_grid),
                     (45, 45, 45), 1)

        # Plot line
        for i in range(1, n):
            emotion_a, conf_a = history[i - 1]
            emotion_b, conf_b = history[i]
            x0 = gx + int((i - 1 + self.HISTORY - n) * step)
            x1 = gx + int((i     + self.HISTORY - n) * step)
            y0 = gy + self.GRAPH_H - int(conf_a * self.GRAPH_H)
            y1 = gy + self.GRAPH_H - int(conf_b * self.GRAPH_H)
            colour = EMOTION_COLOUR.get(emotion_b, (160, 160, 160))
            cv2.line(frame, (x0, y0), (x1, y1), colour, 1, cv2.LINE_AA)

        # Current value dot
        last_emotion, last_conf = history[-1]
        dot_x = gx + self.GRAPH_W
        dot_y = gy + self.GRAPH_H - int(last_conf * self.GRAPH_H)
        cv2.circle(frame, (dot_x, dot_y), 3,
                   EMOTION_COLOUR.get(last_emotion, (160, 160, 160)), -1)
