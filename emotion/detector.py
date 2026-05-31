"""
emotion/detector.py

Local emotion detection — zero API calls, runs fully offline.

Two backends (auto-selected based on what's installed):
  1. FER  — pip install fer tensorflow      (easiest, recommended)
  2. DeepFace — pip install deepface        (heavier, more accurate)
  3. Fallback geometric classifier         (no extra installs, rule-based)

The geometric fallback uses MediaPipe landmark distances to approximate
emotions — not as accurate as a CNN, but works with zero extra packages.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)

EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

# ── Emotion colours for overlay (BGR) ──────────────────────────────────────
EMOTION_COLOUR: Dict[str, Tuple[int, int, int]] = {
    "angry":    (0,   0,   220),
    "disgust":  (0,   140, 0  ),
    "fear":     (130, 0,   130),
    "happy":    (0,   210, 210),
    "sad":      (200, 100, 0  ),
    "surprise": (0,   180, 255),
    "neutral":  (160, 160, 160),
}


# ─────────────────────────────────────────────────────────────────────────────
# Backend loaders
# ─────────────────────────────────────────────────────────────────────────────

def _try_fer():
    try:
        from fer import FER
        detector = FER(mtcnn=False)   # mtcnn=False → uses OpenCV, much faster
        logger.info("EmotionDetector backend: FER (CNN)")
        return detector, "fer"
    except ImportError:
        return None, None


def _try_deepface():
    try:
        import deepface  # noqa: F401
        logger.info("EmotionDetector backend: DeepFace")
        return None, "deepface"
    except ImportError:
        return None, None


# ─────────────────────────────────────────────────────────────────────────────
# Geometric (landmark-based) fallback classifier
# ─────────────────────────────────────────────────────────────────────────────

class _GeometricClassifier:
    """
    Rule-based emotion estimator from 478 MediaPipe landmarks.

    Uses distances / ratios between key facial points as heuristic
    features. Works without any extra packages.

    Accuracy is limited (~50-60%) but demonstrates the concept and
    works fully offline with no model download.
    """

    # ── Landmark indices (MediaPipe FaceLandmarker, 478 pts) ──────────────

    # Mouth
    MOUTH_LEFT  = 61
    MOUTH_RIGHT = 291
    MOUTH_TOP   = 13
    MOUTH_BOT   = 14
    MOUTH_CORNER_L = 57
    MOUTH_CORNER_R = 287

    # Eyes
    L_EYE_TOP = 159
    L_EYE_BOT = 145
    L_EYE_L   = 33
    L_EYE_R   = 133
    R_EYE_TOP = 386
    R_EYE_BOT = 374
    R_EYE_L   = 362
    R_EYE_R   = 263

    # Eyebrows
    L_BROW_INNER = 107
    L_BROW_OUTER = 70
    R_BROW_INNER = 336
    R_BROW_OUTER = 300
    L_BROW_MID   = 105
    R_BROW_MID   = 334

    # Nose / reference
    NOSE_TIP  = 4
    CHIN      = 152
    FOREHEAD  = 10

    def _dist(self, pts, a, b):
        return float(np.linalg.norm(pts[a] - pts[b]))

    def predict(self, norm_coords: np.ndarray) -> Dict[str, float]:
        """Return a probability-like dict over 7 emotions."""
        pts = norm_coords[:, :2]   # use x, y only

        face_h = self._dist(pts, self.FOREHEAD, self.CHIN) + 1e-6

        # ── Mouth openness ────────────────────────────────────────────────
        mouth_open = self._dist(pts, self.MOUTH_TOP, self.MOUTH_BOT) / face_h
        mouth_wide = self._dist(pts, self.MOUTH_LEFT, self.MOUTH_RIGHT) / face_h

        # Mouth corner angle (positive = smile, negative = frown)
        cl = pts[self.MOUTH_CORNER_L]
        cr = pts[self.MOUTH_CORNER_R]
        ml = pts[self.MOUTH_LEFT]
        mr = pts[self.MOUTH_RIGHT]
        corner_lift = ((cl[1] + cr[1]) / 2 - (ml[1] + mr[1]) / 2) / face_h
        # In image coords y increases downward, so negative = corners up = smile
        smile_score = -corner_lift * 20

        # ── Eye openness ──────────────────────────────────────────────────
        l_ear = self._dist(pts, self.L_EYE_TOP, self.L_EYE_BOT) / (
            self._dist(pts, self.L_EYE_L, self.L_EYE_R) + 1e-6)
        r_ear = self._dist(pts, self.R_EYE_TOP, self.R_EYE_BOT) / (
            self._dist(pts, self.R_EYE_L, self.R_EYE_R) + 1e-6)
        eye_open = (l_ear + r_ear) / 2

        # ── Brow raise ────────────────────────────────────────────────────
        l_brow_h = pts[self.L_EYE_TOP][1] - pts[self.L_BROW_MID][1]
        r_brow_h = pts[self.R_EYE_TOP][1] - pts[self.R_BROW_MID][1]
        brow_raise = ((l_brow_h + r_brow_h) / 2) / face_h
        brow_score = brow_raise * 15

        # ── Brow furrow (inner brows closer = angry) ──────────────────────
        brow_gap = self._dist(pts, self.L_BROW_INNER, self.R_BROW_INNER) / face_h
        furrow_score = max(0, 0.18 - brow_gap) * 30

        # ── Score mapping ─────────────────────────────────────────────────
        scores = {
            "happy":    max(0.0, smile_score + (mouth_wide - 0.3) * 5),
            "surprise": max(0.0, mouth_open * 8 + brow_score - 0.5),
            "angry":    max(0.0, furrow_score *0.4 + (0.25 - mouth_wide) * 1.5),
            "sad":      max(0.0, -smile_score + (0.25 - mouth_wide) * 2),
            "fear":     max(0.0, eye_open * 3 + brow_score - 1.2),
            "disgust":  max(0.0, furrow_score * 0.5 - smile_score * 0.3),
            "neutral":  1.0,
        }

        # Suppress neutral when a strong emotion fires
        emotion_strength = sum(v for k, v in scores.items() if k != "neutral")
        scores["neutral"] = max(0.0, 1.0 - emotion_strength * 0.6)

        # Softmax-like normalisation
        total = sum(scores.values()) + 1e-6
        return {k: v / total for k, v in scores.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Public class
# ─────────────────────────────────────────────────────────────────────────────

class EmotionDetector:
    """
    Detects emotions from a face crop or landmark coordinates.

    Auto-selects the best available backend:
      FER (CNN) > DeepFace > Geometric fallback

    Usage
    -----
    detector = EmotionDetector()
    result   = detector.detect(face_crop, norm_coords)
    # result.dominant  → "happy"
    # result.scores    → {"happy": 0.82, "neutral": 0.12, ...}
    # result.colour    → (0, 210, 210)   BGR for overlay
    """

    # Only call the CNN every N frames to keep real-time performance
    CNN_INTERVAL = 6

    def __init__(self, smoothing_window: int = 8) -> None:
        self._geo = _GeometricClassifier()
        self._fer_det, self._backend = None, "geometric"

        fer_obj, backend = _try_fer()
        if backend == "fer":
            self._fer_det, self._backend = fer_obj, "fer"
        else:
            _, backend = _try_deepface()
            if backend == "deepface":
                self._backend = "deepface"

        logger.info("EmotionDetector ready (backend=%s)", self._backend)

        # Temporal smoothing: rolling average over last N predictions
        self._history: deque[Dict[str, float]] = deque(maxlen=smoothing_window)
        self._cache: Optional[EmotionResult] = None
        self._call_count = 0

    @property
    def backend(self) -> str:
        return self._backend

    def detect(
        self,
        face_crop: np.ndarray,
        norm_coords: Optional[np.ndarray] = None,
    ) -> "EmotionResult":
        """
        Detect emotion from a face crop image.

        Parameters
        ----------
        face_crop   : BGR face crop (from FaceResult.region_crop)
        norm_coords : optional (N,3) landmark array for geometric assist
        """
        self._call_count += 1
        run_cnn = (self._call_count % self.CNN_INTERVAL == 0)

        scores: Optional[Dict[str, float]] = None

        if run_cnn:
            if self._backend == "fer":
                scores = self._run_fer(face_crop)
            elif self._backend == "deepface":
                scores = self._run_deepface(face_crop)

        # Fall back to geometric if CNN skipped or failed
        if scores is None and norm_coords is not None:
            scores = self._geo.predict(norm_coords)
        elif scores is None:
            scores = {e: 1.0 / len(EMOTIONS) for e in EMOTIONS}

        self._history.append(scores)
        smoothed = self._smooth()
        result = EmotionResult(smoothed)
        self._cache = result
        return result

    # ------------------------------------------------------------------

    def _run_fer(self, crop: np.ndarray) -> Optional[Dict[str, float]]:
        try:
            results = self._fer_det.detect_emotions(crop)
            if not results:
                return None
            raw = results[0]["emotions"]   # {"angry":0.1, "happy":0.8, ...}
            return raw
        except Exception as exc:
            logger.debug("FER error: %s", exc)
            return None

    def _run_deepface(self, crop: np.ndarray) -> Optional[Dict[str, float]]:
        try:
            from deepface import DeepFace
            r = DeepFace.analyze(crop, actions=["emotion"],
                                 enforce_detection=False, silent=True)
            raw = r[0]["emotion"] if isinstance(r, list) else r["emotion"]
            total = sum(raw.values()) + 1e-6
            return {k.lower(): v / total for k, v in raw.items()}
        except Exception as exc:
            logger.debug("DeepFace error: %s", exc)
            return None

    def _smooth(self) -> Dict[str, float]:
        """Average scores across the history window."""
        if not self._history:
            return {e: 1.0 / len(EMOTIONS) for e in EMOTIONS}
        avg: Dict[str, float] = {}
        for emotion in EMOTIONS:
            avg[emotion] = sum(h.get(emotion, 0.0) for h in self._history) / len(self._history)
        return avg


# ─────────────────────────────────────────────────────────────────────────────
# Result object
# ─────────────────────────────────────────────────────────────────────────────

class EmotionResult:
    """Holds a single emotion prediction with helpers for rendering."""

    def __init__(self, scores: Dict[str, float]) -> None:
        self.scores = scores
        self.dominant: str = max(scores, key=scores.get)
        self.confidence: float = scores[self.dominant]
        self.colour: Tuple[int, int, int] = EMOTION_COLOUR.get(
            self.dominant, (180, 180, 180)
        )

    def top_n(self, n: int = 3) -> List[Tuple[str, float]]:
        """Return top-n (emotion, score) pairs sorted by confidence."""
        return sorted(self.scores.items(), key=lambda x: x[1], reverse=True)[:n]

    def __repr__(self) -> str:
        return f"EmotionResult(dominant={self.dominant!r}, confidence={self.confidence:.2f})"
