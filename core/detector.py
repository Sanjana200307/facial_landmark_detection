"""
core/detector.py
MediaPipe FaceLandmarker wrapper — compatible with mediapipe 0.10.x
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.face_landmarker import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    FaceLandmarkerResult,
)
from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
    VisionTaskRunningMode,
)

from utils.logger import get_logger

logger = get_logger(__name__)

MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = Path("face_landmarker.task")


def _ensure_model() -> str:
    if not MODEL_PATH.exists():
        logger.info("Downloading face_landmarker.task (~3 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        logger.info("Model saved to %s", MODEL_PATH)
    return str(MODEL_PATH)


@dataclass
class FaceResult:
    landmarks:    object
    pixel_coords: np.ndarray   # (N, 2) int32
    norm_coords:  np.ndarray   # (N, 3) float32
    bounding_box: Tuple[int, int, int, int] = field(default_factory=tuple)
    api_enrichment: Optional[dict] = None

    @property
    def num_landmarks(self) -> int:
        return len(self.pixel_coords)

    def get_landmark(self, index: int) -> Tuple[int, int]:
        return tuple(self.pixel_coords[index])

    def region_crop(self, frame: np.ndarray, padding: int = 20) -> np.ndarray:
        x0, y0, x1, y1 = self.bounding_box
        h, w = frame.shape[:2]
        x0 = max(0, x0 - padding)
        y0 = max(0, y0 - padding)
        x1 = min(w, x1 + padding)
        y1 = min(h, y1 + padding)
        return frame[y0:y1, x0:x1]


class FacialLandmarkDetector:
    """MediaPipe FaceLandmarker wrapper compatible with mediapipe 0.10.x"""

    REGIONS = {
        "left_eye":  [33, 160, 158, 133, 153, 144],
        "right_eye": [362, 385, 387, 263, 373, 380],
        "nose_tip":  [1, 2, 5],
        "mouth":     [61, 291, 13, 14, 17, 84, 314],
        "jaw":       [152, 175, 199, 200, 18, 83, 313],
    }

    def __init__(
        self,
        settings=None,
        max_num_faces: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        refine_landmarks: bool = True,
    ) -> None:
        # Accept either a settings object or direct kwargs
        if settings is not None:
            max_num_faces             = getattr(settings, "max_num_faces", max_num_faces)
            min_detection_confidence  = getattr(settings, "min_detection_confidence", min_detection_confidence)
            min_tracking_confidence   = getattr(settings, "min_tracking_confidence", min_tracking_confidence)

        self.max_num_faces = max_num_faces
        model_path = _ensure_model()

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionTaskRunningMode.VIDEO,
            num_faces=max_num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )

        self._landmarker   = FaceLandmarker.create_from_options(options)
        self._timestamp_ms = 0
        logger.debug("FaceLandmarker ready (max_faces=%d)", max_num_faces)

    def detect(self, frame: np.ndarray) -> List[FaceResult]:
        h, w = frame.shape[:2]
        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._timestamp_ms += 33
        result = self._landmarker.detect_for_video(mp_image, self._timestamp_ms)

        if not result.face_landmarks:
            return []

        faces = []
        for lm_list in result.face_landmarks:
            pixel, norm = self._extract_coords(lm_list, w, h)
            bbox = self._compute_bbox(pixel, w, h)
            faces.append(FaceResult(
                landmarks=lm_list,
                pixel_coords=pixel,
                norm_coords=norm,
                bounding_box=bbox,
            ))
        return faces

    def close(self) -> None:
        self._landmarker.close()

    @staticmethod
    def _extract_coords(lm_list, width, height):
        n     = len(lm_list)
        pixel = np.empty((n, 2), dtype=np.int32)
        norm  = np.empty((n, 3), dtype=np.float32)
        for i, lm in enumerate(lm_list):
            pixel[i] = (int(lm.x * width), int(lm.y * height))
            norm[i]  = (lm.x, lm.y, lm.z)
        return pixel, norm

    @staticmethod
    def _compute_bbox(pixel_coords, width, height):
        x_min = int(np.clip(pixel_coords[:, 0].min(), 0, width))
        y_min = int(np.clip(pixel_coords[:, 1].min(), 0, height))
        x_max = int(np.clip(pixel_coords[:, 0].max(), 0, width))
        y_max = int(np.clip(pixel_coords[:, 1].max(), 0, height))
        return x_min, y_min, x_max, y_max