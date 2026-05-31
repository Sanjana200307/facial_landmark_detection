"""
tests/test_detector.py
Unit tests for FacialLandmarkDetector and FaceResult.
"""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.detector import FacialLandmarkDetector, FaceResult


# ---------------------------------------------------------------------------
# FaceResult tests
# ---------------------------------------------------------------------------

def _make_face_result(n_lm: int = 468) -> FaceResult:
    pixel = np.random.randint(0, 640, (n_lm, 2), dtype=np.int32)
    norm  = np.random.rand(n_lm, 3).astype(np.float32)
    return FaceResult(
        landmarks=MagicMock(),
        pixel_coords=pixel,
        norm_coords=norm,
        bounding_box=(10, 20, 200, 300),
    )


def test_face_result_num_landmarks():
    face = _make_face_result(468)
    assert face.num_landmarks == 468


def test_face_result_get_landmark_returns_tuple():
    face = _make_face_result()
    coord = face.get_landmark(0)
    assert isinstance(coord, tuple)
    assert len(coord) == 2


def test_face_result_region_crop_shape():
    face = _make_face_result()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    crop = face.region_crop(frame, padding=10)
    assert crop.ndim == 3
    assert crop.shape[2] == 3


def test_face_result_api_enrichment_defaults_none():
    face = _make_face_result()
    assert face.api_enrichment is None


# ---------------------------------------------------------------------------
# FacialLandmarkDetector tests
# ---------------------------------------------------------------------------

@patch("core.detector.mp_face_mesh.FaceMesh")
def test_detector_init(mock_mesh_cls):
    det = FacialLandmarkDetector(max_num_faces=1, min_detection_confidence=0.7)
    mock_mesh_cls.assert_called_once()


@patch("core.detector.mp_face_mesh.FaceMesh")
def test_detector_returns_empty_on_no_faces(mock_mesh_cls):
    mock_mesh = MagicMock()
    mock_mesh.process.return_value = MagicMock(multi_face_landmarks=None)
    mock_mesh_cls.return_value = mock_mesh

    det = FacialLandmarkDetector()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = det.detect(frame)
    assert results == []


@patch("core.detector.mp_face_mesh.FaceMesh")
def test_detector_returns_face_results(mock_mesh_cls):
    # Build a fake landmark with 468 entries
    fake_lm = MagicMock()
    fake_lm.landmark = [
        MagicMock(x=0.5, y=0.5, z=0.0) for _ in range(468)
    ]
    mock_mesh = MagicMock()
    mock_mesh.process.return_value = MagicMock(
        multi_face_landmarks=[fake_lm]
    )
    mock_mesh_cls.return_value = mock_mesh

    det = FacialLandmarkDetector()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = det.detect(frame)

    assert len(results) == 1
    assert isinstance(results[0], FaceResult)
    assert results[0].num_landmarks == 468


# ---------------------------------------------------------------------------
# FPSCounter tests
# ---------------------------------------------------------------------------

def test_fps_counter_zero_before_ticks():
    from utils.fps_counter import FPSCounter
    counter = FPSCounter()
    assert counter.fps == 0.0


def test_fps_counter_nonzero_after_ticks():
    import time
    from utils.fps_counter import FPSCounter
    counter = FPSCounter(smoothing=5)
    for _ in range(5):
        counter.tick()
        time.sleep(0.01)
    assert counter.fps > 0.0
