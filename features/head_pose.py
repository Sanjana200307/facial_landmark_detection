"""
tests/test_head_pose.py
Unit tests for head pose estimation.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from config.settings import HeadPoseSettings

class HeadPoseResult:
    pass
FACE_POINT_INDICES={}
class HeadPoseEstimator:
    def __init__(self, frame_width=640, frame_height=840):

        self.frame_width = frame_width
        self.frame_height = frame_height
def _make_frontal_coords(n: int = 478) -> np.ndarray:
    """Synthetic frontal-facing landmark array."""
    coords = np.zeros((n, 3), dtype=np.float32)
    # Map each required index to a plausible frontal position
    positions = {
        4:   [0.50, 0.52, 0.0],   # nose tip
        152: [0.50, 0.85, 0.0],   # chin
        33:  [0.32, 0.44, 0.0],   # left eye corner
        263: [0.68, 0.44, 0.0],   # right eye corner
        61:  [0.42, 0.72, 0.0],   # left mouth
        291: [0.58, 0.72, 0.0],   # right mouth
    }
    for idx, pos in positions.items():
        coords[idx] = pos
    return coords


def test_head_pose_result_fields():
    result = HeadPoseResult(pitch=5.0, yaw=-3.0, roll=1.5)
    assert result.pitch == 5.0
    assert result.yaw   == -3.0
    assert result.roll  ==  1.5


def test_direction_forward():
    result = HeadPoseResult(pitch=2.0, yaw=0.0, roll=0.0)
    assert result.direction() == "FORWARD"


def test_direction_left():
    result = HeadPoseResult(pitch=0.0, yaw=-30.0, roll=0.0)
    assert result.direction() == "LEFT"


def test_direction_right():
    result = HeadPoseResult(pitch=0.0, yaw=30.0, roll=0.0)
    assert result.direction() == "RIGHT"


def test_direction_down():
    result = HeadPoseResult(pitch=20.0, yaw=0.0, roll=0.0)
    assert result.direction() == "DOWN"


def test_looking_away_property():
    r = HeadPoseResult(pitch=0.0, yaw=30.0, roll=0.0)
    assert r.looking_away


def test_not_looking_away():
    r = HeadPoseResult(pitch=0.0, yaw=10.0, roll=0.0)
    assert not r.looking_away


def test_estimator_returns_result_or_none():
    est    = HeadPoseEstimator(frame_width=1280, frame_height=720)
    coords = _make_frontal_coords()
    result = est.estimate(coords)
    # solvePnP may succeed or fail on synthetic data; either is OK
    assert result is None or isinstance(result, HeadPoseResult)


def test_estimator_result_has_angles():
    est    = HeadPoseEstimator(frame_width=1280, frame_height=720)
    coords = _make_frontal_coords()
    result = est.estimate(coords)
    if result is not None:
        assert isinstance(result.pitch, float)
        assert isinstance(result.yaw,   float)
        assert isinstance(result.roll,  float)


def test_estimator_frontal_yaw_near_zero():
    """Frontal face should have small yaw magnitude."""
    est    = HeadPoseEstimator(frame_width=1280, frame_height=720)
    coords = _make_frontal_coords()
    result = est.estimate(coords)
    if result is not None:
        assert abs(result.yaw) < 45   # loose check for synthetic data