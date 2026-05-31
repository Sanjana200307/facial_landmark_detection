"""
tests/test_blink.py
Unit tests for blink detection (EAR-based).
"""

import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from features.blink import BlinkDetector, BlinkResult, LEFT_EYE, RIGHT_EYE
from config.settings import BlinkSettings


def _make_coords(ear_value: float = 0.30, n: int = 478) -> np.ndarray:
    """Build a synthetic landmark array with given EAR on both eyes."""
    coords = np.zeros((n, 3), dtype=np.float32)
    # Eye corners (horizontal)
    coords[33]  = [0.30, 0.44, 0]   # L left corner
    coords[133] = [0.44, 0.44, 0]   # L right corner
    coords[362] = [0.56, 0.44, 0]   # R left corner
    coords[263] = [0.70, 0.44, 0]   # R right corner

    # Set vertical eye landmarks to produce desired EAR
    # EAR = (A + B) / (2C)  where C = horizontal width
    h_w = 0.14   # horizontal width
    # A = B = ear_value * 2 * C / 2 = ear_value * h_w
    vert = ear_value * h_w
    mid_y = 0.44

    # Left eye
    coords[160] = [0.37, mid_y - vert / 2, 0]   # top-left
    coords[158] = [0.41, mid_y - vert / 2, 0]   # top-right
    coords[144] = [0.37, mid_y + vert / 2, 0]   # bot-left
    coords[153] = [0.41, mid_y + vert / 2, 0]   # bot-right

    # Right eye
    coords[385] = [0.63, mid_y - vert / 2, 0]
    coords[387] = [0.67, mid_y - vert / 2, 0]
    coords[380] = [0.63, mid_y + vert / 2, 0]
    coords[373] = [0.67, mid_y + vert / 2, 0]

    return coords


def test_blink_result_fields():
    br = BlinkResult(0.30, 0.31, 0.305, False, 0, 0.0)
    assert br.left_ear == 0.30
    assert br.avg_ear  == 0.305
    assert not br.blink_detected


def test_no_blink_open_eyes():
    det = BlinkDetector()
    coords = _make_coords(ear_value=0.30)
    result = det.update(coords)
    assert not result.blink_detected
    assert result.total_blinks == 0


def test_blink_detected_after_low_ear():
    cfg = BlinkSettings(ear_threshold=0.25, consec_frames=2)
    det = BlinkDetector(cfg)

    open_coords  = _make_coords(ear_value=0.30)
    blink_coords = _make_coords(ear_value=0.10)

    # Two frames of closed eyes
    det.update(blink_coords)
    det.update(blink_coords)
    # Eyes reopen — blink should fire
    result = det.update(open_coords)

    assert result.blink_detected
    assert result.total_blinks == 1


def test_no_blink_if_consec_frames_not_met():
    cfg = BlinkSettings(ear_threshold=0.25, consec_frames=3)
    det = BlinkDetector(cfg)

    blink_coords = _make_coords(ear_value=0.10)
    open_coords  = _make_coords(ear_value=0.30)

    # Only 2 frames of closed eyes (need 3)
    det.update(blink_coords)
    det.update(blink_coords)
    result = det.update(open_coords)

    assert not result.blink_detected
    assert result.total_blinks == 0


def test_multiple_blinks_counted():
    cfg = BlinkSettings(ear_threshold=0.25, consec_frames=2)
    det = BlinkDetector(cfg)
    blink = _make_coords(ear_value=0.10)
    open_ = _make_coords(ear_value=0.30)

    for _ in range(3):
        det.update(blink)
        det.update(blink)
        det.update(open_)

    assert det._total_blinks == 3


def test_blinks_per_minute_zero_initially():
    det = BlinkDetector()
    coords = _make_coords(0.30)
    result = det.update(coords)
    assert result.blinks_per_min == 0.0


def test_reset_clears_state():
    cfg = BlinkSettings(ear_threshold=0.25, consec_frames=2)
    det = BlinkDetector(cfg)
    blink = _make_coords(0.10)
    open_ = _make_coords(0.30)
    det.update(blink); det.update(blink); det.update(open_)
    assert det._total_blinks == 1
    det.reset()
    assert det._total_blinks == 0
    assert det._consec_low   == 0