"""
config/settings.py
Central configuration — all thresholds, paths, and defaults live here.
Import from anywhere: from config.settings import Settings
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR   = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "output"
MODELS_DIR = ROOT_DIR / "models"


@dataclass
class DetectorSettings:
    max_num_faces:            int   = 2
    min_detection_confidence: float = 0.5
    min_tracking_confidence:  float = 0.5
    refine_landmarks:         bool  = True
    model_path:               Path  = MODELS_DIR / "face_landmarker.task"
    model_url:                str   = (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    )


@dataclass
class EmotionSettings:
    enabled:          bool  = True
    smoothing_window: int   = 8
    cnn_interval:     int   = 6      # run CNN every N frames
    # backend: "auto" | "fer" | "deepface" | "geometric"
    backend:          str   = "auto"


@dataclass
class BlinkSettings:
    ear_threshold:    float = 0.21   # Eye Aspect Ratio below this = blink
    consec_frames:    int   = 2      # frames EAR must stay low to count blink
    drowsy_threshold: int   = 15     # blinks per minute below = drowsy alert


@dataclass
class HeadPoseSettings:
    # Angles (degrees) beyond which alerts are raised
    pitch_threshold:  float = 20.0   # nodding
    yaw_threshold:    float = 30.0   # looking left/right
    roll_threshold:   float = 20.0   # tilting head


@dataclass
class GazeSettings:
    # Iris ratio thresholds for left/right/up/down
    horizontal_threshold: float = 0.40
    vertical_threshold:   float = 0.35


@dataclass
class DrowsinessSettings:
    blink_rate_low:   int   = 10     # blinks/min below this = drowsy
    yawn_threshold:   float = 0.06   # mouth openness ratio for yawn
    alert_duration:   float = 3.0    # seconds before alert fires


@dataclass
class RendererSettings:
    draw_mesh:     bool = True
    draw_contours: bool = True
    draw_irises:   bool = True
    draw_bbox:     bool = True
    hud:           bool = True


@dataclass
class DatabaseSettings:
    path:          Path = ROOT_DIR / "output" / "sessions.db"
    log_interval:  int  = 30        # save to DB every N frames


@dataclass
class APISettings:
    provider:        str = os.getenv("VISION_API_PROVIDER", "deepface")
    azure_key:       str = os.getenv("AZURE_FACE_KEY", "")
    azure_endpoint:  str = os.getenv("AZURE_FACE_ENDPOINT", "")
    aws_region:      str = os.getenv("AWS_REGION", "us-east-1")
    custom_url:      str = os.getenv("VISION_API_URL", "")
    custom_key:      str = os.getenv("VISION_API_KEY", "")
    call_interval:   int = 30       # call API every N frames


@dataclass
class Settings:
    """Root settings object — pass this through the app."""
    detector:    DetectorSettings    = field(default_factory=DetectorSettings)
    emotion:     EmotionSettings     = field(default_factory=EmotionSettings)
    blink:       BlinkSettings       = field(default_factory=BlinkSettings)
    head_pose:   HeadPoseSettings    = field(default_factory=HeadPoseSettings)
    gaze:        GazeSettings        = field(default_factory=GazeSettings)
    drowsiness:  DrowsinessSettings  = field(default_factory=DrowsinessSettings)
    renderer:    RendererSettings    = field(default_factory=RendererSettings)
    database:    DatabaseSettings    = field(default_factory=DatabaseSettings)
    api:         APISettings         = field(default_factory=APISettings)

    # Video source
    source:      str  = "0"
    save_output: bool = False
    headless:    bool = False


# Singleton for convenience
DEFAULT = Settings()
