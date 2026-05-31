"""
dashboard/charts.py
Chart data preparation helpers for the Streamlit dashboard.
Converts raw DB rows into DataFrames ready for Altair / Plotly / st.line_chart.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import datetime

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

from utils.logger import get_logger
logger = get_logger(__name__)

EMOTION_COLOURS = {
    "happy":    "#00D2D2",
    "neutral":  "#A0A0A0",
    "sad":      "#6464C8",
    "angry":    "#DC0000",
    "surprise": "#00B4FF",
    "fear":     "#820082",
    "disgust":  "#008C00",
}


def fps_chart_data(frame_logs: List[Dict[str, Any]]):
    """Return DataFrame of frame_idx vs fps."""
    if not HAS_PANDAS or not frame_logs:
        return None
    df = pd.DataFrame(frame_logs)[["frame_idx", "fps"]].dropna()
    df = df.rename(columns={"frame_idx": "Frame", "fps": "FPS"})
    return df.set_index("Frame")


def emotion_timeline(frame_logs: List[Dict[str, Any]]):
    """Return DataFrame suitable for emotion over time chart."""
    if not HAS_PANDAS or not frame_logs:
        return None
    df = pd.DataFrame(frame_logs)[
        ["frame_idx", "dominant_emotion", "emotion_conf"]
    ].dropna()
    df = df.rename(columns={
        "frame_idx":        "Frame",
        "dominant_emotion": "Emotion",
        "emotion_conf":     "Confidence",
    })
    return df


def emotion_pie_data(emotion_summary: Dict[str, int]):
    """Return DataFrame for pie / bar chart of emotion distribution."""
    if not HAS_PANDAS or not emotion_summary:
        return None
    df = pd.DataFrame(
        list(emotion_summary.items()),
        columns=["Emotion", "Count"],
    ).sort_values("Count", ascending=False)
    df["Colour"] = df["Emotion"].map(
        lambda e: EMOTION_COLOURS.get(e, "#888888")
    )
    return df


def ear_chart_data(frame_logs: List[Dict[str, Any]]):
    """Return DataFrame of EAR over time."""
    if not HAS_PANDAS or not frame_logs:
        return None
    df = pd.DataFrame(frame_logs)[["frame_idx", "avg_ear"]].dropna()
    df = df.rename(columns={"frame_idx": "Frame", "avg_ear": "EAR"})
    return df.set_index("Frame")


def blink_rate_chart(frame_logs: List[Dict[str, Any]]):
    """Return DataFrame of blinks-per-minute over time."""
    if not HAS_PANDAS or not frame_logs:
        return None
    df = pd.DataFrame(frame_logs)[["frame_idx", "blinks_pm"]].dropna()
    df = df.rename(columns={"frame_idx": "Frame", "blinks_pm": "Blinks/min"})
    return df.set_index("Frame")


def head_pose_chart(frame_logs: List[Dict[str, Any]]):
    """Return DataFrame of pitch/yaw/roll over time."""
    if not HAS_PANDAS or not frame_logs:
        return None
    df = pd.DataFrame(frame_logs)[
        ["frame_idx", "pitch", "yaw", "roll"]
    ].dropna()
    df = df.rename(columns={
        "frame_idx": "Frame",
        "pitch": "Pitch", "yaw": "Yaw", "roll": "Roll",
    })
    return df.set_index("Frame")


def session_summary(session: Dict[str, Any]) -> Dict[str, Any]:
    """Return human-readable summary dict for one session."""
    started = datetime.datetime.fromtimestamp(session["started_at"])
    ended   = (datetime.datetime.fromtimestamp(session["ended_at"])
               if session.get("ended_at") else None)
    duration = (ended - started).seconds if ended else None
    return {
        "Session ID":     session["id"],
        "Started":        started.strftime("%Y-%m-%d %H:%M:%S"),
        "Duration (s)":   duration,
        "Total Frames":   session.get("total_frames", 0),
        "Total Blinks":   session.get("total_blinks", 0),
        "Source":         session.get("source", ""),
    }
