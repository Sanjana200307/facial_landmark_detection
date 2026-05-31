"""
dashboard/app.py
Streamlit analytics dashboard for the facial landmark detection app.

Run with:
    streamlit run dashboard/app.py

Reads from the SQLite database written by utils/db.py.
Shows session history, emotion distribution, EAR/blink trends,
head pose charts, and drowsiness event timeline.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make sure project root is on path when run as `streamlit run dashboard/app.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import streamlit as st
    import pandas as pd
except ImportError:
    print("Install streamlit and pandas: pip install streamlit pandas")
    raise

from utils.db import SessionDB
from dashboard.charts import (
    fps_chart_data, emotion_timeline, emotion_pie_data,
    ear_chart_data, blink_rate_chart, head_pose_chart, session_summary,
)
from config.settings import DatabaseSettings

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Facial Landmark Analytics",
    page_icon="👁",
    layout="wide",
)

st.markdown("""
<style>
    .metric-label { font-size: 12px; color: #5DCAA5; }
    .block-container { padding-top: 1rem; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# DB connection (cached)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def get_db() -> SessionDB:
    return SessionDB(DatabaseSettings())


db = get_db()

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — session selector
# ─────────────────────────────────────────────────────────────────────────────

st.sidebar.title("👁 FLD Analytics")
st.sidebar.markdown("---")

sessions = db.get_sessions()
if not sessions:
    st.warning("No sessions recorded yet. Run `python main.py` first.")
    st.stop()

session_labels = {
    s["id"]: f"Session {s['id']} — {s.get('source','?')} "
             f"({s.get('total_frames',0)} frames)"
    for s in sessions
}
selected_id = st.sidebar.selectbox(
    "Select session",
    options=list(session_labels.keys()),
    format_func=lambda x: session_labels[x],
)

selected_session = next(s for s in sessions if s["id"] == selected_id)
frame_logs       = db.get_frame_logs(selected_id)
emotion_summary  = db.get_emotion_summary(selected_id)
blink_events     = db.get_blink_events(selected_id)

st.sidebar.markdown("---")
st.sidebar.markdown("**Keyboard shortcuts (main app)**")
st.sidebar.markdown("`Q` quit · `S` snapshot · `E` toggle emotion")

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────

st.title("Real-Time Facial Landmark Detection")
st.caption("MediaPipe · OpenCV · Local Emotion Detection · Analytics Dashboard")
st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# Session summary metrics
# ─────────────────────────────────────────────────────────────────────────────

summary = session_summary(selected_session)
cols    = st.columns(5)
metrics = [
    ("Total Frames",  summary["Total Frames"]),
    ("Total Blinks",  summary["Total Blinks"]),
    ("Duration (s)",  summary["Duration (s)"] or "—"),
    ("Source",        summary["Source"] or "webcam"),
    ("Session ID",    summary["Session ID"]),
]
for col, (label, value) in zip(cols, metrics):
    col.metric(label, value)

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# Row 1: FPS + Emotion distribution
# ─────────────────────────────────────────────────────────────────────────────

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("FPS Over Time")
    fps_df = fps_chart_data(frame_logs)
    if fps_df is not None and not fps_df.empty:
        st.line_chart(fps_df, color="#1D9E75")
    else:
        st.info("No FPS data available.")

with col2:
    st.subheader("Emotion Distribution")
    pie_df = emotion_pie_data(emotion_summary)
    if pie_df is not None and not pie_df.empty:
        st.bar_chart(
            pie_df.set_index("Emotion")["Count"],
        )
    else:
        st.info("No emotion data available.")

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# Row 2: Emotion timeline + EAR
# ─────────────────────────────────────────────────────────────────────────────

col3, col4 = st.columns(2)

with col3:
    st.subheader("Emotion Confidence Over Time")
    emo_df = emotion_timeline(frame_logs)
    if emo_df is not None and not emo_df.empty:
        pivot = emo_df.pivot_table(
            index="Frame", columns="Emotion", values="Confidence", aggfunc="mean"
        ).fillna(0)
        st.line_chart(pivot)
    else:
        st.info("No emotion timeline data.")

with col4:
    st.subheader("Eye Aspect Ratio (EAR)")
    ear_df = ear_chart_data(frame_logs)
    if ear_df is not None and not ear_df.empty:
        st.line_chart(ear_df, color="#5DCAA5")
        st.caption("EAR < 0.21 = blink threshold")
    else:
        st.info("No EAR data available.")

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# Row 3: Blink rate + Head pose
# ─────────────────────────────────────────────────────────────────────────────

col5, col6 = st.columns(2)

with col5:
    st.subheader("Blink Rate (blinks/min)")
    br_df = blink_rate_chart(frame_logs)
    if br_df is not None and not br_df.empty:
        st.line_chart(br_df, color="#EF9F27")
        st.caption(f"Total blinks: {len(blink_events)}")
    else:
        st.info("No blink rate data.")

with col6:
    st.subheader("Head Pose (Pitch / Yaw / Roll)")
    hp_df = head_pose_chart(frame_logs)
    if hp_df is not None and not hp_df.empty:
        st.line_chart(hp_df)
    else:
        st.info("No head pose data.")

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# Raw frame log table (expandable)
# ─────────────────────────────────────────────────────────────────────────────

with st.expander("Raw frame log"):
    if frame_logs:
        st.dataframe(pd.DataFrame(frame_logs), use_container_width=True)
    else:
        st.info("No frame logs.")

st.caption("Built with MediaPipe · OpenCV · Streamlit")
