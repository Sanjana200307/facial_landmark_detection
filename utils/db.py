"""
utils/db.py
SQLite session logger.

Records per-session stats every N frames so you can review
emotion trends, blink rates, and drowsiness events over time.

Tables
------
sessions       — one row per app run
frame_logs     — sampled per-frame metrics
blink_events   — timestamp of each detected blink
drowsy_events  — timestamp + level of each drowsiness alert
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import DatabaseSettings
from utils.logger import get_logger

logger = get_logger(__name__)

_CREATE_SQL = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  REAL    NOT NULL,
    ended_at    REAL,
    source      TEXT,
    total_frames INTEGER DEFAULT 0,
    total_blinks INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS frame_logs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    INTEGER NOT NULL REFERENCES sessions(id),
    timestamp     REAL    NOT NULL,
    frame_idx     INTEGER NOT NULL,
    fps           REAL,
    num_faces     INTEGER,
    dominant_emotion TEXT,
    emotion_conf  REAL,
    avg_ear       REAL,
    blinks_pm     REAL,
    pitch         REAL,
    yaw           REAL,
    roll          REAL,
    gaze_h        TEXT,
    gaze_v        TEXT,
    drowsy_level  INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS blink_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL REFERENCES sessions(id),
    timestamp   REAL    NOT NULL,
    blink_num   INTEGER
);

CREATE TABLE IF NOT EXISTS drowsy_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL REFERENCES sessions(id),
    timestamp   REAL    NOT NULL,
    level       INTEGER,
    message     TEXT
);
"""


class SessionDB:
    """
    Thin SQLite wrapper for recording session data.

    Usage
    -----
    db = SessionDB()
    db.start_session(source="0")

    # Every N frames:
    db.log_frame(frame_idx=100, fps=29.5, num_faces=1, ...)

    # On blink:
    db.log_blink(blink_num=5)

    # On drowsiness alert:
    db.log_drowsy(level=2, message="Moderate fatigue")

    db.end_session(total_frames=3000, total_blinks=42)
    db.close()
    """

    def __init__(self, settings: DatabaseSettings = DatabaseSettings()) -> None:
        self.cfg        = settings
        self._db_path   = settings.path
        self._conn:     Optional[sqlite3.Connection] = None
        self._session_id: Optional[int] = None
        self._connect()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _connect(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.executescript(_CREATE_SQL)
        self._conn.commit()
        logger.debug("Database connected: %s", self._db_path)

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            logger.debug("Database closed")

    # ------------------------------------------------------------------
    # Session management
    # ------------------------------------------------------------------

    def start_session(self, source: str = "") -> int:
        cur = self._conn.execute(
            "INSERT INTO sessions (started_at, source) VALUES (?, ?)",
            (time.time(), source),
        )
        self._conn.commit()
        self._session_id = cur.lastrowid
        logger.info("DB session started (id=%d)", self._session_id)
        return self._session_id

    def end_session(
        self,
        total_frames: int = 0,
        total_blinks: int = 0,
    ) -> None:
        if not self._session_id:
            return
        self._conn.execute(
            """UPDATE sessions
               SET ended_at=?, total_frames=?, total_blinks=?
               WHERE id=?""",
            (time.time(), total_frames, total_blinks, self._session_id),
        )
        self._conn.commit()
        logger.info("DB session ended (id=%d, frames=%d, blinks=%d)",
                    self._session_id, total_frames, total_blinks)

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def log_frame(
        self,
        frame_idx:        int,
        fps:              float = 0.0,
        num_faces:        int   = 0,
        dominant_emotion: str   = "",
        emotion_conf:     float = 0.0,
        avg_ear:          float = 0.0,
        blinks_pm:        float = 0.0,
        pitch:            float = 0.0,
        yaw:              float = 0.0,
        roll:             float = 0.0,
        gaze_h:           str   = "",
        gaze_v:           str   = "",
        drowsy_level:     int   = 0,
    ) -> None:
        if not self._session_id:
            return
        self._conn.execute(
            """INSERT INTO frame_logs
               (session_id, timestamp, frame_idx, fps, num_faces,
                dominant_emotion, emotion_conf, avg_ear, blinks_pm,
                pitch, yaw, roll, gaze_h, gaze_v, drowsy_level)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (self._session_id, time.time(), frame_idx, fps, num_faces,
             dominant_emotion, emotion_conf, avg_ear, blinks_pm,
             pitch, yaw, roll, gaze_h, gaze_v, drowsy_level),
        )
        self._conn.commit()

    def log_blink(self, blink_num: int) -> None:
        if not self._session_id:
            return
        self._conn.execute(
            "INSERT INTO blink_events (session_id, timestamp, blink_num) VALUES (?,?,?)",
            (self._session_id, time.time(), blink_num),
        )
        self._conn.commit()

    def log_drowsy(self, level: int, message: str = "") -> None:
        if not self._session_id:
            return
        self._conn.execute(
            "INSERT INTO drowsy_events (session_id, timestamp, level, message) VALUES (?,?,?,?)",
            (self._session_id, time.time(), level, message),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Queries (used by dashboard)
    # ------------------------------------------------------------------

    def get_sessions(self) -> List[Dict[str, Any]]:
        cur = self._conn.execute(
            "SELECT * FROM sessions ORDER BY started_at DESC LIMIT 20"
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def get_frame_logs(self, session_id: int) -> List[Dict[str, Any]]:
        cur = self._conn.execute(
            "SELECT * FROM frame_logs WHERE session_id=? ORDER BY frame_idx",
            (session_id,),
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def get_emotion_summary(self, session_id: int) -> Dict[str, int]:
        cur = self._conn.execute(
            """SELECT dominant_emotion, COUNT(*) as cnt
               FROM frame_logs WHERE session_id=? AND dominant_emotion != ''
               GROUP BY dominant_emotion ORDER BY cnt DESC""",
            (session_id,),
        )
        return {row[0]: row[1] for row in cur.fetchall()}

    def get_blink_events(self, session_id: int) -> List[float]:
        cur = self._conn.execute(
            "SELECT timestamp FROM blink_events WHERE session_id=? ORDER BY timestamp",
            (session_id,),
        )
        return [row[0] for row in cur.fetchall()]
