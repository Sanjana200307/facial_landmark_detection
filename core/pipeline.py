"""
core/pipeline.py
Full orchestration pipeline:
  capture → detect → emotion → blink → head_pose → gaze
          → drowsiness → render → db log → display/save
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np

from config.settings import Settings, DEFAULT
from core.detector import FacialLandmarkDetector
from core.renderer import LandmarkRenderer
from emotion.detector import EmotionDetector
from emotion.renderer import EmotionOverlay
from features.blink import BlinkDetector
from features.head_pose import HeadPoseEstimator
from features.gaze import GazeTracker
from features.drowsiness import DrowsinessDetector
from features.emoji_overlay import EmojiOverlay
from api.vision_client import VisionAPIClient
from utils.fps_counter import FPSCounter
from utils.db import SessionDB
from utils.logger import get_logger

logger = get_logger(__name__)


class VideoPipeline:
    """End-to-end video pipeline with all feature modules wired in."""

    def __init__(
        self,
        source: Union[int, str],
        settings: Settings = DEFAULT,
        detector: Optional[FacialLandmarkDetector] = None,
        renderer: Optional[LandmarkRenderer]       = None,
        api_client: Optional[VisionAPIClient]      = None,
    ) -> None:
        self.source   = source
        self.cfg      = settings

        # Core
        self._detector  = detector or FacialLandmarkDetector(settings.detector)
        self._renderer  = renderer or LandmarkRenderer(settings.renderer)
        self._api       = api_client

        # Feature modules (primary face only)
        self._emotion_det   = EmotionDetector(settings.emotion.smoothing_window) \
                              if settings.emotion.enabled else None
        self._emotion_ov    = EmotionOverlay() if settings.emotion.enabled else None
        self._blink         = BlinkDetector(settings.blink)
        self._head_pose     = HeadPoseEstimator()
        self._gaze          = GazeTracker(settings.gaze)
        self._drowsiness    = DrowsinessDetector(settings.drowsiness)
        self._emoji         = EmojiOverlay()

        # Infra
        self._fps       = FPSCounter(smoothing=30)
        self._db        = SessionDB(settings.database)
        self._frame_idx = 0
        self._cap:    Optional[cv2.VideoCapture]  = None
        self._writer: Optional[cv2.VideoWriter]   = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def run(self) -> None:
        self._open_capture()
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._head_pose = HeadPoseEstimator(
            frame_width=w,
            frame_height=h,
        )

        if self.cfg.save_output:
            self._open_writer()

        session_id = self._db.start_session(source=str(self.source))
        emoji_enabled = True
        logger.info("Pipeline running — Q=quit  S=snapshot  E=toggle emotion  M=toggle emoji")

        while True:
            ok, frame = self._cap.read()
            if not ok:
                break

            self._frame_idx += 1
            self._fps.tick()
            annotated = self._process(frame, emoji_enabled)

            if self.cfg.save_output and self._writer:
                self._writer.write(annotated)

            if not self.cfg.headless:
                cv2.imshow("Facial Landmark Detection", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    self._snapshot(annotated)
                if key == ord("e"):
                    self.cfg.emotion.enabled = not self.cfg.emotion.enabled
                if key == ord("m"):
                    emoji_enabled = not emoji_enabled
                    logger.info("Emoji overlay: %s", "ON" if emoji_enabled else "OFF")

        self._db.end_session(
            total_frames=self._frame_idx,
            total_blinks=self._blink._total_blinks,
        )

    def release(self) -> None:
        if self._cap:    self._cap.release()
        if self._writer: self._writer.release()
        if not self.cfg.headless:
            cv2.destroyAllWindows()
        self._detector.close()
        self._db.close()

    # ------------------------------------------------------------------
    # Per-frame
    # ------------------------------------------------------------------

    def _process(self, frame: np.ndarray, emoji_enabled: bool = True) -> np.ndarray:
        faces = self._detector.detect(frame)

        # ── Per-face feature extraction ───────────────────────────────
        blink_result  = None
        pose_result   = None
        gaze_result   = None
        drowsy_result = None

        for i, face in enumerate(faces):
            crop = face.region_crop(frame, padding=20)
            primary = (i == 0)

            # Emotion
            if self.cfg.emotion.enabled and self._emotion_det and crop.size > 0:
                face._emotion_result = self._emotion_det.detect(
                    crop, face.norm_coords
                )

            # Features on primary face only
            if primary:
                blink_result  = self._blink.update(face.norm_coords)
                pose_result   = None
                gaze_result   = None
                drowsy_result = self._drowsiness.update(blink_result, face.norm_coords)

                # Log blink events
                if blink_result.blink_detected:
                    self._db.log_blink(blink_result.total_blinks)

                # Log drowsiness events
                if drowsy_result and drowsy_result.is_alert:
                    self._db.log_drowsy(
                        drowsy_result.alert_level.value,
                        drowsy_result.message,
                    )

            # Remote API (throttled)
            if (self._api and
                    self._frame_idx % self.cfg.api.call_interval == 0):
                try:
                    face.api_enrichment = self._api.analyse(crop)
                except Exception as exc:
                    logger.warning("API call failed: %s", exc)

        # ── Render ────────────────────────────────────────────────────
        annotated = self._renderer.render(
            frame, faces,
            fps=self._fps.fps,
            frame_idx=self._frame_idx,
        )

        # Emotion overlays
        if self.cfg.emotion.enabled and self._emotion_ov:
            for i, face in enumerate(faces):
                result = getattr(face, "_emotion_result", None)
                if result:
                    self._emotion_ov.draw(annotated, result, face.bounding_box, i)

        # Emoji overlays
        if emoji_enabled and self.cfg.emotion.enabled:
            for i, face in enumerate(faces):
                result = getattr(face, "_emotion_result", None)
                if result:
                    self._emoji.draw(
                        annotated,
                        result.dominant,
                        result.confidence,
                        face.bounding_box,
                        face_idx=i,
                    )

        # Head pose disabled
        

        # Gaze
        if gaze_result and faces:
            h, w = annotated.shape[:2]
            self._gaze.draw(annotated, faces[0].norm_coords, gaze_result, w, h)

        # Drowsiness alert
        if drowsy_result:
            self._drowsiness.draw(annotated, drowsy_result)

        # Blink HUD line
        if blink_result:
            self._draw_blink_hud(annotated, blink_result)

        # ── DB logging (every N frames) ───────────────────────────────
        if self._frame_idx % self.cfg.database.log_interval == 0 and faces:
            face = faces[0]
            emo  = getattr(face, "_emotion_result", None)
            self._db.log_frame(
                frame_idx=self._frame_idx,
                fps=self._fps.fps,
                num_faces=len(faces),
                dominant_emotion=emo.dominant if emo else "",
                emotion_conf=emo.confidence if emo else 0.0,
                avg_ear=blink_result.avg_ear if blink_result else 0.0,
                blinks_pm=blink_result.blinks_per_min if blink_result else 0.0,
                pitch=pose_result.pitch if pose_result else 0.0,
                yaw=pose_result.yaw   if pose_result else 0.0,
                roll=pose_result.roll if pose_result else 0.0,
                gaze_h=gaze_result.direction_h if gaze_result else "",
                gaze_v=gaze_result.direction_v if gaze_result else "",
                drowsy_level=drowsy_result.alert_level.value if drowsy_result else 0,
            )

        return annotated

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _draw_blink_hud(frame: np.ndarray, br) -> None:
        h, w = frame.shape[:2]
        text = (f"EAR {br.avg_ear:.3f}   "
                f"BLINKS {br.total_blinks}   "
                f"{br.blinks_per_min:.0f}/min")
        cv2.putText(frame, text, (12, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (160, 220, 160), 1, cv2.LINE_AA)

    def _open_capture(self) -> None:
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open source: {self.source!r}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    def _open_writer(self) -> None:
        out = Path(self.cfg.database.path).parent
        out.mkdir(parents=True, exist_ok=True)
        w   = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h   = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        ts  = time.strftime("%Y%m%d_%H%M%S")
        path = Path("output") / f"session_{ts}.mp4"
        path.parent.mkdir(exist_ok=True)
        self._writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
        )
        logger.info("Saving to %s", path)

    def _snapshot(self, frame: np.ndarray) -> None:
        path = Path("output") / f"snap_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(path), frame)
        logger.info("Snapshot: %s", path)
