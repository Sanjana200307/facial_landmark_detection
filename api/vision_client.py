"""
api/vision_client.py
Third-party Vision API integration.

Demonstrates sending a cropped face image to an external REST API
for enrichment (emotion, age, attributes, etc.).

Supported providers (set VISION_API_PROVIDER in .env):
  - "deepface"  : local DeepFace library (no network call needed)
  - "azure"     : Azure Face API
  - "aws"       : AWS Rekognition
  - "custom"    : any REST endpoint at VISION_API_URL

Set credentials in .env — see .env.example.
"""

from __future__ import annotations

import base64
import os
from typing import Any, Dict, Optional

import cv2
import numpy as np
import requests
from dotenv import load_dotenv

from utils.logger import get_logger

load_dotenv()
logger = get_logger(__name__)

PROVIDER = os.getenv("VISION_API_PROVIDER", "deepface").lower()


class VisionAPIClient:
    """
    Facade over multiple third-party Vision APIs.

    Call `analyse(crop)` with a BGR face crop; receive a normalised dict.
    """

    def __init__(self) -> None:
        self._provider = PROVIDER
        logger.info("VisionAPIClient using provider: %s", self._provider)

        if self._provider == "azure":
            self._azure_key = os.environ["AZURE_FACE_KEY"]
            self._azure_endpoint = os.environ["AZURE_FACE_ENDPOINT"]
        elif self._provider == "aws":
            import boto3
            self._rekognition = boto3.client(
                "rekognition",
                region_name=os.getenv("AWS_REGION", "us-east-1"),
            )
        elif self._provider == "custom":
            self._custom_url = os.environ["VISION_API_URL"]
            self._custom_key = os.getenv("VISION_API_KEY", "")

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def analyse(self, face_crop: np.ndarray) -> Dict[str, Any]:
        """
        Analyse a face crop and return a normalised attribute dict.

        Returns at least:
            dominant_emotion : str
            age              : int | str
            gender           : str
        """
        if self._provider == "deepface":
            return self._deepface(face_crop)
        elif self._provider == "azure":
            return self._azure(face_crop)
        elif self._provider == "aws":
            return self._aws(face_crop)
        elif self._provider == "custom":
            return self._custom(face_crop)
        else:
            raise ValueError(f"Unknown provider: {self._provider!r}")

    # ------------------------------------------------------------------
    # Provider implementations
    # ------------------------------------------------------------------

    @staticmethod
    def _deepface(crop: np.ndarray) -> Dict[str, Any]:
        """
        Local DeepFace analysis — no network call required.
        `pip install deepface` to use.
        """
        try:
            from deepface import DeepFace  # lazy import
            results = DeepFace.analyze(
                crop,
                actions=["emotion", "age", "gender"],
                enforce_detection=False,
                silent=True,
            )
            r = results[0] if isinstance(results, list) else results
            return {
                "dominant_emotion": r.get("dominant_emotion", ""),
                "emotion_scores":   r.get("emotion", {}),
                "age":              r.get("age", ""),
                "gender":           r.get("dominant_gender", ""),
            }
        except ImportError:
            logger.warning("DeepFace not installed — returning empty enrichment")
            return {}
        except Exception as exc:
            logger.debug("DeepFace analyse error: %s", exc)
            return {}

    def _azure(self, crop: np.ndarray) -> Dict[str, Any]:
        """Azure Cognitive Services Face API."""
        _, buf = cv2.imencode(".jpg", crop)
        url = (
            f"{self._azure_endpoint}/face/v1.0/detect"
            "?returnFaceAttributes=emotion,age,gender"
        )
        resp = requests.post(
            url,
            headers={
                "Ocp-Apim-Subscription-Key": self._azure_key,
                "Content-Type": "application/octet-stream",
            },
            data=buf.tobytes(),
            timeout=5,
        )
        resp.raise_for_status()
        faces = resp.json()
        if not faces:
            return {}
        attrs = faces[0].get("faceAttributes", {})
        emotions = attrs.get("emotion", {})
        dominant_emotion = max(emotions, key=emotions.get) if emotions else ""
        return {
            "dominant_emotion": dominant_emotion,
            "emotion_scores":   emotions,
            "age":              attrs.get("age", ""),
            "gender":           attrs.get("gender", ""),
        }

    def _aws(self, crop: np.ndarray) -> Dict[str, Any]:
        """AWS Rekognition DetectFaces."""
        _, buf = cv2.imencode(".jpg", crop)
        resp = self._rekognition.detect_faces(
            Image={"Bytes": buf.tobytes()},
            Attributes=["ALL"],
        )
        faces = resp.get("FaceDetails", [])
        if not faces:
            return {}
        face = faces[0]
        emotions = {e["Type"]: e["Confidence"] for e in face.get("Emotions", [])}
        dominant_emotion = max(emotions, key=emotions.get) if emotions else ""
        gender = face.get("Gender", {}).get("Value", "")
        age_range = face.get("AgeRange", {})
        age = f"{age_range.get('Low', '')}-{age_range.get('High', '')}"
        return {
            "dominant_emotion": dominant_emotion.lower(),
            "emotion_scores":   {k.lower(): v for k, v in emotions.items()},
            "age":              age,
            "gender":           gender.lower(),
        }

    def _custom(self, crop: np.ndarray) -> Dict[str, Any]:
        """Generic REST endpoint — expects JSON response."""
        _, buf = cv2.imencode(".jpg", crop)
        b64 = base64.b64encode(buf.tobytes()).decode()
        headers = {"Content-Type": "application/json"}
        if self._custom_key:
            headers["Authorization"] = f"Bearer {self._custom_key}"
        resp = requests.post(
            self._custom_url,
            json={"image_b64": b64},
            headers=headers,
            timeout=5,
        )
        resp.raise_for_status()
        return resp.json()
