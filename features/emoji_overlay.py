"""
features/emoji_overlay.py

Animated emoji overlays that react to detected emotions in real time.

Features:
  - Emoji floats above the detected face, matched to dominant emotion
  - Smooth fade-in / fade-out transitions between emotion changes
  - Floating particle emojis burst out on strong emotion (confidence > 0.75)
  - Emoji bounces / pulses with a sine-wave animation
  - Intensity ring around emoji scales with confidence
  - Combo streak counter (same emotion held = streak badge)
  - Mini emoji trail follows face movement

Since OpenCV cannot render Unicode emoji glyphs natively, we draw
high-quality emoji using Pillow (PIL) and composite onto the frame.
Falls back to ASCII art symbols if Pillow is not installed.

Install Pillow:
    pip install Pillow
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)

# ── Pillow import (optional) ─────────────────────────────────────────────────
try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
    logger.info("EmojiOverlay: Pillow available — full emoji rendering enabled")
except ImportError:
    HAS_PIL = False
    logger.warning("EmojiOverlay: Pillow not installed — using symbol fallback. "
                   "Run: pip install Pillow")

# ── Emoji map ─────────────────────────────────────────────────────────────────
EMOTION_EMOJI: Dict[str, str] = {
    "happy":    "😄",
    "sad":      "😢",
    "angry":    "😠",
    "surprise": "😲",
    "fear":     "😨",
    "disgust":  "🤢",
    "neutral":  "😐",
}

# ASCII fallback symbols
EMOTION_SYMBOL: Dict[str, str] = {
    "happy":    ":D",
    "sad":      ":(",
    "angry":    ">:(",
    "surprise": ":O",
    "fear":     "D:",
    "disgust":  ":S",
    "neutral":  ":|",
}

# Colours per emotion (BGR) for rings, particles, streaks
EMOTION_COLOUR: Dict[str, Tuple[int, int, int]] = {
    "happy":    (0,   210, 210),
    "sad":      (200, 100, 0  ),
    "angry":    (0,   0,   220),
    "surprise": (0,   180, 255),
    "fear":     (130, 0,   130),
    "disgust":  (0,   140, 0  ),
    "neutral":  (160, 160, 160),
}

# Particle emojis that burst out on strong emotion
BURST_PARTICLES: Dict[str, List[str]] = {
    "happy":    ["✨", "⭐", "💫", "🌟", "💥"],
    "sad":      ["💧", "😿", "🌧", "💦", "😭"],
    "angry":    ["💢", "🔥", "⚡", "💣", "😤"],
    "surprise": ["❗", "‼️", "✨", "💡", "🎉"],
    "fear":     ["👻", "❄️", "💀", "🕷", "😱"],
    "disgust":  ["🤮", "💚", "🌀", "🤧", "😵"],
    "neutral":  ["💭", "🔘", "⚪", "▫️", "🔲"],
}


# ─────────────────────────────────────────────────────────────────────────────
# Particle system
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Particle:
    x:      float
    y:      float
    vx:     float
    vy:     float
    life:   float = 1.0          # 1.0 = full, 0.0 = dead
    decay:  float = 0.025
    size:   int   = 28
    symbol: str   = "✨"
    colour: Tuple[int, int, int] = (255, 255, 255)

    def update(self) -> bool:
        """Update position and life. Returns False when dead."""
        self.x    += self.vx
        self.y    += self.vy
        self.vy   += 0.4          # gravity
        self.life -= self.decay
        return self.life > 0


# ─────────────────────────────────────────────────────────────────────────────
# Emoji renderer (Pillow-based)
# ─────────────────────────────────────────────────────────────────────────────

class _EmojiRenderer:
    """Renders emoji glyphs onto OpenCV frames using Pillow."""

    # Cache rendered emoji images at different sizes
    _cache: Dict[Tuple[str, int], np.ndarray] = {}

    @classmethod
    def render(
        cls,
        frame: np.ndarray,
        emoji: str,
        cx: int, cy: int,
        size: int = 60,
        alpha: float = 1.0,
    ) -> None:
        """Draw emoji centred at (cx, cy) with given size and opacity."""
        if not HAS_PIL:
            cls._fallback(frame, emoji, cx, cy, size, alpha)
            return

        key = (emoji, size)
        if key not in cls._cache:
            cls._cache[key] = cls._render_to_array(emoji, size)

        img = cls._cache[key]
        if img is None:
            cls._fallback(frame, emoji, cx, cy, size, alpha)
            return

        cls._composite(frame, img, cx, cy, alpha)

    @staticmethod
    def _render_to_array(emoji: str, size: int) -> Optional[np.ndarray]:
        try:
            # Create RGBA canvas
            canvas_size = size + 8
            img = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)

            # Try to find a font that supports emoji
            font = None
            font_paths = [
                # Windows
                "C:/Windows/Fonts/seguiemj.ttf",
                "C:/Windows/Fonts/segoeui.ttf",
                # Linux
                "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",
                "/usr/share/fonts/noto/NotoColorEmoji.ttf",
                # macOS
                "/System/Library/Fonts/Apple Color Emoji.ttc",
            ]
            for path in font_paths:
                try:
                    font = ImageFont.truetype(path, size=int(size * 0.85))
                    break
                except (IOError, OSError):
                    continue

            if font is None:
                font = ImageFont.load_default()

            draw.text((4, 2), emoji, font=font, embedded_color=True)

            # Convert to numpy BGRA
            arr = np.array(img, dtype=np.uint8)
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
            return arr
        except Exception as exc:
            logger.debug("Emoji render error (%s): %s", emoji, exc)
            return None

    @staticmethod
    def _composite(
        frame: np.ndarray,
        emoji_img: np.ndarray,
        cx: int, cy: int,
        alpha: float,
    ) -> None:
        eh, ew = emoji_img.shape[:2]
        x0 = cx - ew // 2
        y0 = cy - eh // 2
        x1, y1 = x0 + ew, y0 + eh

        fh, fw = frame.shape[:2]
        # Clip to frame bounds
        fx0 = max(0, x0); fy0 = max(0, y0)
        fx1 = min(fw, x1); fy1 = min(fh, y1)
        ex0 = fx0 - x0;   ey0 = fy0 - y0
        ex1 = ex0 + (fx1 - fx0)
        ey1 = ey0 + (fy1 - fy0)

        if fx1 <= fx0 or fy1 <= fy0:
            return

        roi   = frame[fy0:fy1, fx0:fx1].astype(np.float32)
        patch = emoji_img[ey0:ey1, ex0:ex1]

        if patch.shape[2] == 4:
            a = patch[:, :, 3:4].astype(np.float32) / 255.0 * alpha
            bgr = patch[:, :, :3].astype(np.float32)
            blended = roi * (1 - a) + bgr * a
        else:
            blended = patch[:, :, :3].astype(np.float32) * alpha + roi * (1 - alpha)

        frame[fy0:fy1, fx0:fx1] = np.clip(blended, 0, 255).astype(np.uint8)

    @staticmethod
    def _fallback(
        frame: np.ndarray,
        emoji: str,
        cx: int, cy: int,
        size: int,
        alpha: float,
    ) -> None:
        """ASCII symbol fallback when Pillow is not available."""
        symbol = EMOTION_SYMBOL.get(emoji, "?")
        scale  = size / 60.0
        (tw, th), _ = cv2.getTextSize(
            symbol, cv2.FONT_HERSHEY_SIMPLEX, scale, 2
        )
        overlay = frame.copy()
        cv2.putText(
            overlay, symbol,
            (cx - tw // 2, cy + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX, scale,
            (0, 220, 255), 2, cv2.LINE_AA,
        )
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


# ─────────────────────────────────────────────────────────────────────────────
# Main overlay class
# ─────────────────────────────────────────────────────────────────────────────

class EmojiOverlay:
    """
    Animated emoji overlay system.

    Call `draw(frame, emotion, confidence, bbox)` once per frame.

    Visual elements:
      1. Main emoji   — floats above face, bounces, scales with confidence
      2. Intensity ring — coloured circle scales with confidence
      3. Particle burst — emoji particles explode on strong emotion
      4. Streak badge  — shows combo count when same emotion held
      5. Emotion trail — mini emojis trail behind position changes
      6. Transition fade — smooth alpha blend when emotion changes
    """

    BURST_THRESHOLD  = 0.78    # confidence above this triggers burst
    STREAK_THRESHOLD = 2.0     # seconds to start counting streak
    TRAIL_LENGTH     = 6       # number of trail positions

    def __init__(self) -> None:
        self._renderer   = _EmojiRenderer()
        self._particles: List[Particle] = []
        self._prev_emotion  = ""
        self._emotion_start = time.time()
        self._streak_count  = 0
        self._alpha         = 0.0          # fade-in alpha
        self._last_pos: Optional[Tuple[int, int]] = None
        self._trail: deque[Tuple[int, int, str, float]] = deque(maxlen=self.TRAIL_LENGTH)
        self._burst_cooldown = 0.0
        self._bounce_offset  = 0.0

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def draw(
        self,
        frame: np.ndarray,
        emotion: str,
        confidence: float,
        bbox: Tuple[int, int, int, int],
        face_idx: int = 0,
    ) -> None:
        """
        Draw all emoji effects for one face.

        Parameters
        ----------
        frame      : BGR frame
        emotion    : dominant emotion string
        confidence : 0-1 confidence score
        bbox       : (x0, y0, x1, y1) face bounding box
        face_idx   : 0 = primary face (gets full effects)
        """
        now = time.time()
        x0, y0, x1, y1 = bbox
        cx  = (x0 + x1) // 2
        face_w = x1 - x0

        # Emoji position: above face centre
        emoji_size = max(40, min(80, face_w // 3))
        base_y     = y0 - emoji_size // 2 - 10
        # Bounce: sine wave
        self._bounce_offset = math.sin(now * 3.5) * 6
        ey = int(base_y + self._bounce_offset)

        # ── Emotion change handling ───────────────────────────────────
        if emotion != self._prev_emotion:
            self._alpha         = 0.0
            self._prev_emotion  = emotion
            self._emotion_start = now
            self._streak_count  = 0
            # Burst on change if confident
            if confidence > self.BURST_THRESHOLD and face_idx == 0:
                self._spawn_burst(cx, ey, emotion, n=8)
        else:
            # Streak counter
            held = now - self._emotion_start
            if held > self.STREAK_THRESHOLD:
                self._streak_count = int((held - self.STREAK_THRESHOLD) / 1.5) + 1

        # Fade-in alpha
        self._alpha = min(1.0, self._alpha + 0.08)

        emoji_str = EMOTION_EMOJI.get(emotion, "😐")
        colour    = EMOTION_COLOUR.get(emotion, (180, 180, 180))

        # ── Trail ─────────────────────────────────────────────────────
        if face_idx == 0:
            self._trail.append((cx, ey, emoji_str, now))
            self._draw_trail(frame)

        # ── Intensity ring ────────────────────────────────────────────
        ring_r = int(emoji_size // 2 + 8 + confidence * 12)
        self._draw_ring(frame, cx, ey, ring_r, colour, confidence)

        # ── Main emoji ────────────────────────────────────────────────
        scale  = 0.85 + confidence * 0.30   # scale with confidence
        size   = int(emoji_size * scale)
        self._renderer.render(frame, emoji_str, cx, ey, size, self._alpha)

        # ── Confidence label ──────────────────────────────────────────
        self._draw_conf_label(frame, emotion, confidence, cx, ey, emoji_size, colour)

        # ── Streak badge ──────────────────────────────────────────────
        if self._streak_count > 0 and face_idx == 0:
            self._draw_streak(frame, cx, ey, emoji_size, self._streak_count, colour)

        # ── Particles ─────────────────────────────────────────────────
        if face_idx == 0:
            self._update_particles(frame)

        # ── Periodic auto-burst on very high confidence ───────────────
        if (confidence > 0.88 and face_idx == 0
                and now - self._burst_cooldown > 3.5):
            self._spawn_burst(cx, ey, emotion, n=5)
            self._burst_cooldown = now

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    def _draw_ring(
        self,
        frame: np.ndarray,
        cx: int, cy: int,
        radius: int,
        colour: Tuple[int, int, int],
        confidence: float,
    ) -> None:
        # Outer glow ring
        for thickness, alpha_mult in [(6, 0.15), (3, 0.35), (1, 0.80)]:
            overlay = frame.copy()
            cv2.circle(overlay, (cx, cy), radius + thickness,
                       colour, thickness, cv2.LINE_AA)
            cv2.addWeighted(overlay, alpha_mult * self._alpha,
                            frame, 1 - alpha_mult * self._alpha, 0, frame)

        # Arc showing confidence level
        angle = int(360 * confidence)
        if angle > 0:
            overlay = frame.copy()
            cv2.ellipse(
                overlay, (cx, cy), (radius, radius),
                -90, 0, angle, colour, 2, cv2.LINE_AA,
            )
            cv2.addWeighted(overlay, 0.9 * self._alpha,
                            frame, 1 - 0.9 * self._alpha, 0, frame)

    def _draw_conf_label(
        self,
        frame: np.ndarray,
        emotion: str,
        confidence: float,
        cx: int, cy: int,
        emoji_size: int,
        colour: Tuple[int, int, int],
    ) -> None:
        label = f"{emotion.upper()}  {confidence * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        lx = cx - tw // 2
        ly = cy + emoji_size // 2 + 18

        # Pill background
        pad = 5
        overlay = frame.copy()
        cv2.rectangle(overlay,
                      (lx - pad, ly - th - pad),
                      (lx + tw + pad, ly + pad),
                      (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65 * self._alpha,
                        frame, 1 - 0.65 * self._alpha, 0, frame)

        overlay2 = frame.copy()
        cv2.putText(overlay2, label, (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    colour, 1, cv2.LINE_AA)
        cv2.addWeighted(overlay2, self._alpha,
                        frame, 1 - self._alpha, 0, frame)

    def _draw_streak(
        self,
        frame: np.ndarray,
        cx: int, cy: int,
        emoji_size: int,
        streak: int,
        colour: Tuple[int, int, int],
    ) -> None:
        badge = f"x{streak}"
        bx = cx + emoji_size // 2 + 4
        by = cy - emoji_size // 2

        (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.circle(frame, (bx + tw // 2, by), tw // 2 + 8, colour, -1)
        cv2.putText(frame, badge, (bx, by + th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 2, cv2.LINE_AA)

    def _draw_trail(self, frame: np.ndarray) -> None:
        now   = time.time()
        trail = list(self._trail)
        for i, (tx, ty, emoji, ts) in enumerate(trail[:-1]):
            age   = now - ts
            if age > 0.8:
                continue
            alpha = (1 - age / 0.8) * (i / len(trail)) * 0.5
            size  = max(16, 30 - i * 4)
            self._renderer.render(frame, emoji, tx, ty, size, alpha)

    # ------------------------------------------------------------------
    # Particle system
    # ------------------------------------------------------------------

    def _spawn_burst(
        self,
        cx: int, cy: int,
        emotion: str,
        n: int = 8,
    ) -> None:
        import random
        particles_list = BURST_PARTICLES.get(emotion, ["✨"])
        colour = EMOTION_COLOUR.get(emotion, (255, 255, 255))

        for i in range(n):
            angle  = (i / n) * 2 * math.pi + random.uniform(-0.3, 0.3)
            speed  = random.uniform(3.5, 8.0)
            symbol = particles_list[i % len(particles_list)]
            self._particles.append(Particle(
                x=float(cx), y=float(cy),
                vx=math.cos(angle) * speed,
                vy=math.sin(angle) * speed - 2,
                size=random.randint(20, 36),
                symbol=symbol,
                colour=colour,
                decay=random.uniform(0.018, 0.032),
            ))

    def _update_particles(self, frame: np.ndarray) -> None:
        alive = []
        for p in self._particles:
            if p.update():
                self._renderer.render(
                    frame, p.symbol,
                    int(p.x), int(p.y),
                    p.size,
                    p.life * 0.9,
                )
                alive.append(p)
        self._particles = alive
