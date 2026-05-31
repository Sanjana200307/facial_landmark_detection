# 👁 Real-Time Facial Landmark Detection

> A complete computer vision application detecting **478 facial landmarks** per face in real time, with local emotion recognition, blink detection, head pose estimation, gaze tracking, drowsiness alerts, animated emoji overlays, SQLite session logging, and a Streamlit analytics dashboard.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-green)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📸 Features

| Feature | Description |
|---------|-------------|
| 🎯 **478 Landmarks** | Full face mesh + iris landmarks via MediaPipe FaceLandmarker |
| 😄 **Emotion Detection** | 7 emotions (happy, sad, angry, surprise, fear, disgust, neutral) — local CNN, no API needed |
| 😊 **Emoji Overlay** | Animated emoji above face — bounces, bursts particles, tracks streaks |
| 👁 **Blink Detection** | Eye Aspect Ratio (EAR) based, counts blinks + blinks/min |
| 🧭 **Head Pose** | Pitch / Yaw / Roll with XYZ axis visualisation |
| 👀 **Gaze Tracking** | Iris-based left/right/up/down gaze direction |
| 💤 **Drowsiness Alert** | Combines blink rate + eye closure + yawn detection |
| 📊 **Dashboard** | Streamlit analytics with FPS, emotion, EAR, blink, head pose charts |
| 💾 **SQLite Logging** | Every session saved — emotions, blinks, drowsiness events |
| 🎥 **Save Output** | Export annotated video to MP4 |

---

## 🗂 Project Structure

```
facial_landmark_detection/
│
├── main.py                          # Entry point + CLI
│
├── config/
│   └── settings.py                  # All thresholds and config in one place
│
├── core/
│   ├── detector.py                  # MediaPipe FaceLandmarker wrapper
│   ├── renderer.py                  # OpenCV drawing — mesh, contours, HUD
│   └── pipeline.py                  # Full frame loop orchestrator
│
├── emotion/
│   ├── detector.py                  # FER / DeepFace / geometric classifier
│   └── renderer.py                  # Badge, bar chart, history graph
│
├── features/
│   ├── blink.py                     # Blink detection (EAR)
│   ├── head_pose.py                 # Pitch / roll / yaw (solvePnP)
│   ├── gaze.py                      # Iris gaze direction
│   ├── drowsiness.py                # Fatigue alert system
│   └── emoji_overlay.py             # Animated emoji reactions
│
├── api/
│   └── vision_client.py             # Azure / AWS / DeepFace API facade
│
├── dashboard/
│   ├── app.py                       # Streamlit dashboard
│   └── charts.py                    # Chart data helpers
│
├── utils/
│   ├── fps_counter.py               # Rolling FPS counter
│   ├── logger.py                    # Coloured console logger
│   └── db.py                        # SQLite session logger
│
├── tests/
│   ├── test_detector.py
│   ├── test_emotion.py
│   ├── test_blink.py
│   └── test_head_pose.py
│
├── output/                          # Saved videos + snapshots
├── models/                          # Downloaded .task model files
├── requirements.txt
├── .env.example
└── README.md
```

---

## ⚡ Quick Start

### 1. Clone the project
```bash
git clone https://github.com/yourusername/facial_landmark_detection
cd facial_landmark_detection
```

### 2. Create virtual environment
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 120
```

### 4. Run the app
```bash
python main.py
```

> On first run the app will automatically download `face_landmarker.task` (~3 MB) from Google.

---

## 🎮 Controls

| Key | Action |
|-----|--------|
| `Q` | Quit application |
| `S` | Save snapshot to `output/` |
| `E` | Toggle emotion detection on/off |
| `M` | Toggle emoji overlay on/off |

---

## 💻 CLI Options

```bash
python main.py                          # webcam, all features on
python main.py --source video.mp4       # run on video file
python main.py --source 1               # second webcam
python main.py --max-faces 4            # detect up to 4 faces
python main.py --confidence 0.7         # higher detection threshold
python main.py --no-emotion             # disable emotion detection
python main.py --save                   # save annotated output
python main.py --no-display --save      # headless mode
python main.py --api                    # enable remote Vision API
```

---

## 📊 Analytics Dashboard

```bash
streamlit run dashboard/app.py
```

Opens at `http://localhost:8501` showing:
- FPS over time
- Emotion distribution pie chart
- Emotion confidence timeline
- Eye Aspect Ratio (EAR) graph
- Blink rate chart
- Head pose (pitch/yaw/roll) chart
- Raw frame log table

---

## 😄 Emotion Detection

Three backends — auto-selected based on what is installed:

| Backend | Accuracy | Install |
|---------|----------|---------|
| **FER** (recommended) | ~85% | `pip install fer tensorflow` |
| **DeepFace** | ~90% | `pip install deepface` |
| **Geometric** (built-in) | ~55% | No install — works offline |

The geometric fallback uses landmark distances (mouth openness, eye aspect ratio, brow raise, smile curvature) — no model download needed.

---

## 🎭 Emoji Overlay

Animated emoji matched to detected emotion:

| Emotion | Emoji | Particles |
|---------|-------|-----------|
| Happy | 😄 | ✨ ⭐ 💫 |
| Sad | 😢 | 💧 🌧 |
| Angry | 😠 | 💢 🔥 ⚡ |
| Surprise | 😲 | ❗ 🎉 💡 |
| Fear | 😨 | 👻 ❄️ |
| Disgust | 🤢 | 🤮 💚 |
| Neutral | 😐 | 💭 ⚪ |

Features: bounce animation · confidence ring · particle burst · streak counter · position trail · fade transitions

---

## 🔌 Vision API Integration (Optional)

Set `VISION_API_PROVIDER` in `.env`:

```env
VISION_API_PROVIDER=deepface     # local — no network
VISION_API_PROVIDER=azure        # Azure Face API
VISION_API_PROVIDER=aws          # AWS Rekognition
VISION_API_PROVIDER=custom       # any REST endpoint
```

Copy `.env.example` to `.env` and fill in your keys.

---

## 💤 Drowsiness Detection

Three signals combined:

| Signal | Threshold |
|--------|-----------|
| Low blink rate | < 10 blinks/min |
| Eye closure | EAR < 0.21 for 48 frames (~1.6s) |
| Yawning | Mouth ratio > 0.06 |

Alert levels: `MILD` (1 signal) → `MODERATE` (2 signals) → `SEVERE` (all 3)

---

## 🧪 Running Tests

```bash
pip install pytest pytest-mock
pytest tests/ -v
```

---

## 📦 Key Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| mediapipe | ≥ 0.10 | Face landmark detection |
| opencv-python | ≥ 4.8 | Camera, drawing, video I/O |
| numpy | ≥ 1.24 | Landmark math |
| Pillow | ≥ 10.0 | Emoji rendering |
| fer | ≥ 22.5 | CNN emotion detection |
| tensorflow | ≥ 2.13 | FER backend |
| streamlit | ≥ 1.28 | Analytics dashboard |
| pandas | ≥ 2.0 | Chart data processing |
| requests | ≥ 2.31 | Remote API calls |
| python-dotenv | ≥ 1.0 | Environment config |

---

## 🗄 Database Schema

Sessions are saved to `output/sessions.db`:

```
sessions       — one row per app run
frame_logs     — sampled metrics every 30 frames
blink_events   — timestamp of every blink
drowsy_events  — timestamp + severity of drowsiness alerts
```

---

## 🛠 Troubleshooting

| Error | Fix |
|-------|-----|
| `No module named 'cv2'` | `pip install opencv-python` |
| `No attribute 'solutions'` | mediapipe 0.10+ — code uses Tasks API, no fix needed |
| `ReadTimeoutError` | Use mirror: add `-i https://pypi.tuna.tsinghua.edu.cn/simple` |
| Emotion stuck on angry | Switch to FER: `pip install fer tensorflow` |
| `FaceLandmarkerOptions` error | Use direct imports — see `core/detector.py` |
| Black screen / no camera | Try `--source 1` for second camera |
| Slow FPS | Reduce `--max-faces 1`, lower resolution in `pipeline.py` |

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 👤 Author
Sanjana B S
GitHub: https://github.com/Sanjana200307
Built with Python · MediaPipe · OpenCV · TensorFlow · Streamlit

> Resume bullet: *Built a real-time application detecting 478 facial landmarks using Python, OpenCV, and MediaPipe FaceLandmarker. Integrated local CNN emotion detection (FER), blink/drowsiness alerts, animated emoji overlays, gaze tracking, head pose estimation, SQLite session logging, and a Streamlit analytics dashboard.*
#   f a c i a l _ l a n d m a r k _ d e t e c t i o n 
 
 #   f a c i a l _ l a n d m a r k _ d e t e c t i o n  
 