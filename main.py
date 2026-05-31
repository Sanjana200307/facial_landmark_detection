

import argparse
from config.settings import Settings, DetectorSettings, EmotionSettings
from core.detector import FacialLandmarkDetector
from core.renderer import LandmarkRenderer
from core.pipeline import VideoPipeline
from api.vision_client import VisionAPIClient
from utils.logger import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Real-Time Facial Landmark Detection + Feature Suite"
    )
    p.add_argument("--source",      default="0",
                   help="Webcam index or video file path (default: 0)")
    p.add_argument("--max-faces",   type=int,   default=2)
    p.add_argument("--confidence",  type=float, default=0.5)
    p.add_argument("--save",        action="store_true",
                   help="Save annotated output video to output/")
    p.add_argument("--api",         action="store_true",
                   help="Enable third-party Vision API enrichment")
    p.add_argument("--no-emotion",  action="store_true",
                   help="Disable local emotion detection")
    p.add_argument("--no-display",  action="store_true",
                   help="Headless mode (use with --save)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    source = int(args.source) if args.source.isdigit() else args.source

    settings = Settings(
        source=args.source,
        save_output=args.save,
        headless=args.no_display,
    )
    settings.detector.max_num_faces            = args.max_faces
    settings.detector.min_detection_confidence = args.confidence
    settings.emotion.enabled                   = not args.no_emotion

    detector = FacialLandmarkDetector(
    max_num_faces=settings.detector.max_num_faces,
    min_detection_confidence=settings.detector.min_detection_confidence,
    min_tracking_confidence=settings.detector.min_tracking_confidence
)
    renderer   = LandmarkRenderer(settings.renderer)
    api_client = VisionAPIClient(settings.api) if args.api else None

    pipeline = VideoPipeline(
        source=source,
        settings=settings,
        detector=detector,
        renderer=renderer,
        api_client=api_client,
    )

    logger.info("=" * 55)
    logger.info(" Facial Landmark Detection  |  All features active")
    logger.info(" Q=quit  S=snapshot  E=toggle emotion")
    logger.info("=" * 55)

    try:
        pipeline.run()
    except KeyboardInterrupt:
        logger.info("Stopped by user")
    finally:
        pipeline.release()
        logger.info("Done")


if __name__ == "__main__":
    main()
