"""Runs object detection over input video files and writes annotated MP4 outputs."""

import argparse
import cv2
from pathlib import Path
from ultralytics import YOLO

from config import get_best_weights
from utils.logger import setup_logger

logger = setup_logger("VideoInference")


def parse_args():
    parser = argparse.ArgumentParser(description="Run Video File Object Detection")
    parser.add_argument("--source", type=str, required=True, help="Input video file path.")
    parser.add_argument(
        "--weights",
        type=str,
        default=get_best_weights(),
        help="Weights path.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/output_video.mp4",
        help="Path for output video.",
    )
    return parser.parse_args()


def process_video(source: str, weights: str, output: str) -> None:
    """Reads video frames, runs predictions, and saves output video stream.

    Args:
        source: Input video file path.
        weights: Path to model weights file.
        output: Destination target path for output video file.
    """
    model = YOLO(weights)
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        logger.error(f"Error opening video stream file at: {source}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    logger.info("Processing video frames...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=0.25)[0]
        annotated_frame = results.plot()
        out.write(annotated_frame)

    cap.release()
    out.release()
    logger.info(f"Video processing finished. Rendered video saved to: {out_path}")


if __name__ == "__main__":
    args = parse_args()
    process_video(args.source, args.weights, args.output)