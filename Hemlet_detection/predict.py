"""Inference script for running detection on single image files or directories."""

import argparse
import cv2
from pathlib import Path
from ultralytics import YOLO

from config import OUTPUTS_DIR
from utils.logger import setup_logger

logger = setup_logger("PredictEngine")


def parse_args():
    parser = argparse.ArgumentParser(description="Run YOLO11 Object Detection")
    parser.add_argument("--source", type=str, required=True, help="Path to image or folder")
    parser.add_argument(
        "--weights",
        type=str,
        default="runs/train/helmet_yolo11m/weights/best.pt",
        help="Path to weights file",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    return parser.parse_args()


def run_prediction(source: str, weights: str, conf: float, iou: float) -> None:
    """Runs inference on source images and outputs prediction visualizations.

    Args:
        source: Image file or directory path.
        weights: Path to model parameters checkpoint.
        conf: Score confidence cut-off threshold.
        iou: Intersection-over-Union threshold for non-max suppression.
    """
    source_path = Path(source)
    model = YOLO(weights)

    logger.info(f"Processing inference for source input: {source_path}")
    results = model.predict(
        source=str(source_path),
        conf=conf,
        iou=iou,
        save=True,
        project=str(OUTPUTS_DIR),
        name="predictions",
    )

    logger.info(f"Predictions saved to directory: {OUTPUTS_DIR / 'predictions'}")


if __name__ == "__main__":
    args = parse_args()
    run_prediction(args.source, args.weights, args.conf, args.iou)