"""Evaluation module to validate trained YOLO model performance and save plots."""

import argparse
from pathlib import Path
from ultralytics import YOLO

from config import DATA_YAML_PATH, OUTPUTS_DIR
from utils.logger import setup_logger
from utils.metrics import format_metrics_summary

logger = setup_logger("EvaluationEngine")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate YOLO11 Model")
    parser.add_argument(
        "--weights",
        type=str,
        default="runs/train/helmet_yolo11m/weights/best.pt",
        help="Path to trained weights checkpoint.",
    )
    return parser.parse_args()


def evaluate_model(weights_path: str) -> None:
    """Executes validation on target weights and logs quantitative metrics.

    Args:
        weights_path: Path to the trained YOLO `.pt` checkpoint file.
    """
    weights = Path(weights_path)
    if not weights.exists():
        logger.error(f"Provided weights checkpoint path does not exist: {weights}")
        return

    logger.info(f"Loading trained weights for evaluation: {weights}")
    model = YOLO(str(weights))

    metrics = model.val(
        data=str(DATA_YAML_PATH),
        split="val",
        imgsz=640,
        batch=16,
        plots=True,
        project=str(OUTPUTS_DIR),
        name="evaluation_results",
    )

    results_dict = {
        "precision": metrics.results_dict.get("metrics/precision(B)", 0.0),
        "recall": metrics.results_dict.get("metrics/recall(B)", 0.0),
        "map50": metrics.results_dict.get("metrics/mAP50(B)", 0.0),
        "map50_95": metrics.results_dict.get("metrics/mAP50-95(B)", 0.0),
    }

    summary_str = format_metrics_summary(results_dict)
    logger.info(summary_str)


if __name__ == "__main__":
    args = parse_args()
    evaluate_model(args.weights)