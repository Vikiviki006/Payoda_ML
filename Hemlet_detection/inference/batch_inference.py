"""Batch directory image processor for large-scale production inference."""

import argparse
from pathlib import Path
from ultralytics import YOLO

from utils.logger import setup_logger

logger = setup_logger("BatchInference")


def run_batch_inference(
    source_dir: str, weights_path: str, output_dir: str
) -> None:
    """Executes high-throughput batch detection across an image directory.

    Args:
        source_dir: Input directory path containing images.
        weights_path: Path to model checkpoint file.
        output_dir: Destination folder path for rendered predictions.
    """
    source = Path(source_dir)
    out_dir = Path(output_dir)

    if not source.exists():
        logger.error(f"Specified source directory does not exist: {source}")
        return

    model = YOLO(weights_path)
    logger.info(f"Starting batch prediction on folder: {source}")

    results = model.predict(
        source=str(source),
        conf=0.25,
        save=True,
        project=str(out_dir.parent),
        name=out_dir.name,
    )

    logger.info(f"Batch processing completed. Renderings saved in: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch Image Folder Inference")
    parser.add_argument("--source", type=str, required=True, help="Source folder.")
    parser.add_argument(
        "--weights",
        type=str,
        default="runs/train/helmet_yolo11m/weights/best.pt",
        help="Model weights path.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/batch_predictions",
        help="Output folder.",
    )
    args = parser.parse_args()

    run_batch_inference(args.source, args.weights, args.output)