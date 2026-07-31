"""Model exporter module for compiling PyTorch YOLO model into deployment formats."""

import argparse
from pathlib import Path
from ultralytics import YOLO

from utils.logger import setup_logger

logger = setup_logger("ModelExporter")


def parse_args():
    parser = argparse.ArgumentParser(description="Export Trained YOLO Model")
    parser.add_argument(
        "--weights",
        type=str,
        default="runs/train/helmet_yolo11m/weights/best.pt",
        help="Path to model weights checkpoint.",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="onnx",
        choices=["onnx", "torchscript", "engine", "openvino", "tflite"],
        help="Target export framework format.",
    )
    return parser.parse_args()


def export_weights(weights_path: str, export_format: str) -> None:
    """Exports trained PyTorch PyTorch model weights to runtime targets.

    Args:
        weights_path: Model checkpoint input path.
        export_format: Desired export string format.
    """
    path = Path(weights_path)
    if not path.exists():
        logger.error(f"Weights file not found: {path}")
        return

    logger.info(f"Loading weights {path} for export to format: {export_format}")
    model = YOLO(str(path))

    exported_path = model.export(format=export_format)
    logger.info(f"Export execution completed! Exported artifact saved: {exported_path}")


if __name__ == "__main__":
    args = parse_args()
    export_weights(args.weights, args.format)