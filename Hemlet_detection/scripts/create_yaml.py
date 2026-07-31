"""Generates the data.yaml file required for Ultralytics YOLO training."""

import sys
import yaml
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import DATA_YAML_PATH, CLASS_NAMES, YOLO_DATA_DIR
from utils.logger import setup_logger

logger = setup_logger("CreateYAML")


def generate_data_yaml() -> None:
    """Generates and writes data.yaml metadata file with path mapping."""
    content = {
        "path": str(YOLO_DATA_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
    }

    with open(DATA_YAML_PATH, "w", encoding="utf-8") as f:
        yaml.dump(content, f, default_flow_style=False)

    logger.info(f"Successfully generated data configuration file at: {DATA_YAML_PATH}")


if __name__ == "__main__":
    generate_data_yaml()