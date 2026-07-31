"""Global project configuration constants and directory setup module."""

import os
from pathlib import Path

# Base Paths
BASE_DIR: Path = Path(__file__).resolve().parent
DATASET_DIR: Path = BASE_DIR / "dataset"
RAW_IMAGES_DIR: Path = DATASET_DIR / "images"
RAW_ANNOTATIONS_DIR: Path = DATASET_DIR / "annotations"

YOLO_DATA_DIR: Path = DATASET_DIR / "yolo"
YOLO_IMAGES_DIR: Path = YOLO_DATA_DIR / "images"
YOLO_LABELS_DIR: Path = YOLO_DATA_DIR / "labels"

CONFIGS_DIR: Path = BASE_DIR / "configs"
MODELS_DIR: Path = BASE_DIR / "models"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
RUNS_DIR: Path = BASE_DIR / "runs"

# Ensure runtime directories exist
for path in [
    DATASET_DIR,
    RAW_IMAGES_DIR,
    RAW_ANNOTATIONS_DIR,
    YOLO_DATA_DIR,
    YOLO_IMAGES_DIR,
    YOLO_LABELS_DIR,
    CONFIGS_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    RUNS_DIR,
]:
    path.mkdir(parents=True, exist_ok=True)

# Dataset Class Mapping
CLASS_NAMES: list[str] = ["helmet", "head", "person"]
CLASS_MAPPING: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
COLOR_MAP: dict[int, tuple[int, int, int]] = {
    0: (0, 255, 0),    # Green for helmet
    1: (0, 0, 255),    # Red for head (no helmet)
    2: (255, 165, 0),  # Orange for person
}

# Configuration Files
DATA_YAML_PATH: Path = BASE_DIR / "data.yaml"
TRAIN_CONFIG_PATH: Path = CONFIGS_DIR / "train_config.yaml"
AUG_CONFIG_PATH: Path = CONFIGS_DIR / "augmentation.yaml"

# Default Model & Seed
PRETRAINED_MODEL: str = "yolo11m.pt"
DEFAULT_WEIGHTS_PATH: Path = RUNS_DIR / "best.pt"
ALT_WEIGHTS_PATH: Path = RUNS_DIR / "train" / "helmet_yolo11m" / "weights" / "best.pt"
SEED: int = 42


def get_best_weights() -> str:
    """Returns the most appropriate weights file path available."""
    if DEFAULT_WEIGHTS_PATH.exists():
        return str(DEFAULT_WEIGHTS_PATH)
    if ALT_WEIGHTS_PATH.exists():
        return str(ALT_WEIGHTS_PATH)
    fallback = BASE_DIR / PRETRAINED_MODEL
    if fallback.exists():
        return str(fallback)
    return str(DEFAULT_WEIGHTS_PATH)