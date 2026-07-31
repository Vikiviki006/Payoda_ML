"""Main training script for Ultralytics YOLO11m Transfer Learning."""

import sys
from pathlib import Path
from ultralytics import YOLO

from config import TRAIN_CONFIG_PATH, AUG_CONFIG_PATH, SEED
from utils.logger import setup_logger
from utils.seed import set_seed
from utils.helpers import load_yaml, check_gpu_environment
from utils.callbacks import register_callbacks

logger = setup_logger("TrainEngine")


def run_training() -> None:
    """Parses settings, initializes YOLO11m model, and starts model training."""
    set_seed(SEED)
    device = check_gpu_environment()

    train_args = load_yaml(TRAIN_CONFIG_PATH)
    aug_args = load_yaml(AUG_CONFIG_PATH)

    # Merge configuration parameters
    combined_args = {**train_args, **aug_args, "device": device}

    logger.info("Initializing Ultralytics YOLO11m Model with Pretrained Weights...")
    model = YOLO(train_args.get("model", "yolo11m.pt"))

    # Register custom callbacks
    register_callbacks(model)

    logger.info("Starting Transfer Learning Pipeline...")
    results = model.train(**combined_args)

    logger.info("Training Run Executed Successfully!")
    logger.info(f"Best Checkpoint Weights Saved at: {model.trainer.save_dir}/weights/best.pt")


if __name__ == "__main__":
    run_training()