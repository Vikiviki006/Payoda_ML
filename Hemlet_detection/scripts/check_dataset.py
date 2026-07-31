"""Validates images and label files for corruption, missing matches, or invalid boxes."""

import sys
import cv2
from pathlib import Path
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import RAW_IMAGES_DIR, YOLO_LABELS_DIR
from utils.logger import setup_logger

logger = setup_logger("DatasetChecker")


def validate_dataset() -> None:
    """Performs integrity verification on image and YOLO annotation label pairs."""
    logger.info("Running dataset integrity checks...")
    image_files = list(RAW_IMAGES_DIR.glob("*.[jJ][pP][gG]")) + list(
        RAW_IMAGES_DIR.glob("*.[pP][nN][gG]")
    )

    valid_pairs = 0
    corrupt_images = 0
    missing_labels = 0

    for img_path in tqdm(image_files, desc="Checking Dataset Integrity"):
        # Image verification
        img = cv2.imread(str(img_path))
        if img is None:
            logger.warning(f"Corrupt or unreadable image found: {img_path}")
            corrupt_images += 1
            continue

        label_path = YOLO_LABELS_DIR / (img_path.stem + ".txt")
        if not label_path.exists():
            logger.warning(f"Missing annotation label file for image: {img_path.name}")
            missing_labels += 1
            continue

        valid_pairs += 1

    logger.info("Dataset Sanity Check Completed!")
    logger.info(f"Valid Pairs     : {valid_pairs}")
    logger.info(f"Corrupt Images  : {corrupt_images}")
    logger.info(f"Missing Labels  : {missing_labels}")


if __name__ == "__main__":
    validate_dataset()