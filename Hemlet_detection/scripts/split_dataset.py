"""Splits image and label files into train and val directories for training."""

import sys
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import RAW_IMAGES_DIR, YOLO_DATA_DIR, YOLO_LABELS_DIR, SEED
from utils.logger import setup_logger

logger = setup_logger("SplitDataset")


def create_split_directories() -> tuple[Path, Path, Path, Path]:
    """Creates train/val target directories for images and labels.

    Returns:
        tuple: Paths to (train_img_dir, val_img_dir, train_lbl_dir, val_lbl_dir).
    """
    train_img = YOLO_DATA_DIR / "images" / "train"
    val_img = YOLO_DATA_DIR / "images" / "val"
    train_lbl = YOLO_DATA_DIR / "labels" / "train"
    val_lbl = YOLO_DATA_DIR / "labels" / "val"

    for d in [train_img, val_img, train_lbl, val_lbl]:
        d.mkdir(parents=True, exist_ok=True)

    return train_img, val_img, train_lbl, val_lbl


def perform_split(val_ratio: float = 0.2) -> None:
    """Executes stratified train/val directory splitting and copies files.

    Args:
        val_ratio: Float fraction of dataset allocated to validation set.
    """
    train_img, val_img, train_lbl, val_lbl = create_split_directories()

    image_files = sorted(
        [
            f
            for f in RAW_IMAGES_DIR.iterdir()
            if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ]
    )

    train_files, val_files = train_test_split(
        image_files, test_size=val_ratio, random_state=SEED
    )

    logger.info(
        f"Splitting dataset: {len(train_files)} Train, {len(val_files)} Validation."
    )

    def copy_pair(files: list[Path], target_img_dir: Path, target_lbl_dir: Path):
        for img_p in tqdm(files, desc=f"Copying to {target_img_dir.name}"):
            shutil.copy2(img_p, target_img_dir / img_p.name)
            lbl_p = YOLO_LABELS_DIR / (img_p.stem + ".txt")
            if lbl_p.exists():
                shutil.copy2(lbl_p, target_lbl_dir / lbl_p.name)

    copy_pair(train_files, train_img, train_lbl)
    copy_pair(val_files, val_img, val_lbl)

    logger.info("Dataset train/val split execution completed successfully.")


if __name__ == "__main__":
    perform_split()