"""Renders sample dataset images with bounding box annotations for verification."""

import sys
import cv2
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import YOLO_DATA_DIR, OUTPUTS_DIR
from utils.visualization import draw_bounding_boxes
from utils.logger import setup_logger

logger = setup_logger("VisualizeDataset")


def visualize_samples(num_samples: int = 5) -> None:
    """Loads images and labels to save visualized annotation outputs.

    Args:
        num_samples: Number of sample images to render.
    """
    train_img_dir = YOLO_DATA_DIR / "images" / "train"
    train_lbl_dir = YOLO_DATA_DIR / "labels" / "train"

    images = list(train_img_dir.glob("*.jpg"))[:num_samples]

    for img_path in images:
        lbl_path = train_lbl_dir / (img_path.stem + ".txt")
        if not lbl_path.exists():
            continue

        image = cv2.imread(str(img_path))
        h, w, _ = image.shape

        boxes, scores, class_ids = [], [], []
        with open(lbl_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])

                x1 = (xc - bw / 2) * w
                y1 = (yc - bh / 2) * h
                x2 = (xc + bw / 2) * w
                y2 = (yc + bh / 2) * h

                boxes.append([x1, y1, x2, y2])
                scores.append(1.0)
                class_ids.append(cid)

        annotated = draw_bounding_boxes(image, boxes, scores, class_ids)
        out_path = OUTPUTS_DIR / f"vis_{img_path.name}"
        cv2.imwrite(str(out_path), annotated)
        logger.info(f"Saved dataset sample visualization to: {out_path}")


if __name__ == "__main__":
    visualize_samples()