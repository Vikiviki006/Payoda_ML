"""Converts Pascal VOC XML annotations to normalized YOLO label files."""

import sys
from pathlib import Path
from lxml import etree
from tqdm import tqdm

# Ensure parent directory is in path for imports
sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import (
    RAW_ANNOTATIONS_DIR,
    RAW_IMAGES_DIR,
    YOLO_IMAGES_DIR,
    YOLO_LABELS_DIR,
    CLASS_MAPPING,
)
from utils.logger import setup_logger

logger = setup_logger("VOC2YOLO")


def parse_voc_xml(xml_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Parses a Pascal VOC XML file and returns normalized YOLO bounding boxes.

    Args:
        xml_path: Path to VOC XML annotation file.

    Returns:
        list: Normalized tuples of (class_id, x_center, y_center, width, height).
    """
    tree = etree.parse(str(xml_path))
    root = tree.getroot()

    size_elem = root.find("size")
    if size_elem is None:
        return []

    img_w = float(size_elem.find("width").text)
    img_h = float(size_elem.find("height").text)

    if img_w <= 0 or img_h <= 0:
        return []

    yolo_boxes = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip().lower()
        if name not in CLASS_MAPPING:
            continue

        class_id = CLASS_MAPPING[name]
        bndbox = obj.find("bndbox")
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)

        # Clip and validate bounding box coordinates
        xmin = max(0.0, min(xmin, img_w))
        ymin = max(0.0, min(ymin, img_h))
        xmax = max(0.0, min(xmax, img_w))
        ymax = max(0.0, min(ymax, img_h))

        if xmax <= xmin or ymax <= ymin:
            continue

        # Calculate normalized YOLO format coordinates
        x_center = ((xmin + xmax) / 2.0) / img_w
        y_center = ((ymin + ymax) / 2.0) / img_h
        bbox_w = (xmax - xmin) / img_w
        bbox_h = (ymax - ymin) / img_h

        yolo_boxes.append((class_id, x_center, y_center, bbox_w, bbox_h))

    return yolo_boxes


def convert_dataset() -> None:
    """Executes full dataset conversion from Pascal VOC XML to YOLO label format."""
    logger.info("Starting Pascal VOC XML to YOLO conversion process...")
    xml_files = list(RAW_ANNOTATIONS_DIR.glob("*.xml"))
    logger.info(f"Found {len(xml_files)} annotation files to process.")

    converted_count = 0
    for xml_path in tqdm(xml_files, desc="Converting VOC to YOLO"):
        yolo_boxes = parse_voc_xml(xml_path)
        label_filename = xml_path.stem + ".txt"
        label_save_path = YOLO_LABELS_DIR / label_filename

        with open(label_save_path, "w", encoding="utf-8") as f:
            for box in yolo_boxes:
                f.write(f"{box[0]} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f} {box[4]:.6f}\n")

        converted_count += 1

    logger.info(f"Conversion complete. Successfully processed {converted_count} files.")


if __name__ == "__main__":
    convert_dataset()