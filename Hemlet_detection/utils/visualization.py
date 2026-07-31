"""Visualization utilities for drawing bounding boxes and rendering metrics."""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from config import COLOR_MAP, CLASS_NAMES


def draw_bounding_boxes(
    image: np.ndarray,
    boxes: list[list[float]],
    scores: list[float],
    class_ids: list[int],
    threshold: float = 0.25,
) -> np.ndarray:
    """Draws bounding boxes and label text on an BGR image array.

    Args:
        image: Original BGR image as OpenCV numpy array.
        boxes: List of bounding boxes [x1, y1, x2, y2].
        scores: Confidence scores for each box.
        class_ids: Class integer IDs for each box.
        threshold: Score threshold for displaying detection.

    Returns:
        np.ndarray: Image annotated with bounding boxes.
    """
    annotated = image.copy()
    for box, score, class_id in zip(boxes, scores, class_ids):
        if score < threshold:
            continue
        x1, y1, x2, y2 = map(int, box)
        color = COLOR_MAP.get(class_id, (255, 255, 255))
        class_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else str(class_id)
        label = f"{class_name}: {score:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        text_w, text_h = text_size
        cv2.rectangle(annotated, (x1, y1 - text_h - 4), (x1 + text_w, y1), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1, y1 - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return annotated


def plot_class_distribution(
    counts: dict[str, int], output_path: Path | str
) -> None:
    """Plots and saves class label instance counts histogram.

    Args:
        counts: Dictionary mapping class names to instance counts.
        output_path: Path to save output plot figure.
    """
    plt.figure(figsize=(8, 5))
    classes = list(counts.keys())
    values = list(counts.values())

    plt.bar(classes, values, color=["#2ecc71", "#e74c3c", "#3498db"])
    plt.xlabel("Class Name")
    plt.ylabel("Number of Instances")
    plt.title("Class Distribution in Dataset")
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()