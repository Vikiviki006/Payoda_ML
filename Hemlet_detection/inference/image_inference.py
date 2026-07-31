"""Standalone modular script for single image detection inference."""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO


class ImageInferencePipeline:
    """Encapsulates image loading, object prediction, and output rendering."""

    def __init__(self, weights_path: str, conf_thresh: float = 0.25):
        self.model = YOLO(weights_path)
        self.conf_thresh = conf_thresh

    def process_image(self, image_path: str) -> np.ndarray:
        """Processes an image and returns annotated BGR image.

        Args:
            image_path: System file path to input image.

        Returns:
            np.ndarray: Annotated BGR image matrix.
        """
        results = self.model(image_path, conf=self.conf_thresh)[0]
        annotated = results.plot()
        return annotated