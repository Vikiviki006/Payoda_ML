"""Runs real-time helmet detection on connected live USB webcam streams."""

import argparse
import cv2
from ultralytics import YOLO

from config import get_best_weights

logger = setup_logger("WebcamInference")



def run_webcam(weights: str, camera_id: int = 0) -> None:
    """Connects to system camera device and displays real-time detection window.

    Args:
        weights: Path to trained model weights.
        camera_id: System index integer for camera hardware.
    """
    logger.info(f"Initializing camera stream hardware ID: {camera_id}")
    model = YOLO(weights)
    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        logger.error(f"Could not open live video stream for camera ID: {camera_id}")
        return

    logger.info("Live stream active. Press 'q' key to stop display window.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=0.25)[0]
        annotated_frame = results.plot()

        cv2.imshow("Helmet Detection Live - YOLO11m", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live Webcam Detection")
    parser.add_argument(
        "--weights",
        type=str,
        default=get_best_weights(),
        help="Path to trained model weights.",
    )
    parser.add_argument("--cam", type=int, default=0, help="Camera index ID.")
    args = parser.parse_args()

    run_webcam(args.weights, args.cam)