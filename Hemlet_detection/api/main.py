"""Production REST API built with FastAPI for image, video, and live stream helmet detection."""

import io
import tempfile
from pathlib import Path
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from ultralytics import YOLO

from config import CLASS_NAMES, get_best_weights, COLOR_MAP
from utils.logger import setup_logger

logger = setup_logger("FastAPIApp")

app = FastAPI(
    title="Helmet & Hard Hat Detection API",
    description="Production-ready REST API for real-time safety helmet detection using YOLO.",
    version="1.0.0",
)

# Load best weights
WEIGHTS_PATH = get_best_weights()
try:
    model = YOLO(WEIGHTS_PATH)
    logger.info(f"API loaded trained model weights from: {WEIGHTS_PATH}")
except Exception as e:
    logger.error(f"Failed to load weights from {WEIGHTS_PATH}: {e}")
    raise RuntimeError(f"Could not load YOLO model from {WEIGHTS_PATH}")


@app.get("/", tags=["General"])
async def root() -> dict:
    """Root endpoint returning project info and endpoints documentation link."""
    return {
        "name": "Helmet Detection Production API",
        "status": "online",
        "docs": "/docs",
        "weights": WEIGHTS_PATH,
        "classes": CLASS_NAMES,
    }


@app.get("/health", tags=["Health"])
async def health_check() -> dict:
    """Returns the API health status, loaded model details, and class names."""
    return {
        "status": "healthy",
        "model_weights": WEIGHTS_PATH,
        "classes": CLASS_NAMES,
        "supported_outputs": ["json", "annotated_image", "annotated_video", "mjpeg_stream"],
    }


@app.post("/predict/image", tags=["Inference"])
async def predict_image(
    file: UploadFile = File(...),
    conf_threshold: float = Query(0.25, ge=0.01, le=1.0),
    iou_threshold: float = Query(0.45, ge=0.01, le=1.0),
) -> dict:
    """Processes an uploaded image file and returns detailed JSON bounding boxes and compliance status.

    Args:
        file: Uploaded image file.
        conf_threshold: Confidence score cut-off threshold.
        iou_threshold: NMS IoU threshold.

    Returns:
        dict: Detection counts, bounding boxes, safety compliance report.
    """
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid image content type.")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image file.")

    results = model(image, conf=conf_threshold, iou=iou_threshold)[0]

    detections = []
    class_counts = {name: 0 for name in CLASS_NAMES}

    for box in results.boxes:
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        xyxy = box.xyxy[0].tolist()
        cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)
        
        if cls_name in class_counts:
            class_counts[cls_name] += 1

        detections.append(
            {
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": round(conf, 4),
                "bbox": [round(coord, 2) for coord in xyxy],
            }
        )

    # Safety compliance calculation: head without helmet is a safety violation
    unhelmeted_heads = class_counts.get("head", 0)
    helmets = class_counts.get("helmet", 0)
    is_compliant = unhelmeted_heads == 0

    return {
        "filename": file.filename,
        "detection_count": len(detections),
        "class_breakdown": class_counts,
        "safety_compliance": {
            "is_compliant": is_compliant,
            "helmets_detected": helmets,
            "unhelmeted_heads_detected": unhelmeted_heads,
            "status": "COMPLIANT" if is_compliant else "VIOLATION_DETECTED",
        },
        "detections": detections,
    }


@app.post("/predict/image/annotated", tags=["Inference"])
async def predict_image_annotated(
    file: UploadFile = File(...),
    conf_threshold: float = Query(0.25, ge=0.01, le=1.0),
    iou_threshold: float = Query(0.45, ge=0.01, le=1.0),
):
    """Processes an uploaded image file and returns the rendered JPEG image with bounding boxes.

    Args:
        file: Uploaded image file.
        conf_threshold: Confidence score threshold.
        iou_threshold: NMS IoU threshold.

    Returns:
        StreamingResponse: JPEG image bytes stream.
    """
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid image content type.")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image file.")

    results = model(image, conf=conf_threshold, iou=iou_threshold)[0]
    annotated_frame = results.plot()

    _, encoded_img = cv2.imencode(".jpg", annotated_frame)
    return StreamingResponse(io.BytesIO(encoded_img.tobytes()), media_type="image/jpeg")


@app.post("/predict/video", tags=["Inference"])
async def predict_video(
    file: UploadFile = File(...),
    conf_threshold: float = Query(0.25, ge=0.01, le=1.0),
):
    """Processes an uploaded video file frame-by-frame and returns the annotated MP4 video file.

    Args:
        file: Video file (MP4, AVI, MOV, etc.).
        conf_threshold: Minimum confidence score threshold.

    Returns:
        FileResponse: Downloadable annotated MP4 video file.
    """
    temp_in = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")

    try:
        content = await file.read()
        temp_in.write(content)
        temp_in.close()

        cap = cv2.VideoCapture(temp_in.name)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Unable to read video file.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(temp_out.name, fourcc, fps, (width, height))

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            results = model(frame, conf=conf_threshold)[0]
            annotated_frame = results.plot()
            out.write(annotated_frame)

        cap.release()
        out.release()

        return FileResponse(
            path=temp_out.name,
            filename=f"annotated_{file.filename or 'video.mp4'}",
            media_type="video/mp4",
        )
    except Exception as e:
        logger.error(f"Error processing video in API: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def generate_mjpeg_frames(camera_id: int = 0, conf_threshold: float = 0.25):
    """Generator function that yields JPEG frames from live OpenCV webcam capture."""
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        logger.error(f"Cannot open webcam ID {camera_id}")
        return

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break
            results = model(frame, conf=conf_threshold)[0]
            annotated = results.plot()
            ret, buffer = cv2.imencode(".jpg", annotated)
            if not ret:
                continue
            frame_bytes = buffer.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
    finally:
        cap.release()


@app.get("/live_feed", tags=["Live Feed"])
async def live_feed(
    camera_id: int = Query(0, ge=0),
    conf_threshold: float = Query(0.25, ge=0.01, le=1.0),
):
    """Streams live webcam feed with YOLO detections over HTTP MJPEG stream."""
    return StreamingResponse(
        generate_mjpeg_frames(camera_id=camera_id, conf_threshold=conf_threshold),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )