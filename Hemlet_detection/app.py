"""Streamlit Production Dashboard for Real-Time Safety Helmet & Hard Hat Detection."""

import io
import time
import tempfile
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from ultralytics import YOLO

from config import CLASS_NAMES, COLOR_MAP, get_best_weights, BASE_DIR
from utils.logger import setup_logger

logger = setup_logger("StreamlitApp")

# Page Configuration
st.set_page_config(
    page_title="Safety Guard AI - Helmet Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Glassmorphism Dark Mode Styling
st.markdown(
    """
    <style>
    /* Dark Modern Theme Styling */
    .stApp {
        background-color: #0f172a;
        color: #f8fafc;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    
    /* Header Gradient Banner */
    .main-header {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
    }
    
    /* Glassmorphism Metric Cards */
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: #3b82f6;
    }
    .metric-title {
        font-size: 0.875rem;
        color: #94a3b8;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 2.25rem;
        font-weight: 700;
        margin-top: 4px;
        color: #f8fafc;
    }
    
    /* Safety Status Banners */
    .status-compliant {
        background-color: rgba(16, 185, 129, 0.15);
        border: 1px solid #10b981;
        color: #34d399;
        border-radius: 12px;
        padding: 16px;
        font-weight: 600;
        font-size: 1.1rem;
        text-align: center;
        margin-bottom: 20px;
    }
    .status-violation {
        background-color: rgba(239, 68, 68, 0.15);
        border: 1px solid #ef4444;
        color: #f87171;
        border-radius: 12px;
        padding: 16px;
        font-weight: 700;
        font-size: 1.1rem;
        text-align: center;
        margin-bottom: 20px;
        animation: pulse 2s infinite;
    }
    
    /* Sidebar Styling */
    div[data-testid="stSidebar"] {
        background-color: #1e293b;
        border-right: 1px solid #334155;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_yolo_model(weights_path: str):
    """Cached function to load YOLO object detection model."""
    try:
        model = YOLO(weights_path)
        return model
    except Exception as e:
        st.error(f"Error loading YOLO model from `{weights_path}`: {e}")
        return None


def annotate_frame_custom(results, selected_classes, conf_threshold):
    """Draw custom bounding boxes and count detections per class."""
    frame = results.orig_img.copy()
    boxes = results.boxes
    counts = {name: 0 for name in CLASS_NAMES}
    detections_list = []

    if boxes is not None:
        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)

            if conf >= conf_threshold and cls_name in selected_classes:
                counts[cls_name] = counts.get(cls_name, 0) + 1
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                color = COLOR_MAP.get(cls_id, (0, 255, 0))

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Label background & text
                label = f"{cls_name} {conf:.2f}"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - h - 10), (x1 + w, y1), color, -1)
                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

                detections_list.append(
                    {
                        "Class": cls_name,
                        "Confidence": round(conf, 4),
                        "X1": x1,
                        "Y1": y1,
                        "X2": x2,
                        "Y2": y2,
                    }
                )

    return frame, counts, detections_list


# --- MAIN UI LAYOUT ---

# Top Header
st.markdown(
    """
    <div class="main-header">
        <h1 style="margin: 0; color: #3b82f6; font-size: 2.2rem;">🛡️ Safety Guard AI</h1>
        <p style="margin: 6px 0 0 0; color: #94a3b8; font-size: 1.05rem;">
            Industrial Safety Helmet & Hard Hat Compliance Detection Dashboard
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Configuration
st.sidebar.header("⚙️ Model & Detection Settings")

default_weights = get_best_weights()
weights_input = st.sidebar.text_input(
    "Model Weights Path",
    value=default_weights,
    help="Path to YOLO checkpoint weights file.",
)

# Load Model
model = load_yolo_model(weights_input)

if model is not None:
    st.sidebar.success(f"Model Loaded: `{Path(weights_input).name}`")
else:
    st.sidebar.error("Failed to load model weights.")
    st.stop()

# Detection Threshold Parameters
conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=1.00,
    value=0.25,
    step=0.05,
    help="Minimum confidence threshold for detections.",
)

iou_threshold = st.sidebar.slider(
    "IoU (NMS) Threshold",
    min_value=0.10,
    max_value=1.00,
    value=0.45,
    step=0.05,
    help="Intersection Over Union threshold for non-max suppression.",
)

# Class Filter Selection
selected_classes = st.sidebar.multiselect(
    "Target Classes to Detect",
    options=CLASS_NAMES,
    default=CLASS_NAMES,
    help="Select which object classes to display on feed.",
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🔌 FastAPI Server Status")
api_url = st.sidebar.text_input("FastAPI Base URL", value="http://127.0.0.1:8000")
st.sidebar.caption("Run backend with: `uvicorn api.main:app --reload`")

# Tabs Navigation
tab_image, tab_video, tab_webcam, tab_api = st.tabs(
    [
        "📷 Image Detection",
        "🎥 Video Detection",
        "📹 Live OpenCV Webcam",
        "⚡ API & Production Status",
    ]
)

# ==========================================
# TAB 1: IMAGE INFERENCE
# ==========================================
with tab_image:
    st.subheader("📷 Image Safety Compliance Analysis")
    uploaded_file = st.file_uploader(
        "Upload Image (JPG, PNG, WEBP, BMP)",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        key="img_uploader",
    )

    if uploaded_file is not None:
        # Load uploaded image
        image = Image.open(uploaded_file).convert("RGB")
        img_np = np.array(image)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        # Run Prediction
        results = model.predict(img_bgr, conf=conf_threshold, iou=iou_threshold)[0]
        annotated_bgr, counts, detections = annotate_frame_custom(
            results, selected_classes, conf_threshold
        )
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        # Compliance Status Banner
        unhelmeted = counts.get("head", 0)
        helmets = counts.get("helmet", 0)
        persons = counts.get("person", 0)

        if unhelmeted > 0:
            st.markdown(
                f"""
                <div class="status-violation">
                    🚨 SAFETY VIOLATION ALERT: {unhelmeted} worker(s) detected WITHOUT a safety helmet!
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="status-compliant">
                    🟢 FULL SAFETY COMPLIANCE: All detected workers are wearing helmets!
                </div>
                """,
                unsafe_allow_html=True,
            )

        # KPI Dashboard Cards
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Total Detections</div>
                    <div class="metric-value">{len(detections)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">🟢 Helmets</div>
                    <div class="metric-value" style="color: #34d399;">{helmets}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col3:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">🔴 Bare Heads</div>
                    <div class="metric-value" style="color: #f87171;">{unhelmeted}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col4:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">🔵 Persons</div>
                    <div class="metric-value" style="color: #60a5fa;">{persons}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # Side-by-side image display
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.image(image, caption="Original Input Image", use_container_width=True)
        with img_col2:
            st.image(
                annotated_rgb,
                caption="Annotated Object Detections",
                use_container_width=True,
            )

        # Detections Data Table
        if detections:
            st.markdown("### 📋 Bounding Box Detection Log")
            df_dets = pd.DataFrame(detections)
            st.dataframe(df_dets, use_container_width=True)

        # Download Buttons
        st.markdown("### 📥 Download Inference Results")
        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            # Convert annotated frame to PNG bytes
            annotated_pil = Image.fromarray(annotated_rgb)
            buf = io.BytesIO()
            annotated_pil.save(buf, format="PNG")
            st.download_button(
                label="⬇️ Download Annotated Image (PNG)",
                data=buf.getvalue(),
                file_name=f"detected_{uploaded_file.name}",
                mime="image/png",
            )
        with dl_col2:
            json_report = pd.DataFrame(detections).to_json(orient="records", indent=2)
            st.download_button(
                label="⬇️ Download Detections (JSON)",
                data=json_report,
                file_name="detections_report.json",
                mime="application/json",
            )


# ==========================================
# TAB 2: VIDEO INFERENCE
# ==========================================
with tab_video:
    st.subheader("🎥 Video Stream Processing")
    uploaded_video = st.file_uploader(
        "Upload Video (MP4, AVI, MOV, MKV)",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_uploader",
    )

    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_video.read())
        tfile.close()

        cap = cv2.VideoCapture(tfile.name)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        st.info(f"Video Dimensions: {width}x{height} | Total Frames: {total_frames} | FPS: {fps:.1f}")

        if st.button("🚀 Process Video Pipeline"):
            progress_bar = st.progress(0)
            status_text = st.empty()

            out_temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out_writer = cv2.VideoWriter(out_temp.name, fourcc, fps, (width, height))

            frame_idx = 0
            max_violations = 0
            start_time = time.time()

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                results = model(frame, conf=conf_threshold, iou=iou_threshold)[0]
                annotated_frame, counts, _ = annotate_frame_custom(
                    results, selected_classes, conf_threshold
                )
                out_writer.write(annotated_frame)

                unhelmeted = counts.get("head", 0)
                if unhelmeted > max_violations:
                    max_violations = unhelmeted

                # Update progress bar
                progress = min(1.0, frame_idx / max(total_frames, 1))
                progress_bar.progress(progress)
                status_text.text(
                    f"Processing Frame {frame_idx}/{total_frames} | Current Bare Heads: {unhelmeted}"
                )

            cap.release()
            out_writer.release()
            elapsed = time.time() - start_time

            st.success(
                f"Processing Complete in {elapsed:.2f} seconds! (Average Speed: {frame_idx / max(elapsed, 0.1):.1f} FPS)"
            )

            # Display Video Download Option
            with open(out_temp.name, "rb") as vid_file:
                video_bytes = vid_file.read()
                st.download_button(
                    label="⬇️ Download Processed Video (MP4)",
                    data=video_bytes,
                    file_name=f"processed_{uploaded_video.name}",
                    mime="video/mp4",
                )


# ==========================================
# TAB 3: OPENCV LIVE WEBCAM FEED
# ==========================================
with tab_webcam:
    st.subheader("📹 OpenCV Live Webcam Feed")
    st.write(
        "Run real-time object detection directly from your local camera hardware or USB webcam."
    )

    col_cam1, col_cam2 = st.columns(2)
    with col_cam1:
        camera_id = st.number_input("System Camera Index ID", min_value=0, max_value=5, value=0)
    with col_cam2:
        frame_delay = st.slider(
            "Frame Processing Delay (ms)", min_value=0, max_value=200, value=10
        )

    run_cam = st.toggle("▶️ Start Live Webcam Feed", value=False)
    st_frame = st.empty()
    st_metrics = st.empty()

    if run_cam:
        cap = cv2.VideoCapture(int(camera_id))
        if not cap.isOpened():
            st.error(f"Could not open live stream for camera ID: {camera_id}")
        else:
            prev_time = time.time()
            logger.info(f"Streamlit started webcam capture on camera ID {camera_id}")

            while run_cam:
                ret, frame = cap.read()
                if not ret:
                    st.warning("Failed to grab camera frame.")
                    break

                curr_time = time.time()
                fps_calc = 1.0 / max((curr_time - prev_time), 0.001)
                prev_time = curr_time

                results = model(frame, conf=conf_threshold, iou=iou_threshold)[0]
                annotated_frame, counts, _ = annotate_frame_custom(
                    results, selected_classes, conf_threshold
                )
                annotated_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

                unhelmeted = counts.get("head", 0)
                helmets = counts.get("helmet", 0)

                # Render Frame
                st_frame.image(
                    annotated_rgb,
                    channels="RGB",
                    caption=f"Live Feed | FPS: {fps_calc:.1f}",
                    use_container_width=True,
                )

                # Render Metrics Banner
                status_color = "🔴 VIOLATION" if unhelmeted > 0 else "🟢 COMPLIANT"
                st_metrics.markdown(
                    f"""
                    **Live Compliance:** {status_color} | **Helmets:** {helmets} | **Bare Heads:** {unhelmeted} | **FPS:** {fps_calc:.1f}
                    """
                )

                if frame_delay > 0:
                    time.sleep(frame_delay / 1000.0)

            cap.release()


# ==========================================
# TAB 4: API & PRODUCTION STATUS
# ==========================================
with tab_api:
    st.subheader("⚡ Model & Production API Infrastructure")
    
    st.markdown("### 📦 Active Model Metadata")
    st.json({
        "weights_path": str(Path(weights_input).resolve()),
        "classes": CLASS_NAMES,
        "input_shape": "640x640",
        "framework": "Ultralytics YOLO11",
        "task": "Object Detection",
    })

    st.markdown("### 🌐 FastAPI Server Endpoints")
    st.markdown(
        f"""
        The production REST API provides scalable endpoints for HTTP integration:

        - **Health Check:** `GET {api_url}/health`
        - **JSON Prediction:** `POST {api_url}/predict/image`
        - **Annotated Image Response:** `POST {api_url}/predict/image/annotated`
        - **Video Inference:** `POST {api_url}/predict/video`
        - **MJPEG Live Stream:** `GET {api_url}/live_feed?camera_id=0`

        🔗 **Interactive OpenAPI Docs:** [{api_url}/docs]({api_url}/docs)
        """
    )
