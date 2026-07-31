# Helmet & Hard Hat Detection System using Ultralytics YOLO11m

A production-ready, high-performance Computer Vision pipeline engineered to detect hard hats and helmets in real time. Built with **Ultralytics YOLO11m**, **PyTorch**, and **FastAPI**, this project adheres to modern Python software engineering principles, incorporating data validation, custom callbacks, comprehensive metrics evaluation, export workflows, and a RESTful API.

---

## Key Features

- **End-to-End Pipeline**: Automated conversion from Pascal VOC XML to YOLO format, dataset sanity checks, and stratified splitting.
- **State-of-the-Art Object Detection**: Leverages pretrained **YOLO11m** with transfer learning, Cosine Annealing LR schedules, and Automatic Mixed Precision (AMP).
- **Extensive Augmentations**: Mosaic, MixUp, CopyPaste, HSV adjustments, random perspective, blur, and scale transformations.
- **Comprehensive Evaluation**: Automated metric computation (mAP@50, mAP@50-95, Precision, Recall, F1) alongside Confusion Matrix, PR Curve, and loss plot exports.
- **Multi-Modal Inference**: Optimized inference scripts for single images, directory batches, video files, and live webcams.
- **Multi-Format Model Export**: One-command export to ONNX, TorchScript, TensorRT, OpenVINO, and TFLite.
- **Production REST API**: Built with FastAPI, providing `/predict/image`, `/predict/video`, and `/health` endpoints with interactive Swagger UI.

---

## Folder Structure

```text
helmet-detection-yolo11/
├── README.md
├── requirements.txt
├── config.py
├── train.py
├── evaluate.py
├── predict.py
├── export.py
├── data.yaml
├── configs/
│   ├── train_config.yaml
│   └── augmentation.yaml
├── dataset/
│   ├── images/
│   ├── annotations/
│   └── yolo/
│       ├── images/
│       ├── labels/
│       └── data.yaml
├── scripts/
│   ├── convert_voc_to_yolo.py
│   ├── split_dataset.py
│   ├── visualize_dataset.py
│   ├── create_yaml.py
│   └── check_dataset.py
├── utils/
│   ├── logger.py
│   ├── metrics.py
│   ├── helpers.py
│   ├── visualization.py
│   ├── seed.py
│   └── callbacks.py
├── inference/
│   ├── image_inference.py
│   ├── video_inference.py
│   ├── webcam_inference.py
│   └── batch_inference.py
├── api/
│   └── main.py
├── models/
├── outputs/
├── runs/
└── tests/
    └── test_pipeline.py





Run the preprocessing scripts to convert VOC XML to YOLO format and perform dataset split:

Bash
python scripts/convert_voc_to_yolo.py
python scripts/check_dataset.py
python scripts/split_dataset.py
python scripts/create_yaml.py


Training
python train.py

Evaluation
python evaluate.py --weights runs/train/helmet_yolo11m/weights/best.pt

Inference
Run inference on a single image, folder, or video:
# Single image
python predict.py --source data/sample.jpg --weights runs/train/helmet_yolo11m/weights/best.pt
# Video
python inference/video_inference.py --source data/sample.mp4 --weights runs/train/helmet_yolo11m/weights/best.pt

uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

Exporting Models
Export weights to production formats:
python export.py --weights runs/train/helmet_yolo11m/weights/best.pt --format onnx