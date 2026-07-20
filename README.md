# RTDETR-knowledge-distillation
## Overview
This project applies **knowledge distillation** to compress RT‑DETR for efficient edge deployment:
  Benchmarked YOLO, EfficientNet‑B0, and ResNet‑50 on a custom dataset.
  Trained **RT‑DETR‑50** (teacher) and distilled into **RT‑DETR‑18** (student).
  Achieved ~60% parameter reduction with **<3% mAP drop**.
  Validated FPS/accuracy on PC, Jetson Orin Nano, and Raspberry Pi.

## Features
  Teacher–student distillation pipeline.
  Lightweight RT‑DETR‑18 optimized for edge devices.
  Benchmarks: accuracy, latency, FPS.

## 📂 Structure
├── models/           # Trained .pt files (teacher & student)
├── notebooks/        # Google Colab notebook(s)
├── tests/            # PyCharm testing scripts
├── demo/             # Optional video or FPS benchmark results
└── requirements.txt  # Dependencies
