#!/usr/bin/env python3
"""
Train YOLOv8 Rock Classification Model on DCID-512-35 dataset
35 rock types, 800 images per class
"""

from ultralytics import YOLO
from pathlib import Path
import shutil

# Dataset path
DATASET_PATH = Path("/home/dastrix/workspace/tauken/rlvr/dataset/DCID/DCID-512-35")
OUTPUT_DIR = Path("/home/dastrix/workspace/tauken/rlvr/runs/classify")

print(f"Dataset: {DATASET_PATH}")
print(f"Train classes: {len(list((DATASET_PATH / 'train').iterdir()))}")
print(f"Test classes: {len(list((DATASET_PATH / 'test').iterdir()))}")

# Count total images
train_count = sum(len(list(d.iterdir())) for d in (DATASET_PATH / 'train').iterdir())
test_count = sum(len(list(d.iterdir())) for d in (DATASET_PATH / 'test').iterdir())
print(f"Train images: {train_count}")
print(f"Test images: {test_count}")

# Load YOLOv8x classification model (pretrained on ImageNet)
print("\nLoading YOLOv8x-cls model...")
model = YOLO("yolov8x-cls.pt")

# Train
print("\nStarting training...")
results = model.train(
    data=str(DATASET_PATH),
    epochs=50,
    imgsz=512,
    batch=32,
    patience=10,
    device=0,  # GPU 0
    workers=8,
    project=str(OUTPUT_DIR),
    name="rock_35_class",
    exist_ok=True,
    pretrained=True,
    optimizer="AdamW",
    lr0=0.001,
    lrf=0.01,
    weight_decay=0.0005,
    warmup_epochs=3,
    # Augmentation
    hsv_h=0.015,
    hsv_s=0.5,
    hsv_v=0.4,
    degrees=15,
    translate=0.1,
    scale=0.2,
    fliplr=0.5,
    flipud=0.0,
    mosaic=0.0,  # Disable mosaic for classification
    erasing=0.2,
)

print("\n=== Training Complete ===")
print(f"Best model: {OUTPUT_DIR}/rock_35_class/weights/best.pt")

# Validate
print("\nValidating...")
metrics = model.val()
print(f"Top-1 Accuracy: {metrics.top1:.4f}")
print(f"Top-5 Accuracy: {metrics.top5:.4f}")

# Print class names
print("\nClass names:")
for i, name in model.names.items():
    print(f"  {i}: {name}")
