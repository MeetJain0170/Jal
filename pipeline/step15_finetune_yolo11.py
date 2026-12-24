"""
STEP 15: Fine-Tune YOLO11 on Merged Underwater Dataset (DeepFish + Fish4Knowledge + TrashCan + Optional RUOD/DUO)
─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
Upgrades the custom marine detector from YOLOv8 to YOLO11 with underwater-specific
color/haze/shadow augmentations and 1280px multi-scale training.

Usage:
    python pipeline/step15_finetune_yolo11.py --model yolo11m.pt --epochs 60 --imgsz 1280
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_YAML = os.path.join(BASE_DIR, "data", "marine_detection.yaml")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLO11 for underwater marine & debris detection")
    parser.add_argument("--data", default=DEFAULT_DATA_YAML, help="Path to dataset YAML")
    parser.add_argument("--model", default="yolo11m.pt", help="Base YOLO11 checkpoint (yolo11n/s/m/l.pt)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--project", default=os.path.join(BASE_DIR, "runs", "marine"))
    parser.add_argument("--name", default="yolo11_v2")
    args = parser.parse_args()

    if not os.path.exists(args.data):
        print(f"Dataset YAML not found: {args.data}")
        sys.exit(1)

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Starting YOLO11 underwater fine-tuning: model={args.model}, imgsz={args.imgsz}, device={device}")

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=args.project,
        name=args.name,
        cos_lr=True,
        lr0=0.002,
        lrf=0.01,
        mosaic=1.0,
        close_mosaic=15,
        # Underwater-tuned color & lighting augmentations
        hsv_h=0.035,
        hsv_s=0.65,
        hsv_v=0.45,
        scale=0.5,
        fliplr=0.5,
        mixup=0.15,
        patience=15,
    )
    print(f"Training complete. Best weights saved under {os.path.join(args.project, args.name, 'weights', 'best.pt')}")


if __name__ == "__main__":
    main()
