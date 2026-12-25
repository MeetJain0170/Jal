"""
scripts/finetune_underwater_yolo.py — Reproducible Underwater Stage-1 Fine-Tuning
Script (YOLO11-Seg / RT-DETR on DUO + RUOD + Brackish + FathomNet).

Run on GPU (Colab T4/A100 or local CUDA workstation):
  python scripts/finetune_underwater_yolo.py --data data/underwater_merged/data.yaml --model yolo11m-seg.pt --epochs 60 --imgsz 960

Exports best checkpoint automatically to `outputs/checkpoints/underwater_yolo.pt`,
which JalDrishti `detection/pipeline.py` auto-enables in Weighted Box Fusion.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO11-Seg / RT-DETR on underwater datasets.")
    parser.add_argument("--data", type=str, required=True, help="Merged DUO/RUOD/FathomNet YOLO data.yaml")
    parser.add_argument("--model", type=str, default="yolo11m-seg.pt", help="Base checkpoint (yolo11m-seg.pt or rtdetr-l.pt)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--out", type=str, default=config.CUSTOM_UNDERWATER_YOLO)
    args = parser.parse_args()

    from ultralytics import RTDETR, YOLO

    is_rtdetr = "rtdetr" in args.model.lower()
    trainer = RTDETR(args.model) if is_rtdetr else YOLO(args.model)
    results = trainer.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="outputs/runs",
        name="underwater_detector",
        exist_ok=True,
        # Underwater domain robustness augmentations
        hsv_h=0.035,
        hsv_s=0.45,
        hsv_v=0.35,
        scale=0.60,
        mosaic=0.85,
        mixup=0.15,
        copy_paste=0.25 if not is_rtdetr else 0.0,
        close_mosaic=10,
        patience=20,
    )
    best_pt = os.path.join(str(results.save_dir), "weights", "best.pt")
    if os.path.exists(best_pt):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        shutil.copy2(best_pt, args.out)
        print(f"Exported fine-tuned underwater detector -> {args.out}")
    else:
        print(f"Training completed; best weights not found at {best_pt}")


if __name__ == "__main__":
    main()
