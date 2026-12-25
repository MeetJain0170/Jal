"""
STEP 15: Fine-Tune YOLO11 on Merged Underwater Dataset with Optional Boosting R-CNN
Hard-Example Sample Reweighting (Song et al., Neurocomputing 2023).

Usage:
    python pipeline/step15_finetune_yolo11.py --model yolo11m.pt --epochs 60 --imgsz 1280
    python pipeline/step15_finetune_yolo11.py --model yolo11m.pt --boosting-reweight --beta 1.5
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import List

import torch
import yaml
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_YAML = os.path.join(BASE_DIR, "data", "marine_detection.yaml")


def _box_iou_xywh(a, b) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = max(1e-6, (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
    return inter / union


def build_boosting_reweighted_yaml(data_yaml: str, base_model: str, beta: float = 1.5, imgsz: int = 640) -> str:
    """
    Boosting R-CNN cross-stage hard-example reweighting:
      - Hard positives (camouflaged/hazy GT targets missed or low-prior by Stage 1):
            w+ = (1 - p_prior) ^ beta
      - Hard negatives (high-prior rock/kelp false alarms):
            w- = (p_prior) ^ beta
    Builds an oversampled YOLO train manifest (`train_boosted.txt`) emphasizing high-error frames.
    """
    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    root = cfg.get("path") or os.path.dirname(os.path.abspath(data_yaml))
    train_entry = cfg.get("train", "images/train")
    train_dir = train_entry if os.path.isabs(train_entry) else os.path.join(root, train_entry)
    img_paths = sorted(
        p for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp")
        for p in glob.glob(os.path.join(train_dir, "**", ext), recursive=True)
    )
    if not img_paths:
        print(f"[Boosting] No images found under {train_dir}; using original YAML.")
        return data_yaml

    print(f"[Boosting] Scoring {len(img_paths)} training images with {base_model} (beta={beta})...")
    model = YOLO(base_model)
    boosted_list: List[str] = []

    for img_p in img_paths:
        lbl_p = img_p.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)
        lbl_p = os.path.splitext(lbl_p)[0] + ".txt"
        gt_boxes = []
        if os.path.exists(lbl_p):
            with open(lbl_p, "r", encoding="utf-8") as lf:
                for line in lf:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        gt_boxes.append([float(v) for v in parts[1:5]])

        res = model.predict(img_p, conf=0.15, imgsz=imgsz, verbose=False)
        preds = []
        if res and res[0].boxes is not None and len(res[0].boxes) > 0:
            for xywhn, conf in zip(res[0].boxes.xywhn.cpu().tolist(), res[0].boxes.conf.cpu().tolist()):
                preds.append((xywhn, float(conf)))

        # Compute Boosting R-CNN image error weight from missed/low-prior GT + high-prior FP
        pos_err = 0.0
        for g in gt_boxes:
            best_p = max((c * _box_iou_xywh(g, pb) for pb, c in preds), default=0.0)
            pos_err += (1.0 - min(1.0, best_p)) ** beta
        neg_err = 0.0
        for pb, c in preds:
            best_iou = max((_box_iou_xywh(g, pb) for g in gt_boxes), default=0.0)
            if best_iou < 0.30:
                neg_err += (min(1.0, c)) ** beta

        mean_err = (pos_err + neg_err) / max(1.0, float(len(gt_boxes) + len(preds)))
        repeats = 1 + (2 if mean_err > 0.55 else (1 if mean_err > 0.30 else 0))
        boosted_list.extend([img_p] * repeats)

    manifest_path = os.path.join(BASE_DIR, "outputs", "logs", "train_boosted.txt")
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as mf:
        mf.write("\n".join(boosted_list) + "\n")

    boosted_yaml = os.path.join(BASE_DIR, "outputs", "logs", "marine_detection_boosted.yaml")
    new_cfg = dict(cfg)
    new_cfg["train"] = manifest_path
    with open(boosted_yaml, "w", encoding="utf-8") as yf:
        yaml.safe_dump(new_cfg, yf, sort_keys=False)

    print(f"[Boosting] Expanded {len(img_paths)} -> {len(boosted_list)} hard-weighted samples ({boosted_yaml})")
    return boosted_yaml


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLO11 for underwater marine & debris detection")
    parser.add_argument("--data", default=DEFAULT_DATA_YAML, help="Path to dataset YAML")
    parser.add_argument("--model", default="yolo11m.pt", help="Base YOLO11 checkpoint (yolo11n/s/m/l.pt)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--boosting-reweight", action="store_true", help="Enable Boosting R-CNN hard-sample reweighting")
    parser.add_argument("--beta", type=float, default=1.5, help="Boosting reweighting exponent beta")
    parser.add_argument("--project", default=os.path.join(BASE_DIR, "runs", "marine"))
    parser.add_argument("--name", default="yolo11_v2")
    args = parser.parse_args()

    if not os.path.exists(args.data):
        print(f"Dataset YAML not found: {args.data}")
        sys.exit(1)

    train_yaml = args.data
    if args.boosting_reweight:
        train_yaml = build_boosting_reweighted_yaml(args.data, args.model, beta=args.beta)

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Starting YOLO11 underwater fine-tuning: model={args.model}, imgsz={args.imgsz}, device={device}")

    model = YOLO(args.model)
    model.train(
        data=train_yaml,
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
