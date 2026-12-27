"""
scripts/export_onnx.py — Export JalDrishti U-Net Restorer & Fine-Tuned YOLO11-Seg to ONNX.

Usage:
  python scripts/export_onnx.py
  python scripts/export_onnx.py --half --imgsz 640
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from model_loader import load_model


def export_unet_onnx(out_path: Path, opset: int = 17) -> bool:
    model = load_model()
    if model is None:
        print("[skip] U-Net checkpoint not found; skipping U-Net ONNX export.")
        return False

    model = model.to("cpu").eval()
    dummy = torch.randn(1, 3, config.IMAGE_HEIGHT, config.IMAGE_WIDTH, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    export_kwargs = dict(
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["restored"],
        dynamic_axes={"input": {0: "batch", 2: "height", 3: "width"}, "restored": {0: "batch", 2: "height", 3: "width"}},
    )
    try:
        torch.onnx.export(model, dummy, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(out_path), **export_kwargs)
    print(f"[ok] Exported U-Net ONNX -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return True


def export_yolo_onnx(weights_path: Path, imgsz: int = 640, half: bool = False) -> bool:
    if not weights_path.exists():
        print(f"[skip] YOLO checkpoint not found at {weights_path}; skipping YOLO ONNX export.")
        return False
    from ultralytics import YOLO

    yolo = YOLO(str(weights_path))
    exported = yolo.export(format="onnx", imgsz=imgsz, half=half, simplify=True, dynamic=True)
    print(f"[ok] Exported YOLO ONNX -> {exported}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Export JalDrishti models to ONNX for ONNX Runtime / TensorRT.")
    parser.add_argument("--unet-out", type=str, default=os.path.join(config.CHECKPOINT_DIR, "unet_restorer.onnx"))
    parser.add_argument("--yolo-weights", type=str, default=config.CUSTOM_UNDERWATER_YOLO)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--half", action="store_true", help="Export FP16 ONNX (requires CUDA GPU).")
    args = parser.parse_args()

    export_unet_onnx(Path(args.unet_out))
    export_yolo_onnx(Path(args.yolo_weights), imgsz=args.imgsz, half=args.half)


if __name__ == "__main__":
    main()
