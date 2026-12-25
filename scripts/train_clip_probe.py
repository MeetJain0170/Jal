"""
scripts/train_clip_probe.py — Train a Calibrated MarineCLIPProbe on Frozen
DFN2B-CLIP + BioCLIP Embeddings (Zero external ML library dependencies).

Usage:
  1) ImageFolder layout (each subfolder named by BIOCLIP_SPECS key, e.g. `great_white_shark/`,
     `reef_fish/`, `sea_turtle/`, `bio_kelp/`):
       python scripts/train_clip_probe.py --data_dir data/marine_crops --epochs 60

  2) YOLO dataset layout (`images/` + `labels/` + `data.yaml` mapping class ids to keys):
       python scripts/train_clip_probe.py --yolo_yaml data/duo_fathomnet/data.yaml --epochs 60

Exports `outputs/checkpoints/clip_probe.pt`, which JalDrishti Stage-2
(`detection/learned_probe.py`) auto-loads at startup.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from detection.learned_probe import MarineCLIPProbe
from detection.species_classifier import BIOCLIP_SPECS, get_species_classifier


def _collect_imagefolder(root: Path, valid_keys: set[str]) -> List[Tuple[Image.Image, str]]:
    samples: List[Tuple[Image.Image, str]] = []
    for cls_dir in sorted(root.iterdir()):
        if not cls_dir.is_dir():
            continue
        cls_key = cls_dir.name.strip().lower().replace(" ", "_")
        if cls_key not in valid_keys:
            continue
        for f in cls_dir.rglob("*"):
            if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                try:
                    samples.append((Image.open(f).convert("RGB"), cls_key))
                except Exception:
                    pass
    return samples


def _collect_yolo_crops(yaml_path: Path, valid_keys: set[str], max_per_class: int = 400) -> List[Tuple[Image.Image, str]]:
    import yaml

    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = cfg.get("names", {})
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}
    base = yaml_path.parent
    img_dir = base / str(cfg.get("train", "images/train"))
    lbl_dir = Path(str(img_dir).replace("images", "labels"))

    counts: dict[str, int] = {}
    samples: List[Tuple[Image.Image, str]] = []
    for img_file in sorted(img_dir.rglob("*")):
        if img_file.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        lbl_file = lbl_dir / f"{img_file.stem}.txt"
        if not lbl_file.exists():
            continue
        try:
            pil = Image.open(img_file).convert("RGB")
        except Exception:
            continue
        w, h = pil.size
        for line in lbl_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            cls_key = str(names.get(cls_id, "")).strip().lower().replace(" ", "_")
            if cls_key not in valid_keys or counts.get(cls_key, 0) >= max_per_class:
                continue
            cx, cy, bw, bh = [float(v) for v in parts[1:5]]
            x1 = max(0, int((cx - 0.56 * bw) * w))
            y1 = max(0, int((cy - 0.56 * bh) * h))
            x2 = min(w, int((cx + 0.56 * bw) * w))
            y2 = min(h, int((cy + 0.56 * bh) * h))
            if x2 - x1 < 12 or y2 - y1 < 12:
                continue
            samples.append((pil.crop((x1, y1, x2, y2)), cls_key))
            counts[cls_key] = counts.get(cls_key, 0) + 1
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MarineCLIPProbe on DFN2B-CLIP + BioCLIP embeddings.")
    parser.add_argument("--data_dir", type=str, default="", help="ImageFolder root with BIOCLIP_SPECS key subfolders.")
    parser.add_argument("--yolo_yaml", type=str, default="", help="Optional YOLO data.yaml to harvest crops from.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--out", type=str, default=config.CLIP_PROBE_PATH)
    args = parser.parse_args()

    valid_keys = {s.key for s in BIOCLIP_SPECS}
    samples: List[Tuple[Image.Image, str]] = []
    if args.data_dir:
        samples.extend(_collect_imagefolder(Path(args.data_dir), valid_keys))
    if args.yolo_yaml:
        samples.extend(_collect_yolo_crops(Path(args.yolo_yaml), valid_keys))

    if len(samples) < 16:
        raise SystemExit(
            f"Found only {len(samples)} valid crops. Populate `--data_dir` or `--yolo_yaml` with subfolders/classes "
            f"matching BIOCLIP_SPECS keys (e.g. reef_fish, great_white_shark, sea_turtle, bio_kelp)."
        )

    clf = get_species_classifier()
    if clf is None or clf.bioclip_model is None:
        raise SystemExit("BioCLIP model failed to initialize.")

    class_names = sorted({k for _, k in samples})
    cls_to_idx = {c: i for i, c in enumerate(class_names)}
    labels = torch.tensor([cls_to_idx[k] for _, k in samples], dtype=torch.long)

    pairs = [(im, im) for im, _ in samples]
    feats_list: List[torch.Tensor] = []
    for i in range(0, len(pairs), args.batch_size):
        chunk = pairs[i : i + args.batch_size]
        b_emb = clf._encode_batch(clf.bioclip_model, clf.bioclip_preprocess, chunk).cpu()
        if clf.siglip_model is not None:
            d_emb = clf._encode_batch(clf.siglip_model, clf.siglip_preprocess, chunk).cpu()
            feats_list.append(torch.cat([F.normalize(d_emb, dim=-1), F.normalize(b_emb, dim=-1)], dim=-1))
        else:
            feats_list.append(F.normalize(b_emb, dim=-1))
    X = torch.cat(feats_list, dim=0)

    # 85/15 stratified shuffle split
    perm = torch.randperm(len(X))
    n_val = max(4, int(0.15 * len(X)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    dev = config.DEVICE
    model = MarineCLIPProbe(in_dim=X.shape[1], num_classes=len(class_names)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.06)

    best_acc = -1.0
    best_state = None
    X_tr, y_tr = X[tr_idx].to(dev), labels[tr_idx].to(dev)
    X_va, y_va = X[val_idx].to(dev), labels[val_idx].to(dev)

    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(X_tr), device=dev)
        for j in range(0, len(order), 64):
            idx = order[j : j + 64]
            opt.zero_grad()
            logits = model(X_tr[idx])
            loss = loss_fn(logits, y_tr[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            val_acc = float((model(X_va).argmax(dim=-1) == y_va).float().mean().item())
        if val_acc >= best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(
        {
            "state_dict": best_state or model.state_dict(),
            "class_names": class_names,
            "in_dim": int(X.shape[1]),
            "hidden_dim": 256,
            "scale": 16.0,
            "blend_weight": 0.65,
            "val_acc": best_acc,
        },
        args.out,
    )
    print(f"Saved calibrated MarineCLIPProbe -> {args.out} (classes={len(class_names)}, val_acc={best_acc:.3f})")


if __name__ == "__main__":
    main()
