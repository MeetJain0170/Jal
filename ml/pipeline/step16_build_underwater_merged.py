"""
pipeline/step16_build_underwater_merged.py — Unified Underwater Dataset Builder.

Normalizes and merges any combination of YOLO-format underwater datasets
(DeepFish, TrashCan, Fish4Knowledge, DUO, RUOD, Brackish, FathomNet) into a
single taxonomy at `data/underwater_merged/` with `data.yaml` and a class-balance
report, ready for `scripts/finetune_underwater_yolo.py` and `scripts/train_clip_probe.py`.

Usage:
  python pipeline/step16_build_underwater_merged.py --out data/underwater_merged
  python pipeline/step16_build_underwater_merged.py --sources data/DeepFish data/TrashCan data/DUO
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

# Canonical 16-class JalDrishti marine taxonomy
UNIFIED_CLASSES: List[str] = [
    "fish",
    "shark",
    "ray",
    "sea_turtle",
    "diver",
    "jellyfish",
    "octopus",
    "crab",
    "starfish",
    "eel",
    "sea_urchin",
    "sea_cucumber",
    "scallop",
    "coral",
    "debris_net",
    "debris_other",
]
CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(UNIFIED_CLASSES)}

# Alias mapping across DUO, RUOD, Brackish, DeepFish, TrashCan, FathomNet
ALIAS_MAP: Dict[str, str] = {
    "fish": "fish",
    "small_fish": "fish",
    "reef_fish": "fish",
    "barracuda": "fish",
    "cuttlefish": "octopus",
    "squid": "octopus",
    "octopus": "octopus",
    "shark": "shark",
    "reef_shark": "shark",
    "great_white_shark": "shark",
    "whale_shark": "shark",
    "hammerhead_shark": "shark",
    "ray": "ray",
    "manta_ray": "ray",
    "stingray": "ray",
    "turtle": "sea_turtle",
    "sea_turtle": "sea_turtle",
    "diver": "diver",
    "scuba_diver": "diver",
    "person": "diver",
    "jellyfish": "jellyfish",
    "crab": "crab",
    "shrimp": "crab",
    "lobster": "crab",
    "starfish": "starfish",
    "seastar": "starfish",
    "eel": "eel",
    "moray_eel": "eel",
    "echinus": "sea_urchin",
    "sea_urchin": "sea_urchin",
    "urchin": "sea_urchin",
    "holothurian": "sea_cucumber",
    "sea_cucumber": "sea_cucumber",
    "scallop": "scallop",
    "coral": "coral",
    "trash_net": "debris_net",
    "fishing_net": "debris_net",
    "net": "debris_net",
    "trash_rope": "debris_net",
    "rope": "debris_net",
    "trash_bag": "debris_other",
    "trash_bottle": "debris_other",
    "trash_can": "debris_other",
    "trash_cup": "debris_other",
    "trash_pipe": "debris_other",
    "trash_wreckage": "debris_other",
    "trash_other": "debris_other",
    "debris": "debris_other",
    "plastic": "debris_other",
    "trash": "debris_other",
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _norm_label(raw: str) -> Optional[str]:
    key = "_".join(str(raw).strip().lower().replace("-", " ").split())
    return ALIAS_MAP.get(key)


def _load_source_names(src_root: Path) -> Dict[int, str]:
    for cand in ("data.yaml", "dataset.yaml", "classes.yaml"):
        yp = src_root / cand
        if yp.exists():
            cfg = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
            names = cfg.get("names")
            if isinstance(names, list):
                return {i: str(n) for i, n in enumerate(names)}
            if isinstance(names, dict):
                return {int(k): str(v) for k, v in names.items()}
    return {0: "fish"}


def _iter_pairs(src_root: Path) -> List[Tuple[str, Path, Path]]:
    pairs: List[Tuple[str, Path, Path]] = []
    for split_in, split_out in [("train", "train"), ("valid", "val"), ("val", "val"), ("test", "val")]:
        img_dir = src_root / split_in / "images"
        lbl_dir = src_root / split_in / "labels"
        if not img_dir.exists() or not lbl_dir.exists():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in IMG_EXTS:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                pairs.append((split_out, img_path, lbl_path))
    return pairs


def merge_datasets(sources: List[Path], out_dir: Path, max_per_source: int = 0, seed: int = 42) -> Counter:
    rng = random.Random(seed)
    for split in ("train", "val"):
        (out_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    counts: Counter = Counter()
    copied_images = Counter()

    for src in sources:
        if not src.exists():
            print(f"[skip] Missing source directory: {src}")
            continue
        names = _load_source_names(src)
        pairs = _iter_pairs(src)
        if not pairs:
            print(f"[skip] No YOLO train/val image+label pairs found in: {src}")
            continue
        if max_per_source > 0 and len(pairs) > max_per_source:
            rng.shuffle(pairs)
            pairs = pairs[:max_per_source]

        prefix = src.name.lower().replace(" ", "_")
        for split, img_path, lbl_path in pairs:
            remapped_lines: List[str] = []
            for raw_line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = raw_line.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    src_cls_id = int(float(parts[0]))
                except ValueError:
                    continue
                unified = _norm_label(names.get(src_cls_id, ""))
                if not unified:
                    continue
                new_id = CLASS_TO_ID[unified]
                remapped_lines.append(" ".join([str(new_id)] + parts[1:]))
                counts[unified] += 1

            if not remapped_lines:
                continue

            out_stem = f"{prefix}_{img_path.stem}"
            out_img = out_dir / split / "images" / f"{out_stem}{img_path.suffix.lower()}"
            out_lbl = out_dir / split / "labels" / f"{out_stem}.txt"
            shutil.copy2(img_path, out_img)
            out_lbl.write_text("\n".join(remapped_lines) + "\n", encoding="utf-8")
            copied_images[split] += 1

    yaml_payload = {
        "path": str(out_dir.resolve()),
        "train": "train/images",
        "val": "val/images",
        "nc": len(UNIFIED_CLASSES),
        "names": UNIFIED_CLASSES,
    }
    (out_dir / "data.yaml").write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")

    print("\n=== JalDrishti Merged Underwater Dataset Report ===")
    print(f"Output: {out_dir.resolve()}")
    print(f"Images: train={copied_images['train']}, val={copied_images['val']}")
    print("Annotations per class:")
    for cls in UNIFIED_CLASSES:
        print(f"  {cls:15s}: {counts[cls]}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge underwater YOLO datasets into unified taxonomy.")
    parser.add_argument(
        "--sources",
        nargs="*",
        default=["data/DeepFish", "data/TrashCan", "data/Fish4Knowledge", "data/DUO", "data/RUOD", "data/Brackish", "data/FathomNet"],
        help="List of YOLO dataset roots to scan and merge.",
    )
    parser.add_argument("--out", type=str, default="data/underwater_merged")
    parser.add_argument("--max-per-source", type=int, default=0, help="Optional cap per source (0 = unlimited).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    merge_datasets([Path(s) for s in args.sources], Path(args.out), max_per_source=args.max_per_source, seed=args.seed)


if __name__ == "__main__":
    main()
