"""
scripts/bench_detection.py — Hard-Case & Sample Detection Benchmark Harness.

Runs JalDrishti's full enhancement + 2-stage detection pipeline on a manifest of
evaluation images (defaulting to `static/samples/` + optional hard-cases JSON)
and reports latency, detected classes, threat score, and expected-class pass/fail.

Usage:
  python scripts/bench_detection.py
  python scripts/bench_detection.py --manifest data/JalDrishti/hardcases/manifest.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT))

from analysis.threat_analysis import compute_threat_score
from detection.pipeline import get_detection_pipeline
from enhance import enhance_best
from model_loader import load_model

DEFAULT_CASES: List[Dict[str, Any]] = [
    {
        "name": "subsea_divers",
        "path": "frontend/samples/subsea_divers.jpg",
        "expected_any": ["diver", "scuba diver", "survey grid"],
    },
    {
        "name": "barracuda_reef",
        "path": "frontend/samples/barracuda_reef.jpg",
        "expected_any": ["great barracuda", "barracuda", "reef fish", "fish"],
    },
    {
        "name": "cavern_depth",
        "path": "frontend/samples/cavern_depth.jpg",
        "expected_any": [],
    },
]


def run_benchmark(cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    unet = load_model()
    pipe = get_detection_pipeline()

    results: List[Dict[str, Any]] = []
    passed = 0
    checked = 0

    for item in cases:
        img_path = Path(item["path"])
        if not img_path.is_absolute():
            img_path = ROOT / img_path
        if not img_path.exists():
            print(f"[skip] {item['name']}: missing {img_path}")
            continue

        img = Image.open(img_path).convert("RGB")
        raw_np = np.array(img)

        t0 = time.perf_counter()
        enh = enhance_best(unet, img, max_side=960)
        enh_np = np.array(enh["best_image"])
        t_enh = time.perf_counter() - t0

        t1 = time.perf_counter()
        dets, engine = pipe.detect_frame(enh_np, raw_rgb=raw_np)
        t_det = time.perf_counter() - t1

        threat = compute_threat_score(dets)
        labels = [str(d.get("display_class") or d.get("class") or "").lower() for d in dets]
        expected_any = [e.lower() for e in (item.get("expected_any") or [])]

        ok = True
        if expected_any:
            checked += 1
            ok = any(any(exp in lbl for lbl in labels) for exp in expected_any)
            if ok:
                passed += 1

        row = {
            "name": item["name"],
            "engine": engine,
            "enhance_s": round(t_enh, 2),
            "detect_s": round(t_det, 2),
            "count": len(dets),
            "top_labels": [(d.get("display_class"), round(float(d.get("confidence", 0.0)), 3)) for d in dets[:5]],
            "threat_score": threat["threat_score"],
            "alert_level": threat["alert_level"],
            "pass": ok,
        }
        results.append(row)
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {row['name']:18s} | {row['engine']:24s} | "
            f"enh={row['enhance_s']}s det={row['detect_s']}s | "
            f"threat={row['threat_score']} ({row['alert_level']}) | {row['top_labels']}"
        )

    summary = {
        "checked": checked,
        "passed": passed,
        "pass_rate": round(passed / max(1, checked), 3),
        "cases": results,
    }
    print(f"\nBenchmark summary: {passed}/{checked} expected hard-cases passed ({summary['pass_rate']*100:.1f}%).")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark JalDrishti detection accuracy & latency.")
    parser.add_argument("--manifest", type=str, default="", help="Optional JSON list of {name, path, expected_any}.")
    parser.add_argument("--out", type=str, default="", help="Optional JSON report output path.")
    args = parser.parse_args()

    if args.manifest and os.path.exists(args.manifest):
        cases = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    else:
        cases = DEFAULT_CASES

    summary = run_benchmark(cases)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
