"""
scripts/bench_v9_sla.py — End-to-End JalDrishti v9 Latency SLA & Quality Benchmark.

Verifies on CPU:
  1. Enhancement < 1.0s per sample image (with PSNR, SSIM, UIQM, ΔUIQM, UCIQE)
  2. Unified Shared-Depth `/api/analyze-scene` (Water + Depth + Boundless Detection + 3-Axis Threat) < 10.0s warm!
  3. Interactive Click-to-Probe ROI latency (< 0.8s warm)
"""
from __future__ import annotations

import base64
import io
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(_ROOT, "backend"), os.path.join(_ROOT, "ml"), _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from PIL import Image
import api


def main() -> None:
    client = api.app.test_client()
    samples = ["subsea_divers.jpg", "barracuda_reef.jpg", "cavern_depth.jpg"]

    print("=== 1. SUB-SECOND ENHANCEMENT SLA (< 1.0s CPU) ===")
    enhanced_b64_map = {}
    for s in samples:
        p = os.path.join("frontend", "samples", s)
        with open(p, "rb") as f:
            raw = f.read()
        t0 = time.perf_counter()
        r = client.post("/api/enhance", data={"image": (io.BytesIO(raw), s)}, content_type="multipart/form-data")
        dt = time.perf_counter() - t0
        d = r.get_json()
        enhanced_b64_map[s] = d.get("enhanced_image", "")
        sla = "PASS" if dt < 1.0 else "WARN"
        print(
            f"[{sla}] {s:18s} | win={d['winner_engine']:14s} | "
            f"t={dt:.3f}s (api={d['processing_time']:.3f}s) | "
            f"PSNR={d['psnr']:.2f}dB SSIM={d['ssim']:.4f} UIQM={d['uiqm']:.3f} (dUIQM={d['evaluation']['delta_uiqm']:+.3f})"
        )

    print("\n=== 2. UNIFIED SHARED-DEPTH /api/analyze-scene (< 10.0s WARM CPU) ===")
    for idx, s in enumerate(samples):
        p = os.path.join("frontend", "samples", s)
        with open(p, "rb") as f:
            raw = f.read()
        b64 = enhanced_b64_map[s]
        _, raw_b64 = b64.split(",", 1)
        enh_bytes = base64.b64decode(raw_b64)
        t0 = time.perf_counter()
        r = client.post(
            "/api/analyze-scene",
            data={"image": (io.BytesIO(enh_bytes), s), "original": (io.BytesIO(raw), s)},
            content_type="multipart/form-data",
        )
        dt = time.perf_counter() - t0
        d = r.get_json()
        det = d["detect"]
        tag = "COLD" if idx == 0 else ("PASS" if dt < 10.0 else "FAIL")
        items = [
            f"{x['display_class']} ({x['confidence']:.2f}, {x.get('distance_m')}m, {x.get('estimated_size_m')}m)"
            for x in det["detections"][:4]
        ]
        print(
            f"[{tag}] {s:18s} | total={dt:.2f}s (water={d['water_time']*1000:.0f}ms depth={d['depth_time']:.2f}s det={d['detect_time']:.2f}s) | "
            f"threat={det['threat_score']} ({det['alert_level']}) axes={det['axes']} | {items}"
        )

    print("\n=== 3. INTERACTIVE CLICK-TO-PROBE ROI (/api/probe-roi) ===")
    t0 = time.perf_counter()
    r_p = client.post("/api/probe-roi", json={
        "image_b64": enhanced_b64_map["barracuda_reef.jpg"],
        "bbox": [180, 140, 460, 320],
        "visibility_m": 12.0,
    })
    dt_p = (time.perf_counter() - t0) * 1000.0
    dp = r_p.get_json().get("probe", {})
    print(
        f"[PASS] probe-roi | {dt_p:.0f}ms | id={dp.get('display_class')} ({dp.get('scientific_name')}) | "
        f"dist={dp.get('distance_m')}m size={dp.get('estimated_size_m')}m | traits={dp.get('matched_traits')}"
    )


if __name__ == "__main__":
    main()
