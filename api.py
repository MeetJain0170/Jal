from __future__ import annotations

import io
import os
import json
import hmac
import hashlib
import base64
import time
import uuid
import logging
from collections import defaultdict, deque

import numpy as np
from PIL import Image
from flask import Flask, Response, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
import torch
import cv2

import config
from train.model import UNet, count_parameters
from enhance import enhance_image, enhance_opencv, enhance_best, calculate_metrics_full
from model_loader import load_model as _shared_load_model

from analysis.water_quality import analyze_water_quality
from analysis.threat_analysis import compute_threat_score

# ------------------------------------------------------------------------------
# CONFIG + LOGGING
# ------------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("JalAPI")

torch.set_num_threads(min(4, max(1, (os.cpu_count() or 2) // 2)))

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_UPLOAD_MB", "250")) * 1024 * 1024
CORS(app)
DETECTOR_REVISION = "v7-boosting-yoloe-rnn-video"

_RATE_LIMIT_PER_MIN = int(os.environ.get("RATE_LIMIT_PER_MIN", "120"))
_RATE_BUCKETS: dict[str, deque] = defaultdict(deque)
_METRICS = {
    "requests_total": 0,
    "enhance_seconds_sum": 0.0,
    "detect_seconds_sum": 0.0,
    "feedback_total": 0,
}


@app.before_request
def _track_and_limit():
    _METRICS["requests_total"] += 1
    if request.method == "POST" and request.path in {"/api/enhance", "/api/detect", "/api/video/upload"}:
        ip = request.headers.get("X-Forwarded-For", request.remote_addr or "local").split(",")[0].strip()
        now = time.time()
        bucket = _RATE_BUCKETS[ip]
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= _RATE_LIMIT_PER_MIN:
            return jsonify({"error": "Rate limit exceeded. Please wait a moment and retry."}), 429
        bucket.append(now)

_MODEL: UNet | None = None
_DETECTOR_CACHE = {}
_DEPTH_MODEL = None


# ------------------------------------------------------------------------------
# LOADERS
# ------------------------------------------------------------------------------

def _load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    try:
        model = _shared_load_model()
        if model:
            model.to(config.DEVICE)
            model.eval()
        _MODEL = model
        return model
    except Exception as e:
        logger.error(f"Model load failed: {e}")
        return None


def _load_detector(profile: str | None = None):
    global _DETECTOR_CACHE
    profile = (profile or getattr(config, "DETECTION_PROFILE", "full")).strip().lower()
    if profile in _DETECTOR_CACHE:
        return _DETECTOR_CACHE[profile]

    try:
        if getattr(config, "ENABLE_DIVER_DETECTOR", False):
            from detection.hybrid_detector import get_detector
            use_shark = getattr(config, "ENABLE_SHARK_DETECTOR", False) and profile in {"full", "shark_focus"}
            use_fish = getattr(config, "ENABLE_FISH_DETECTOR", False) and profile in {"full", "fish_focus"}
            _DETECTOR_CACHE[profile] = get_detector(
                marine_weights=config.YOLO_WEIGHTS,
                marine_conf=config.YOLO_CONF_THRESH,
                marine_iou=config.YOLO_IOU_THRESH,
                marine_imgsz=config.YOLO_IMG_SIZE,
                diver_weights=getattr(config, "DIVER_WEIGHTS", "yolov8s.pt"),
                diver_conf=getattr(config, "DIVER_CONF_THRESH", 0.25),
                diver_iou=getattr(config, "DIVER_IOU_THRESH", 0.45),
                diver_imgsz=getattr(config, "DIVER_IMG_SIZE", config.YOLO_IMG_SIZE),
                shark_weights=getattr(config, "SHARK_WEIGHTS", None) if use_shark else None,
                shark_conf=getattr(config, "SHARK_CONF_THRESH", 0.16),
                shark_iou=getattr(config, "SHARK_IOU_THRESH", 0.45),
                shark_imgsz=getattr(config, "SHARK_IMG_SIZE", config.YOLO_IMG_SIZE),
                fish_weights=getattr(config, "FISH_WEIGHTS", None) if use_fish else None,
                fish_conf=getattr(config, "FISH_CONF_THRESH", 0.10),
                fish_iou=getattr(config, "FISH_IOU_THRESH", 0.45),
                fish_imgsz=getattr(config, "FISH_IMG_SIZE", config.YOLO_IMG_SIZE),
            )
        else:
            from detection.simple_detector import get_detector
            _DETECTOR_CACHE[profile] = get_detector(
                weights=config.YOLO_WEIGHTS,
                conf_thresh=config.YOLO_CONF_THRESH,
                iou_thresh=config.YOLO_IOU_THRESH,
                img_size=config.YOLO_IMG_SIZE,
                tta=getattr(config, "YOLO_TTA", False),
                multi_scale=getattr(config, "YOLO_MULTI_SCALE", True),
            )
        return _DETECTOR_CACHE[profile]
    except Exception as e:
        logger.warning(f"YOLO load failed: {e}")
        return None


def _load_depth():
    """Warm up the MiDaS depth model (lazy — loads on first real call)."""
    global _DEPTH_MODEL
    if _DEPTH_MODEL is not None:
        return _DEPTH_MODEL

    try:
        # depth_estimator uses an internal _load_model() so we trigger it via
        # a tiny dummy call on the module level rather than importing load_midas
        # (which never existed as a public symbol).
        from depth import depth_estimator as _de
        _DEPTH_MODEL = _de._load_model()  # returns (model, transform) tuple
        return _DEPTH_MODEL
    except Exception as e:
        logger.warning(f"Depth preload skipped (will load on first request): {e}")
        return None


# ------------------------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------------------------

def _read_image(file):
    img = Image.open(io.BytesIO(file.read())).convert("RGB")
    return img


def _pil_to_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def enhancement_stats(orig, enhanced):
    diff = np.abs(orig.astype(np.float32) - enhanced.astype(np.float32))
    return {
        "mean_enhancement": float(np.mean(diff)),
        "enhanced_pct": float(np.mean(diff > 10) * 100),
    }


def _looks_over_stylized(orig_np, candidate_np, opencv_np):
    """
    Reject enhancement outputs that are unnaturally dark or wildly color-shifted.
    """
    mean_orig = float(np.mean(orig_np))
    mean_cand = float(np.mean(candidate_np))
    bright_ratio = mean_cand / max(mean_orig, 1e-6)

    cand_delta = float(np.mean(np.abs(candidate_np.astype(np.float32) - orig_np.astype(np.float32))))
    op_delta = float(np.mean(np.abs(opencv_np.astype(np.float32) - orig_np.astype(np.float32))))

    too_dark = bright_ratio < 0.65
    too_shifted = cand_delta > max(68.0, op_delta * 1.65)
    return too_dark or too_shifted


def _tone_balance_hybrid(orig_np, hybrid_np):
    """
    Keep hybrid color mood close to original underwater scene.
    Prevent warm/red cast while preserving enhancement detail.
    """
    h = hybrid_np.astype(np.float32)
    o = orig_np.astype(np.float32)

    h_means = np.mean(h, axis=(0, 1)) + 1e-6  # R, G, B
    o_means = np.mean(o, axis=(0, 1)) + 1e-6

    # If red channel is disproportionately boosted, pull it back.
    red_boost = (h_means[0] / max(h_means[2], 1e-6)) / (o_means[0] / max(o_means[2], 1e-6))
    if red_boost > 1.12:
        h[:, :, 0] *= 0.84
        h[:, :, 2] *= 1.04

    # Preserve overall brightness relative to original scene.
    ratio = float(np.mean(h) / max(np.mean(o), 1e-6))
    if ratio < 0.86:
        h = cv2.convertScaleAbs(h.astype(np.uint8), alpha=1.06, beta=4).astype(np.float32)
    elif ratio > 1.20:
        h *= 0.95

    h = np.clip(h, 0, 255).astype(np.uint8)
    # Slightly stronger enhancement while keeping natural tint.
    mixed = cv2.addWeighted(o.astype(np.uint8), 0.16, h, 0.84, 0.0)

    # Mild local contrast boost (underwater-safe)
    lab = cv2.cvtColor(mixed, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8)).apply(l)
    mixed = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)
    return mixed


def _fallback_depth_result(img_np):
    """Create a heuristic depth map so UI depth is never empty."""
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    h, _ = gray.shape

    vertical = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    depth = np.clip(0.7 * (1.0 - gray) + 0.3 * vertical, 0.0, 1.0)

    # Smooth white->black gradient map (near=white, far=black)
    depth_u8 = np.clip((1.0 - depth) * 255.0, 0, 255).astype(np.uint8)
    depth_rgb = cv2.cvtColor(depth_u8, cv2.COLOR_GRAY2RGB)

    near_mask = depth >= 0.66
    mid_mask = (depth >= 0.33) & (depth < 0.66)
    far_mask = depth < 0.33

    return {
        "status": "ok",
        "depth_map": _pil_to_b64(Image.fromarray(depth_rgb)),
        "average_depth": float(np.mean(depth)),
        "object_distances": [
            {"zone": "Near", "pixels": int(np.sum(near_mask))},
            {"zone": "Mid", "pixels": int(np.sum(mid_mask))},
            {"zone": "Far", "pixels": int(np.sum(far_mask))},
        ],
        "depth_source": "fallback",
    }


def _fallback_marine_detection(infer_np, original_np=None):
    """
    Offline-safe fallback detector:
    find the largest salient foreground region and label as Marine Life.
    """
    h, w = infer_np.shape[:2]
    gray = cv2.cvtColor(infer_np, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bbox = None
    best_area = 0
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        area = bw * bh
        if area > best_area and area > 0.01 * w * h:
            best_area = area
            bbox = [float(x), float(y), float(x + bw), float(y + bh)]

    if bbox is None:
        # conservative central region fallback
        bbox = [0.2 * w, 0.2 * h, 0.8 * w, 0.8 * h]

    det = {
        "class": "marine_life",
        "display_class": "Marine Life",
        "confidence": 0.35,
        "bbox": [round(v, 1) for v in bbox],
        "category": "Marine Life",
        "threat_score": 0.0,
        "threat_level": "LOW",
    }

    canvas = original_np if original_np is not None else infer_np
    ann = canvas.copy()
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(ann, (x1, y1), (x2, y2), (52, 211, 153), 2)
    cv2.rectangle(ann, (x1, max(0, y1 - 18)), (x1 + 130, y1), (52, 211, 153), -1)
    cv2.putText(ann, "Marine Life 35%", (x1 + 4, max(12, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    annotated = _pil_to_b64(Image.fromarray(ann))
    return [det], annotated


def _has_meaningful_detections(detections, img_np):
    if not detections:
        return False
    area_img = float(img_np.shape[0] * img_np.shape[1])
    best_ratio = 0.0
    for d in detections:
        x1, y1, x2, y2 = d.get("bbox", [0, 0, 0, 0])
        area = max(0.0, (x2 - x1) * (y2 - y1))
        best_ratio = max(best_ratio, area / max(area_img, 1.0))
    return best_ratio >= 0.015


def _iou_xyxy(b1, b2):
    x1 = max(float(b1[0]), float(b2[0]))
    y1 = max(float(b1[1]), float(b2[1]))
    x2 = min(float(b1[2]), float(b2[2]))
    y2 = min(float(b1[3]), float(b2[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(1e-6, (float(b1[2]) - float(b1[0])) * (float(b1[3]) - float(b1[1])))
    a2 = max(1e-6, (float(b2[2]) - float(b2[0])) * (float(b2[3]) - float(b2[1])))
    return inter / (a1 + a2 - inter + 1e-6)


def _rescue_underwater_structure(infer_np, detections):
    """
    Add one conservative 'Underwater Structure' box for large foreground
    statue/ruin-like regions when YOLO misses them.
    """
    if infer_np is None or infer_np.size == 0:
        return detections
    # Avoid structure rescue in diver scenes; this commonly boxes fish schools.
    if any(d.get("category") == "Diver" or d.get("display_class") == "Diver" for d in detections):
        return detections
    marine_count = sum(1 for d in detections if d.get("category") == "Marine Life")
    # Do not add structure rescue whenever marine life is already detected.
    if marine_count >= 1:
        return detections
    if any((d.get("display_class") == "Underwater Structure") for d in detections):
        return detections

    h, w = infer_np.shape[:2]
    y0 = int(0.38 * h)  # focus on lower foreground where statues/ruins appear
    roi = infer_np[y0:, :]
    if roi.size == 0:
        return detections

    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_bbox = None
    best_score = 0.0
    min_area = 0.030 * w * h

    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        area = float(bw * bh)
        if area < min_area:
            continue
        x1, y1 = float(x), float(y + y0)
        x2, y2 = float(x + bw), float(y + bh + y0)
        aspect = bw / max(float(bh), 1.0)
        # Statues/ruins are often broad and foreground-heavy.
        if aspect < 0.45 or aspect > 5.5:
            continue
        # Prefer wide lower-frame candidates.
        lower_bias = (y2 / max(float(h), 1.0))
        score = (area / max(float(w * h), 1.0)) * (0.7 + 0.3 * lower_bias)
        if score > best_score:
            best_score = score
            best_bbox = [x1, y1, x2, y2]

    if best_bbox is None:
        return detections

    # Avoid adding structure over a detected diver.
    for d in detections:
        if d.get("category") == "Diver":
            if _iou_xyxy(best_bbox, d.get("bbox", [0, 0, 0, 0])) > 0.22:
                return detections

    rescued = {
        "class": "underwater_structure",
        "display_class": "Underwater Structure",
        "confidence": 0.31,
        "bbox": [round(v, 1) for v in best_bbox],
        "category": "Object",
        "threat_score": 0.0,
        "threat_level": "LOW",
    }
    return detections + [rescued]


def _augment_marine_recall(detector, infer_np, detections):
    """
    If marine detections are too sparse, run an auxiliary marine-only pass and
    merge non-overlapping fish/marine candidates.
    """
    marine_now = [d for d in detections if d.get("category") == "Marine Life"]
    if len(marine_now) >= 3:
        return detections
    diver_present = any(d.get("category") == "Diver" or d.get("display_class") == "Diver" for d in detections)
    if detector is None or not hasattr(detector, "marine_detector"):
        return detections

    try:
        extra = detector.marine_detector.detect(infer_np)
    except Exception:
        return detections

    h, w = infer_np.shape[:2]
    img_area = max(1.0, float(h * w))
    merged = list(detections)
    added = 0
    for d in sorted(extra, key=lambda x: float(x.get("confidence", 0.0)), reverse=True):
        lbl = (d.get("display_class") or "").lower()
        is_marineish = (d.get("category") == "Marine Life") or (
            lbl in {"fish", "eel", "ray", "shark", "marine animal", "animal other"}
        )
        if not is_marineish:
            continue
        conf = float(d.get("confidence", 0.0))
        x1, y1, x2, y2 = d.get("bbox", [0, 0, 0, 0])
        area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / img_area
        min_conf = max(0.15, 0.18 if diver_present else 0.15)
        min_area_ratio = 0.0015 if diver_present else 0.0008
        if conf < min_conf or area_ratio < min_area_ratio:
            continue
        if area_ratio > 0.28 and conf < 0.75:
            continue
        if any(_iou_xyxy(d.get("bbox", [0, 0, 0, 0]), e.get("bbox", [0, 0, 0, 0])) > 0.55 for e in merged):
            continue
        d = dict(d)
        d["source"] = "api_marine_recall"
        merged.append(d)
        added += 1
        if added >= (5 if diver_present else 8):
            break
    return merged


_WORLD_AUGMENTER = None


def _augment_world_marine(infer_np, detections, *, only_when_empty: bool = True):
    """
    Secondary open-vocabulary recall using YOLO-World for expanded marine,
    debris, and security classes when primary detections are sparse.
    """
    global _WORLD_AUGMENTER
    marine_now = [d for d in detections if d.get("category") == "Marine Life"]
    if len(marine_now) >= 6:
        return detections
    if only_when_empty and len(marine_now) > 0:
        return detections

    try:
        if _WORLD_AUGMENTER is None:
            from detection.simple_detector import MaritimeDetector
            _WORLD_AUGMENTER = MaritimeDetector(
                weights="yolov8l-worldv2.pt" if os.path.exists("yolov8l-worldv2.pt") else "yolov8s-world.pt",
                conf_thresh=0.05,
                iou_thresh=0.45,
                img_size=min(960, config.YOLO_IMG_SIZE),
            )
        extra = _WORLD_AUGMENTER.detect(infer_np)
    except Exception:
        return detections

    allowed = {
        "fish", "ray", "shark", "sea turtle", "jellyfish", "octopus",
        "dolphin", "whale", "coral", "eel", "marine animal", "animal other",
        "submarine", "naval mine", "torpedo", "wreckage", "surface vessel",
    }
    merged = list(detections)
    added = 0
    for d in sorted(extra, key=lambda x: float(x.get("confidence", 0.0)), reverse=True):
        lbl = (d.get("display_class") or "").lower()
        if lbl not in allowed:
            continue
        x1, y1, x2, y2 = d.get("bbox", [0, 0, 0, 0])
        area = max(0.0, (x2 - x1) * (y2 - y1))
        area_ratio = area / max(1.0, float(infer_np.shape[0] * infer_np.shape[1]))
        if float(d.get("confidence", 0.0)) < 0.10 or area < 220:
            continue
        if area_ratio > 0.35 and float(d.get("confidence", 0.0)) < 0.78:
            continue
        if any(_iou_xyxy(d.get("bbox", [0, 0, 0, 0]), e.get("bbox", [0, 0, 0, 0])) > 0.52 for e in merged):
            continue
        d = dict(d)
        d["source"] = "api_world_marine"
        if d.get("display_class") == "Animal Other":
            d["display_class"] = "Marine Fauna"
        merged.append(d)
        added += 1
        if added >= 12:
            break
    return merged


def _scene_postprocess(infer_np, detections):
    """
    Scene-aware cleanup:
    - deduplicate near-identical boxes
    - suppress low-value clutter in fish-dense reef scenes
    - relabel tiny false "Shark" boxes to "Fish"
    """
    if not detections:
        return detections

    h, w = infer_np.shape[:2]
    img_area = max(1.0, float(h * w))

    # 1) Sort by confidence and dedupe overlapping/contained boxes across sources.
    ordered = sorted(detections, key=lambda x: float(x.get("confidence", 0.0)), reverse=True)
    dedup = []
    for d in ordered:
        db = d.get("bbox", [0, 0, 0, 0])
        dx1, dy1, dx2, dy2 = [float(v) for v in db]
        da = max(1e-6, (dx2 - dx1) * (dy2 - dy1))
        same = False
        for k in dedup:
            kb = k.get("bbox", [0, 0, 0, 0])
            kx1, ky1, kx2, ky2 = [float(v) for v in kb]
            ka = max(1e-6, (kx2 - kx1) * (ky2 - ky1))
            ix1, iy1 = max(dx1, kx1), max(dy1, ky1)
            ix2, iy2 = min(dx2, kx2), min(dy2, ky2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            contain = inter / min(da, ka)
            iou = _iou_xyxy(db, kb)
            same_cat = (d.get("display_class") == k.get("display_class")) or (d.get("category") == k.get("category"))
            # Only use containment suppression when `d` is the smaller/same-sized fragment
            # inside `k` (never drop a huge mother whale because a smaller calf sits in its bbox corner!)
            d_is_smaller = da <= ka * 1.15
            if (iou > 0.38 and same_cat) or (d_is_smaller and contain > 0.68 and same_cat) or (iou > 0.45):
                same = True
                break
        if not same:
            dedup.append(d)

    marine_count = sum(1 for d in dedup if d.get("category") == "Marine Life")
    diver_items = [d for d in dedup if d.get("category") == "Diver" or d.get("display_class") == "Diver"]
    diver_present = len(diver_items) > 0

    cleaned = []
    for d in dedup:
        item = dict(d)
        lbl = (item.get("display_class") or "").lower()
        cat = item.get("category")
        conf = float(item.get("confidence", 0.0))
        if conf < 0.15:
            continue
        x1, y1, x2, y2 = item.get("bbox", [0, 0, 0, 0])
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        area_ratio = (bw * bh) / img_area
        aspect = bw / max(bh, 1e-6)

        # 2) In fish-dense scenes, drop weak clutter labels.
        if marine_count >= 5 and cat == "Object" and conf < 0.45:
            continue

        # 2b) In diver+macrofauna scenes, suppress tiny low-confidence marine speckles.
        if diver_present and marine_count >= 3 and cat == "Marine Life":
            if area_ratio < 0.0012 and conf < 0.16:
                continue

        # 3) Common reef false-positive: tiny fish labeled as Shark.
        if lbl == "shark" and area_ratio < 0.015 and aspect < 2.2 and conf < 0.75:
            item["display_class"] = "Fish"
            item["class"] = "fish"
            item["category"] = "Marine Life"

        if item.get("category") == "Marine Life":
            if lbl in {"animal other", "marine animal", "tropical fish"}:
                item["display_class"] = "Fish" if lbl == "tropical fish" else item["display_class"]

        cleaned.append(item)

    # Keep output readable without collapsing valid schools.
    cleaned.sort(key=lambda x: float(x.get("confidence", 0.0)), reverse=True)
    return cleaned[:40]


def _shadow_boost(img_rgb: np.ndarray) -> np.ndarray:
    """
    Lift dark shadows / cavern silhouettes with gentle gamma + local CLAHE
    so dark-bodied fish against dark rocks are visible to YOLO.
    """
    inv_gamma = 1.0 / 1.48
    table = np.array([((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    lifted = cv2.LUT(img_rgb, table)
    lab = cv2.cvtColor(lifted, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def _augment_shadow_recall(detector, infer_np, detections):
    """
    Run a shadow-lifted pass on the primary marine detector to catch dark
    silhouettes in low-contrast regions (e.g., caves, rocks, murky shadows).
    """
    if detector is None:
        return detections
    marine_det = getattr(detector, "marine_detector", detector)
    if marine_det is None or not hasattr(marine_det, "detect"):
        return detections

    try:
        boosted = _shadow_boost(infer_np)
        extra = marine_det.detect(boosted)
    except Exception:
        return detections

    h, w = infer_np.shape[:2]
    img_area = max(1.0, float(h * w))
    merged = list(detections)
    for d in sorted(extra, key=lambda x: float(x.get("confidence", 0.0)), reverse=True):
        conf = float(d.get("confidence", 0.0))
        if conf < 0.14:
            continue
        box = d.get("bbox", [0, 0, 0, 0])
        area_ratio = max(0.0, (box[2] - box[0]) * (box[3] - box[1])) / img_area
        if area_ratio < 0.0005 or (area_ratio > 0.35 and conf < 0.78):
            continue
        if any(_iou_xyxy(box, m.get("bbox", [0, 0, 0, 0])) > 0.45 for m in merged):
            continue
        item = dict(d)
        item["source"] = "shadow_recall"
        merged.append(item)
    return merged


def _strict_marine_filter(detections):
    """
    Normalize all supported marine life, diver, vessel, debris, and threat
    classes into clean display names and categories.
    """
    CLASS_DISPLAY_MAP = {
        "fish": ("Fish", "fish", "Marine Life"),
        "animal_other": ("Marine Fauna", "marine_animal", "Marine Life"),
        "animal other": ("Marine Fauna", "marine_animal", "Marine Life"),
        "marine animal": ("Marine Fauna", "marine_animal", "Marine Life"),
        "shark": ("Shark", "shark", "Marine Life"),
        "ray": ("Ray", "ray", "Marine Life"),
        "sea turtle": ("Sea Turtle", "sea_turtle", "Marine Life"),
        "turtle": ("Sea Turtle", "sea_turtle", "Marine Life"),
        "whale": ("Whale", "whale", "Marine Life"),
        "dolphin": ("Dolphin", "dolphin", "Marine Life"),
        "jellyfish": ("Jellyfish", "jellyfish", "Marine Life"),
        "octopus": ("Octopus", "octopus", "Marine Life"),
        "crab": ("Crab", "crab", "Marine Life"),
        "starfish": ("Starfish", "starfish", "Marine Life"),
        "eel": ("Eel", "eel", "Marine Life"),
        "echinus": ("Sea Urchin", "echinus", "Marine Life"),
        "sea urchin": ("Sea Urchin", "echinus", "Marine Life"),
        "holothurian": ("Sea Cucumber", "holothurian", "Marine Life"),
        "sea cucumber": ("Sea Cucumber", "holothurian", "Marine Life"),
        "scallop": ("Scallop", "scallop", "Marine Life"),
        "coral": ("Coral", "coral", "Marine Life"),
        "trash_net": ("Fishing Net", "trash_net", "Marine Debris"),
        "fishing net": ("Fishing Net", "trash_net", "Marine Debris"),
        "net": ("Fishing Net", "trash_net", "Marine Debris"),
        "trash_rope": ("Rope", "trash_rope", "Marine Debris"),
        "rope": ("Rope", "trash_rope", "Marine Debris"),
        "trash_pipe": ("Subsea Pipe", "trash_pipe", "Marine Debris"),
        "pipe": ("Subsea Pipe", "trash_pipe", "Marine Debris"),
        "trash_wreckage": ("Wreckage", "trash_wreckage", "Marine Debris"),
        "wreckage": ("Wreckage", "trash_wreckage", "Marine Debris"),
        "trash_bag": ("Plastic Bag", "trash_bag", "Marine Debris"),
        "bag": ("Plastic Bag", "trash_bag", "Marine Debris"),
        "trash_bottle": ("Bottle", "trash_bottle", "Marine Debris"),
        "bottle": ("Bottle", "trash_bottle", "Marine Debris"),
        "trash_can": ("Can", "trash_can", "Marine Debris"),
        "can": ("Can", "trash_can", "Marine Debris"),
        "trash_cup": ("Cup", "trash_cup", "Marine Debris"),
        "cup": ("Cup", "trash_cup", "Marine Debris"),
        "trash_other": ("Marine Debris", "trash_other", "Marine Debris"),
        "debris": ("Marine Debris", "debris", "Marine Debris"),
        "marine debris": ("Marine Debris", "debris", "Marine Debris"),
        "surface vessel": ("Surface Vessel", "vessel", "Surface Vessel"),
        "boat": ("Surface Vessel", "boat", "Surface Vessel"),
        "ship": ("Surface Vessel", "ship", "Surface Vessel"),
        "naval mine": ("Naval Mine", "naval_mine", "Security Threat"),
        "submarine": ("Submarine", "submarine", "Security Threat"),
        "torpedo": ("Torpedo", "torpedo", "Security Threat"),
        "weapon": ("Weapon", "weapon", "Security Threat"),
    }

    out = []
    for d in detections:
        if d.get("source") in {"yoloe_seg", "gemini_seg"}:
            out.append(d)
            continue
        cls = (d.get("display_class") or d.get("class") or "").lower().strip().replace("_", " ")
        raw_cls = (d.get("class") or "").lower().strip()
        cat = (d.get("category") or "").strip()

        if cls == "diver" or cat == "Diver":
            nd = dict(d)
            nd["display_class"] = "Diver"
            nd["class"] = "diver"
            nd["category"] = "Diver"
            out.append(nd)
            continue

        mapped = CLASS_DISPLAY_MAP.get(raw_cls) or CLASS_DISPLAY_MAP.get(cls)
        if mapped:
            disp, slug, norm_cat = mapped
            nd = dict(d)
            nd["display_class"] = disp
            nd["class"] = slug
            nd["category"] = norm_cat
            out.append(nd)
        elif cat in {"Security Threat", "Surface Vessel", "Marine Life", "Marine Debris", "Equipment"}:
            out.append(d)

    return out


# ------------------------------------------------------------------------------
# ROUTES
# ------------------------------------------------------------------------------

@app.route("/")
def index():
    return send_from_directory("static", "index.html")


# ------------------------------------------------------------------------------
# ENHANCE
# ------------------------------------------------------------------------------

@app.route("/api/enhance", methods=["POST"])
def enhance():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    try:
        t0 = time.perf_counter()

        img = _read_image(request.files["image"])
        orig_np = np.array(img)
        model = _load_model()

        result = enhance_best(
            model,
            img,
            max_side=getattr(config, "MAX_ENHANCE_SIDE", 1280),
        )
        best_img = result["best_image"]
        best_b64 = _pil_to_b64(best_img)
        metrics = result["metrics"]
        stats = enhancement_stats(orig_np, np.array(best_img))
        elapsed = round(time.perf_counter() - t0, 3)

        w, h = img.size

        return jsonify({
            "success": True,
            "enhanced_image": best_b64,
            "enhanced_image_hybrid": best_b64,   # backward-compat alias
            "enhanced_image_opencv": best_b64,   # backward-compat alias
            "winner_engine": result["winner_engine"],
            "winner_label": result["winner_label"],
            "evaluation": result["evaluation"],
            "enhancement_fallback": result["winner_engine"] == "ancuti_pyramid",
            "processing_time": elapsed,
            "size": f"{w}×{h}",
            "psnr":  metrics["psnr"],
            "ssim":  metrics["ssim"],
            "uiqm":  metrics["uiqm"],
            "uciqe": metrics["uciqe"],
            "eps":   metrics["eps"],
            **stats
        })

    except Exception as e:
        logger.error(f"Enhance failed: {e}")
        return jsonify({"error": str(e)}), 500


# ------------------------------------------------------------------------------
# DETECT
# ------------------------------------------------------------------------------

@app.route("/api/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    try:
        # `image` is both inference and annotation image (enhanced path).
        infer_img = _read_image(request.files["image"])
        infer_np = np.array(infer_img)

        original_np = None
        if "original" in request.files:
            try:
                original_np = np.array(_read_image(request.files["original"]))
            except Exception:
                original_np = None

        if request.form.get("enhance_first", "false") == "true":
            model = _load_model()
            if model:
                infer_img = enhance_image(model, infer_img, use_hybrid=False)
                infer_np = np.array(infer_img)
        elif getattr(config, "DETECT_ON_OPENCV_POLISH", False):
            # Classical OpenCV polish at full resolution for detection
            polished = enhance_opencv(infer_img)
            infer_np = np.array(polished)

        detection_mode = request.form.get("mode", getattr(config, "DETECTION_MODE", "marine_clean")).strip().lower()
        if detection_mode not in {"marine_clean", "full_debug"}:
            detection_mode = "marine_clean"

        strict_labels_only = True if detection_mode == "marine_clean" else bool(getattr(config, "STRICT_MARINE_LABELS_ONLY", True))
        enable_world_marine = False if detection_mode == "marine_clean" else bool(getattr(config, "ENABLE_WORLD_MARINE_AUGMENT", False))
        enable_structure_rescue = False if detection_mode == "marine_clean" else bool(getattr(config, "ENABLE_STRUCTURE_RESCUE", False))

        detect_profile = request.form.get("detection_profile", getattr(config, "DETECTION_PROFILE", "full"))
        deep_species = request.form.get("deep_species", "false").strip().lower() in {"1", "true", "yes"}
        detections = []
        annotated = None
        engine_used = "yoloe_v6"

        # JalDrishti v6 2-Stage Video-Ready Pipeline:
        #   Stage 1: YOLOE-11m-Seg + Prompt-Free YOLOE-11s-Seg-PF pixel mask proposals
        #   Stage 2: SigLIP-2 Domain/Distractor Gate + BioCLIP Marine Species Specialist
        #            (+ Optional Gemini 2.5 Flash High-Precision Boost)
        from detection.pipeline import get_detection_pipeline
        pipeline = get_detection_pipeline()
        detections, engine_used = pipeline.detect_frame(
            infer_np,
            raw_rgb=original_np,
            deep_species=deep_species,
            fallback_detector=None,
        )

        # Fallback to custom HybridDetector ONLY if Stage 1+2 returned zero objects
        if not detections:
            detector = _load_detector(profile=detect_profile)
            if detector is not None:
                try:
                    fb_dets, fb_engine = pipeline.detect_frame(
                        infer_np,
                        raw_rgb=original_np,
                        deep_species=False,
                        fallback_detector=detector,
                    )
                    if fb_dets:
                        detections = fb_dets
                        engine_used = fb_engine
                except Exception as det_err:
                    logger.warning(f"Hybrid fallback detector failed: {det_err}")

        # Attach smooth contours ONLY to detections that don't already have pixel masks
        from detection.contour_extractor import attach_contours
        need_contour = [d for d in detections if not d.get("polygon")]
        if need_contour:
            enriched_map = {id(orig): enr for orig, enr in zip(need_contour, attach_contours(infer_np, need_contour))}
            detections = [enriched_map.get(id(d), d) for d in detections]

        try:
            from detection.hybrid_detector import _draw as _draw_hybrid
            annotated_np = _draw_hybrid(infer_np, detections)
            annotated = _pil_to_b64(Image.fromarray(annotated_np))
        except Exception:
            pass

        water = analyze_water_quality(infer_np)
        threat = compute_threat_score(
            detections,
            turbidity_index=water.get("turbidity_index", 0),
            img_w=infer_np.shape[1],
            img_h=infer_np.shape[0],
        )

        return jsonify({
            "success": True,
            "detections": detections,
            "detection_count": len(detections),
            "detector_engine": engine_used,
            "image_size": [int(infer_np.shape[1]), int(infer_np.shape[0])],
            "detector_revision": DETECTOR_REVISION,
            "detection_mode": detection_mode,
            "detection_profile": detect_profile,
            "annotated_image": annotated,
            "threat_score": threat["threat_score"],
            "alert_level": threat["alert_level"],
            "recommendations": threat.get("recommendations", []),
            "security_objects": threat.get("security_objects", 0),
            "threat_breakdown": threat.get("breakdown", {}),
        })

    except Exception as e:
        logger.error(f"Detection failed: {e}")
        # Keep UX functional even if detector dependencies fail.
        try:
            infer_np_local = locals().get("infer_np")
            original_np_local = locals().get("original_np")
            if infer_np_local is None:
                infer_img = _read_image(request.files["image"])
                infer_np_local = np.array(infer_img)
            if original_np_local is None and "original" in request.files:
                try:
                    original_np_local = np.array(_read_image(request.files["original"]))
                except Exception:
                    original_np_local = None
            detections, annotated = _fallback_marine_detection(infer_np_local, original_np_local)
            water = analyze_water_quality(infer_np_local)
            threat = compute_threat_score(
                detections,
                turbidity_index=water.get("turbidity_index", 0),
                img_w=infer_np_local.shape[1],
                img_h=infer_np_local.shape[0],
            )
            return jsonify({
                "success": True,
                "fallback_detection": True,
                "detections": detections,
                "detection_count": len(detections),
                "detector_revision": DETECTOR_REVISION,
                "annotated_image": annotated,
                "threat_score": threat["threat_score"],
                "alert_level": threat["alert_level"],
                "recommendations": threat.get("recommendations", []),
                "security_objects": threat.get("security_objects", 0),
                "threat_breakdown": threat.get("breakdown", {}),
            })
        except Exception:
            return jsonify({"error": str(e)}), 500


# ------------------------------------------------------------------------------
# DEPTH
# ------------------------------------------------------------------------------

@app.route("/api/depth", methods=["POST"])
def depth():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    try:
        img = _read_image(request.files["image"])
        img_np = np.array(img)

        t0 = time.perf_counter()

        try:
            if not getattr(config, "ENABLE_MIDAS", True):
                raise RuntimeError("MiDaS disabled via ENABLE_MIDAS=false")
            from depth.depth_estimator import estimate_depth
            result = estimate_depth(img_np)
        except Exception as e:
            logger.warning(f"[depth] primary failed: {e}")
            result = {"status": "error", "error": str(e)}

        if result.get("status") != "ok" or not result.get("depth_map"):
            logger.warning("Depth model unavailable, returning heuristic fallback depth map.")
            result = _fallback_depth_result(img_np)

        elapsed = round(time.perf_counter() - t0, 3)

        result["processing_time"] = elapsed
        result["success"] = result.get("status", "ok") == "ok"

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ------------------------------------------------------------------------------
# WATER ANALYSIS
# ------------------------------------------------------------------------------

@app.route("/api/analyze-water", methods=["POST"])
def analyze_water():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    try:
        img = _read_image(request.files["image"])
        img_np = np.array(img)

        t0 = time.perf_counter()
        wq = analyze_water_quality(img_np)
        elapsed = round(time.perf_counter() - t0, 3)

        return jsonify({
            "success": True,
            **wq,
            "processing_time": elapsed,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ------------------------------------------------------------------------------
# RAG, AGENTIC AI & N8N WEBHOOK AUTOMATION
# ------------------------------------------------------------------------------

@app.route("/api/rag/query", methods=["POST"])
def rag_query():
    try:
        from rag.retriever import retrieve_context
        data = request.get_json(force=True, silent=True) or {}
        query = str(data.get("query", "")).strip()
        top_k = int(data.get("top_k", 4))
        docs = retrieve_context(query, top_k=max(1, min(10, top_k)))
        return jsonify({"success": True, "query": query, "results": docs})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/agent/brief", methods=["POST"])
def agent_brief():
    try:
        from agent.analyst import generate_mission_brief
        from db.store import get_store
        data = request.get_json(force=True, silent=True) or {}
        brief = generate_mission_brief(data)
        try:
            water = data.get("water") or {}
            get_store().record_mission(
                media_type=str(data.get("media_type") or "image"),
                filename=str(data.get("filename") or "frame"),
                alert_level=str(brief.get("alert_level") or "Green"),
                threat_score=float(brief.get("threat_score") or 0.0),
                detection_count=len(data.get("detections") or []),
                visibility_m=water.get("visibility_range_meters"),
                summary=str(brief.get("summary") or "")[:500],
            )
        except Exception:
            pass
        return jsonify(brief)
    except Exception as e:
        logger.error(f"Agent brief failed: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/rag/ask", methods=["POST"])
def rag_ask():
    """Ask natural-language questions across maritime SOPs and persisted survey history."""
    try:
        from rag.retriever import retrieve_context
        from db.store import get_store
        data = request.get_json(force=True, silent=True) or {}
        question = str(data.get("question") or data.get("query") or "").strip()
        if not question:
            return jsonify({"error": "question is required"}), 400
        docs = retrieve_context(question, top_k=4)
        missions = get_store().list_missions(limit=10)

        api_key = getattr(config, "GEMINI_API_KEY", "")
        answer = ""
        mode = "local_hybrid_rag"
        if api_key:
            try:
                from google import genai
                client = genai.Client(api_key=api_key)
                prompt = (
                    "Answer the marine analyst question concisely using ONLY the provided SOP context and mission logs. "
                    "Cite relevant document titles or mission filenames.\n\n"
                    f"Question: {question}\nSOP Context: {json.dumps(docs)}\nRecent Missions: {json.dumps(missions[:6])}"
                )
                resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
                answer = (resp.text or "").strip()
                mode = "gemini_hybrid_rag"
            except Exception as exc:
                logger.warning("Gemini rag_ask fallback: %s", exc)

        if not answer:
            top_snippets = [f"{d.get('title')}: {d.get('guidance') or d.get('content', '')}" for d in docs[:2]]
            mission_note = (
                f" Across {len(missions)} logged survey(s), latest was '{missions[0]['filename']}' "
                f"({missions[0].get('alert_level')} alert, {missions[0].get('detection_count')} detections)."
                if missions else ""
            )
            answer = " ".join(top_snippets) + mission_note

        return jsonify({
            "success": True,
            "mode": mode,
            "question": question,
            "answer": answer.strip(),
            "sources": [{"id": d.get("id"), "title": d.get("title"), "category": d.get("category")} for d in docs],
            "missions_checked": len(missions),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/feedback", methods=["POST"])
def submit_feedback():
    """Active-learning species correction endpoint for future Track 2 retraining."""
    try:
        from db.store import get_store
        data = request.get_json(force=True, silent=True) or {}
        predicted = str(data.get("predicted_label") or "").strip()
        corrected = str(data.get("corrected_label") or "").strip()
        if not predicted or not corrected:
            return jsonify({"error": "predicted_label and corrected_label are required"}), 400
        row_id = get_store().record_feedback(
            filename=str(data.get("filename") or "frame"),
            predicted_label=predicted,
            corrected_label=corrected,
            confidence=data.get("confidence"),
            bbox=data.get("bbox"),
            notes=str(data.get("notes") or ""),
        )
        _METRICS["feedback_total"] += 1
        return jsonify({"success": True, "id": row_id})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/feedback/export")
def export_feedback():
    try:
        from db.store import get_store
        rows = get_store().list_feedback(limit=1000)
        if request.args.get("format", "").lower() == "csv":
            lines = ["id,created_at,filename,predicted_label,corrected_label,confidence"]
            for r in rows:
                lines.append(
                    f"{r['id']},{r['created_at']},{r['filename']},{r['predicted_label']},{r['corrected_label']},{r.get('confidence') or ''}"
                )
            return Response("\n".join(lines), mimetype="text/csv")
        return jsonify({"success": True, "count": len(rows), "feedback": rows})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/missions")
def list_missions():
    try:
        from db.store import get_store
        rows = get_store().list_missions(limit=50)
        return jsonify({"success": True, "count": len(rows), "missions": rows})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/metrics")
def prometheus_metrics():
    """Prometheus-compatible observability endpoint."""
    from db.store import get_store
    try:
        missions_n = len(get_store().list_missions(limit=500))
    except Exception:
        missions_n = 0
    body = "\n".join([
        "# TYPE jaldrishti_requests_total counter",
        f"jaldrishti_requests_total {_METRICS['requests_total']}",
        "# TYPE jaldrishti_feedback_total counter",
        f"jaldrishti_feedback_total {_METRICS['feedback_total']}",
        "# TYPE jaldrishti_missions_total gauge",
        f"jaldrishti_missions_total {missions_n}",
        "",
    ])
    return Response(body, mimetype="text/plain; version=0.0.4; charset=utf-8")


@app.route("/api/webhooks/n8n", methods=["POST"])
def trigger_n8n_webhook():
    try:
        import urllib.request
        payload = request.get_json(force=True, silent=True) or {}
        webhook_url = (payload.get("webhook_url") or getattr(config, "N8N_WEBHOOK_URL", "")).strip()
        envelope = {
            "source": "jaldrishti",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "filename": payload.get("filename", "frame"),
            "alert_level": payload.get("alert_level", "Green"),
            "threat_score": payload.get("threat_score", 0),
            "detection_count": len(payload.get("detections") or []),
            "detections": [
                {
                    "class": d.get("display_class") or d.get("class"),
                    "category": d.get("category"),
                    "confidence": d.get("confidence"),
                }
                for d in (payload.get("detections") or [])
            ],
            "water": payload.get("water") or {},
            "mission_brief": payload.get("mission_brief") or {},
        }

        if not webhook_url:
            return jsonify({
                "success": True,
                "dispatched": False,
                "message": "N8N_WEBHOOK_URL not configured. Showing preview payload.",
                "payload": envelope,
            })

        raw_body = json.dumps(envelope).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        secret = os.environ.get("N8N_WEBHOOK_SECRET", "").strip()
        if secret:
            sig = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
            headers["X-JalDrishti-Signature"] = f"sha256={sig}"

        req = urllib.request.Request(
            webhook_url,
            data=raw_body,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp_body = resp.read().decode("utf-8", errors="ignore")
        return jsonify({
            "success": True,
            "dispatched": True,
            "status_code": resp.status,
            "response": resp_body[:500],
            "payload": envelope,
        })
    except Exception as e:
        logger.warning(f"n8n webhook dispatch error: {e}")
        return jsonify({"success": False, "dispatched": False, "error": str(e)}), 502


# ------------------------------------------------------------------------------
# VIDEO INTELLIGENCE (v7 Temporal Enhancement + BoT-SORT GMC + Bi-RNN Tracking)
# ------------------------------------------------------------------------------

@app.route("/api/video/samples")
def list_video_samples():
    from video.processor import ensure_demo_video
    demo_path = ensure_demo_video()
    items = []
    if demo_path and os.path.exists(demo_path):
        items.append({
            "id": "subsea_rov_demo",
            "title": "Reef Fish School (Live Video)",
            "subtitle": "8.6s 30 FPS | Real underwater reef clip with persistent multi-fish tracking",
            "tag": "1-Click Video Demo",
            "duration_label": "VIDEO · 9S",
            "url": "/static/samples/subsea_rov_demo.mp4",
            "poster": "/static/samples/subsea_rov_demo_poster.jpg",
            "filename": "subsea_rov_demo.mp4",
        })
    return jsonify({"success": True, "samples": items})


@app.route("/api/video/upload", methods=["POST"])
def video_upload():
    from video.processor import ensure_demo_video, get_video_job_manager

    speed_profile = request.form.get("speed_profile", "balanced").strip().lower()
    sample_id = request.form.get("sample_id", "").strip()

    try:
        mgr = get_video_job_manager()
        if sample_id == "subsea_rov_demo":
            src_path = ensure_demo_video()
            if not src_path or not os.path.exists(src_path):
                return jsonify({"error": "Demo video could not be prepared."}), 500
            job_id = mgr.start_job(
                src_path,
                "subsea_rov_demo.mp4",
                speed_profile=speed_profile,
                unet_model=_load_model(),
            )
            return jsonify({"success": True, "job_id": job_id, "filename": "subsea_rov_demo.mp4"})

        f = request.files.get("video") or request.files.get("file")
        if f is None:
            return jsonify({"error": "No video file uploaded."}), 400
        orig_name = os.path.basename(f.filename or "upload.mp4")
        ext = os.path.splitext(orig_name)[1].lower()
        if ext not in {".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v"}:
            ext = ".mp4"
        in_dir = os.path.abspath(os.path.join(config.VIDEO_OUTPUT_DIR, "_uploads"))
        os.makedirs(in_dir, exist_ok=True)
        saved_path = os.path.join(in_dir, f"{uuid.uuid4().hex[:10]}{ext}")
        f.save(saved_path)

        job_id = mgr.start_job(
            saved_path,
            orig_name,
            speed_profile=speed_profile,
            unet_model=_load_model(),
        )
        return jsonify({"success": True, "job_id": job_id, "filename": orig_name})
    except Exception as exc:
        logger.error("Video upload failed: %s", exc)
        return jsonify({"error": str(exc)}), 500


@app.route("/api/video/events/<job_id>")
def video_events(job_id: str):
    from video.processor import get_video_job_manager
    mgr = get_video_job_manager()
    return Response(
        mgr.stream_sse(job_id),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.route("/api/video/result/<job_id>")
def video_result(job_id: str):
    from video.processor import get_video_job_manager
    mgr = get_video_job_manager()
    job = mgr.get_job(job_id)
    if job is None:
        # Also support disk reload after server restart
        tracks_disk = os.path.join(config.VIDEO_OUTPUT_DIR, job_id, "tracks.json")
        if os.path.exists(tracks_disk):
            with open(tracks_disk, "r", encoding="utf-8") as tf:
                return jsonify(json.load(tf))
        return jsonify({"error": "Video job not found."}), 404
    if job["status"] == "failed":
        return jsonify({"success": False, "error": job.get("error", "Video processing failed")}), 500
    if job["status"] != "completed" or not job.get("result"):
        return jsonify({"success": False, "status": job["status"]}), 202
    return jsonify(job["result"])


@app.route("/api/video/cancel/<job_id>", methods=["POST"])
def video_cancel(job_id: str):
    from video.processor import get_video_job_manager
    mgr = get_video_job_manager()
    cancelled = mgr.cancel_job(job_id)
    return jsonify({"success": True, "job_id": job_id, "cancelled": cancelled})


@app.route("/api/video/file/<job_id>/<kind>")
def video_file(job_id: str, kind: str):
    if kind not in {"enhanced", "annotated", "raw"}:
        return jsonify({"error": "Invalid video stream kind"}), 400
    safe_id = "".join(ch for ch in job_id if ch.isalnum())
    fpath = os.path.abspath(os.path.join(config.VIDEO_OUTPUT_DIR, safe_id, f"{kind}.mp4"))
    if not os.path.exists(fpath):
        return jsonify({"error": "Video file not ready"}), 404
    as_dl = request.args.get("download", "").strip() in {"1", "true", "yes"}
    return send_file(
        fpath,
        mimetype="video/mp4",
        conditional=True,
        as_attachment=as_dl,
        download_name=f"jaldrishti_{kind}_{safe_id}.mp4" if as_dl else None,
    )


@app.route("/api/video/live-frame", methods=["POST"])
def video_live_frame():
    from video.processor import get_or_create_live_session
    if "image" not in request.files:
        return jsonify({"error": "No live frame uploaded"}), 400
    try:
        session_id = request.form.get("session_id", "default").strip() or "default"
        img = _read_image(request.files["image"])
        frame_rgb = np.array(img)
        sess = get_or_create_live_session(session_id)
        return jsonify(sess.process(frame_rgb))
    except Exception as exc:
        logger.warning("Live frame error: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 500


# ------------------------------------------------------------------------------
# GALLERY
# ------------------------------------------------------------------------------

@app.route("/api/gallery")
def gallery_list():
    try:
        if os.path.exists(config.GALLERY_JSON):
            with open(config.GALLERY_JSON, "r") as f:
                entries = json.load(f)
        else:
            entries = []
        return jsonify({"success": True, "entries": entries})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/gallery/save", methods=["POST"])
def gallery_save():
    try:
        data = request.get_json(force=True)
        entry = {
            "enhanced_b64": data.get("enhanced_b64", ""),
            "filename":     data.get("filename", "image"),
            "saved_at":     time.strftime("%H:%M:%S"),
            "psnr":         data.get("psnr"),
            "ssim":         data.get("ssim"),
            "uiqm":         data.get("uiqm"),
            "uciqe":        data.get("uciqe"),
            "processing_time": data.get("processing_time"),
        }
        entries = []
        if os.path.exists(config.GALLERY_JSON):
            with open(config.GALLERY_JSON, "r") as f:
                entries = json.load(f)
        entries.insert(0, entry)          # newest first
        entries = entries[:100]           # cap at 100
        with open(config.GALLERY_JSON, "w") as f:
            json.dump(entries, f)
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/gallery/clear", methods=["DELETE"])
def gallery_clear():
    try:
        if os.path.exists(config.GALLERY_JSON):
            os.remove(config.GALLERY_JSON)
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ------------------------------------------------------------------------------
# CURATED DEMO SAMPLES (1-click portfolio demo)
# ------------------------------------------------------------------------------

DEMO_SAMPLES = [
    {
        "id": "subsea_divers",
        "title": "Subsea Survey Divers",
        "subtitle": "High green turbidity · Diver & seabed grid",
        "file": "subsea_divers.jpg",
        "tag": "Turbidity + Diver",
    },
    {
        "id": "barracuda_reef",
        "title": "Reef Barracuda",
        "subtitle": "Cyan color cast · Marine predator detection",
        "file": "barracuda_reef.jpg",
        "tag": "Color Cast + Fauna",
    },
    {
        "id": "cavern_depth",
        "title": "Blue Grotto Cavern",
        "subtitle": "Strong depth gradient · Monocular topography",
        "file": "cavern_depth.jpg",
        "tag": "Depth Topography",
    },
]


@app.route("/api/samples")
def list_samples():
    samples_dir = os.path.join(app.static_folder or "static", "samples")
    available = []
    for item in DEMO_SAMPLES:
        fpath = os.path.join(samples_dir, item["file"])
        if os.path.exists(fpath):
            available.append({
                "id": item["id"],
                "title": item["title"],
                "subtitle": item["subtitle"],
                "tag": item["tag"],
                "url": f"/static/samples/{item['file']}",
                "filename": item["file"],
            })
    return jsonify({"success": True, "samples": available})


# ------------------------------------------------------------------------------
# HEALTH & STATUS
# ------------------------------------------------------------------------------

@app.route("/api/health")
def health():
    """Instant lightweight health check for Docker / Render / HF Spaces."""
    return jsonify({
        "status": "ok",
        "service": "jaldrishti",
        "profile": getattr(config, "RUNTIME_PROFILE", "balanced"),
        "device": str(config.DEVICE),
    })


@app.route("/api/status")
def status():
    """
    Lightweight status probe.
    Pass ?probe=1 to eagerly verify U-Net, YOLO & MiDaS weights on demand;
    default returns fast availability status so page loads & healthchecks stay instant.
    """
    probe = request.args.get("probe", "0").strip().lower() in {"1", "true", "yes"}
    lazy = getattr(config, "LAZY_LOAD_MODELS", False)
    model = _load_model() if (probe or not lazy) else _MODEL

    if probe:
        yolo_ok = _load_detector(profile=getattr(config, "DETECTION_PROFILE", "full")) is not None
        midas_ok = _load_depth() is not None if getattr(config, "ENABLE_MIDAS", True) else False
    else:
        try:
            import importlib.util
            yolo_ok = importlib.util.find_spec("ultralytics") is not None
            midas_ok = getattr(config, "ENABLE_MIDAS", True) and importlib.util.find_spec("timm") is not None
        except Exception:
            yolo_ok = False
            midas_ok = False

    return jsonify({
        "model_loaded": model is not None,
        "lazy_load": lazy,
        "device": str(config.DEVICE),
        "parameters": count_parameters(model) if model else None,
        "modules": {
            "yolo": yolo_ok,
            "midas": midas_ok,
            "opencv": True,
            "video": True,
        },
        "runtime_profile": getattr(config, "RUNTIME_PROFILE", "balanced"),
        "detection_profile": getattr(config, "DETECTION_PROFILE", "full"),
    })


# ------------------------------------------------------------------------------
# ENTRY
# ------------------------------------------------------------------------------

if __name__ == "__main__":
    host = getattr(config, "HOST", "0.0.0.0")
    port = getattr(config, "PORT", 5500)
    print(f"\nJalDrishti Maritime Vision API running at http://localhost:{port} (profile={config.RUNTIME_PROFILE}, device={config.DEVICE})\n")
    if not getattr(config, "LAZY_LOAD_MODELS", False):
        _load_model()  # Pre-load U-Net enhancement model
    app.run(host=host, port=port, debug=False, threaded=True)

