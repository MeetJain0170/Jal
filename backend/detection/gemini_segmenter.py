"""
detection/gemini_segmenter.py — Optional Gemini 2.5 Flash Native Species
Identification & Pixel-Level Segmentation Engine.

Activated only when GEMINI_API_KEY is configured and `deep_species=true`
(or ENABLE_GEMINI_SEGMENTATION=true). Returns exact biological species names
(e.g. "Great Barracuda", "Scuba Diver", "Benthic Quadrat Frame") and native
segmentation mask polygons.
"""
from __future__ import annotations

import base64
import io
import json
import logging
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image

import config
from detection.contour_extractor import _mask_to_smooth_polygon, _smooth_ellipse_polygon

logger = logging.getLogger("JalGeminiSeg")


def _classify_species_category(label: str) -> str:
    low = (label or "").lower()
    if any(k in low for k in ("mine", "torpedo", "submarine", "weapon", "explosive")):
        return "Security Threat"
    if any(k in low for k in ("diver", "scuba", "snorkeler", "swimmer", "person")):
        return "Diver"
    if any(k in low for k in ("boat", "ship", "vessel")):
        return "Surface Vessel"
    if any(k in low for k in ("grid", "quadrat", "frame", "camera", "tank", "equipment", "rov")):
        return "Equipment"
    if any(k in low for k in ("net", "rope", "trash", "debris", "plastic", "bottle", "pipe", "wreck")):
        return "Marine Debris"
    return "Marine Life"


def detect_and_segment_gemini(img_rgb: np.ndarray) -> List[Dict[str, Any]]:
    api_key = getattr(config, "GEMINI_API_KEY", "").strip()
    if not api_key:
        return []

    try:
        from google import genai
    except ImportError:
        logger.warning("google-genai not installed; skipping Gemini native segmentation.")
        return []

    img_h, img_w = img_rgb.shape[:2]
    pil_img = Image.fromarray(img_rgb)

    prompt = (
        "Identify and segment all distinct foreground underwater subjects in this image "
        "(such as scuba divers, specific fish species like great barracuda or reef fish, "
        "sharks, sea turtles, crabs, starfish, corals, benthic survey grids/quadrats, "
        "marine debris, or security hazards). Do NOT segment generic open water or plain seafloor. "
        "Output a JSON list where each item has keys: "
        '"box_2d" ([ymin, xmin, ymax, xmax] normalized 0-1000), '
        '"mask" (base64 PNG mask string), '
        '"label" (concise specific name like "Great Barracuda" or "Scuba Diver"), '
        'and "confidence" (float 0.5-0.99).'
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[pil_img, prompt],
            config={
                "temperature": 0.2,
                "thinking_config": {"thinking_budget": 0},
                "response_mime_type": "application/json",
            },
        )
        raw_text = (response.text or "").strip().strip("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].strip()
        items = json.loads(raw_text)
        if not isinstance(items, list):
            return []
    except Exception as exc:
        logger.warning("Gemini native segmentation failed: %s", exc)
        return []

    detections: List[Dict[str, Any]] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        box = entry.get("box_2d")
        if not isinstance(box, list) or len(box) != 4:
            continue
        ymin, xmin, ymax, xmax = [float(v) for v in box]
        x1 = max(0.0, min(float(img_w), (xmin / 1000.0) * img_w))
        y1 = max(0.0, min(float(img_h), (ymin / 1000.0) * img_h))
        x2 = max(0.0, min(float(img_w), (xmax / 1000.0) * img_w))
        y2 = max(0.0, min(float(img_h), (ymax / 1000.0) * img_h))
        if x2 <= x1 + 4 or y2 <= y1 + 4:
            continue

        label = str(entry.get("label") or "Marine Subject").strip()
        conf = float(entry.get("confidence") or 0.85)
        conf = max(0.2, min(0.99, conf))
        category = _classify_species_category(label)
        bbox = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]

        # Decode native base64 PNG mask if present
        poly = None
        mask_source = "gemini_pixel_mask"
        mask_b64 = entry.get("mask")
        if isinstance(mask_b64, str) and mask_b64:
            try:
                if "," in mask_b64:
                    mask_b64 = mask_b64.split(",", 1)[1]
                mask_bytes = base64.b64decode(mask_b64)
                mask_im = Image.open(io.BytesIO(mask_bytes)).convert("L")
                bw = max(1, int(round(x2 - x1)))
                bh = max(1, int(round(y2 - y1)))
                mask_resized = np.array(mask_im.resize((bw, bh), Image.Resampling.BILINEAR))
                mask_bin = (mask_resized > 127).astype(np.uint8) * 255
                poly = _mask_to_smooth_polygon(mask_bin, int(round(x1)), int(round(y1)), 1.0, img_w, img_h, bbox)
            except Exception:
                poly = None

        if not poly:
            poly = _smooth_ellipse_polygon(x1, y1, x2, y2, img_w, img_h)
            mask_source = "gemini_bbox_spline"

        detections.append({
            "class": label.lower().replace(" ", "_"),
            "display_class": label,
            "category": category,
            "confidence": round(conf, 4),
            "bbox": bbox,
            "polygon": poly,
            "center": [
                round(max(0.0, min(1.0, ((x1 + x2) * 0.5) / img_w)), 4),
                round(max(0.0, min(1.0, ((y1 + y2) * 0.5) / img_h)), 4),
            ],
            "source": "gemini_seg",
            "mask_source": mask_source,
        })

    return detections
