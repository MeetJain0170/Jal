"""
detection/contour_extractor.py — Detect-then-Segment Silhouette Extractor.

Supports:
  1. FastSAM (ultralytics.FastSAM) prompted by detected bounding boxes when
     ENABLE_SAM_SEGMENTATION=true and weights are available.
  2. GrabCut + LAB saliency refinement (zero extra weights required) with
     Gaussian mask smoothing.
  3. Catmull-Rom spline smoothing so every object highlight renders as a clean,
     organic contour instead of a jagged polygon.
"""
from __future__ import annotations

import logging
import math
import os
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

import config

logger = logging.getLogger("JalSegmenter")

_FASTSAM_MODEL = None
_FASTSAM_CHECKED = False


def _get_fastsam():
    global _FASTSAM_MODEL, _FASTSAM_CHECKED
    if _FASTSAM_CHECKED:
        return _FASTSAM_MODEL
    _FASTSAM_CHECKED = True

    if not getattr(config, "ENABLE_SAM_SEGMENTATION", False):
        return None

    weights = getattr(config, "FASTSAM_WEIGHTS", "FastSAM-s.pt")
    if not os.path.exists(weights):
        logger.info("FastSAM weights %s not present locally; using GrabCut+Saliency segmenter.", weights)
        return None
    try:
        from ultralytics import FastSAM
        _FASTSAM_MODEL = FastSAM(weights)
        logger.info("Loaded FastSAM segmenter: %s", weights)
    except Exception as exc:
        logger.warning("FastSAM unavailable (%s); using GrabCut+Saliency segmenter.", exc)
        _FASTSAM_MODEL = None
    return _FASTSAM_MODEL


def _smooth_ellipse_polygon(
    x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int, steps: int = 24
) -> List[List[float]]:
    """Organic superellipse silhouette normalized to [0..1]."""
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    rx = max(2.0, (x2 - x1) * 0.46)
    ry = max(2.0, (y2 - y1) * 0.46)
    pts: List[List[float]] = []
    for i in range(steps):
        ang = (2.0 * math.pi * i) / steps
        ca, sa = math.cos(ang), math.sin(ang)
        px = cx + rx * math.copysign(abs(ca) ** 0.78, ca)
        py = cy + ry * math.copysign(abs(sa) ** 0.78, sa)
        pts.append([
            round(max(0.0, min(1.0, px / img_w)), 4),
            round(max(0.0, min(1.0, py / img_h)), 4),
        ])
    return pts


def _catmull_rom_closed(pts: np.ndarray, samples_per_seg: int = 2) -> np.ndarray:
    """Subdivide a closed polygon using Catmull-Rom splines for smooth curves."""
    n = len(pts)
    if n < 4:
        return pts
    out = []
    for i in range(n):
        p0 = pts[(i - 1) % n]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n]
        for s in range(samples_per_seg):
            t = s / float(samples_per_seg)
            t2 = t * t
            t3 = t2 * t
            pt = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(pt)
    return np.array(out, dtype=np.float32)


def _mask_to_smooth_polygon(
    mask_u8: np.ndarray,
    x1: int,
    y1: int,
    scale: float,
    img_w: int,
    img_h: int,
    bbox: List[float],
) -> List[List[float]]:
    rh, rw = mask_u8.shape[:2]
    # Smooth mask edges with Gaussian blur before contour extraction
    k = max(3, min(11, (min(rh, rw) // 14) | 1))
    blurred = cv2.GaussianBlur(mask_u8, (k, k), 0)
    _, clean_mask = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return _smooth_ellipse_polygon(bbox[0], bbox[1], bbox[2], bbox[3], img_w, img_h)

    best = max(contours, key=cv2.contourArea)
    area_ratio = float(cv2.contourArea(best)) / max(1.0, float(rh * rw))
    if area_ratio < 0.08 or area_ratio > 0.92 or len(best) < 6:
        return _smooth_ellipse_polygon(bbox[0], bbox[1], bbox[2], bbox[3], img_w, img_h)

    peri = cv2.arcLength(best, True)
    approx = cv2.approxPolyDP(best, max(2.0, 0.018 * peri), True).reshape(-1, 2).astype(np.float32)
    if len(approx) < 5:
        return _smooth_ellipse_polygon(bbox[0], bbox[1], bbox[2], bbox[3], img_w, img_h)

    # Cap control points before Catmull-Rom interpolation
    if len(approx) > 18:
        idx = np.linspace(0, len(approx) - 1, 18, dtype=int)
        approx = approx[idx]

    smooth = _catmull_rom_closed(approx, samples_per_seg=2)
    pts: List[List[float]] = []
    for p in smooth:
        gx = x1 + (float(p[0]) / scale)
        gy = y1 + (float(p[1]) / scale)
        pts.append([
            round(max(0.0, min(1.0, gx / img_w)), 4),
            round(max(0.0, min(1.0, gy / img_h)), 4),
        ])
    return pts


def _extract_roi_polygon(
    img_rgb: np.ndarray, bbox: List[float], img_w: int, img_h: int
) -> List[List[float]]:
    x1 = max(0, int(round(bbox[0])))
    y1 = max(0, int(round(bbox[1])))
    x2 = min(img_w, int(round(bbox[2])))
    y2 = min(img_h, int(round(bbox[3])))
    bw = x2 - x1
    bh = y2 - y1

    if bw < 18 or bh < 18:
        return _smooth_ellipse_polygon(x1, y1, x2, y2, img_w, img_h)

    roi = img_rgb[y1:y2, x1:x2]
    if roi.size == 0:
        return _smooth_ellipse_polygon(x1, y1, x2, y2, img_w, img_h)

    scale = 1.0
    max_dim = max(bw, bh)
    if max_dim > 160:
        scale = 160.0 / max_dim
        roi_work = cv2.resize(
            roi,
            (max(16, int(round(bw * scale))), max(16, int(round(bh * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        roi_work = roi

    rh, rw = roi_work.shape[:2]

    # Try GrabCut initialized with center foreground ellipse vs border background
    try:
        gc_mask = np.full((rh, rw), cv2.GC_PR_BGD, dtype=np.uint8)
        gc_mask[0:2, :] = cv2.GC_BGD
        gc_mask[-2:, :] = cv2.GC_BGD
        gc_mask[:, 0:2] = cv2.GC_BGD
        gc_mask[:, -2:] = cv2.GC_BGD

        cy, cx = rh // 2, rw // 2
        cv2.ellipse(
            gc_mask,
            (cx, cy),
            (max(3, int(rw * 0.30)), max(3, int(rh * 0.30))),
            0, 0, 360,
            cv2.GC_PR_FGD,
            -1,
        )
        cv2.ellipse(
            gc_mask,
            (cx, cy),
            (max(2, int(rw * 0.14)), max(2, int(rh * 0.14))),
            0, 0, 360,
            cv2.GC_FGD,
            -1,
        )
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(roi_work, gc_mask, None, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_MASK)
        fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        fg_ratio = float(np.mean(fg > 0))
        if 0.08 <= fg_ratio <= 0.88:
            return _mask_to_smooth_polygon(fg, x1, y1, scale, img_w, img_h, bbox)
    except Exception:
        pass

    # Fallback: LAB border-distance saliency
    lab = cv2.cvtColor(roi_work, cv2.COLOR_RGB2LAB).astype(np.float32)
    border_pixels = np.concatenate(
        [
            lab[0:2, :, :].reshape(-1, 3),
            lab[-2:, :, :].reshape(-1, 3),
            lab[:, 0:2, :].reshape(-1, 3),
            lab[:, -2:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border_pixels, axis=0)
    dist = np.linalg.norm(lab - bg_med[None, None, :], axis=2)
    yy, xx = np.mgrid[0:rh, 0:rw]
    nx = (xx - rw * 0.5) / max(rw * 0.5, 1.0)
    ny = (yy - rh * 0.5) / max(rh * 0.5, 1.0)
    sal = dist * (0.4 + 0.6 * np.exp(-0.8 * (nx * nx + ny * ny)))
    sal_u8 = cv2.normalize(sal, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(sal_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return _mask_to_smooth_polygon(mask, x1, y1, scale, img_w, img_h, bbox)


def attach_contours(img_rgb: np.ndarray, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Attach smooth silhouette polygons (FastSAM or GrabCut+Catmull-Rom) to every detection."""
    if img_rgb is None or img_rgb.size == 0 or not detections:
        return detections

    img_h, img_w = img_rgb.shape[:2]
    sam = _get_fastsam()
    sam_masks: Optional[np.ndarray] = None

    if sam is not None:
        try:
            boxes = [d["bbox"] for d in detections if len(d.get("bbox", [])) == 4]
            if boxes:
                res = sam(img_rgb, bboxes=boxes, imgsz=640, retina_masks=True, verbose=False)
                if res and res[0].masks is not None:
                    sam_masks = res[0].masks.data.cpu().numpy()
        except Exception as exc:
            logger.warning("FastSAM mask inference failed (%s); falling back to GrabCut.", exc)
            sam_masks = None

    enriched: List[Dict[str, Any]] = []
    mask_idx = 0
    for det in detections:
        item = dict(det)
        bbox = item.get("bbox", [0, 0, 0, 0])
        if len(bbox) == 4:
            x1, y1, x2, y2 = [float(v) for v in bbox]
            poly = None
            if sam_masks is not None and mask_idx < len(sam_masks):
                m = (sam_masks[mask_idx] > 0.5).astype(np.uint8) * 255
                if m.shape[0] != img_h or m.shape[1] != img_w:
                    m = cv2.resize(m, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
                poly = _mask_to_smooth_polygon(m, 0, 0, 1.0, img_w, img_h, bbox)
                item["mask_source"] = "fastsam"
            mask_idx += 1

            if not poly:
                poly = _extract_roi_polygon(img_rgb, bbox, img_w, img_h)
                item["mask_source"] = "grabcut_spline"

            item["polygon"] = poly
            item["center"] = [
                round(max(0.0, min(1.0, ((x1 + x2) * 0.5) / img_w)), 4),
                round(max(0.0, min(1.0, ((y1 + y2) * 0.5) / img_h)), 4),
            ]
        enriched.append(item)
    return enriched
