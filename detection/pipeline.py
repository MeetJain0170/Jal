"""
detection/pipeline.py — JalDrishti v6 Unified 2-Stage Video-Ready Detection Pipeline.

Architecture:
  Stage 1 (Localization & Pixel-Exact Masks):
      - YOLOE-11m-Seg (expanded marine prompts + explicit kelp/rock/sunbeam distractors)
      - YOLOE-11s-Seg-PF (4,585-class prompt-free safety net for extreme close-ups)
      - Mask-aware directional deduplication (preserves mother+calf / whale shark+remoras)

  Stage 2 (Batched Specialist Classification):
      - Gate A: SigLIP-2 ViT-B/16 (rejects kelp/rock/bubbles/flippers, verifies Maritime Ops)
      - Gate B: BioCLIP ViT-B/16 (TreeOfLife-10M fine-grained marine species + scientific names)
      - Optional Cloud Boost: Gemini 2.5 Flash native species segmentation when API key is set

Phase 2 Video Readiness:
  `detect_frame(enhanced_rgb, raw_rgb=None, *, track_cache=None, deep_species=False)`
  decouples Stage 1 proposals from Stage 2 crop classification via `track_cache` keyed
  by `track_id`, so adding ByteTrack video tracking requires zero core rewrites.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import config

logger = logging.getLogger("JalPipeline")


def _bbox_iou(b1: List[float], b2: List[float]) -> float:
    x1 = max(float(b1[0]), float(b2[0]))
    y1 = max(float(b1[1]), float(b2[1]))
    x2 = min(float(b1[2]), float(b2[2]))
    y2 = min(float(b1[3]), float(b2[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(1e-6, (float(b1[2]) - float(b1[0])) * (float(b1[3]) - float(b1[1])))
    a2 = max(1e-6, (float(b2[2]) - float(b2[0])) * (float(b2[3]) - float(b2[1])))
    return inter / (a1 + a2 - inter + 1e-6)


def _dedupe_proposals(proposals: List[Dict[str, Any]], *, post_classified: bool = False) -> List[Dict[str, Any]]:
    """
    Confidence-ordered directional deduplication.
    - Suppresses duplicate/overlapping detections of the same physical subject.
    - NEVER suppresses a large subject (e.g. Mother Whale or Whale Shark) just
      because a smaller higher-confidence companion (Calf / Remora) lies inside
      its bounding box corner (`da <= ka * 1.15`).
    """
    if not proposals:
        return []

    # Prefer pixel-mask sources & higher confidence
    def _sort_key(d: Dict[str, Any]) -> Tuple[int, float]:
        has_pixel_mask = 1 if "pixel_mask" in str(d.get("mask_source", "")) else 0
        return (has_pixel_mask, float(d.get("confidence", 0.0)))

    ordered = sorted(proposals, key=_sort_key, reverse=True)
    kept: List[Dict[str, Any]] = []
    for d in ordered:
        db = d.get("bbox", [0, 0, 0, 0])
        dx1, dy1, dx2, dy2 = [float(v) for v in db]
        da = max(1e-6, (dx2 - dx1) * (dy2 - dy1))

        duplicate = False
        for k in kept:
            kb = k.get("bbox", [0, 0, 0, 0])
            kx1, ky1, kx2, ky2 = [float(v) for v in kb]
            ka = max(1e-6, (kx2 - kx1) * (ky2 - ky1))

            ix1, iy1 = max(dx1, kx1), max(dy1, ky1)
            ix2, iy2 = min(dx2, kx2), min(dy2, ky2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            contain = inter / min(da, ka)
            iou = _bbox_iou(db, kb)

            d_is_smaller = da <= ka * 1.15
            same_label = (d.get("display_class") == k.get("display_class"))
            same_cat = (d.get("category") == k.get("category"))

            # Pre-classification: only merge very strong spatial duplicates so Stage 2
            # gets clean distinct masks. Post-classification: merge same-species fragments.
            if iou > (0.42 if post_classified else 0.55):
                duplicate = True
                break
            if post_classified and same_label and (iou > 0.35 or (d_is_smaller and contain > 0.75 and (da / ka) > 0.25)):
                duplicate = True
                break
            if post_classified and same_cat and d_is_smaller and contain > 0.78 and (da / ka) > 0.22:
                duplicate = True
                break

        if not duplicate:
            kept.append(d)

    return kept


def _filter_diver_limb_fragments(detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Never tag a scuba diver's flipper, tank, arm, or shadow inside their body as
    a small Fish, Crab, or Debris fragment. Preserves real separate large animals
    swimming next to a diver.
    """
    divers = [d for d in detections if d.get("category") == "Diver"]
    if not divers:
        return detections

    out: List[Dict[str, Any]] = []
    for d in detections:
        if d.get("category") == "Diver":
            out.append(d)
            continue

        if d.get("category") in {"Marine Life", "Marine Debris"}:
            bx1, by1, bx2, by2 = [float(v) for v in d.get("bbox", [0, 0, 0, 0])]
            cx, cy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
            ba = max(1.0, (bx2 - bx1) * (by2 - by1))
            drop = False
            for dv in divers:
                vx1, vy1, vx2, vy2 = [float(v) for v in dv.get("bbox", [0, 0, 0, 0])]
                va = max(1.0, (vx2 - vx1) * (vy2 - vy1))
                # Don't drop a massive animal (e.g. whale shark) that's bigger than the diver
                if ba > va * 0.85:
                    continue
                pad_x = (vx2 - vx1) * 0.08
                pad_y = (vy2 - vy1) * 0.08
                ix1, iy1 = max(bx1, vx1 - pad_x), max(by1, vy1 - pad_y)
                ix2, iy2 = min(bx2, vx2 + pad_x), min(by2, vy2 + pad_y)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                inside = (vx1 - pad_x <= cx <= vx2 + pad_x) and (vy1 - pad_y <= cy <= vy2 + pad_y)
                if inside or (inter / ba > 0.28):
                    drop = True
                    break
            if drop:
                continue

        out.append(d)
    return out


class MarineDetectionPipeline:
    """
    Decoupled 2-Stage Detection & Species Identification Pipeline.
    Ready for both single-frame `/api/detect` and Phase 2 real-time video tracking.
    """

    def propose_and_segment(
        self,
        enhanced_rgb: np.ndarray,
        raw_rgb: Optional[np.ndarray] = None,
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """
        Stage 1: Gather high-recall pixel mask proposals from:
          - YOLOE-11m-Seg (open-vocab with distractors) on enhanced + raw frames
          - YOLOE-11s-Seg-PF (prompt-free safety net) for close-ups & unseen fauna
        """
        from detection.yoloe_detector import get_yoloe_pf_proposer, get_yoloe_segmenter

        proposals: List[Dict[str, Any]] = []
        engines: List[str] = []

        # 1A) Open-Vocab YOLOE-11-Seg (dual-pass: restored + raw)
        yoloe = get_yoloe_segmenter()
        if yoloe is not None:
            try:
                proposals.extend(yoloe.detect_and_segment(enhanced_rgb))
                if raw_rgb is not None:
                    proposals.extend(yoloe.detect_and_segment(raw_rgb))
                engines.append(os.path.basename(yoloe.weights))
            except Exception as exc:
                logger.warning("YOLOE open-vocab pass failed: %s", exc)

        # 1B) Prompt-Free YOLOE-11s-Seg-PF Safety Net (catches close-up Sea Lions & unseen species)
        pf = get_yoloe_pf_proposer()
        if pf is not None:
            try:
                pf_props = pf.propose(enhanced_rgb)
                proposals.extend(pf_props)
                # Also check raw_rgb if enhanced_rgb had no large close-up subject (>15% area)
                img_area = max(1.0, float(enhanced_rgb.shape[0] * enhanced_rgb.shape[1]))
                has_large = any(
                    ((p["bbox"][2] - p["bbox"][0]) * (p["bbox"][3] - p["bbox"][1])) / img_area > 0.15
                    for p in proposals
                )
                if raw_rgb is not None and not has_large:
                    proposals.extend(pf.propose(raw_rgb))
                engines.append(os.path.basename(pf.weights))
            except Exception as exc:
                logger.warning("YOLOE prompt-free pass failed: %s", exc)

        # Cap raw proposals before Stage 2 batching to keep CPU latency crisp
        merged = _dedupe_proposals(proposals, post_classified=False)
        return merged[:36], engines

    def detect_frame(
        self,
        enhanced_rgb: np.ndarray,
        raw_rgb: Optional[np.ndarray] = None,
        *,
        track_cache: Optional[Dict[int, Dict[str, Any]]] = None,
        deep_species: bool = False,
        fallback_detector: Any = None,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """
        Run the complete v6 2-stage pipeline on a single frame.
        Returns `(detections, engine_label)`.
        """
        # 0) Optional Gemini 2.5 Flash High-Precision Boost (when enabled + API key present)
        if (deep_species or getattr(config, "ENABLE_GEMINI_SEGMENTATION", False)) and getattr(config, "GEMINI_API_KEY", ""):
            try:
                from detection.gemini_segmenter import detect_and_segment_gemini
                gem_dets = detect_and_segment_gemini(enhanced_rgb)
                if gem_dets:
                    return gem_dets, "gemini_2.5_flash_seg"
            except Exception as gem_err:
                logger.warning("Gemini native segmentation skipped: %s", gem_err)

        # 1) Stage 1: Pixel-Exact Mask Proposals (YOLOE + Prompt-Free Safety Net)
        proposals, stage1_engines = self.propose_and_segment(enhanced_rgb, raw_rgb=raw_rgb)

        # Optional custom marine best.pt rescue ONLY if Stage 1 returned zero proposals
        if not proposals and fallback_detector is not None:
            try:
                fb_dets = fallback_detector.detect(enhanced_rgb)
                for d in fb_dets:
                    if float(d.get("confidence", 0.0)) >= 0.25:
                        item = dict(d)
                        item["det_confidence"] = float(d.get("confidence", 0.25))
                        item["source"] = item.get("source") or "custom_fallback"
                        proposals.append(item)
                if proposals:
                    stage1_engines.append("custom_yolo")
            except Exception as fb_err:
                logger.warning("Fallback detector failed: %s", fb_err)

        if not proposals:
            return [], "+".join(stage1_engines) if stage1_engines else "yoloe_v6"

        # 2) Stage 2: Specialist Crop Classification (SigLIP-2 Gate + BioCLIP Species ID)
        from detection.species_classifier import get_species_classifier

        classifier = get_species_classifier()
        engine_parts = list(stage1_engines)
        if classifier is not None and classifier.is_ready:
            # Classify on enhanced_rgb (true natural colors restored by Ancuti/U-Net Auto-Eval!)
            verified = classifier.classify_proposals(enhanced_rgb, proposals, track_cache=track_cache)
            engine_parts.append(classifier.active_tag)
        else:
            verified = proposals

        # 3) Clean Post-Classification Refinement (NO legacy Sea Turtle overwrite!)
        verified = _filter_diver_limb_fragments(verified)

        # Drop whole-frame prompt-free background boxes (>91% area) whenever a tighter
        # foreground subject (<=75% area) was already verified in the same image.
        img_area = max(1.0, float(enhanced_rgb.shape[0] * enhanced_rgb.shape[1]))
        has_tight_fg = any(
            ((d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1])) / img_area <= 0.75
            for d in verified
        )
        if has_tight_fg:
            verified = [
                d for d in verified
                if not (
                    d.get("source") == "yoloe_pf_seg"
                    and ((d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1])) / img_area > 0.91
                )
            ]

        verified = _dedupe_proposals(verified, post_classified=True)

        min_conf = float(getattr(config, "DETECTION_MIN_CONFIDENCE", 0.14))
        verified = [d for d in verified if float(d.get("confidence", 0.0)) >= min_conf]
        verified.sort(key=lambda x: float(x.get("confidence", 0.0)), reverse=True)

        engine_label = " + ".join(engine_parts) if engine_parts else "yoloe_v6"
        return verified[:32], engine_label


_PIPELINE_SINGLETON: Optional[MarineDetectionPipeline] = None


def get_detection_pipeline() -> MarineDetectionPipeline:
    global _PIPELINE_SINGLETON
    if _PIPELINE_SINGLETON is None:
        _PIPELINE_SINGLETON = MarineDetectionPipeline()
    return _PIPELINE_SINGLETON
