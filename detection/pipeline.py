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


def _center_to_poly_dist(
    db: List[float],
    k_poly: Any,
    img_shape: Optional[Tuple[int, int]],
) -> Optional[float]:
    """
    Signed pixel distance from `db`'s center to `k_poly` (>= 0 inside mask,
    negative outside). Returns None if mask geometry is unavailable.
    """
    if not k_poly or not img_shape or len(k_poly) < 3:
        return None
    h, w = int(img_shape[0]), int(img_shape[1])
    if h <= 0 or w <= 0:
        return None
    import cv2

    pts = np.array([[float(pt[0]) * w, float(pt[1]) * h] for pt in k_poly], dtype=np.float32)
    cx = 0.5 * (float(db[0]) + float(db[2]))
    cy = 0.5 * (float(db[1]) + float(db[3]))
    return float(cv2.pointPolygonTest(pts, (cx, cy), True))


def _dedupe_proposals(
    proposals: List[Dict[str, Any]],
    *,
    post_classified: bool = False,
    img_shape: Optional[Tuple[int, int]] = None,
) -> List[Dict[str, Any]]:
    """
    Confidence-ordered directional, mask-aware deduplication.
    - Suppresses same-species half-body splits, contained fins, and detached
      dorsal-fin stubs on single subjects.
    - NEVER suppresses physically separate companions outside the parent's
      pixel mask polygon (e.g. Mother + Calf Humpback Whale) or remoras around
      a Whale Shark.
    """
    if not proposals:
        return []

    # Prefer prompted pixel-mask sources over oversized prompt-free backdrops, then confidence
    def _sort_key(d: Dict[str, Any]) -> Tuple[int, int, float]:
        src = str(d.get("source", ""))
        has_pixel_mask = 1 if "pixel_mask" in str(d.get("mask_source", "")) else 0
        # Penalize prompt-free masks relative to prompted masks only when both are same species
        not_pf = 0 if src == "yoloe_pf_seg" else 1
        return (has_pixel_mask, not_pf if not post_classified else 1, float(d.get("confidence", 0.0)))

    img_area = float(img_shape[0] * img_shape[1]) if (img_shape and img_shape[0] > 0 and img_shape[1] > 0) else 0.0
    wildlife_count = sum(1 for p in proposals if p.get("category") == "Marine Life")
    generic_fish_labels = {"Reef Fish", "Fish", "Marine Fauna"}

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
            kw = max(1.0, kx2 - kx1)
            kh = max(1.0, ky2 - ky1)
            ka = max(1e-6, kw * kh)

            ix1, iy1 = max(dx1, kx1), max(dy1, ky1)
            ix2, iy2 = min(dx2, kx2), min(dy2, ky2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            contain = inter / min(da, ka)
            iou = _bbox_iou(db, kb)

            d_is_smaller = da <= ka * 1.15
            k_disp = str(k.get("display_class") or "")
            d_disp = str(d.get("display_class") or "")
            same_label = (d_disp == k_disp)
            same_cat = (d.get("category") == k.get("category"))

            poly_dist = _center_to_poly_dist(db, k.get("polygon"), img_shape)
            in_mask = (poly_dist is None) or (poly_dist >= -0.06 * min(kw, kh))

            # Pre-classification: merge strong spatial duplicates before Stage 2.
            if iou > (0.42 if post_classified else 0.55):
                duplicate = True
                break

            if post_classified and same_label and d_is_smaller:
                is_parent_scale = (img_area <= 0.0) or ((ka / img_area) >= 0.04)
                iou_lim = 0.28 if is_parent_scale else 0.35
                contain_lim = 0.58 if is_parent_scale else 0.72
                if iou > iou_lim or (in_mask and contain > contain_lim and (da / ka) > 0.02):
                    duplicate = True
                    break

            if post_classified and same_cat and d_is_smaller:
                if contain > 0.78 and (da / ka) > 0.22:
                    duplicate = True
                    break

                # Fin / gill / appendage sub-part suppression inside or perched atop a specific marine animal
                specific_host = (
                    k_disp not in generic_fish_labels
                    and k_disp != "Whale Shark"
                    and ((img_area <= 0.0) or (ka / img_area) >= 0.04)
                )
                if specific_host and d_disp in generic_fish_labels:
                    if contain > 0.72 and ((poly_dist is None) or (poly_dist >= -0.25 * kh)):
                        duplicate = True
                        break
                    # Detached dorsal/pectoral fin hovering directly atop/alongside a lone subject's bbox
                    is_tiny_stub = (img_area > 0.0) and ((da / img_area) < 0.018) and ((da / ka) < 0.06)
                    horiz_overlap = max(0.0, ix2 - ix1) / max(1.0, dx2 - dx1)
                    vert_near = (dy2 >= ky1 - 0.14 * kh) and (dy1 <= ky2 + 0.08 * kh)
                    if wildlife_count <= 5 and is_tiny_stub and horiz_overlap >= 0.55 and vert_near:
                        duplicate = True
                        break

                # Embedded non-companion FathomNet sub-patch inside a giant Whale Shark body mask
                if (
                    k_disp == "Whale Shark"
                    and d.get("source") == "fathomnet_megalodon"
                    and d_disp not in {"Remora", "Reef Fish"}
                    and contain > 0.85
                    and poly_dist is not None
                    and poly_dist > 15.0
                ):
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
                pad_x = (vx2 - vx1) * 0.12
                pad_y = (vy2 - vy1) * 0.10
                ix1, iy1 = max(bx1, vx1 - pad_x), max(by1, vy1 - pad_y)
                ix2, iy2 = min(bx2, vx2 + pad_x), min(by2, vy2 + pad_y)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                inside = (vx1 - pad_x <= cx <= vx2 + pad_x) and (vy1 - pad_y <= cy <= vy2 + pad_y)
                if inside or (inter / ba > 0.20):
                    drop = True
                    break
            if drop:
                continue

        out.append(d)
    return out


def _fuse_proposals_wbf(proposals: List[Dict[str, Any]], iou_thresh: float = 0.55) -> List[Dict[str, Any]]:
    """
    Weighted Box Fusion (WBF) across multi-domain & multi-model Stage-1 proposals
    (yoloe_seg, yoloe_pf_seg, fathomnet_megalodon, custom_yolo on enhanced + raw).
    Clusters agreeing boxes (`IoU >= iou_thresh`), averages coordinates by confidence^2,
    keeps the highest-quality segmentation polygon, and boosts consensus `stage1_prior`.
    """
    if len(proposals) <= 1:
        return list(proposals)

    src_rank = {"custom_yolo": 4, "yoloe_seg": 3, "fathomnet_megalodon": 2, "yoloe_pf_seg": 1}
    ordered = sorted(
        proposals,
        key=lambda d: (src_rank.get(str(d.get("source")), 0), float(d.get("confidence", 0.0))),
        reverse=True,
    )
    wildlife_hints = {
        "fish", "reef fish", "shark", "whale shark", "barracuda", "manta ray",
        "ray", "sea turtle", "whale", "dolphin", "orca", "sea lion", "remora",
        "octopus", "squid", "jellyfish", "moray eel",
    }
    clusters: List[List[Dict[str, Any]]] = []
    for cand in ordered:
        c_cls = str(cand.get("raw_class") or cand.get("class") or "").lower().strip()
        placed = False
        for cl in clusters:
            anchor = cl[0]
            a_cls = str(anchor.get("raw_class") or anchor.get("class") or "").lower().strip()
            same_or_generic = (
                a_cls == c_cls
                or (a_cls in wildlife_hints and c_cls in wildlife_hints)
                or "fathomnet" in a_cls
                or "fathomnet" in c_cls
                or anchor.get("source") == "yoloe_pf_seg"
                or cand.get("source") == "yoloe_pf_seg"
            )
            if same_or_generic and _bbox_iou(cand["bbox"], anchor["bbox"]) >= iou_thresh:
                cl.append(cand)
                placed = True
                break
        if not placed:
            clusters.append([cand])

    fused_out: List[Dict[str, Any]] = []
    for cl in clusters:
        if len(cl) == 1:
            fused_out.append(cl[0])
            continue
        # Best semantic anchor (highest source rank + conf) and best geometric mask
        semantic = max(cl, key=lambda d: (src_rank.get(str(d.get("source")), 0) * 0.4 + float(d.get("confidence", 0.0))))
        poly_owner = max(cl, key=lambda d: float(d.get("mask_quality", 0.5)) + (0.25 if d.get("source") == "yoloe_seg" else 0.0))
        weights = [max(0.05, float(d.get("confidence", 0.2))) ** 2 for d in cl]
        w_sum = sum(weights)
        bx1 = sum(w * float(d["bbox"][0]) for w, d in zip(weights, cl)) / w_sum
        by1 = sum(w * float(d["bbox"][1]) for w, d in zip(weights, cl)) / w_sum
        bx2 = sum(w * float(d["bbox"][2]) for w, d in zip(weights, cl)) / w_sum
        by2 = sum(w * float(d["bbox"][3]) for w, d in zip(weights, cl)) / w_sum

        item = dict(semantic)
        item["bbox"] = [round(bx1, 1), round(by1, 1), round(bx2, 1), round(by2, 1)]
        if poly_owner.get("polygon"):
            item["polygon"] = poly_owner["polygon"]
            item["mask_source"] = poly_owner.get("mask_source", item.get("mask_source"))
            item["mask_quality"] = poly_owner.get("mask_quality", item.get("mask_quality"))

        unique_sources = {str(d.get("source")) for d in cl}
        max_conf = max(float(d.get("confidence", 0.0)) for d in cl)
        max_prior = max(float(d.get("stage1_prior", d.get("det_confidence", max_conf))) for d in cl)
        consensus_bonus = min(0.14, 0.05 * (len(unique_sources) - 1) + 0.02 * min(3, len(cl) - 1))
        item["confidence"] = round(min(0.99, max_conf + consensus_bonus * 0.6), 4)
        item["stage1_prior"] = round(min(0.99, max_prior + consensus_bonus), 4)
        item["wbf_votes"] = len(cl)
        fused_out.append(item)
    return fused_out


class MarineDetectionPipeline:
    """
    Decoupled 2-Stage Detection & Species Identification Pipeline.
    Ready for both single-frame `/api/detect` and Phase 2 real-time video tracking.
    """

    def propose_and_segment(
        self,
        enhanced_rgb: np.ndarray,
        raw_rgb: Optional[np.ndarray] = None,
        *,
        imgsz: Optional[int] = None,
        is_video: bool = False,
        use_pf: Optional[bool] = None,
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """
        Stage 1: Gather high-recall pixel mask proposals from:
          - YOLOE-11m-Seg (open-vocab with distractors) on enhanced + raw frames
          - YOLOE-11s-Seg-PF (prompt-free safety net) for close-ups & unseen fauna
          - Optional FathomNet/megalodon-2024-yolov11 marine proposer
        Applies GCC-Net-inspired cross-domain agreement weighting to each
        proposal's Boosting-R-CNN Stage-1 prior `stage1_prior`.
        """
        from detection.yoloe_detector import (
            get_fathomnet_proposer,
            get_yoloe_pf_proposer,
            get_yoloe_segmenter,
        )

        enh_props: List[Dict[str, Any]] = []
        raw_props: List[Dict[str, Any]] = []
        engines: List[str] = []

        # 1A) Open-Vocab YOLOE-11-Seg (dual-pass: restored + raw)
        yoloe = get_yoloe_segmenter()
        if yoloe is not None:
            try:
                for p in yoloe.detect_and_segment(enhanced_rgb, imgsz=imgsz):
                    p["_domain"] = "enhanced"
                    enh_props.append(p)
                if raw_rgb is not None:
                    for p in yoloe.detect_and_segment(raw_rgb, imgsz=imgsz):
                        p["_domain"] = "raw"
                        raw_props.append(p)
                engines.append(os.path.basename(yoloe.weights))
            except Exception as exc:
                logger.warning("YOLOE open-vocab pass failed: %s", exc)

        # 1B) Prompt-Free YOLOE-11s-Seg-PF Safety Net (skip on routine video keyframes unless enabled)
        run_pf = (not is_video) if use_pf is None else bool(use_pf)
        pf = get_yoloe_pf_proposer() if run_pf else None
        if pf is not None:
            try:
                for p in pf.propose(enhanced_rgb, imgsz=imgsz):
                    p["_domain"] = "enhanced"
                    enh_props.append(p)
                img_area = max(1.0, float(enhanced_rgb.shape[0] * enhanced_rgb.shape[1]))
                has_large = any(
                    ((p["bbox"][2] - p["bbox"][0]) * (p["bbox"][3] - p["bbox"][1])) / img_area > 0.15
                    for p in (enh_props + raw_props)
                )
                if raw_rgb is not None and not has_large:
                    for p in pf.propose(raw_rgb, imgsz=imgsz):
                        p["_domain"] = "raw"
                        raw_props.append(p)
                engines.append(os.path.basename(pf.weights))
            except Exception as exc:
                logger.warning("YOLOE prompt-free pass failed: %s", exc)

        # 1C) MBARI FathomNet Megalodon YOLOv11 marine-native proposer (image / precision only)
        if not is_video:
            fn_prop = get_fathomnet_proposer()
            if fn_prop is not None:
                try:
                    probe_fn_img = raw_rgb if raw_rgb is not None else enhanced_rgb
                    for p in fn_prop.propose(probe_fn_img, imgsz=imgsz):
                        p["_domain"] = "raw" if raw_rgb is not None else "enhanced"
                        (raw_props if raw_rgb is not None else enh_props).append(p)
                    engines.append("fathomnet-megalodon")
                except Exception as exc:
                    logger.warning("FathomNet proposer failed: %s", exc)

        # 1D) Primary Fine-Tuned Underwater YOLO11-Seg checkpoint (`outputs/checkpoints/underwater_yolo.pt`)
        from detection.yoloe_detector import get_custom_underwater_yolo, _mask_poly_to_smooth_norm, _mask_geometry_quality
        custom_yolo = get_custom_underwater_yolo()
        if custom_yolo is not None:
            try:
                import cv2 as _cv2
                res_list = custom_yolo.predict(
                    _cv2.cvtColor(enhanced_rgb, _cv2.COLOR_RGB2BGR), conf=0.20, iou=0.55, imgsz=int(imgsz or 640), verbose=False
                )
                if res_list and res_list[0].boxes is not None:
                    h_im, w_im = enhanced_rgb.shape[:2]
                    masks_xy = res_list[0].masks.xy if getattr(res_list[0], "masks", None) is not None else None
                    for bi in range(len(res_list[0].boxes)):
                        c_conf = float(res_list[0].boxes.conf[bi].item())
                        cls_i = int(res_list[0].boxes.cls[bi].item())
                        cls_n = str(custom_yolo.names.get(cls_i, "fish")).lower()
                        x1, y1, x2, y2 = [float(v) for v in res_list[0].boxes.xyxy[bi].tolist()]
                        bbox = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
                        poly = None
                        mask_q = 0.72
                        mask_source = "custom_yolo_bbox"
                        if masks_xy is not None and bi < len(masks_xy) and len(masks_xy[bi]) >= 4:
                            poly = _mask_poly_to_smooth_norm(masks_xy[bi], bbox, w_im, h_im)
                            mask_q = _mask_geometry_quality(masks_xy[bi], bbox)
                            mask_source = "custom_yolo_pixel_mask"
                        enh_props.append({
                            "class": cls_n, "display_class": cls_n.replace("_", " ").title(), "raw_class": cls_n,
                            "category": "Diver" if cls_n == "diver" else ("Marine Debris" if "debris" in cls_n or "trash" in cls_n else "Marine Life"),
                            "confidence": round(c_conf, 4),
                            "det_confidence": round(c_conf, 4),
                            "mask_quality": round(mask_q, 4),
                            "stage1_prior": round(min(0.99, c_conf * 1.08), 4),
                            "bbox": bbox,
                            "polygon": poly,
                            "mask_source": mask_source,
                            "source": "custom_yolo", "_domain": "enhanced",
                        })
                    engines.append("underwater-yolo")
            except Exception as exc:
                logger.warning("Custom underwater YOLO pass failed: %s", exc)

        # GCC-Net Cross-Domain Consensus Prior Calibration:
        # Boost proposals corroborated by both Enhanced + Raw passes; mildly damp
        # tiny single-domain enhanced-only specks that may be enhancement artifacts.
        img_area = max(1.0, float(enhanced_rgb.shape[0] * enhanced_rgb.shape[1]))
        if raw_props:
            for p in enh_props:
                best_iou = max((_bbox_iou(p["bbox"], rp["bbox"]) for rp in raw_props), default=0.0)
                base_prior = float(p.get("stage1_prior", p.get("det_confidence", 0.35)))
                area_ratio = ((p["bbox"][2] - p["bbox"][0]) * (p["bbox"][3] - p["bbox"][1])) / img_area
                if best_iou >= 0.40:
                    p["cross_domain_iou"] = round(best_iou, 3)
                    p["stage1_prior"] = round(min(0.99, base_prior * (0.94 + 0.16 * best_iou)), 4)
                elif area_ratio < 0.015 and base_prior < 0.45:
                    p["cross_domain_iou"] = 0.0
                    p["stage1_prior"] = round(max(0.12, base_prior * 0.88), 4)
            for rp in raw_props:
                best_iou = max((_bbox_iou(rp["bbox"], ep["bbox"]) for ep in enh_props), default=0.0)
                base_prior = float(rp.get("stage1_prior", rp.get("det_confidence", 0.35)))
                if best_iou >= 0.40:
                    rp["cross_domain_iou"] = round(best_iou, 3)
                    rp["stage1_prior"] = round(min(0.99, base_prior * (0.94 + 0.16 * best_iou)), 4)

        proposals = enh_props + raw_props
        for p in proposals:
            p.pop("_domain", None)

        # Fuse overlapping boxes across models & domains via Weighted Box Fusion (WBF)
        merged = _fuse_proposals_wbf(proposals, iou_thresh=0.55)
        return merged[:48], engines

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

        # 1) Stage 1: Pixel-Exact Mask Proposals (YOLOE + Prompt-Free + FathomNet Megalodon)
        proposals, stage1_engines = self.propose_and_segment(
            enhanced_rgb, raw_rgb=raw_rgb, is_video=(track_cache is not None)
        )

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

        # Dense fish school expansion: when >=6 Stage-1 fish targets appear, run high-res
        # 960px + 2x2 tile expansion on enhanced_rgb before batched Stage-2 classification.
        fish_count_s1 = sum(
            1 for p in proposals if str(p.get("raw_class", "")).lower().strip() in {"fish", "reef fish"}
        )
        if track_cache is None and fish_count_s1 >= 6:
            dense_extra = self._collect_highres_proposals(
                enhanced_rgb, max_area_ratio=0.05, use_pf=True,
            )
            if dense_extra:
                proposals = _dedupe_proposals(proposals + dense_extra, post_classified=False)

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

        # Sparse / cavern single-frame tiny-target rescue:
        # When 640px full-frame returns 0 targets (or only 1 tiny <2% target), probe raw_rgb
        # at 960px + overlapping 2x2 tiles with prompted yoloe_seg so camouflaged/tiny fish are caught.
        img_area = max(1.0, float(enhanced_rgb.shape[0] * enhanced_rgb.shape[1]))
        max_verified_area = max(
            (((d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1])) / img_area for d in verified),
            default=0.0,
        )
        if track_cache is None and (len(verified) == 0 or (len(verified) == 1 and max_verified_area < 0.02)):
            rescue_dets = self._sparse_highres_rescue(
                raw_rgb if raw_rgb is not None else enhanced_rgb,
                classifier=classifier,
            )
            if rescue_dets:
                verified.extend(rescue_dets)

        # Drop whole-frame prompt-free background boxes (>86% area, e.g. 'summer evening' sky/water)
        # BEFORE limb filtering whenever tighter foreground targets (<=65% area) are already verified.
        has_tight_fg = any(
            ((d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1])) / img_area <= 0.65
            for d in verified
        )
        if has_tight_fg:
            verified = [
                d for d in verified
                if not (
                    d.get("source") == "yoloe_pf_seg"
                    and ((d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1])) / img_area > 0.86
                )
            ]

        # 3) Clean Post-Classification Refinement (NO legacy Sea Turtle overwrite!)
        verified = _filter_diver_limb_fragments(verified)
        verified = _dedupe_proposals(verified, post_classified=True, img_shape=enhanced_rgb.shape[:2])

        min_conf = float(getattr(config, "DETECTION_MIN_CONFIDENCE", 0.14))
        verified = [d for d in verified if float(d.get("confidence", 0.0)) >= min_conf]
        verified.sort(key=lambda x: float(x.get("confidence", 0.0)), reverse=True)

        engine_label = " + ".join(engine_parts) if engine_parts else "yoloe_v6"
        return verified[:55], engine_label

    def _collect_highres_proposals(
        self,
        probe_rgb: np.ndarray,
        *,
        max_area_ratio: float = 0.025,
        use_pf: bool = False,
    ) -> List[Dict[str, Any]]:
        """Collect 960px full-frame + 2x2 overlapping tile proposals without seam-clipped artifacts."""
        from detection.yoloe_detector import get_yoloe_pf_proposer, get_yoloe_segmenter

        yoloe = get_yoloe_segmenter()
        if yoloe is None:
            return []

        h, w = probe_rgb.shape[:2]
        img_area = max(1.0, float(h * w))
        allowed_raw = {
            "fish", "reef fish", "shark", "sea turtle", "octopus",
            "jellyfish", "squid", "crab", "lobster", "diver", "scuba diver", "naval mine",
        }
        candidates: List[Dict[str, Any]] = []

        # 1) Full-frame 960px prompted scan
        for p in yoloe.detect_and_segment(probe_rgb, imgsz=960):
            x1, y1, x2, y2 = [float(v) for v in p.get("bbox", [0, 0, 0, 0])]
            area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / img_area
            if str(p.get("raw_class", "")).lower().strip() in allowed_raw and area_ratio < max(0.12, max_area_ratio):
                p_copy = dict(p)
                p_copy["source"] = "yoloe_seg"
                p_copy["det_confidence"] = float(p.get("confidence", 0.25))
                candidates.append(p_copy)

        pf = get_yoloe_pf_proposer() if use_pf else None

        # 2) Overlapping 2x2 tile scan for small/crowded subjects
        windows = [
            (0, 0, int(w * 0.60), int(h * 0.60)),
            (int(w * 0.40), 0, w, int(h * 0.60)),
            (0, int(h * 0.40), int(w * 0.60), h),
            (int(w * 0.40), int(h * 0.40), w, h),
        ]
        for wx1, wy1, wx2, wy2 in windows:
            tile = probe_rgb[wy1:wy2, wx1:wx2]
            th, tw = tile.shape[:2]
            if th < 64 or tw < 64:
                continue
            tile_props = list(yoloe.detect_and_segment(tile, imgsz=640))
            if pf is not None:
                for pfp in pf.propose(tile, imgsz=640):
                    if str(pfp.get("raw_class", "")).lower().strip() in {"fish", "reef fish", "person", "diver", "scuba diver"}:
                        tile_props.append(pfp)
            for tp in tile_props:
                raw_low = str(tp.get("raw_class", "")).lower().strip()
                if raw_low not in allowed_raw and not (use_pf and raw_low == "person"):
                    continue
                bx1, by1, bx2, by2 = [float(v) for v in tp.get("bbox", [0, 0, 0, 0])]
                touch_seam = (
                    (wx1 > 0 and bx1 <= 2.0)
                    or (wy1 > 0 and by1 <= 2.0)
                    or (wx2 < w and bx2 >= tw - 2.0)
                    or (wy2 < h and by2 >= th - 2.0)
                )
                area_ratio = max(0.0, (bx2 - bx1) * (by2 - by1)) / img_area
                if touch_seam or area_ratio >= max_area_ratio:
                    continue
                gp = dict(tp)
                gp["bbox"] = [bx1 + wx1, by1 + wy1, bx2 + wx1, by2 + wy1]
                if tp.get("polygon"):
                    gp["polygon"] = [
                        [round((pt[0] * tw + wx1) / w, 5), round((pt[1] * th + wy1) / h, 5)]
                        for pt in tp["polygon"]
                    ]
                gp["source"] = tp.get("source") or "yoloe_seg"
                gp["det_confidence"] = float(tp.get("confidence", 0.25))
                candidates.append(gp)

        return _dedupe_proposals(candidates, post_classified=False) if candidates else []

    def _sparse_highres_rescue(
        self,
        probe_rgb: np.ndarray,
        *,
        classifier: Any = None,
    ) -> List[Dict[str, Any]]:
        """High-res 960px + 2x2 overlapping tile scan for sparse/cavern tiny targets."""
        deduped = self._collect_highres_proposals(probe_rgb, max_area_ratio=0.025, use_pf=False)
        if not deduped:
            return []
        if classifier is not None and classifier.is_ready:
            return classifier.classify_proposals(probe_rgb, deduped, track_cache=None)
        return deduped


_PIPELINE_SINGLETON: Optional[MarineDetectionPipeline] = None


def get_detection_pipeline() -> MarineDetectionPipeline:
    global _PIPELINE_SINGLETON
    if _PIPELINE_SINGLETON is None:
        _PIPELINE_SINGLETON = MarineDetectionPipeline()
    return _PIPELINE_SINGLETON
