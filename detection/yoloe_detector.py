"""
detection/yoloe_detector.py — Stage 1 High-Recall Pixel Mask Proposals powered
by Ultralytics YOLOE-11-Seg (Open-Vocabulary + Prompt-Free Safety Net).

v6 Upgrades:
- Expanded marine wildlife + apex predator + pinniped prompt list (sea lion,
  seal, whale shark, great white shark, hammerhead, orca, manatee, remora, etc.)
- Explicit background distractor prompts (kelp, seaweed, underwater rock,
  sunlight rays, water bubbles, sand seafloor) so YOLOE stops forcing kelp into
  Diver/Fish classes.
- Fixed close-up killer: large foreground animals/divers up to 97% of frame
  area are preserved (only whole-frame scenery/corals are dropped).
- Added YOLOEPromptFreeProposer (`yoloe-11s-seg-pf.pt`, 4,585 built-in classes)
  so extreme close-ups (e.g. a Sea Lion snout filling the lens) or unseen
  species always receive a pixel-exact mask for Stage 2 classification.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from detection.contour_extractor import _catmull_rom_closed, _smooth_ellipse_polygon

logger = logging.getLogger("JalYOLOE")

# Canonical underwater open-vocabulary prompt list (with explicit distractors)
UNDERWATER_PROMPTS: List[str] = [
    # Humans / Maritime Ops
    "scuba diver",
    "diver",
    "underwater survey grid",
    "boat",
    "submarine",
    "naval mine",
    "fishing net",
    "subsea pipe",
    "shipwreck",
    # Marine Mammals (previously missing sea lion / seal / orca / manatee!)
    "sea lion",
    "seal",
    "whale",
    "humpback whale",
    "orca",
    "dolphin",
    "manatee",
    # Sharks, Rays & Reptiles
    "great white shark",
    "whale shark",
    "shark",
    "sea turtle",
    "manta ray",
    "stingray",
    # Fish & Invertebrates
    "barracuda",
    "fish",
    "remora",
    "jellyfish",
    "octopus",
    "squid",
    "coral",
    "crab",
    "lobster",
    "starfish",
    "sea urchin",
    "moray eel",
    # Explicit Background Distractors (silently rejected after matching!)
    "kelp",
    "seaweed",
    "underwater rock",
    "sunlight rays",
    "water bubbles",
    "sand seafloor",
]

DISTRACTOR_SLUG = "__distractor__"

PROMPT_TAXONOMY: Dict[str, Tuple[str, str, str]] = {
    # Background distractors -> silently discarded before Stage 2
    "kelp":                             ("Kelp", DISTRACTOR_SLUG, "Distractor"),
    "seaweed":                          ("Seaweed", DISTRACTOR_SLUG, "Distractor"),
    "algae":                            ("Algae", DISTRACTOR_SLUG, "Distractor"),
    "underwater rock":                  ("Rock", DISTRACTOR_SLUG, "Distractor"),
    "rock":                             ("Rock", DISTRACTOR_SLUG, "Distractor"),
    "sunlight rays":                    ("Sunlight Rays", DISTRACTOR_SLUG, "Distractor"),
    "water bubbles":                    ("Water Bubbles", DISTRACTOR_SLUG, "Distractor"),
    "sand seafloor":                    ("Seafloor", DISTRACTOR_SLUG, "Distractor"),
    # Divers
    "scuba diver":                      ("Scuba Diver", "diver", "Diver"),
    "diver":                            ("Scuba Diver", "diver", "Diver"),
    "snorkeler":                        ("Scuba Diver", "diver", "Diver"),
    "person":                           ("Scuba Diver", "diver", "Diver"),
    "swimmer":                          ("Scuba Diver", "diver", "Diver"),
    # Marine Mammals
    "sea lion":                         ("Sea Lion", "sea_lion", "Marine Life"),
    "seal":                             ("Harbor Seal", "seal", "Marine Life"),
    "humpback whale":                   ("Humpback Whale", "whale", "Marine Life"),
    "whale":                            ("Humpback Whale", "whale", "Marine Life"),
    "orca":                             ("Orca", "orca", "Marine Life"),
    "dolphin":                          ("Bottlenose Dolphin", "dolphin", "Marine Life"),
    "manatee":                          ("Manatee", "manatee", "Marine Life"),
    # Sharks & Rays
    "great white shark":                ("Great White Shark", "shark", "Marine Life"),
    "whale shark":                      ("Whale Shark", "whale_shark", "Marine Life"),
    "hammerhead shark":                 ("Hammerhead Shark", "shark", "Marine Life"),
    "shark":                            ("Shark", "shark", "Marine Life"),
    "manta ray":                        ("Manta Ray", "ray", "Marine Life"),
    "stingray":                         ("Stingray", "ray", "Marine Life"),
    "ray":                              ("Manta Ray", "ray", "Marine Life"),
    # Reptiles & Fish
    "sea turtle":                       ("Sea Turtle", "sea_turtle", "Marine Life"),
    "turtle":                           ("Sea Turtle", "sea_turtle", "Marine Life"),
    "barracuda fish":                   ("Great Barracuda", "barracuda", "Marine Life"),
    "barracuda":                        ("Great Barracuda", "barracuda", "Marine Life"),
    "remora":                           ("Remora", "fish", "Marine Life"),
    "reef fish":                        ("Reef Fish", "fish", "Marine Life"),
    "fish":                             ("Reef Fish", "fish", "Marine Life"),
    "moray eel":                        ("Moray Eel", "eel", "Marine Life"),
    "eel":                              ("Moray Eel", "eel", "Marine Life"),
    # Invertebrates
    "jellyfish":                        ("Jellyfish", "jellyfish", "Marine Life"),
    "octopus":                          ("Octopus", "octopus", "Marine Life"),
    "squid":                            ("Squid", "squid", "Marine Life"),
    "coral reef":                       ("Coral", "coral", "Marine Life"),
    "coral":                            ("Coral", "coral", "Marine Life"),
    "crab":                             ("Crab", "crab", "Marine Life"),
    "lobster":                          ("Lobster", "lobster", "Marine Life"),
    "starfish":                         ("Starfish", "starfish", "Marine Life"),
    "sea urchin":                       ("Sea Urchin", "echinus", "Marine Life"),
    "sea cucumber":                     ("Sea Cucumber", "holothurian", "Marine Life"),
    # Equipment / Debris / Security / Vessels
    "underwater survey quadrat frame":  ("Survey Grid", "equipment", "Equipment"),
    "underwater survey grid":           ("Survey Grid", "equipment", "Equipment"),
    "grid":                             ("Survey Grid", "equipment", "Equipment"),
    "diving equipment":                 ("Diving Equipment", "equipment", "Equipment"),
    "fishing net":                      ("Fishing Net", "trash_net", "Marine Debris"),
    "net":                              ("Fishing Net", "trash_net", "Marine Debris"),
    "underwater rope":                  ("Rope", "trash_rope", "Marine Debris"),
    "rope":                             ("Rope", "trash_rope", "Marine Debris"),
    "subsea pipe":                      ("Subsea Pipe", "trash_pipe", "Marine Debris"),
    "pipe":                             ("Subsea Pipe", "trash_pipe", "Marine Debris"),
    "shipwreck":                        ("Shipwreck", "trash_wreckage", "Marine Debris"),
    "wreckage":                         ("Shipwreck", "trash_wreckage", "Marine Debris"),
    "plastic trash debris":             ("Marine Debris", "debris", "Marine Debris"),
    "plastic debris":                   ("Marine Debris", "debris", "Marine Debris"),
    "bottle":                           ("Marine Debris", "trash_bottle", "Marine Debris"),
    "military submarine":               ("Submarine", "submarine", "Security Threat"),
    "submarine":                        ("Submarine", "submarine", "Security Threat"),
    "spiked naval mine":                ("Naval Mine", "naval_mine", "Security Threat"),
    "naval mine":                       ("Naval Mine", "naval_mine", "Security Threat"),
    "torpedo":                          ("Torpedo", "torpedo", "Security Threat"),
    "surface boat":                     ("Surface Vessel", "boat", "Surface Vessel"),
    "boat":                             ("Surface Vessel", "boat", "Surface Vessel"),
    "ship":                             ("Surface Vessel", "ship", "Surface Vessel"),
}

# Scenery/background words from RAM++ 4,585-class prompt-free vocabulary to skip
_PF_BACKGROUND_TOKENS = {
    "water", "ocean", "sea", "sky", "lake", "river", "pond", "pool",
    "kelp", "seaweed", "algae", "plant", "leaf", "leaves", "foliage", "grass",
    "weed", "branch", "tree", "forest", "bush", "moss", "vine", "stem",
    "rock", "rocks", "stone", "stones", "boulder", "cliff", "cave", "cavern",
    "sand", "seafloor", "seabed", "ground", "floor", "surface", "soil", "mud",
    "wave", "waves", "ripple", "bubble", "bubbles", "foam", "splash", "current",
    "light", "sunlight", "sunbeam", "beam", "shadow", "reflection", "glare",
    "background", "wall", "cloud", "clouds", "fog", "mist", "haze", "horizon",
    "smoke", "dust", "underwater", "blue", "green", "dark", "blur",
    "eye", "nose", "mouth", "whisker", "fin", "tail", "tooth", "teeth", "hand",
    "arm", "leg", "foot", "head", "ear", "snout", "jaw", "eyebrow", "chin",
    "watermark", "overlay", "stamp", "signature", "logo", "text", "label",
    "caption", "banner", "billboard", "plaque", "sign", "blog", "poster",
    "screenshot", "frame", "border", "morning", "evening", "sunset", "sunrise",
    "ravine", "canyon", "peak", "mountain", "hill", "waistband", "pegleg",
    "snowflake", "gasmask",
}


def _map_yoloe_label(raw_name: str) -> Optional[Tuple[str, str, str]]:
    key = (raw_name or "").lower().strip().replace("_", " ")
    if key in PROMPT_TAXONOMY:
        return PROMPT_TAXONOMY[key]
    for k, val in PROMPT_TAXONOMY.items():
        if k in key:
            return val
    return None


def _is_pf_background_label(raw_name: str) -> bool:
    low = (raw_name or "").lower().strip().replace("_", " ")
    if not low:
        return True
    if low in _PF_BACKGROUND_TOKENS:
        return True
    tokens = set(low.split())
    # Skip pure scenery phrases (e.g. "sea water", "ocean surface", "green seaweed")
    if tokens and tokens.issubset(_PF_BACKGROUND_TOKENS | {"of", "the", "in", "on", "a", "an", "under", "deep"}):
        return True
    if any(t in tokens for t in ("kelp", "seaweed", "algae", "bubble", "bubbles", "sunlight", "sunbeam", "shadow", "reflection", "sand", "seafloor", "seabed")):
        return True
    return False


def _mask_poly_to_smooth_norm(
    poly_px: np.ndarray,
    bbox: List[float],
    img_w: int,
    img_h: int,
) -> List[List[float]]:
    """Convert raw YOLOE pixel mask contour into a clean, smooth normalized polygon."""
    if poly_px is None or len(poly_px) < 4:
        return _smooth_ellipse_polygon(bbox[0], bbox[1], bbox[2], bbox[3], img_w, img_h)

    pts = np.asarray(poly_px, dtype=np.float32).reshape(-1, 2)
    peri = cv2.arcLength(pts.reshape(-1, 1, 2), True)
    approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2), max(1.5, 0.008 * peri), True).reshape(-1, 2)
    if len(approx) < 4:
        approx = pts

    # Cap control points before Catmull-Rom smoothing
    if len(approx) > 28:
        idx = np.linspace(0, len(approx) - 1, 28, dtype=int)
        approx = approx[idx]

    smooth = _catmull_rom_closed(approx.astype(np.float32), samples_per_seg=2)
    out: List[List[float]] = []
    for p in smooth:
        out.append([
            round(max(0.0, min(1.0, float(p[0]) / img_w)), 4),
            round(max(0.0, min(1.0, float(p[1]) / img_h)), 4),
        ])
    return out


class YOLOEMaritimeSegmenter:
    """Open-vocabulary underwater detector + pixel-exact instance segmenter."""

    def __init__(self, weights: str = "yoloe-11m-seg.pt", conf: float = 0.16, imgsz: int = 640):
        self.weights = weights
        self.conf = conf
        self.imgsz = imgsz
        self.model = None
        self.is_prompt_free = "-pf" in os.path.basename(weights).lower()
        self._init_model()

    def _init_model(self) -> None:
        from ultralytics import YOLOE

        try:
            m = YOLOE(self.weights)
            if not self.is_prompt_free:
                try:
                    m.set_classes(UNDERWATER_PROMPTS, m.get_text_pe(UNDERWATER_PROMPTS))
                except TypeError:
                    m.set_classes(UNDERWATER_PROMPTS)
            self.model = m
            logger.info("Loaded YOLOE open-vocab segmenter: %s (prompt_free=%s)", self.weights, self.is_prompt_free)
        except Exception as exc:
            if not self.is_prompt_free:
                pf_weights = self.weights.replace("-seg.pt", "-seg-pf.pt")
                logger.warning("Text-prompted YOLOE failed (%s); trying prompt-free %s", exc, pf_weights)
                m = YOLOE(pf_weights)
                self.model = m
                self.weights = pf_weights
                self.is_prompt_free = True
                logger.info("Loaded prompt-free YOLOE segmenter: %s", pf_weights)
            else:
                raise

    def detect_and_segment(self, img_rgb: np.ndarray) -> List[Dict[str, Any]]:
        if self.model is None or img_rgb is None or img_rgb.size == 0:
            return []

        img_h, img_w = img_rgb.shape[:2]
        img_area = max(1.0, float(img_h * img_w))
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        results = self.model.predict(
            img_bgr,
            conf=self.conf,
            iou=0.45,
            imgsz=self.imgsz,
            retina_masks=True,
            verbose=False,
        )
        if not results:
            return []

        res = results[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []

        masks_xy = res.masks.xy if (res.masks is not None and hasattr(res.masks, "xy")) else None
        names = res.names or {}

        detections: List[Dict[str, Any]] = []
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            raw_label = str(names.get(cls_id, "")).strip()
            mapped = _map_yoloe_label(raw_label)
            if mapped is None:
                continue

            disp_cls, slug, category = mapped
            # Explicitly drop matched background distractors (kelp, rock, bubbles, sunlight)
            if slug == DISTRACTOR_SLUG:
                continue

            conf = float(boxes.conf[i].item())
            x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[i].tolist()]
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            area_ratio = (bw * bh) / img_area

            # Only block whole-frame background scenery (coral/reef); ALLOW close-up animals & divers!
            if slug == "coral" and area_ratio > 0.65:
                continue
            if area_ratio > 0.97 or area_ratio < 0.0004:
                continue

            bbox = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
            poly = None
            mask_source = "yoloe_pixel_mask"
            if masks_xy is not None and i < len(masks_xy) and len(masks_xy[i]) >= 4:
                poly = _mask_poly_to_smooth_norm(masks_xy[i], bbox, img_w, img_h)
            else:
                poly = _smooth_ellipse_polygon(x1, y1, x2, y2, img_w, img_h)
                mask_source = "yoloe_bbox_spline"

            detections.append({
                "class": slug,
                "display_class": disp_cls,
                "raw_class": raw_label,
                "category": category,
                "confidence": round(conf, 4),
                "det_confidence": round(conf, 4),
                "bbox": bbox,
                "polygon": poly,
                "center": [
                    round(max(0.0, min(1.0, ((x1 + x2) * 0.5) / img_w)), 4),
                    round(max(0.0, min(1.0, ((y1 + y2) * 0.5) / img_h)), 4),
                ],
                "source": "yoloe_seg",
                "mask_source": mask_source,
            })

        return detections


class YOLOEPromptFreeProposer:
    """
    Lightweight Prompt-Free YOLOE-11s-Seg-PF safety net (4,585 built-in classes).
    Guarantees foreground proposals + pixel masks even on extreme close-ups
    (like a Sea Lion face filling 80% of the frame) or unusual species that
    text-prompted MobileCLIP misses. All proposals are verified by Stage 2
    SigLIP-2 + BioCLIP so background objects are cleanly dropped.
    """

    def __init__(self, weights: str = "yoloe-11s-seg-pf.pt", conf: float = 0.16, imgsz: int = 640):
        self.weights = weights
        self.conf = conf
        self.imgsz = imgsz
        from ultralytics import YOLOE

        self.model = YOLOE(self.weights)
        logger.info("Loaded YOLOE prompt-free proposer: %s", self.weights)

    def propose(self, img_rgb: np.ndarray) -> List[Dict[str, Any]]:
        if self.model is None or img_rgb is None or img_rgb.size == 0:
            return []

        img_h, img_w = img_rgb.shape[:2]
        img_area = max(1.0, float(img_h * img_w))
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        results = self.model.predict(
            img_bgr,
            conf=self.conf,
            iou=0.50,
            imgsz=self.imgsz,
            retina_masks=True,
            verbose=False,
        )
        if not results:
            return []

        res = results[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []

        masks_xy = res.masks.xy if (res.masks is not None and hasattr(res.masks, "xy")) else None
        names = res.names or {}

        proposals: List[Dict[str, Any]] = []
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            raw_label = str(names.get(cls_id, "")).strip()
            if _is_pf_background_label(raw_label):
                continue

            conf = float(boxes.conf[i].item())
            x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[i].tolist()]
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            area_ratio = (bw * bh) / img_area

            if area_ratio < 0.0012 or area_ratio > 0.98:
                continue

            # Map if known, else mark as tentative foreground subject for Stage 2 classifier
            mapped = _map_yoloe_label(raw_label)
            if mapped is not None:
                disp_cls, slug, category = mapped
                if slug == DISTRACTOR_SLUG:
                    continue
            else:
                disp_cls = "Marine Fauna"
                slug = "marine_fauna"
                category = "Marine Life"

            bbox = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
            poly = None
            mask_source = "yoloe_pf_pixel_mask"
            if masks_xy is not None and i < len(masks_xy) and len(masks_xy[i]) >= 4:
                poly = _mask_poly_to_smooth_norm(masks_xy[i], bbox, img_w, img_h)
            else:
                poly = _smooth_ellipse_polygon(x1, y1, x2, y2, img_w, img_h)
                mask_source = "yoloe_pf_bbox_spline"

            proposals.append({
                "class": slug,
                "display_class": disp_cls,
                "raw_class": raw_label,
                "category": category,
                "confidence": round(conf, 4),
                "det_confidence": round(conf, 4),
                "bbox": bbox,
                "polygon": poly,
                "center": [
                    round(max(0.0, min(1.0, ((x1 + x2) * 0.5) / img_w)), 4),
                    round(max(0.0, min(1.0, ((y1 + y2) * 0.5) / img_h)), 4),
                ],
                "source": "yoloe_pf_seg",
                "mask_source": mask_source,
            })

        return proposals


_YOLOE_SINGLETON: Optional[YOLOEMaritimeSegmenter] = None
_YOLOE_FAILED = False

_YOLOE_PF_SINGLETON: Optional[YOLOEPromptFreeProposer] = None
_YOLOE_PF_FAILED = False


def get_yoloe_segmenter() -> Optional[YOLOEMaritimeSegmenter]:
    global _YOLOE_SINGLETON, _YOLOE_FAILED
    if _YOLOE_SINGLETON is not None:
        return _YOLOE_SINGLETON
    if _YOLOE_FAILED or not getattr(config, "ENABLE_YOLOE_SEGMENTER", True):
        return None

    weights = getattr(config, "YOLOE_WEIGHTS", "yoloe-11m-seg.pt")
    conf = float(getattr(config, "YOLOE_CONF_THRESH", 0.18))
    imgsz = int(getattr(config, "YOLOE_IMG_SIZE", 640))
    try:
        _YOLOE_SINGLETON = YOLOEMaritimeSegmenter(weights=weights, conf=conf, imgsz=imgsz)
        return _YOLOE_SINGLETON
    except Exception as exc:
        logger.warning("YOLOE segmenter unavailable (%s); falling back to HybridDetector.", exc)
        _YOLOE_FAILED = True
        return None


def get_yoloe_pf_proposer() -> Optional[YOLOEPromptFreeProposer]:
    global _YOLOE_PF_SINGLETON, _YOLOE_PF_FAILED
    if _YOLOE_PF_SINGLETON is not None:
        return _YOLOE_PF_SINGLETON
    if _YOLOE_PF_FAILED or not getattr(config, "ENABLE_YOLOE_PROMPT_FREE", True):
        return None

    weights = getattr(config, "YOLOE_PF_WEIGHTS", "yoloe-11s-seg-pf.pt")
    conf = float(getattr(config, "YOLOE_PF_CONF_THRESH", 0.16))
    imgsz = int(getattr(config, "YOLOE_IMG_SIZE", 640))
    try:
        _YOLOE_PF_SINGLETON = YOLOEPromptFreeProposer(weights=weights, conf=conf, imgsz=imgsz)
        return _YOLOE_PF_SINGLETON
    except Exception as exc:
        logger.warning("YOLOE prompt-free proposer unavailable (%s).", exc)
        _YOLOE_PF_FAILED = True
        return None
