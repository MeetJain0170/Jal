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

# Canonical underwater open-vocabulary prompt list (85+ targets + explicit distractors)
UNDERWATER_PROMPTS: List[str] = [
    # Humans / Subsea Infrastructure / ROVs
    "scuba diver", "diver", "person", "swimmer",
    "underwater rov", "autonomous underwater vehicle", "underwater survey grid",
    "subsea pipe", "subsea cable", "offshore platform piling", "buoy",
    "boat", "shipwreck",
    # Maritime Security & UXO
    "submarine", "naval mine", "torpedo", "unexploded ordnance",
    # Marine Debris & Submerged Objects
    "fishing net", "plastic bottle", "submerged tire", "metal can",
    "ship anchor", "underwater rope", "plastic trash debris", "barrel",
    # Marine Mammals
    "sea lion", "seal", "whale", "humpback whale", "blue whale", "orca",
    "dolphin", "manatee", "dugong",
    # Sharks, Rays & Reptiles
    "great white shark", "tiger shark", "bull shark", "hammerhead shark",
    "reef shark", "nurse shark", "whale shark", "shark",
    "manta ray", "eagle ray", "stingray", "sea turtle",
    # Pelagic, Reef & Venomous Fish
    "barracuda", "tuna", "trevally", "fish", "remora",
    "clownfish", "lionfish", "stonefish", "scorpionfish", "parrotfish",
    "angelfish", "butterflyfish", "grouper", "snapper", "pufferfish",
    "triggerfish", "seahorse", "flounder", "moray eel", "sea snake",
    # Invertebrates & Corals
    "jellyfish", "box jellyfish", "octopus", "cuttlefish", "squid", "nautilus",
    "crab", "lobster", "shrimp", "starfish", "crown of thorns starfish",
    "sea urchin", "sea cucumber", "nudibranch", "giant clam",
    "coral", "bleached coral", "sea anemone", "barrel sponge",
    # Explicit Background Distractors (silently rejected after matching!)
    "kelp", "seaweed", "underwater rock", "sunlight rays",
    "water bubbles", "sand seafloor", "dark cast shadow",
]

_DISTRACTOR_PROMPTS: List[str] = [
    "kelp", "seaweed", "underwater rock", "sunlight rays",
    "water bubbles", "sand seafloor", "dark cast shadow",
]

MISSION_PROMPT_PRESETS: Dict[str, List[str]] = {
    "all": UNDERWATER_PROMPTS,
    "reef_ecology": [
        "scuba diver", "reef shark", "manta ray", "eagle ray", "stingray", "sea turtle",
        "barracuda", "fish", "clownfish", "lionfish", "stonefish", "scorpionfish",
        "parrotfish", "angelfish", "butterflyfish", "grouper", "snapper", "pufferfish",
        "triggerfish", "seahorse", "moray eel", "sea snake", "jellyfish", "octopus",
        "cuttlefish", "squid", "crab", "lobster", "shrimp", "starfish",
        "crown of thorns starfish", "sea urchin", "nudibranch", "giant clam",
        "coral", "bleached coral", "sea anemone", "barrel sponge",
    ] + _DISTRACTOR_PROMPTS,
    "subsea_rov_infra": [
        "scuba diver", "diver", "underwater rov", "autonomous underwater vehicle",
        "underwater survey grid", "subsea pipe", "subsea cable", "offshore platform piling",
        "buoy", "shipwreck", "ship anchor", "underwater rope", "boat", "fish",
    ] + _DISTRACTOR_PROMPTS,
    "debris_pollution": [
        "fishing net", "plastic bottle", "submerged tire", "metal can",
        "ship anchor", "underwater rope", "plastic trash debris", "barrel",
        "shipwreck", "subsea pipe", "sea turtle", "fish", "crab", "scuba diver",
    ] + _DISTRACTOR_PROMPTS,
    "naval_defense": [
        "scuba diver", "diver", "submarine", "naval mine", "torpedo",
        "unexploded ordnance", "underwater rov", "autonomous underwater vehicle",
        "boat", "shipwreck", "buoy", "subsea cable", "great white shark", "shark",
    ] + _DISTRACTOR_PROMPTS,
}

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
    "dark cast shadow":                 ("Shadow", DISTRACTOR_SLUG, "Distractor"),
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
    "tiger shark":                      ("Tiger Shark", "shark", "Marine Life"),
    "reef shark":                       ("Reef Shark", "shark", "Marine Life"),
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
    "underwater rov":                   ("Subsea ROV", "rov", "Equipment"),
    "autonomous underwater vehicle":    ("Autonomous Underwater Vehicle", "auv", "Equipment"),
    "subsea cable":                     ("Subsea Fiber / Power Cable", "subsea_cable", "Equipment"),
    "offshore platform piling":         ("Offshore Platform Piling", "offshore_piling", "Equipment"),
    "buoy":                             ("Subsurface Buoy", "sensor_buoy", "Equipment"),
    "plastic bottle":                   ("Plastic Bottle Debris", "trash_plastic_bottle", "Marine Debris"),
    "submerged tire":                   ("Submerged Tire", "trash_tire", "Marine Debris"),
    "metal can":                        ("Metal Can / Drum", "trash_can", "Marine Debris"),
    "barrel":                           ("Metal Can / Drum", "trash_can", "Marine Debris"),
    "ship anchor":                      ("Ship Anchor", "anchor", "Marine Debris"),
    "unexploded ordnance":              ("Unexploded Ordnance (UXO)", "uxo_shell", "Security Threat"),
    "lionfish":                         ("Lionfish", "lionfish", "Marine Life"),
    "stonefish":                        ("Reef Stonefish", "stonefish", "Marine Life"),
    "scorpionfish":                     ("Scorpionfish", "scorpionfish", "Marine Life"),
    "clownfish":                        ("Clownfish", "clownfish", "Marine Life"),
    "seahorse":                         ("Seahorse", "seahorse", "Marine Life"),
    "cuttlefish":                       ("Cuttlefish", "cuttlefish", "Marine Life"),
    "nudibranch":                       ("Nudibranch", "nudibranch", "Marine Life"),
    "giant clam":                       ("Giant Clam", "giant_clam", "Marine Life"),
    "bleached coral":                   ("Bleached Coral", "bleached_coral", "Marine Life"),
    "crown of thorns starfish":         ("Crown-of-Thorns Starfish", "crown_of_thorns", "Marine Life"),
    "sea snake":                        ("Banded Sea Krait", "sea_snake", "Marine Life"),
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
    "summer evening", "drought", "landscape", "terrain", "desert", "field", "meadow",
    "wilderness", "ravine", "canyon", "peak", "mountain", "hill", "waistband",
    "pegleg", "snowflake", "gasmask", "cast", "shade",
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


def _mask_geometry_quality(poly_px: Optional[np.ndarray], bbox: List[float]) -> float:
    """
    RetinaRPN-inspired mask localization quality Q_mask in [0.40, 1.0].
    Measures polygon solidity (area / convex hull area) and bbox fill coherence
    so crisp animal silhouettes score high while jagged backscatter slivers score low.
    """
    if poly_px is None or len(poly_px) < 4:
        return 0.68
    pts = np.asarray(poly_px, dtype=np.float32).reshape(-1, 1, 2)
    area = float(cv2.contourArea(pts))
    if area <= 1.0:
        return 0.45
    hull = cv2.convexHull(pts)
    hull_area = max(1.0, float(cv2.contourArea(hull)))
    solidity = min(1.0, area / hull_area)

    bw = max(1.0, float(bbox[2] - bbox[0]))
    bh = max(1.0, float(bbox[3] - bbox[1]))
    extent = min(1.0, area / (bw * bh))
    # Healthy marine masks (fins/tails) naturally have extent ~0.28..0.85, solidity ~0.55..0.98
    extent_score = min(1.0, extent / 0.35) if extent < 0.35 else 1.0
    q = 0.65 * solidity + 0.35 * extent_score
    return float(max(0.40, min(1.0, q)))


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
        self._active_prompt_sig: str = ""
        self._custom_prompts_set: set = set()
        self._init_model()

    def set_dynamic_prompts(
        self,
        *,
        preset: str = "all",
        custom_prompts: Optional[List[str]] = None,
    ) -> List[str]:
        """
        Dynamically switch YOLOE open-vocabulary classes to a Mission Preset and/or
        user-typed custom targets (e.g. 'sunken anchor', 'yellow ROV', 'seahorse').
        Cached by prompt signature so unchanged calls are O(1).
        """
        if self.model is None or self.is_prompt_free:
            return []
        base = list(MISSION_PROMPT_PRESETS.get((preset or "all").strip().lower(), UNDERWATER_PROMPTS))
        extras = [p.strip().lower() for p in (custom_prompts or []) if p and p.strip()]
        self._custom_prompts_set = set(extras)
        merged: List[str] = []
        seen = set()
        for p in extras + base:
            if p not in seen:
                seen.add(p)
                merged.append(p)
        sig = "|".join(merged)
        if sig == self._active_prompt_sig:
            return merged
        try:
            try:
                self.model.set_classes(merged, self.model.get_text_pe(merged))
            except TypeError:
                self.model.set_classes(merged)
            self._active_prompt_sig = sig
            logger.info("Updated YOLOE dynamic prompts: preset=%s, custom=%d, total=%d", preset, len(extras), len(merged))
        except Exception as exc:
            logger.warning("Dynamic YOLOE prompt update failed (%s)", exc)
        return merged

    def _init_model(self) -> None:
        from ultralytics import YOLOE

        try:
            m = YOLOE(self.weights)
            if not self.is_prompt_free:
                try:
                    m.set_classes(UNDERWATER_PROMPTS, m.get_text_pe(UNDERWATER_PROMPTS))
                except TypeError:
                    m.set_classes(UNDERWATER_PROMPTS)
                self._active_prompt_sig = "|".join(UNDERWATER_PROMPTS)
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

    def detect_and_segment(self, img_rgb: np.ndarray, *, imgsz: Optional[int] = None) -> List[Dict[str, Any]]:
        if self.model is None or img_rgb is None or img_rgb.size == 0:
            return []

        img_h, img_w = img_rgb.shape[:2]
        img_area = max(1.0, float(img_h * img_w))
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        results = self.model.predict(
            img_bgr,
            conf=self.conf,
            iou=0.55,
            imgsz=int(imgsz or self.imgsz),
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
            is_custom_match = raw_label.lower() in self._custom_prompts_set
            custom_unmapped = False
            if mapped is None:
                if is_custom_match:
                    disp_cls = raw_label.title()
                    slug = raw_label.lower().replace(" ", "_")
                    category = "Object"
                    custom_unmapped = True
                else:
                    continue
            else:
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
            raw_poly_px = masks_xy[i] if (masks_xy is not None and i < len(masks_xy) and len(masks_xy[i]) >= 4) else None
            if raw_poly_px is not None:
                poly = _mask_poly_to_smooth_norm(raw_poly_px, bbox, img_w, img_h)
            else:
                poly = _smooth_ellipse_polygon(x1, y1, x2, y2, img_w, img_h)
                mask_source = "yoloe_bbox_spline"

            mask_q = _mask_geometry_quality(raw_poly_px, bbox)
            stage1_prior = float(np.sqrt(max(1e-4, conf * mask_q)))

            detections.append({
                "class": slug,
                "display_class": disp_cls,
                "raw_class": raw_label,
                "category": category,
                "confidence": round(conf, 4),
                "det_confidence": round(conf, 4),
                "mask_quality": round(mask_q, 4),
                "stage1_prior": round(stage1_prior, 4),
                "bbox": bbox,
                "polygon": poly,
                "center": [
                    round(max(0.0, min(1.0, ((x1 + x2) * 0.5) / img_w)), 4),
                    round(max(0.0, min(1.0, ((y1 + y2) * 0.5) / img_h)), 4),
                ],
                "source": "yoloe_custom_prompt" if is_custom_match else "yoloe_seg",
                "custom_prompt_match": is_custom_match,
                "custom_unmapped": custom_unmapped,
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

    def propose(self, img_rgb: np.ndarray, *, imgsz: Optional[int] = None) -> List[Dict[str, Any]]:
        if self.model is None or img_rgb is None or img_rgb.size == 0:
            return []

        img_h, img_w = img_rgb.shape[:2]
        img_area = max(1.0, float(img_h * img_w))
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        results = self.model.predict(
            img_bgr,
            conf=self.conf,
            iou=0.58,
            imgsz=int(imgsz or self.imgsz),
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

            # Map if known, else preserve exact 4,585-class open-world PF semantic label
            # for Stage-2 Helmholtz OOD + Zero-Shot Cross-Modal Ocean Atlas RAG Discovery!
            mapped = _map_yoloe_label(raw_label)
            open_world_cand = False
            if mapped is not None:
                disp_cls, slug, category = mapped
                if slug == DISTRACTOR_SLUG:
                    continue
            else:
                open_world_cand = True
                disp_cls = raw_label.replace("_", " ").strip().title() or "Open-World Contact"
                slug = raw_label.lower().strip().replace(" ", "_") or "open_world_contact"
                category = "Object"

            bbox = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
            poly = None
            mask_source = "yoloe_pf_pixel_mask"
            raw_poly_px = masks_xy[i] if (masks_xy is not None and i < len(masks_xy) and len(masks_xy[i]) >= 4) else None
            if raw_poly_px is not None:
                poly = _mask_poly_to_smooth_norm(raw_poly_px, bbox, img_w, img_h)
            else:
                poly = _smooth_ellipse_polygon(x1, y1, x2, y2, img_w, img_h)
                mask_source = "yoloe_pf_bbox_spline"

            mask_q = _mask_geometry_quality(raw_poly_px, bbox)
            stage1_prior = float(np.sqrt(max(1e-4, conf * mask_q)))

            proposals.append({
                "class": slug,
                "display_class": disp_cls,
                "raw_class": raw_label,
                "pf_raw_label": raw_label,
                "open_world_candidate": open_world_cand,
                "category": category,
                "confidence": round(conf, 4),
                "det_confidence": round(conf, 4),
                "mask_quality": round(mask_q, 4),
                "stage1_prior": round(stage1_prior, 4),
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


class FathomNetMegalodonProposer:
    """
    Optional MBARI FathomNet/megalodon-2024-yolov11 universal marine foreground
    proposer (300k+ underwater ROV localizations). Activated only when
    ENABLE_FATHOMNET_PROPOSER=true.
    """

    def __init__(self, weights_path: Optional[str] = None, conf: float = 0.20, imgsz: int = 640):
        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO

        if not weights_path or not os.path.exists(weights_path):
            repo_id = getattr(config, "FATHOMNET_REPO_ID", "FathomNet/megalodon-2024-yolov11")
            filename = getattr(config, "FATHOMNET_WEIGHTS_FILE", "mbari-megalodon-yolo11x.pt")
            try:
                weights_path = hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True)
            except Exception:
                weights_path = hf_hub_download(repo_id=repo_id, filename=filename)
        self.weights = weights_path
        self.conf = conf
        self.imgsz = imgsz
        self.model = YOLO(weights_path)
        logger.info("Loaded FathomNet Megalodon proposer: %s", weights_path)

    def propose(self, img_rgb: np.ndarray, *, imgsz: Optional[int] = None) -> List[Dict[str, Any]]:
        if self.model is None or img_rgb is None or img_rgb.size == 0:
            return []
        from detection.contour_extractor import _extract_roi_polygon

        img_h, img_w = img_rgb.shape[:2]
        img_area = max(1.0, float(img_h * img_w))
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        results = self.model.predict(img_bgr, conf=self.conf, iou=0.55, imgsz=int(imgsz or self.imgsz), verbose=False)
        if not results or results[0].boxes is None:
            return []
        boxes = results[0].boxes
        out: List[Dict[str, Any]] = []
        for i in range(len(boxes)):
            conf = float(boxes.conf[i].item())
            x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[i].tolist()]
            area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / img_area
            # Drop giant >72% baitball swarm wrappers so individual schooling fish stay intact
            if area_ratio < 0.001 or area_ratio > 0.72:
                continue
            bbox = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
            poly = _extract_roi_polygon(img_rgb, bbox, img_w, img_h)
            out.append({
                "class": "marine_fauna",
                "display_class": "Marine Fauna",
                "raw_class": "fathomnet_object",
                "category": "Marine Life",
                "confidence": round(conf, 4),
                "det_confidence": round(conf, 4),
                "mask_quality": 0.76,
                "stage1_prior": round(float(np.sqrt(max(1e-4, conf * 0.76))), 4),
                "bbox": bbox,
                "polygon": poly,
                "center": [
                    round(max(0.0, min(1.0, ((x1 + x2) * 0.5) / img_w)), 4),
                    round(max(0.0, min(1.0, ((y1 + y2) * 0.5) / img_h)), 4),
                ],
                "source": "fathomnet_megalodon",
                "mask_source": "fathomnet_grabcut_spline",
            })
        return out


_FATHOMNET_SINGLETON: Optional[FathomNetMegalodonProposer] = None
_FATHOMNET_FAILED = False


def get_fathomnet_proposer() -> Optional[FathomNetMegalodonProposer]:
    global _FATHOMNET_SINGLETON, _FATHOMNET_FAILED
    if _FATHOMNET_SINGLETON is not None:
        return _FATHOMNET_SINGLETON
    mode = getattr(config, "ENABLE_FATHOMNET_PROPOSER", "auto")
    if _FATHOMNET_FAILED or mode in (False, "false", "0", "no"):
        return None
    if mode == "auto" and getattr(config, "RUNTIME_PROFILE", "balanced") == "lite":
        return None
    try:
        weights_path = getattr(config, "FATHOMNET_WEIGHTS_PATH", "")
        if mode == "auto" and not (weights_path and os.path.exists(weights_path)):
            from huggingface_hub import hf_hub_download
            repo_id = getattr(config, "FATHOMNET_REPO_ID", "FathomNet/megalodon-2024-yolov11")
            filename = getattr(config, "FATHOMNET_WEIGHTS_FILE", "mbari-megalodon-yolo11x.pt")
            weights_path = hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True)
        _FATHOMNET_SINGLETON = FathomNetMegalodonProposer(
            weights_path=weights_path,
            imgsz=int(getattr(config, "YOLOE_IMG_SIZE", 640)),
        )
        return _FATHOMNET_SINGLETON
    except Exception as exc:
        logger.info("FathomNet Megalodon proposer skipped (%s).", exc)
        _FATHOMNET_FAILED = True
        return None


_CUSTOM_YOLO_SINGLETON = None
_CUSTOM_YOLO_CHECKED = False


def get_custom_underwater_yolo():
    """Load user fine-tuned underwater YOLO11-Seg checkpoint if exported by scripts/finetune_underwater_yolo.py."""
    global _CUSTOM_YOLO_SINGLETON, _CUSTOM_YOLO_CHECKED
    if _CUSTOM_YOLO_CHECKED:
        return _CUSTOM_YOLO_SINGLETON
    _CUSTOM_YOLO_CHECKED = True

    weights_path = getattr(config, "CUSTOM_UNDERWATER_YOLO", "")
    if weights_path and not os.path.exists(weights_path):
        url = getattr(config, "UNDERWATER_YOLO_URL", "")
        if url:
            from model_loader import ensure_checkpoint
            ensure_checkpoint(weights_path, url, label="underwater YOLO checkpoint")
    if not weights_path or not os.path.exists(weights_path):
        return None
    try:
        from ultralytics import YOLO
        _CUSTOM_YOLO_SINGLETON = YOLO(weights_path)
        logger.info("Loaded fine-tuned underwater YOLO checkpoint: %s", weights_path)
    except Exception as exc:
        logger.warning("Custom underwater YOLO skipped (%s).", exc)
        _CUSTOM_YOLO_SINGLETON = None
    return _CUSTOM_YOLO_SINGLETON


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
