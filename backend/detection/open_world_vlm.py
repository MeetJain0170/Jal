"""
detection/open_world_vlm.py — Tier 4 Open-World Zero-Shot VLM Crop Identification
& 1-Click Dynamic Taxonomy Expansion.

When Stage 1 localizes a high-confidence unknown underwater object that scores
ambiguously against local prototypes, this module can:
  1. Escalate ONLY that cropped region to Gemini 2.5 Flash (when GEMINI_API_KEY
     is configured) for zero-shot species / object identification.
  2. Persist any newly discovered or user-defined class into `detection/taxonomy.json`
     and hot-reload Stage-2 BioCLIP prototypes so JalDrishti recognizes it locally
     offline on every future frame.
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

import config

logger = logging.getLogger("JalOpenWorldVLM")
_TAXONOMY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "taxonomy.json")


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_") or "custom_target"


def identify_unknown_crop_vlm(
    img_rgb: np.ndarray,
    bbox: List[float],
    *,
    pad_ratio: float = 0.25,
) -> Dict[str, Any]:
    """
    Zero-shot open-world identification of an ambiguous underwater crop via
    Gemini 2.5 Flash (requires GEMINI_API_KEY). Returns structured JSON metadata.
    """
    api_key = getattr(config, "GEMINI_API_KEY", "")
    if not api_key:
        return {
            "success": False,
            "mode": "offline",
            "error": "GEMINI_API_KEY not set — open-world VLM escalation runs when API key is configured.",
        }
    if img_rgb is None or img_rgb.size == 0 or not bbox or len(bbox) < 4:
        return {"success": False, "error": "Invalid image or bbox"}

    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
    cx1 = max(0, int(x1 - bw * pad_ratio))
    cy1 = max(0, int(y1 - bh * pad_ratio))
    cx2 = min(w, int(x2 + bw * pad_ratio))
    cy2 = min(h, int(y2 + bh * pad_ratio))
    crop = Image.fromarray(img_rgb[cy1:cy2, cx1:cx2])
    crop.thumbnail((512, 512))

    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=90)
    img_bytes = buf.getvalue()

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        prompt = (
            "You are a marine biologist and subsea ROV specialist. Identify the primary underwater "
            "organism, debris, vessel, infrastructure, or object in this cropped image.\n"
            "Return ONLY valid JSON with keys: display_class (concise common name), "
            "scientific_name (Latin binomial if biological else short material/type), "
            "category (one of: Marine Life, Diver, Equipment, Marine Debris, Surface Vessel, Security Threat), "
            "group (one of: Pelagic & Apex Predators, Reef & Benthic Fauna, Invasive & Venomous Species, "
            "Marine Debris & Ghost Gear, Subsea Infrastructure & ROV/AUV, Maritime Security & UXO), "
            "iucn (LC/NT/VU/EN/CR/DD/N/A), risk (low/medium/high/critical), habitat (reef/pelagic/benthic/wreck/industrial/deep), "
            "confidence (0.0-1.0), visual_evidence (1 short sentence)."
        )
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                prompt,
            ],
        )
        raw = (resp.text or "").strip().strip("`")
        if raw.startswith("json"):
            raw = raw[4:].strip()
        parsed = json.loads(raw)
        parsed["slug"] = _slugify(parsed.get("display_class", ""))
        return {"success": True, "mode": "gemini_vlm", "discovery": parsed}
    except Exception as exc:
        logger.warning("Open-world VLM crop identification failed: %s", exc)
        return {"success": False, "error": str(exc)}


def add_class_to_taxonomy(
    display_class: str,
    *,
    scientific_name: str = "",
    category: str = "Marine Life",
    group: str = "Reef & Benthic Fauna",
    iucn: str = "N/A",
    risk: str = "low",
    habitat: str = "reef",
) -> Dict[str, Any]:
    """
    Append a new marine species or subsea object to `detection/taxonomy.json`,
    invalidate cached graph/taxonomy indices, and hot-reload Stage-2 BioCLIP prototypes.
    """
    disp = str(display_class or "").strip()
    if not disp or len(disp) > 80:
        return {"success": False, "error": "display_class is required (max 80 chars)"}

    valid_cats = {"Marine Life", "Diver", "Equipment", "Marine Debris", "Surface Vessel", "Security Threat"}
    cat = category if category in valid_cats else "Marine Life"
    slug = _slugify(disp)
    sci = str(scientific_name or "").strip() or (disp if cat == "Marine Life" else "Custom Subsea Target")

    with open(_TAXONOMY_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    classes: List[Dict[str, Any]] = data.get("classes", [])
    existing = next((c for c in classes if c.get("display_class", "").strip().lower() == disp.lower() or c.get("slug") == slug), None)
    already_exists = existing is not None
    if not already_exists:
        entry = {
            "slug": slug,
            "display_class": disp,
            "scientific_name": sci,
            "category": cat,
            "group": group or "Reef & Benthic Fauna",
            "iucn": (iucn or "N/A").upper(),
            "risk": (risk or "low").lower(),
            "habitat": (habitat or "reef").lower(),
        }
        classes.append(entry)
        data["classes"] = classes
        with open(_TAXONOMY_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    else:
        entry = existing

    # Hot-reload pipeline taxonomy index, LightRAG graph, and Stage-2 BioCLIP prototypes if loaded
    active_bio_count = None
    try:
        import detection.pipeline as dp
        dp._TAXONOMY_INDEX = None
    except Exception:
        pass
    try:
        import rag.graph_store as gs
        gs._GRAPH_CACHE = None
    except Exception:
        pass
    try:
        import detection.species_classifier as sc
        if sc._CLASSIFIER_SINGLETON is not None and sc._CLASSIFIER_SINGLETON.bioclip_model is not None:
            active_bio_count = sc._CLASSIFIER_SINGLETON.reload_taxonomy_prototypes()
    except Exception:
        pass

    return {
        "success": True,
        "already_exists": already_exists,
        "entry": entry,
        "total_taxonomy_classes": len(classes),
        "active_bioclip_species": active_bio_count,
    }
