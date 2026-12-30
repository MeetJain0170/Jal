"""
analysis/threat_analysis.py — JalDrishti v9 3-Axis Dynamic Risk & 3D Metric Threat Engine.

Replaces static closed-set threat lookup tables with a dynamic, detection-coupled
3-Axis Risk & Priority Scorer grounded in:
  1. True 3D metric distance (`distance_m`) + physical size (`estimated_size_m`)
     from shared Beer-Lambert Depth Geometry (falling back to 2D bbox proximity if absent).
  2. Dynamic Ocean Atlas RAG `hazard_profile` (`security`, `safety`, `ecological`)
     so even brand-new RAG-discovered organisms, vents, leaks, or naval ordnance
     score accurately without being hardcoded.
  3. Three cleanly separated operational axes (matching Anduril Lattice / NATO MCM
     + NOAA ecological monitoring standards):
       - `security_score`   (0-100): Naval Mines, UXO, Submarines, SDVs, Sonobuoys, Armed Divers
       - `safety_score`     (0-100): Diver/ROV 3D standoff to Apex Sharks, Venomous Fauna,
                                     Hydrothermal Vents, Hydrocarbon Leaks, Ghost Nets, Turbidity
       - `ecological_score` (0-100): IUCN CR/EN/VU wildlife, Invasive Outbreaks, Bleaching,
                                     Pollution, Rare Deep-Sea Discoveries
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from rag.ocean_atlas import get_ocean_atlas

DIVER_CLASSES = {"person", "diver", "scuba diver", "human", "freediver", "commercial diver", "commercial saturation diver"}

SECURITY_CLASSES = {
    "mine", "naval mine", "naval_mine", "submersible", "submarine", "torpedo",
    "weapon", "hull_damage", "hull damage", "explosive", "suspicious package",
    "uxo_shell", "limpet_mine", "combat_diver", "sonar_array", "unauthorized_uuv",
}


def _metric_range_multiplier(det: Dict[str, Any], img_w: int = 640, img_h: int = 480) -> float:
    """
    True 3D metric standoff multiplier in [0.55 .. 1.55]:
      - <= 3.0m away -> 1.45x - 1.55x (immediate close-range contact)
      - 3.0m .. 8.0m -> 1.05x - 1.45x (mid-field operational contact)
      - > 12.0m away -> 0.65x - 0.90x (distant perimeter contact)
    Falls back cleanly to 2D bbox area ratio when depth_m is unavailable.
    """
    dist_m = det.get("distance_m")
    if dist_m is not None:
        d = max(0.5, float(dist_m))
        if d <= 3.0:
            return 1.50
        if d <= 6.0:
            return 1.25
        if d <= 12.0:
            return 1.00
        return 0.72
    bbox = det.get("bbox") or []
    if len(bbox) >= 4:
        area = abs((float(bbox[2]) - float(bbox[0])) * (float(bbox[3]) - float(bbox[1])))
        ratio = area / max(1.0, float(img_w * img_h))
        return 0.75 + min(0.75, ratio * 4.0)
    return 1.0


def _resolve_hazard_profile(det: Dict[str, Any]) -> Dict[str, float]:
    """Resolve 3-axis hazard profile dynamically from detection payload -> Ocean Atlas RAG -> category priors."""
    hp = det.get("hazard_profile")
    if isinstance(hp, dict) and {"security", "safety", "ecological"} <= set(hp.keys()):
        return {
            "security": float(hp["security"]),
            "safety": float(hp["safety"]),
            "ecological": float(hp["ecological"]),
        }

    atlas = get_ocean_atlas()
    disp = str(det.get("display_class") or "").strip()
    cls = str(det.get("class") or "").strip()
    entry = atlas.lookup(disp) or atlas.lookup(cls)
    if entry and isinstance(entry.get("hazard_profile"), dict):
        ehp = entry["hazard_profile"]
        return {
            "security": float(ehp.get("security", 0.0)),
            "safety": float(ehp.get("safety", 4.0)),
            "ecological": float(ehp.get("ecological", 15.0)),
        }

    # Semantic & category fallback (never drops unknown hazards!)
    text = f"{disp} {cls} {det.get('category', '')} {det.get('taxonomy_group', '')}".lower()
    cat = str(det.get("category") or "Object").lower()
    iucn = str(det.get("iucn_status") or "N/A").upper()

    sec, saf, eco = 0.0, 2.0, 12.0
    if cat == "security threat" or any(k in text for k in ("mine", "uxo", "torpedo", "submarine", "explosive", "weapon", "limpet", "sonobuoy")):
        sec, saf, eco = 88.0, 80.0, 10.0
    elif cat == "diver" or cls.lower() in DIVER_CLASSES:
        sec, saf, eco = 6.0, 14.0, 0.0
    elif any(k in text for k in ("great white", "tiger shark", "bull shark", "oceanic whitetip", "mako", "crocodile")):
        sec, saf, eco = 0.0, 56.0, 48.0
    elif "shark" in text and "whale shark" not in text:
        sec, saf, eco = 0.0, 36.0, 45.0
    elif any(k in text for k in ("box jellyfish", "blue-ringed", "stonefish", "lionfish", "scorpionfish", "sea krait", "sea snake", "cone snail", "venomous")):
        sec, saf, eco = 0.0, 52.0, 55.0
    elif any(k in text for k in ("barracuda", "moray", "stingray", "triggerfish")):
        sec, saf, eco = 0.0, 18.0, 20.0
    elif any(k in text for k in ("leak", "plume", "oil", "hydrocarbon", "vent")):
        sec, saf, eco = 18.0, 55.0, 88.0
    elif any(k in text for k in ("net", "longline", "rope", "wreck", "ghost")):
        sec, saf, eco = 2.0, 22.0, 62.0
    elif cat == "marine debris":
        sec, saf, eco = 0.0, 8.0, 45.0
    elif cat == "surface vessel":
        sec, saf, eco = 14.0, 24.0, 10.0
    elif cat == "equipment":
        sec, saf, eco = 4.0, 10.0, 5.0

    if iucn == "CR":
        eco = max(eco, 88.0)
    elif iucn == "EN":
        eco = max(eco, 74.0)
    elif iucn == "VU":
        eco = max(eco, 55.0)
    return {"security": sec, "safety": saf, "ecological": eco}


def compute_threat_score(
    detections: List[Dict[str, Any]],
    turbidity_index: float = 0.0,
    img_w: int = 640,
    img_h: int = 480,
) -> Dict[str, Any]:
    """
    Compute 3-Axis Dynamic Risk & Priority telemetry + calibrated overall operational alert.
    """
    if not detections:
        return {
            "threat_score": 0.0,
            "alert_level": "Green",
            "security_objects": 0,
            "axes": {"security": 0.0, "safety": 0.0, "ecological": 0.0},
            "breakdown": {"detection_score": 0.0, "proximity_bonus": 0.0, "visibility_penalty": 0.0},
            "recommendations": ["Continue routine monitoring."],
        }

    divers = [
        d for d in detections
        if str(d.get("category", "")).lower() == "diver"
        or str(d.get("class", "")).lower() in DIVER_CLASSES
    ]
    has_diver = len(divers) > 0
    has_weapon = any(
        any(k in f"{d.get('display_class', '')} {d.get('class', '')}".lower() for k in ("weapon", "knife", "torpedo", "explosive", "limpet"))
        for d in detections
    )

    sec_peak, sec_acc = 0.0, 0.0
    saf_peak, saf_acc = 0.0, 0.0
    eco_peak, eco_acc = 0.0, 0.0
    security_count = 0
    venomous_found: List[str] = []
    predatory_sharks: List[Dict[str, Any]] = []
    rag_discoveries: List[str] = []

    for d in detections:
        conf = max(0.35, min(0.99, float(d.get("confidence", 0.5))))
        rng_mult = _metric_range_multiplier(d, img_w, img_h)
        hp = _resolve_hazard_profile(d)

        disp = str(d.get("display_class") or d.get("class") or "Target")
        low = f"{disp} {d.get('class', '')} {d.get('taxonomy_group', '')}".lower()

        if d.get("rag_discovery"):
            rag_discoveries.append(disp)
        if str(d.get("category", "")).lower() == "security threat" or hp["security"] >= 60.0:
            security_count += 1
        if "shark" in low and "whale shark" not in low:
            predatory_sharks.append(d)
        if any(k in low for k in ("lionfish", "stonefish", "scorpionfish", "blue-ringed", "box jellyfish", "sea krait", "cone snail", "venomous")):
            venomous_found.append(disp)

        s_sec = hp["security"] * conf * rng_mult
        s_saf = hp["safety"] * conf * rng_mult
        s_eco = hp["ecological"] * conf

        if has_weapon and (str(d.get("category", "")).lower() == "diver" or str(d.get("class", "")).lower() in DIVER_CLASSES):
            s_sec = max(s_sec, 65.0 * conf)

        sec_peak = max(sec_peak, s_sec)
        sec_acc += s_sec * 0.25
        saf_peak = max(saf_peak, s_saf)
        saf_acc += s_saf * 0.22
        eco_peak = max(eco_peak, s_eco)
        eco_acc += s_eco * 0.18

    # True 3D Standoff Escalation: Diver co-occurring with Apex Shark or Ordnance in close metric range
    standoff_bonus = 0.0
    close_standoff_msg: Optional[str] = None
    if has_diver and (predatory_sharks or security_count > 0):
        hazards = predatory_sharks + [d for d in detections if str(d.get("category", "")).lower() == "security threat"]
        min_delta: Optional[float] = None
        for dv in divers:
            for hz in hazards:
                if dv.get("distance_m") is not None and hz.get("distance_m") is not None:
                    delta = abs(float(dv["distance_m"]) - float(hz["distance_m"]))
                    min_delta = delta if min_delta is None else min(min_delta, delta)
        if min_delta is not None and min_delta <= 4.5:
            standoff_bonus = 24.0
            close_standoff_msg = f"3D standoff alert: diver within ~{min_delta:.1f}m depth plane of high-risk contact."
        else:
            standoff_bonus = 14.0

    vis_penalty = round(max(0.0, min(12.0, float(turbidity_index) * 10.0)), 2)

    security_score = round(min(100.0, sec_peak + max(0.0, sec_acc - sec_peak * 0.25) + (standoff_bonus if security_count > 0 else 0.0)), 1)
    safety_score = round(min(100.0, saf_peak + max(0.0, saf_acc - saf_peak * 0.22) + standoff_bonus + (vis_penalty if (has_diver or saf_peak >= 18.0) else 0.0)), 1)
    ecological_score = round(min(100.0, eco_peak + max(0.0, eco_acc - eco_peak * 0.18)), 1)

    # Overall operational threat combines Security/MCM + Diver/ROV Safety (never inflated by harmless fish/turtles!)
    operational = max(security_score, safety_score * 0.90)
    if security_score == 0.0 and safety_score < 14.0:
        operational = min(14.0, safety_score + (vis_penalty * 0.35 if has_diver else 0.0))
    threat_score = round(min(100.0, max(0.0, operational)), 1)

    recommendations: List[str] = []
    if close_standoff_msg:
        recommendations.append(close_standoff_msg)

    if threat_score >= 58.0 or security_score >= 55.0:
        alert_level = "Red"
        if security_count > 0:
            recommendations.append("CRITICAL MCM / SECURITY CONTACT: Hold >=150-200m standoff and route through Red HITL EOD approval.")
            recommendations.append("Suspend dive operations in sector and export Cursor-on-Target (CoT) telemetry.")
        else:
            recommendations.append("HIGH OPERATIONAL HAZARD: Recall nearby dive teams smoothly and maintain continuous visual track.")
    elif threat_score >= 22.0:
        alert_level = "Yellow"
        if predatory_sharks:
            recommendations.append("Predatory shark in operating envelope: keep compact horizontal trim and clear ascent sightline.")
        if venomous_found:
            recommendations.append(f"Venomous/invasive fauna detected ({', '.join(dict.fromkeys(venomous_found)[:2])}): enforce >=1.5m hands-off clearance.")
        if not recommendations:
            recommendations.append("Elevated caution contact detected: verify standoff distance and monitor trajectory.")
    else:
        alert_level = "Green"
        if ecological_score >= 60.0:
            recommendations.append("High conservation-priority wildlife/habitat observed: hold non-invasive standoff and log Darwin Core transect.")
        else:
            recommendations.append("Continue routine monitoring.")

    if rag_discoveries:
        recommendations.append(f"Open-World RAG resolved novel contact(s): {', '.join(dict.fromkeys(rag_discoveries)[:2])} — verify or promote to taxonomy.")

    return {
        "threat_score": threat_score,
        "alert_level": alert_level,
        "security_objects": security_count,
        "axes": {
            "security": security_score,
            "safety": safety_score,
            "ecological": ecological_score,
        },
        "breakdown": {
            "detection_score": round(max(sec_peak, saf_peak), 2),
            "proximity_bonus": round(standoff_bonus, 2),
            "visibility_penalty": vis_penalty,
        },
        "recommendations": recommendations[:4],
    }
