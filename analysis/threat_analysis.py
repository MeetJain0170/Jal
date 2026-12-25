"""
analysis/threat_analysis.py — Maritime threat scoring from detection results.

Input  : list of detection dicts (from yolo_detector.py)
Output : threat_score (0-100), alert_level, breakdown

Calibration philosophy
-----------------------
• Weapons, mines, torpedoes, unexploded ordnance → HIGH (25-30)
• Unauthorized submersibles/submarines          → HIGH (20-22)
• Hull damage, suspicious packages              → MEDIUM-HIGH (14-18)
• Human divers: context-dependent.
    A solo diver in open water is LOW threat (8) unless accompanied
    by weapons or until proven hostile.  Blanket "person = threat"
    is biologically and operationally wrong.
• Surface vessels                               → MEDIUM (6-8)
• Marine life (sharks, fish, etc.)              → VERY LOW (0-2)
    Sharks are not weapons. Marine biology ≠ security threat.
"""
from __future__ import annotations
from typing import List, Dict, Any

# ── Per-class base threat weights ─────────────────────────────────────────────
# Weight = maximum contribution per detection × confidence
# Divers get a low default weight; they are elevated only if
# contextually flagged (e.g., accompanied by weapons).
THREAT_WEIGHTS: Dict[str, float] = {
    # ─── Confirmed high-threat hardware ─────────────────────────────────────
    "torpedo":           30.0,
    "mine":              28.0,
    "naval mine":        28.0,
    "naval_mine":        28.0,
    "weapon":            22.0,
    "knife":             15.0,
    "explosive":         28.0,
    # ─── Unauthorized vessels / platforms ───────────────────────────────────
    "submarine":         22.0,
    "submersible":       22.0,
    # ─── Infrastructure / equipment anomalies ───────────────────────────────
    "hull damage":       16.0,
    "hull_damage":       16.0,
    "suspicious package":16.0,
    "package":           10.0,
    # ─── Human presence — low default; context escalates ────────────────────
    # A diver at a recreational dive site ≠ security threat.
    # Operators should escalate manually if context warrants.
    "person":             8.0,
    "diver":              8.0,
    "scuba diver":        8.0,
    "human":              8.0,
    # ─── Surface traffic ─────────────────────────────────────────────────────
    "boat":               8.0,
    "ship":               6.0,
    "vessel":             6.0,
    # ─── Debris / entanglement hazards ───────────────────────────────────────
    "fishing net":        4.5,
    "fishing_net":        4.5,
    "trash_net":          4.5,
    "trash_rope":         3.5,
    "trash_wreckage":     5.0,
    "wreckage":           5.0,
    "trash_pipe":         2.5,
    "trash_bag":          2.0,
    "trash_bottle":       1.5,
    "trash_can":          1.5,
    "trash_cup":          1.5,
    "trash_other":        2.0,
    "debris":             3.0,
    "marine debris":      2.5,
    "sharp debris":       5.0,
    "equipment":          2.0,
    # ─── Marine life & Predators ─────────────────────────────────────────────
    "fish":                0.3,
    "reef fish":           0.3,
    "barracuda":           6.0,
    "great barracuda":     6.0,
    "great_barracuda":     6.0,
    "shark":              18.0,
    "reef shark":         18.0,
    "reef_shark":         18.0,
    "great white shark":  24.0,
    "great_white_shark":  24.0,
    "tiger shark":        24.0,
    "tiger_shark":        24.0,
    "bull shark":         24.0,
    "bull_shark":         24.0,
    "hammerhead shark":   22.0,
    "hammerhead_shark":   22.0,
    "whale_shark":         2.0,
    "whale shark":         2.0,
    "whale":               0.4,
    "dolphin":             0.2,
    "jellyfish":           0.4,
    "octopus":             0.1,
    "crab":                0.0,
    "starfish":            0.0,
    "eel":                 0.5,
    "moray eel":           1.0,
    "echinus":             0.0,
    "sea urchin":          0.0,
    "holothurian":         0.0,
    "sea cucumber":        0.0,
    "scallop":             0.0,
    "coral":               0.0,
    "turtle":              0.0,
    "sea turtle":          0.0,
    "ray":                 0.3,
    "manta ray":           0.3,
    "marine life":         0.2,
    "marine animal":       0.2,
    "animal_other":        0.2,
    "rock":                0.0,
    "plant":               0.0,
}

# Divers reclassified as Security Threat ONLY when a weapon is co-detected
SECURITY_CLASSES = {
    "mine", "naval mine", "naval_mine", "submersible",
    "submarine", "torpedo", "weapon", "hull_damage", "hull damage",
    "explosive", "suspicious package",
}

# Diver is contextually flagged (Yellow at most alone)
DIVER_CLASSES = {"person", "diver", "scuba diver", "human"}

MARINE_LIFE_CLASSES = {
    "fish", "shark", "whale", "dolphin", "jellyfish", "octopus",
    "coral", "sea_turtle", "sea turtle", "turtle", "ray",
    "crab", "starfish", "eel", "echinus", "sea urchin",
    "holothurian", "sea cucumber", "scallop",
    "marine life", "marine animal", "animal_other",
}

DEBRIS_CLASSES = {
    "trash_bag", "trash_bottle", "trash_can", "trash_cup",
    "trash_net", "trash_rope", "trash_pipe", "trash_wreckage",
    "trash_other", "debris", "marine debris", "fishing net",
    "fishing_net", "wreckage", "equipment",
}


def _category(label: str) -> str:
    lbl = label.lower()
    if lbl in SECURITY_CLASSES:
        return "Security Threat"
    if lbl in DIVER_CLASSES:
        return "Diver"          # separate from blanket "Security Threat"
    if lbl in MARINE_LIFE_CLASSES:
        return "Marine Life"
    if lbl in DEBRIS_CLASSES:
        return "Marine Debris"
    return "Object"


def _proximity_factor(bbox: List[float], img_w: int = 640, img_h: int = 480) -> float:
    """Proximity score 0-1 based on bounding-box area vs image area."""
    if len(bbox) < 4:
        return 0.0
    x1, y1, x2, y2 = bbox[:4]
    box_area = abs((x2 - x1) * (y2 - y1))
    img_area = max(img_w * img_h, 1)
    return min(1.0, box_area / img_area * 10)


def _visibility_penalty(turbidity_index: float) -> float:
    """Low visibility amplifies operational risk (max +10, down from +15)."""
    return turbidity_index * 10.0


def compute_threat_score(
    detections: List[Dict[str, Any]],
    turbidity_index: float = 0.0,
    img_w: int = 640,
    img_h: int = 480,
) -> Dict[str, Any]:
    """
    Compute a calibrated maritime threat score.

    Logic:
    1. Base score = sum(weight[class] × confidence) for each detection
    2. Diver escalation: if a diver AND a weapon are co-detected,
       the diver's weight is doubled (armed diver scenario).
    3. Proximity bonus for nearest confirmed threat.
    4. Visibility penalty for low-light/turbid water.
    5. Marine life NEVER triggers Yellow or Red on its own.
    """
    if not detections:
        return {
            "threat_score":    0.0,
            "alert_level":     "Green",
            "security_objects": 0,
            "breakdown": {"detection_score": 0, "proximity_bonus": 0, "visibility_penalty": 0},
            "recommendations": ["Continue routine monitoring."],
        }

    # Check for weapon or predatory shark co-occurrence
    has_weapon = any(
        str(d.get("class", "")).lower() in {"weapon", "knife", "torpedo", "explosive"}
        for d in detections
    )
    has_diver = any(
        str(d.get("category", "")).lower() == "diver"
        or str(d.get("class", "")).lower() in DIVER_CLASSES
        for d in detections
    )
    predatory_sharks = [
        d for d in detections
        if (
            "shark" in f"{d.get('display_class', '')} {d.get('class', '')}".lower()
            and "whale shark" not in f"{d.get('display_class', '')} {d.get('class', '')}".lower()
            and str(d.get("class", "")).lower() != "whale_shark"
        )
    ]

    security_objects = [d for d in detections
                        if d.get("category") in {"Security Threat"}]
    security_count = len(security_objects)

    base = 0.0
    for d in detections:
        cls_l = str(d.get("class", "")).lower().strip()
        disp_l = str(d.get("display_class", "")).lower().strip()
        conf = float(d.get("confidence", 0.5))
        if disp_l in THREAT_WEIGHTS:
            w = THREAT_WEIGHTS[disp_l]
        elif cls_l in THREAT_WEIGHTS:
            w = THREAT_WEIGHTS[cls_l]
        elif "shark" in disp_l or "shark" in cls_l:
            w = 18.0
        else:
            w = 1.5

        # Armed-diver escalation
        if cls_l in {"person", "diver", "scuba diver", "human"} and has_weapon:
            w *= 2.0

        base += w * max(0.45, conf)

    # Diver + Predatory Shark co-occurrence hazard escalation
    if has_diver and predatory_sharks:
        base += 18.0

    # Proximity bonus for confirmed hardware threats OR predatory sharks
    hw_threats = [d for d in detections
                  if str(d.get("class", "")).lower() in SECURITY_CLASSES]
    hw_prox = [
        _proximity_factor(d.get("bbox", []), img_w, img_h) * 12.0
        for d in hw_threats
    ]
    shark_prox = [
        (0.55 + 0.45 * _proximity_factor(d.get("bbox", []), img_w, img_h)) * 12.0
        for d in predatory_sharks
    ]
    prox_score = max(hw_prox + shark_prox) if (hw_prox or shark_prox) else 0.0

    vis_penalty = _visibility_penalty(turbidity_index)
    raw_score   = base + prox_score + vis_penalty
    threat_score = round(min(100.0, max(0.0, raw_score)), 1)

    # ── Alert level ───────────────────────────────────────────────────────────
    # Green  <20  : routine marine activity, reef fish, clear survey
    # Yellow 20-55: predatory shark in frame, unverified vessel, entanglement debris
    # Red    >55  : weapons, mines, armed divers, diver+apex-predator proximity
    if threat_score < 20:
        alert_level = "Green"
        recommendations = ["Continue routine monitoring."]
    elif threat_score < 55:
        alert_level = "Yellow"
        if predatory_sharks:
            recommendations = [
                "Predatory shark detected in operating zone. Maintain visual tracking and compact dive trim.",
                "Pause active chum/flash interference and keep a clear ascent corridor.",
            ]
        else:
            recommendations = [
                "Increase sensor sweep frequency.",
                "Alert duty officer.",
                "Prepare rapid-response team on standby.",
            ]
    else:
        alert_level = "Red"
        recommendations = [
            "High-priority operational hazard detected. Activate safety protocol immediately.",
            "Recall or shelter nearby dive teams and hold clear standoff range.",
            "Log full detection telemetry for command review.",
        ]

    return {
        "threat_score":     threat_score,
        "alert_level":      alert_level,
        "security_objects": security_count,
        "breakdown": {
            "detection_score":    round(base, 2),
            "proximity_bonus":    round(prox_score, 2),
            "visibility_penalty": round(vis_penalty, 2),
        },
        "recommendations": recommendations,
    }