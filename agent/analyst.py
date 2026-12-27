"""
agent/analyst.py — Context-Aware Maritime Mission Brief & Ocean Insights Synthesizer.

Synthesizes structured vision telemetry (species counts, confidence, optical
attenuation percentages, visibility range, turbidity, depth zones) + strictly
gated Maritime RAG SOPs. Uses Gemini (`google-genai`) when GEMINI_API_KEY is
set, or a high-signal deterministic telemetry synthesizer offline.
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from typing import Any, Dict, List

import config
from agent.orchestrator import run_vision_agent_orchestrator
from rag.retriever import retrieve_context

logger = logging.getLogger("JalAgent")

# Concise natural-history metadata per normalized species/display label
_SPECIES_PROFILES: Dict[str, Dict[str, str]] = {
    "reef_fish": {
        "role": "Grazers & meso-predators sustaining coral-reef nutrient balance",
        "tip": "Maintain 2m calm distance and avoid bright strobe bursts so schooling behavior stays undisturbed.",
    },
    "fish": {
        "role": "Active pelagic or reef swimmers shaping local food-web energy transfer",
        "tip": "Track swimming direction and depth gradient; schooling density suggests healthy current circulation.",
    },
    "great_barracuda": {
        "role": "Solitary ambush predator (Sphyraena barracuda) patrolling reef drop-offs",
        "tip": "Keep shiny reflective gear stowed and avoid erratic rapid camera approaches.",
    },
    "reef_shark": {
        "role": "Reef apex regulator indicating intact fish stocks and balanced predation",
        "tip": "Maintain calm horizontal trim, clear exit sightlines, and do not corner near reef crevices.",
    },
    "great_white_shark": {
        "role": "Pelagic apex predator (Carcharodon carcharias) sensitive to baitfish zones",
        "tip": "Keep continuous visual tracking, exit murky surface eddies, and avoid solitary perimeter drifts.",
    },
    "whale_shark": {
        "role": "Filter-feeding pelagic giant (Rhincodon typus, IUCN Endangered)",
        "tip": "Stay >=3-4m off head and tail, never block swimming path, and refrain from strobe photography.",
    },
    "hammerhead_shark": {
        "role": "Schooling pelagic predator tuned to bathymetric drop-offs and currents",
        "tip": "Minimize bubble noise and observe from neutral depth outside deep-water current channels.",
    },
    "manta_ray": {
        "role": "Plankton filter feeder (Mobula birostris) frequenting cleaning stations",
        "tip": "Hover below the animal's horizon without chasing or touching dorsal mucus membranes.",
    },
    "sea_lion": {
        "role": "Agile benthic-pelagic pinniped using kelp beds as shelter and foraging habitat",
        "tip": "Let curious individuals approach on their own terms and keep kelp canopy clear for surfacing.",
    },
    "humpback_whale": {
        "role": "Migratory baleen cetacean (Megaptera novaeangliae); mother-calf pairs require extra care",
        "tip": "Hold >=50-100m standoff distance, cut vessel thrust to idle, and avoid positioning between adults and calves.",
    },
    "sea_turtle": {
        "role": "Reef & seagrass grazer maintaining healthy benthic sponge and algae balance",
        "tip": "Keep vertical surfacing lanes clear so the turtle can breathe effortlessly.",
    },
    "remora": {
        "role": "Commensal hitchhiker (Echeneis naucrates) riding sharks, rays, or large sea turtles",
        "tip": "Check nearby wide-field silhouettes—remoras frequently signal larger pelagic megafauna close by.",
    },
    "scuba_diver": {
        "role": "Human subsea personnel operating within sensor field of view",
        "tip": "Maintain buddy visual contact, monitor SMB markers, and watch buoyancy over benthic habitats.",
    },
    "survey_grid": {
        "role": "Scientific benthic quadrat deployed for reef cover and biodiversity transects",
        "tip": "Keep fins above transect perimeter to avoid disturbing settled sediment inside the quadrat.",
    },
}


def _norm_key(d: Dict[str, Any]) -> str:
    raw = str(d.get("display_class") or d.get("class") or "object").strip().lower()
    return "_".join(raw.split())


def _summarize_counts(detections: List[Dict[str, Any]]) -> tuple[str, List[tuple[str, int, float]]]:
    counts: Counter[str] = Counter()
    best_conf: Dict[str, float] = {}
    for d in detections:
        lbl = str(d.get("display_class") or d.get("class") or "Target").strip()
        counts[lbl] += 1
        best_conf[lbl] = max(best_conf.get(lbl, 0.0), float(d.get("confidence", 0.0)))
    ordered = sorted(counts.items(), key=lambda x: (-x[1], -best_conf[x[0]]))
    parts = [f"{n} {lbl}" if n > 1 else lbl for lbl, n in ordered[:4]]
    return (", ".join(parts) if parts else "no foreground targets"), [(l, n, best_conf[l]) for l, n in ordered]


def generate_mission_brief(telemetry: Dict[str, Any]) -> Dict[str, Any]:
    detections: List[Dict[str, Any]] = telemetry.get("detections") or []
    threat_score = float(telemetry.get("threat_score") or 0.0)
    alert_level = telemetry.get("alert_level") or "Green"
    water = telemetry.get("water") or {}
    visibility = water.get("visibility_range_meters")
    turbidity = str(water.get("turbidity_level") or "Moderate")
    env_type = str(water.get("environment_type") or "Coastal Marine")
    att = water.get("attenuation") or {}
    red_pct = round(float(att.get("red", 0.0)) * 100)
    green_pct = round(float(att.get("green", 0.0)) * 100)
    blue_pct = round(float(att.get("blue", 0.0)) * 100)
    depth_zones = telemetry.get("depth_zones") or []

    count_phrase, species_stats = _summarize_counts(detections)
    labels = [s[0] for s in species_stats]
    slug_set = {_norm_key(d) for d in detections} | {str(d.get("class") or "").lower() for d in detections}

    rag_query = " ".join(labels + [turbidity, env_type, alert_level])
    orch = run_vision_agent_orchestrator(
        telemetry,
        rag_query=rag_query,
        detected_slugs=slug_set,
        labels=labels,
    )
    rag_docs = orch["rag_docs"]
    rag_meta = orch["rag_meta"]
    agent_trace = orch["agent_trace"]
    hitl_routing = orch["hitl_routing"]
    reflexion_lessons = orch["reflexion_lessons"]

    # Structured metric pills for clean scannable UI display
    vis_text = f"{visibility}m" if visibility is not None else "--"
    highlights = [
        {"label": "Detected Scene", "value": count_phrase if detections else "Open Water / Substrate"},
        {"label": "Water Clarity", "value": f"{vis_text} est. ({turbidity})"},
        {"label": "Light Loss (R/G/B)", "value": f"{red_pct}% / {green_pct}% / {blue_pct}%"},
        {"label": "Safety Status", "value": f"{alert_level} ({round(threat_score, 1)}/100)"},
    ]

    api_key = getattr(config, "GEMINI_API_KEY", "")
    if api_key:
        try:
            from google import genai
            client = genai.Client(api_key=api_key)
            prompt = (
                "You are JalDrishti's Marine Vision & Oceanographic Analyst.\n"
                "Write natural, flowing, human-readable prose grounded in the telemetry below. "
                "Do NOT recite raw stats in robotic templates or repeat the metric highlight cards; describe "
                "what is happening visually, water clarity, depth structure, and practical guidance in plain English. "
                "Never mention scuba divers or safety tethers unless Divers are in the detections. "
                "Return ONLY valid JSON with keys: summary (2-3 fluent conversational sentences), "
                "ecological_notes (2-3 readable natural sentences on species & light/optics), "
                "operational_actions (2-3 practical plain-English recommendations).\n\n"
                f"Detections: {[(s[0], s[1], round(s[2], 2)) for s in species_stats]}\n"
                f"Water: environment={env_type}, visibility_m={vis_text}, turbidity={turbidity}, "
                f"attenuation_pct={{red:{red_pct}, green:{green_pct}, blue:{blue_pct}}}\n"
                f"Depth zones: {depth_zones}\nThreat: {alert_level} ({threat_score}/100)\n"
                f"RAG Context: {json.dumps(rag_docs)}"
            )
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            raw_text = (resp.text or "").strip().strip("`")
            if raw_text.startswith("json"):
                raw_text = raw_text[4:].strip()
            parsed = json.loads(raw_text)
            return {
                "success": True,
                "mode": "gemini_react_graph_rag",
                "alert_level": alert_level,
                "threat_score": threat_score,
                "summary": parsed.get("summary", ""),
                "highlights": highlights,
                "ecological_notes": parsed.get("ecological_notes", []),
                "operational_actions": parsed.get("operational_actions", []),
                "rag_references": [
                    {
                        "id": d["id"],
                        "title": d["title"],
                        "category": d["category"],
                        "crag_grade": d.get("crag_grade", "correct"),
                        "crag_score": d.get("crag_score", 0.8),
                    }
                    for d in rag_docs
                ],
                "rag_meta": rag_meta,
                "agent_trace": agent_trace,
                "hitl_routing": hitl_routing,
                "reflexion_lessons": reflexion_lessons,
            }
        except Exception as exc:
            logger.warning("Gemini agent fallback to local RAG synthesizer: %s", exc)

    # Fluent prose offline synthesizer (human-readable narrative; raw numbers live cleanly in highlights cards)
    turb_low = turbidity.lower()
    env_low = env_type.lower()
    dom_loss = "red" if red_pct >= max(green_pct, blue_pct) else ("green" if green_pct >= blue_pct else "blue")
    dom_pct = max(red_pct, green_pct, blue_pct)
    clarity_clause = (
        f"The frame sits in fairly clear {env_low} water where sunlight carries down well across the field of view"
        if turb_low in {"clear", "low"}
        else f"Heavy suspended scatter in these {env_low} waters washed out the original contrast before restoration balanced the color channels"
    )
    has_shark = any("shark" in s[0].lower() and "whale shark" not in s[0].lower() for s in species_stats)
    has_diver = any("diver" in s[0].lower() for s in species_stats)

    if detections:
        if len(species_stats) == 1 and species_stats[0][1] == 1:
            lbl0 = species_stats[0][0]
            art = "an" if lbl0[0].lower() in "aeiou" else "a"
            subj_phrase = f"{art} {lbl0}"
        elif len(species_stats) == 1:
            subj_phrase = f"{species_stats[0][1]} {species_stats[0][0].lower()}s" if not species_stats[0][0].lower().endswith("fish") else count_phrase.lower()
        else:
            subj_phrase = count_phrase
        if has_shark and has_diver:
            mood_sentence = "Co-occurring dive personnel and predatory shark activity elevate operational caution across this sweep."
        elif has_shark:
            mood_sentence = "Because a predatory shark is moving through the midground, keep visual situational awareness while monitoring its trajectory."
        elif alert_level != "Green":
            mood_sentence = "Elevated caution is warranted around the flagged contact until closer inspection confirms clearance."
        else:
            mood_sentence = "Conditions look steady for passive ecological monitoring and routine underwater inspection."
        summary = f"{clarity_clause}. Across the restored scene, our tracker isolates {subj_phrase}. {mood_sentence}"
    else:
        summary = (
            f"{clarity_clause}. Restoration recovers clean terrain and water-column detail, though no marine wildlife or structural hazards appeared above confidence threshold."
        )

    ecological_notes: List[str] = []

    # 1) Readable species & open-world Ocean Atlas natural history sentences
    from rag.ocean_atlas import get_ocean_atlas
    atlas = get_ocean_atlas()
    for label, count, _conf in species_stats[:2]:
        key = "_".join(label.lower().split())
        prof = _SPECIES_PROFILES.get(key)
        if prof:
            role_txt = f"{prof['role'][0].lower()}{prof['role'][1:]}"
            subj = f"This group of {count} {label}" if count > 1 else f"The observed {label} is"
            if count > 1:
                ecological_notes.append(f"{subj} highlights {role_txt}.")
            else:
                art = "an" if role_txt[0].lower() in "aeiou" else "a"
                ecological_notes.append(f"{subj} {art} {role_txt}.")
        else:
            entry = atlas.lookup(label)
            if entry:
                sci = entry.get("scientific_name") or ""
                realm = entry.get("realm") or "marine"
                ecological_notes.append(
                    f"{label} ({sci}) is catalogued in the {realm} realm ({entry.get('lineage', 'Ocean Atlas')})."
                )

    # 2) Readable water-optics sentence
    if dom_pct >= 55:
        ecological_notes.append(
            f"Strong {dom_loss}-wavelength absorption muted fine contours in the raw capture, so color restoration was key to pulling subjects out from the haze."
        )
    else:
        ecological_notes.append(
            f"Balanced underwater lighting keeps edges well defined across foreground subjects and the background water column."
        )

    # 3) Depth structure takeaway in plain English
    if depth_zones:
        near_z = next((z for z in depth_zones if z.get("zone") == "Near"), None)
        far_z = next((z for z in depth_zones if z.get("zone") == "Far"), None)
        if far_z and float(far_z.get("pct", 0)) >= 45:
            ecological_notes.append(
                "Depth estimation shows a wide open far-field backdrop behind the main subjects, which helps isolate silhouettes cleanly."
            )
        elif near_z and float(near_z.get("pct", 0)) >= 40:
            ecological_notes.append(
                "Most textures sit close to the lens in the near field, giving crisp surface detail for biological identification."
            )

    operational_actions: List[str] = []
    for label, _count, _conf in species_stats[:2]:
        key = "_".join(label.lower().split())
        prof = _SPECIES_PROFILES.get(key)
        if prof:
            operational_actions.append(prof["tip"])

    # Fill remaining slots strictly from gated RAG guidance
    for d in rag_docs:
        cat = d.get("category", "")
        txt = d.get("guidance", "")
        if cat in {"Marine Biology", "Ecology", "Water Optics"} and len(ecological_notes) < 3 and txt not in ecological_notes:
            ecological_notes.append(txt)
        elif cat in {"Operations", "Security", "Environmental", "Marine Safety"} and len(operational_actions) < 3 and txt not in operational_actions:
            operational_actions.append(txt)

    if not operational_actions:
        operational_actions.append("Conditions look nominal; you can save the restored comparison card or log this sweep directly.")

    return {
        "success": True,
        "mode": "local_react_graph_rag",
        "alert_level": alert_level,
        "threat_score": threat_score,
        "summary": summary,
        "highlights": highlights,
        "ecological_notes": ecological_notes[:3],
        "operational_actions": operational_actions[:3],
        "rag_references": [
            {
                "id": d["id"],
                "title": d["title"],
                "category": d["category"],
                "crag_grade": d.get("crag_grade", "correct"),
                "crag_score": d.get("crag_score", 0.75),
            }
            for d in rag_docs
        ],
        "rag_meta": rag_meta,
        "agent_trace": agent_trace,
        "hitl_routing": hitl_routing,
        "reflexion_lessons": reflexion_lessons,
    }
