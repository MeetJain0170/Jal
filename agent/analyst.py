"""
agent/analyst.py — Agentic AI Maritime Mission Brief Synthesizer.

Combines JalDrishti's structured CV telemetry (detections, threat score,
water optics, depth zones) with RAG-retrieved maritime/biological SOPs.
Uses Gemini (`google-genai`) when GEMINI_API_KEY is configured, or falls
back to a deterministic RAG-grounded analyst synthesizer offline.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

import config
from rag.retriever import retrieve_context

logger = logging.getLogger("JalAgent")


def generate_mission_brief(telemetry: Dict[str, Any]) -> Dict[str, Any]:
    detections: List[Dict[str, Any]] = telemetry.get("detections") or []
    threat_score = float(telemetry.get("threat_score") or 0.0)
    alert_level = telemetry.get("alert_level") or "Green"
    water = telemetry.get("water") or {}
    visibility = water.get("visibility_range_meters", "—")
    turbidity = water.get("turbidity_level", "Unknown")
    env_type = water.get("environment_type", "Coastal")

    labels = sorted({str(d.get("display_class") or d.get("class") or "Object") for d in detections})
    rag_query = " ".join(labels + [str(turbidity), str(env_type), str(alert_level), "optics"])
    rag_docs = retrieve_context(rag_query, top_k=4)

    api_key = getattr(config, "GEMINI_API_KEY", "")
    if api_key:
        try:
            from google import genai
            client = genai.Client(api_key=api_key)
            prompt = (
                "You are JalDrishti's Autonomous Maritime Vision Analyst.\n"
                "Synthesize a concise, actionable JSON Mission Brief from the telemetry and RAG SOPs below.\n"
                "Return ONLY valid JSON with keys: summary (string), ecological_notes (list of strings), "
                "operational_actions (list of strings).\n\n"
                f"Telemetry: detections={labels}, threat_score={threat_score}, alert_level={alert_level}, "
                f"visibility_m={visibility}, turbidity={turbidity}, environment={env_type}.\n"
                f"RAG Context: {json.dumps(rag_docs)}"
            )
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            raw_text = (resp.text or "").strip().strip("`")
            if raw_text.startswith("json"):
                raw_text = raw_text[4:].strip()
            parsed = json.loads(raw_text)
            return {
                "success": True,
                "mode": "gemini_rag_agent",
                "alert_level": alert_level,
                "threat_score": threat_score,
                "summary": parsed.get("summary", ""),
                "ecological_notes": parsed.get("ecological_notes", []),
                "operational_actions": parsed.get("operational_actions", []),
                "rag_references": [{"id": d["id"], "title": d["title"], "category": d["category"]} for d in rag_docs],
            }
        except Exception as exc:
            logger.warning("Gemini agent fallback to local RAG synthesizer: %s", exc)

    # Deterministic RAG-grounded fallback (zero external API keys required)
    obj_phrase = ", ".join(labels) if labels else "no distinct targets"
    summary = (
        f"Scene classified as {env_type} with {visibility}m horizontal visibility and {turbidity} turbidity. "
        f"Detected {len(detections)} target(s) ({obj_phrase}) yielding a {alert_level} operational alert "
        f"(threat score {round(threat_score, 1)}/100)."
    )

    ecological_notes = [d["guidance"] for d in rag_docs if d["category"] in {"Marine Biology", "Ecology", "Water Optics"}]
    operational_actions = [d["guidance"] for d in rag_docs if d["category"] in {"Operations", "Security", "Environmental", "Marine Safety"}]

    if not ecological_notes:
        ecological_notes = ["Optical restoration stabilized color attenuation for reliable species verification."]
    if not operational_actions:
        operational_actions = ["Continue routine autonomous monitoring and archive restored frame to Gallery."]

    return {
        "success": True,
        "mode": "local_rag_agent",
        "alert_level": alert_level,
        "threat_score": threat_score,
        "summary": summary,
        "ecological_notes": ecological_notes[:3],
        "operational_actions": operational_actions[:3],
        "rag_references": [{"id": d["id"], "title": d["title"], "category": d["category"]} for d in rag_docs],
    }
