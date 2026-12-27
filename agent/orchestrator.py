"""
agent/orchestrator.py — JalDrishti v8 Multi-Step Vision Agent Orchestrator (ReAct / VisProg / Reflexion).

Executes a bounded, deterministic-safe 5-tool agentic reasoning trace over
structured vision telemetry, LightRAG/CRAG knowledge graph, metric depth
proximity, Reflexion episodic memory, and n8n HITL risk routing.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Set

import config
from agent.memory import query_relevant_lessons
from rag.retriever import retrieve_with_crag


def _tool_check_3d_proximity(detections: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Assess 3D metric proximity between Divers and Apex Predators / Security Threats."""
    divers = [d for d in detections if str(d.get("category", "")).lower() == "diver"]
    hazards = [
        d for d in detections
        if str(d.get("category", "")).lower() == "security threat"
        or str(d.get("risk_tier", "")).lower() in {"high", "critical"}
        or ("shark" in str(d.get("display_class", "")).lower() and "whale shark" not in str(d.get("display_class", "")).lower())
    ]
    alerts: List[str] = []
    if divers and hazards:
        for dv in divers[:2]:
            for hz in hazards[:3]:
                dv_m = dv.get("distance_m")
                hz_m = hz.get("distance_m")
                if dv_m is not None and hz_m is not None:
                    delta_m = round(abs(float(dv_m) - float(hz_m)), 1)
                    if delta_m <= 4.0:
                        alerts.append(
                            f"Close 3D proximity (~{delta_m}m depth delta) between Scuba Diver and {hz.get('display_class')}."
                        )
                else:
                    alerts.append(
                        f"Co-occurrence of Scuba Diver and {hz.get('display_class')} in active frame."
                    )
    return {
        "diver_count": len(divers),
        "hazard_count": len(hazards),
        "proximity_alerts": alerts[:3],
    }


def _tool_audit_low_confidence(detections: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Flag ambiguous detections (<0.48 conf) or critical security contacts for verification."""
    ambiguous = [
        {
            "label": d.get("display_class") or d.get("class"),
            "confidence": round(float(d.get("confidence", 0.0)), 3),
            "source": d.get("source", "unknown"),
        }
        for d in detections
        if 0.14 <= float(d.get("confidence", 0.0)) < 0.48
    ]
    high_risk = [
        d.get("display_class") or d.get("class")
        for d in detections
        if str(d.get("category", "")).lower() == "security threat"
        or str(d.get("risk_tier", "")).lower() in {"high", "critical"}
    ]
    return {
        "ambiguous_count": len(ambiguous),
        "ambiguous_samples": ambiguous[:4],
        "high_risk_contacts": high_risk[:4],
        "recommendation": (
            "Secondary zoom-crop verification advised for low-confidence contacts."
            if ambiguous
            else "All detections cleared confidence audit cleanly."
        ),
    }


def _tool_evaluate_hitl_routing(
    threat_score: float,
    alert_level: str,
    detections: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Tiered Risk Human-in-the-Loop (HITL) routing policy for n8n + MCP."""
    hitl_thresh = float(getattr(config, "N8N_HITL_THRESHOLD", 70.0))
    has_security = any(str(d.get("category", "")).lower() == "security threat" for d in detections)
    if threat_score >= hitl_thresh or has_security or str(alert_level).lower() == "red":
        return {
            "tier": "RED_HITL_GATE",
            "requires_human_approval": True,
            "workflow": "01_tiered_threat_hitl",
            "action": "Pause in n8n HITL Approval Node (Slack/Telegram Approve/Dismiss) before emergency escalation.",
        }
    if threat_score >= 30.0 or str(alert_level).lower() == "yellow":
        return {
            "tier": "YELLOW_ADVISORY",
            "requires_human_approval": False,
            "workflow": "01_tiered_threat_hitl",
            "action": "Send automated advisory card + RAG SOP snapshot to operations channel.",
        }
    return {
        "tier": "GREEN_AUTO_LOG",
        "requires_human_approval": False,
        "workflow": "02_scheduled_reef_digest",
        "action": "Autonomous ecological mission log & weekly reef digest aggregation.",
    }


def run_vision_agent_orchestrator(
    telemetry: Dict[str, Any],
    *,
    rag_query: str,
    detected_slugs: Set[str],
    labels: List[str],
) -> Dict[str, Any]:
    """
    Execute the 5-step Vision Agent tool trace and return structured reasoning artifacts
    for both the LLM synthesizer and the Developer Workbench UI.
    """
    trace: List[Dict[str, Any]] = []
    detections = telemetry.get("detections") or []
    threat_score = float(telemetry.get("threat_score") or 0.0)
    alert_level = str(telemetry.get("alert_level") or "Green")

    # Step 1: LightRAG + CRAG Hybrid Retrieval
    t0 = time.perf_counter()
    rag_docs, rag_meta = retrieve_with_crag(rag_query, top_k=4, detected_slugs=detected_slugs)
    trace.append({
        "step": 1,
        "tool": "query_marine_graph_crag",
        "status": rag_meta.get("crag_grade", "correct"),
        "summary": (
            f"Retrieved {len(rag_docs)} SOPs ({rag_meta.get('chunks_correct', 0)} CRAG-correct), "
            f"matched {rag_meta.get('graph_entities_matched', 0)} graph entities across {rag_meta.get('graph_hops', 0)} hops."
        ),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    })

    # Step 2: 3D Metric Depth Proximity Check
    t0 = time.perf_counter()
    prox = _tool_check_3d_proximity(detections)
    trace.append({
        "step": 2,
        "tool": "check_3d_depth_proximity",
        "status": "alert" if prox["proximity_alerts"] else "clear",
        "summary": (
            prox["proximity_alerts"][0]
            if prox["proximity_alerts"]
            else f"Verified {prox['diver_count']} divers and {prox['hazard_count']} hazard contacts; no close 3D collision."
        ),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    })

    # Step 2b: Boundless Open-World RAG Discovery Audit
    t0 = time.perf_counter()
    rag_finds = [d for d in detections if d.get("rag_discovery")]
    if rag_finds:
        find_names = ", ".join(f"{d.get('display_class')} ({d.get('discovery_mode', 'atlas_rag')})" for d in rag_finds[:3])
        disc_summary = f"Resolved {len(rag_finds)} open-world contact(s) via Ocean Atlas RAG: {find_names}."
        disc_status = "discovered"
    else:
        disc_summary = "All detected contacts matched in-distribution local marine & subsea prototypes cleanly."
        disc_status = "in_distribution"
    trace.append({
        "step": 3,
        "tool": "resolve_unknown_via_rag",
        "status": disc_status,
        "summary": disc_summary,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    })

    # Step 4: Low-Confidence & High-Risk Verification Audit
    t0 = time.perf_counter()
    conf_audit = _tool_audit_low_confidence(detections)
    trace.append({
        "step": 4,
        "tool": "inspect_low_confidence_targets",
        "status": "review" if conf_audit["ambiguous_count"] > 0 else "verified",
        "summary": conf_audit["recommendation"],
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    })

    # Step 5: Reflexion Episodic Memory Lookup
    t0 = time.perf_counter()
    lessons = query_relevant_lessons(labels, limit=3)
    trace.append({
        "step": 5,
        "tool": "query_reflexion_memory",
        "status": "hit" if lessons else "clean",
        "summary": (
            f"Loaded {len(lessons)} past operator correction rule(s) for active species."
            if lessons
            else "No conflicting operator flag rules in episodic memory."
        ),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    })

    # Step 6: Tiered n8n HITL Routing Evaluation
    t0 = time.perf_counter()
    hitl = _tool_evaluate_hitl_routing(threat_score, alert_level, detections)
    trace.append({
        "step": 6,
        "tool": "evaluate_hitl_routing",
        "status": hitl["tier"],
        "summary": hitl["action"],
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    })

    return {
        "rag_docs": rag_docs,
        "rag_meta": rag_meta,
        "proximity": prox,
        "confidence_audit": conf_audit,
        "reflexion_lessons": lessons,
        "hitl_routing": hitl,
        "agent_trace": trace,
    }
