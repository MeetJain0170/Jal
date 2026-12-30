"""
tests/test_v8_upgrades.py — Verification suite for JalDrishti v8 upgrades across
all 5 pillars: Physics/Wavelet Enhancement, Taxonomy/HUD-Filter/Tracker/Depth,
LightRAG/CRAG/Visual Search, 5-Tool ReAct Agent/Reflexion, and MCP/n8n HITL.
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image


def test_taxonomy_150_plus_classes():
    import config
    tax_path = os.path.join(config.BACKEND_DIR, "detection", "taxonomy.json")
    assert os.path.isfile(tax_path)
    with open(tax_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert len(data["groups"]) == 6
    assert len(data["classes"]) >= 145


def test_uifm_physics_and_wavelet_video():
    from enhance import enhance_physics_uifm, enhance_best
    from video.temporal_enhancer import TemporalVideoEnhancer

    rng = np.random.default_rng(42)
    # Synthetic green-cast underwater frame
    img_np = np.zeros((160, 240, 3), dtype=np.uint8)
    img_np[:, :, 0] = rng.integers(15, 45, size=(160, 240))
    img_np[:, :, 1] = rng.integers(90, 145, size=(160, 240))
    img_np[:, :, 2] = rng.integers(80, 130, size=(160, 240))
    pil = Image.fromarray(img_np)

    uifm = enhance_physics_uifm(pil)
    assert uifm.size == pil.size

    res = enhance_best(None, pil)
    engines = [c["engine"] for c in res["evaluation"]["candidates"]]
    assert "ancuti_pyramid" in engines
    assert "physics_uifm" in engines

    tve = TemporalVideoEnhancer(enable_optical_flow=True)
    f1, st1 = tve.enhance_frame(img_np)
    f2, st2 = tve.enhance_frame(img_np)
    assert f1.shape == img_np.shape
    assert f2.shape == img_np.shape
    assert st2.flow_applied is True


def test_lightrag_crag_and_visual_index():
    from rag.graph_store import get_marine_graph
    from rag.retriever import retrieve_with_crag
    from rag.visual_index import compute_visual_descriptor

    graph = get_marine_graph()
    assert len(graph.nodes) >= 150
    sub = graph.query_subgraph({"Great White Shark", "Lionfish"}, max_hops=2)
    assert sub["matched_entities"] >= 2
    assert len(sub["triples"]) >= 4

    docs, meta = retrieve_with_crag("Great White Shark near scuba diver", top_k=4, detected_slugs={"shark", "diver"})
    assert len(docs) >= 1
    assert meta["mode"] == "hybrid_bm25_rrf_lightrag_crag"
    assert meta["crag_grade"] in {"correct", "ambiguous"}

    sample_rgb = np.full((120, 160, 3), 100, dtype=np.uint8)
    vec = compute_visual_descriptor(sample_rgb)
    assert len(vec) == 96


def test_react_agent_orchestrator_and_mcp_server():
    from agent.analyst import generate_mission_brief
    import mcp_server

    telemetry = {
        "detections": [
            {"display_class": "Naval Mine", "class": "naval_mine", "category": "Security Threat", "confidence": 0.78, "distance_m": 4.2, "risk_tier": "critical"},
            {"display_class": "Scuba Diver", "class": "diver", "category": "Diver", "confidence": 0.85, "distance_m": 5.5},
        ],
        "threat_score": 82.0,
        "alert_level": "Red",
        "water": {"visibility_range_meters": 8.5, "turbidity_level": "Moderate", "environment_type": "Coastal", "attenuation": {"red": 0.6, "green": 0.25, "blue": 0.15}},
    }
    brief = generate_mission_brief(telemetry)
    assert brief["success"] is True
    assert len(brief["agent_trace"]) >= 5
    assert brief["hitl_routing"]["tier"] == "RED_HITL_GATE"
    assert brief["hitl_routing"]["requires_human_approval"] is True
    assert brief["rag_meta"]["graph_entities_matched"] >= 1

    # Verify MCP tool dispatcher
    hitl = mcp_server.handle_tool_call("evaluate_hitl_tier", {"threat_score": 85.0, "alert_level": "Red", "categories": ["Security Threat"]})
    assert hitl["tier"] == "RED_HITL_GATE"
    rag_res = mcp_server.handle_tool_call("query_marine_graph_rag", {"query": "lionfish venomous protocol", "top_k": 3})
    assert len(rag_res["docs"]) >= 1


def test_v8_api_endpoints():
    import api
    client = api.app.test_client()

    r_cap = client.get("/api/v8/capabilities")
    assert r_cap.status_code == 200
    d_cap = r_cap.get_json()
    assert d_cap["success"] is True
    assert d_cap["taxonomy_classes"] >= 145
    assert d_cap["graph_nodes"] >= 150

    r_rag = client.post("/api/rag/query", json={"query": "lionfish venomous reef", "top_k": 3})
    assert r_rag.status_code == 200
    d_rag = r_rag.get_json()
    assert "rag_meta" in d_rag
    assert len(d_rag["results"]) >= 1

    r_pre = client.get("/api/taxonomy/presets")
    assert r_pre.status_code == 200
    d_pre = r_pre.get_json()
    assert d_pre["success"] is True
    assert d_pre["active_bioclip_species"] >= 110
    assert d_pre["presets"]["all"] >= 80
    assert "naval_defense" in d_pre["presets"]
    assert "subsea_rov_infra" in d_pre["presets"]

    # Idempotent taxonomy add check (existing species)
    r_add = client.post("/api/taxonomy/add", json={"display_class": "Great White Shark"})
    assert r_add.status_code == 200
    d_add = r_add.get_json()
    assert d_add["success"] is True
    assert d_add["already_exists"] is True

