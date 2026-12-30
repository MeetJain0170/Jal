"""
tests/test_v9_boundless.py — Verification suite for JalDrishti v9 Boundless Open-World
RAG Discovery, Sub-Second Enhancement SLA, Fast Guided Metric Depth, 3-Axis Dynamic
Threat Engine, CoT/DarwinCore Exports, and MCP Ocean Atlas tools.
"""
from __future__ import annotations

import io
import os
import time

import numpy as np
from PIL import Image


def test_sub_second_enhancement_sla():
    from enhance import enhance_best
    from model_loader import load_model

    model = load_model()
    # 1-pass warm-up so cold PyTorch MKL threadpool init doesn't skew steady-state SLA
    _warm = Image.open(os.path.join("frontend", "samples", "subsea_divers.jpg"))
    enhance_best(model, _warm)
    for fname in ("subsea_divers.jpg", "barracuda_reef.jpg", "cavern_depth.jpg"):
        img = Image.open(os.path.join("frontend", "samples", fname))
        t0 = time.perf_counter()
        res = enhance_best(model, img)
        dt = time.perf_counter() - t0
        assert res["best_image"].size == img.size
        assert dt < 1.0, f"Enhancement SLA violated on {fname}: {dt:.3f}s >= 1.0s"
        assert res["evaluation"]["proxy_tournament_px"] == 320


def test_ocean_atlas_boundless_rag_discovery():
    from detection.rag_discovery import resolve_unknown_crop_via_rag
    from rag.ocean_atlas import get_ocean_atlas

    atlas = get_ocean_atlas()
    assert len(atlas.entries) >= 180

    # Unhardcoded deep-sea, geological, industrial, and stealth MCM concepts resolved purely via RAG!
    queries = [
        ("elongated silver ribbon crimson dorsal crest", 5.0, "Giant Oarfish"),
        ("truncated conical stealth bottom mine flat seabed", 1.1, "Bottom Influence Mine (Manta / Stealth)"),
        ("billowing dark mineral smoke volcanic chimney", 6.0, "Hydrothermal Black Smoker Chimney"),
        ("four angled circular ceramic acoustic transducer", 0.5, "ADCP Acoustic Current Profiler"),
    ]
    for q_hint, sz_m, expected_title in queries:
        t0 = time.perf_counter()
        res = resolve_unknown_crop_via_rag(
            dfn_emb=None,
            pf_raw_label=q_hint,
            estimated_size_m=sz_m,
            stage1_prior=0.70,
            allow_worms_net=False,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        assert ms < 50.0, f"RAG discovery too slow: {ms:.1f}ms"
        assert res["rag_discovery"] is True
        assert res["atlas_candidates"][0]["title"] == expected_title


def test_3axis_dynamic_threat_and_metric_geometry():
    from analysis.threat_analysis import compute_threat_score
    from depth.depth_estimator import estimate_target_geometry

    depth_norm = np.full((240, 320), 0.72, dtype=np.float32)
    geom = estimate_target_geometry(depth_norm, [100, 60, 220, 180], 320, 240, visibility_m=12.0)
    assert geom["distance_m"] is not None and 0.8 <= geom["distance_m"] <= 12.0
    assert geom["estimated_size_m"] is not None and geom["estimated_size_m"] > 0.1
    assert -40.0 <= geom["bearing_deg"] <= 40.0

    # 1) Close-range Bottom Influence Manta Mine (unhardcoded in old THREAT_WEIGHTS!) -> Red Security
    th_mine = compute_threat_score([
        {"display_class": "Bottom Influence Mine (Manta / Stealth)", "category": "Security Threat", "confidence": 0.85, "distance_m": 2.4}
    ])
    assert th_mine["alert_level"] == "Red"
    assert th_mine["axes"]["security"] >= 70.0

    # 2) Critically Endangered Coelacanth -> High Ecological Priority, Green Operational Threat!
    th_eco = compute_threat_score([
        {"display_class": "Coelacanth", "category": "Marine Life", "confidence": 0.90, "distance_m": 4.0, "iucn_status": "CR"}
    ])
    assert th_eco["alert_level"] == "Green"
    assert th_eco["axes"]["ecological"] >= 80.0
    assert th_eco["axes"]["security"] == 0.0

    # 3) Active Pipeline Flange Leak -> High Safety + Ecological, Yellow/Red Alert!
    th_leak = compute_threat_score([
        {"display_class": "Pipeline Flange / Gas-Oil Leak Plume", "category": "Marine Debris", "confidence": 0.88, "distance_m": 3.0}
    ])
    assert th_leak["axes"]["safety"] >= 50.0
    assert th_leak["axes"]["ecological"] >= 75.0


def test_v9_exports_and_mcp_atlas():
    import api
    import mcp_server

    client = api.app.test_client()
    sample_dets = [
        {
            "display_class": "Giant Oarfish",
            "scientific_name": "Regalecus glesne",
            "category": "Marine Life",
            "confidence": 0.81,
            "distance_m": 5.2,
            "bearing_deg": 12.4,
            "estimated_size_m": 3.4,
            "rag_discovery": True,
            "lineage": "Chordata > Actinopterygii > Lampriformes > Regalecidae",
            "iucn_status": "LC",
        }
    ]

    r_cot = client.post("/api/export/cot", json={"filename": "dive01.jpg", "detections": sample_dets, "alert_level": "Green"})
    assert r_cot.status_code == 200
    d_cot = r_cot.get_json()
    assert d_cot["schema"] == "MITRE-CoT-JSON/2.0"
    assert len(d_cot["events"]) == 1
    assert d_cot["events"][0]["detail"]["jaldrishti"]["estimated_size_m"] == 3.4

    r_dwc = client.post("/api/export/darwin-core", json={"filename": "dive01.jpg", "detections": sample_dets})
    assert r_dwc.status_code == 200
    assert "Regalecus glesne" in r_dwc.get_data(as_text=True)

    r_cap = client.get("/api/v8/capabilities")
    d_cap = r_cap.get_json()
    assert d_cap["version"] == "9.0"
    assert d_cap["ocean_atlas_concepts"] >= 180

    mcp_res = mcp_server.handle_tool_call("query_ocean_atlas", {"query": "hydrothermal black smoker chimney", "top_k": 2})
    assert len(mcp_res["concepts"]) >= 1
    assert "Hydrothermal" in mcp_res["concepts"][0]["title"]


def test_csp_rescan_and_probe_roi_guards():
    import api
    from detection.species_classifier import MarineSpeciesClassifier

    client = api.app.test_client()
    # 1) CSP must allow data:/blob: for client-side enhanced image conversion & Re-Scan
    csp = client.get("/").headers.get("Content-Security-Policy", "")
    assert "connect-src 'self' data: blob:;" in csp

    # 2) Flat open-water patch must immediately return Background (Open Water) without hallucinating
    clf = MarineSpeciesClassifier.__new__(MarineSpeciesClassifier)
    clf.siglip_model = None
    clf.siglip_preprocess = None
    clf.siglip_text_feats = None
    clf.bioclip_model = None
    clf.bioclip_text_feats = None
    water_np = np.full((240, 320, 3), (14, 78, 112), dtype=np.uint8)
    probe = clf.probe_single_roi(water_np, [40.0, 40.0, 180.0, 180.0], is_point_click=True, allow_worms_net=False)
    assert probe["is_background"] is True
    assert "Background" in probe["display_class"]
    assert probe["discovery_mode"] == "background_gate"


def test_v9_video_uifm_depth_and_rag_parity():
    from video.temporal_enhancer import TemporalVideoEnhancer
    from video.temporal_rnn import TrackRecurrentMemory
    from video.tracker_engine import UnderwaterVideoTracker

    # 1) Shot-adaptive UIFM/Ancuti temporal video enhancer (zero flicker + scene-cut reset)
    enh = TemporalVideoEnhancer(enable_optical_flow=True)
    sample_im = np.array(Image.open(os.path.join("frontend", "samples", "barracuda_reef.jpg")).convert("RGB").resize((480, 270)))
    out0, st0 = enh.enhance_frame(sample_im)
    assert out0.shape == sample_im.shape and out0.dtype == np.uint8
    assert st0.engine in {"ancuti_temporal", "uifm_temporal", "unet_guided"}
    out1, st1 = enh.enhance_frame(sample_im)
    assert out1.shape == sample_im.shape and st1.engine == st0.engine and st1.scene_cut is False

    # 2) TrackRecurrentMemory preserves Boundless Ocean Atlas RAG metadata across Bi-RNN finalize
    mem = TrackRecurrentMemory(confirm_hits=1, confirm_window=3)
    mem.register_detection(7, 0, stage1_prior=0.72, area_ratio=0.10, raw_class="oarfish", is_pf=True)
    mem.update_keyframe(
        7,
        0,
        stage1_prior=0.72,
        area_ratio=0.10,
        sharpness=0.80,
        turbidity_index=0.20,
        classified={
            "display_class": "Giant Oarfish",
            "class": "giant_oarfish",
            "category": "Marine Life",
            "scientific_name": "Regalecus glesne",
            "confidence": 0.78,
            "classifier_source": "ocean_atlas_rag",
            "rag_discovery": True,
            "discovery_mode": "ocean_atlas_rag",
            "lineage": "Chordata > Actinopterygii > Lampriformes",
            "iucn_status": "LC",
            "matched_traits": ["ribbon_elongated"],
        },
        classifier=None,
    )
    final_ids = mem.finalize_bidirectional(classifier=None)
    assert 7 in final_ids
    assert final_ids[7]["display_class"] == "Giant Oarfish"
    assert final_ids[7]["rag_discovery"] is True
    assert final_ids[7]["lineage"] == "Chordata > Actinopterygii > Lampriformes"

    # 3) Tracker accepts dynamic prompt_preset, custom_prompts, enable_depth, and initializes peak_axes
    tr = UnderwaterVideoTracker(
        stride=3,
        fps=24.0,
        prompt_preset="reef_ecology",
        custom_prompts=["sunken anchor"],
        enable_depth=False,
    )
    assert tr.prompt_preset == "reef_ecology"
    assert tr.custom_prompts == ["sunken anchor"]
    assert set(tr.peak_axes.keys()) == {"security", "safety", "ecological"}
