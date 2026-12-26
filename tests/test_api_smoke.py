"""
tests/test_api_smoke.py — Fast API smoke tests for CI and local verification.
Runs against Flask's test_client() without downloading multi-GB weights.
"""
from __future__ import annotations

import io
import os
import sys
from unittest.mock import patch

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Force cloud + lazy mode before importing api so CI never downloads weights
os.environ.setdefault("JALDRISHTI_PROFILE", "cloud")
os.environ.setdefault("LAZY_LOAD_MODELS", "true")
os.environ.setdefault("ENABLE_MIDAS", "false")
os.environ.setdefault("ENABLE_SPECIES_CLASSIFIER", "false")

import api  # noqa: E402


def _sample_image_bytes() -> bytes:
    sample_path = os.path.join(ROOT, "static", "samples", "subsea_divers.jpg")
    if os.path.exists(sample_path):
        with open(sample_path, "rb") as f:
            return f.read()
    buf = io.BytesIO()
    Image.new("RGB", (128, 96), color=(18, 92, 110)).save(buf, format="JPEG")
    return buf.getvalue()


def test_health_and_status():
    client = api.app.test_client()

    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.get_json()
    assert body["status"] == "ok"
    assert body["service"] == "jaldrishti"

    r2 = client.get("/api/status")
    assert r2.status_code == 200
    s = r2.get_json()
    assert "modules" in s
    assert s["runtime_profile"] in {"cloud", "lite", "balanced", "full"}


def test_samples_and_video_samples():
    client = api.app.test_client()

    r = client.get("/api/samples")
    assert r.status_code == 200
    body = r.get_json()
    assert body["success"] is True
    assert len(body["samples"]) >= 1

    r2 = client.get("/api/video/samples")
    assert r2.status_code == 200
    assert r2.get_json()["success"] is True


def test_enhance_and_water_optics():
    client = api.app.test_client()
    img_bytes = _sample_image_bytes()

    with patch.object(api, "_load_model", return_value=None):
        r = client.post(
            "/api/enhance",
            data={"image": (io.BytesIO(img_bytes), "sample.jpg")},
            content_type="multipart/form-data",
        )
    assert r.status_code == 200
    data = r.get_json()
    assert data["success"] is True
    assert data["enhanced_image"].startswith("data:image/")
    assert data["uiqm"] is not None

    r2 = client.post(
        "/api/analyze-water",
        data={"image": (io.BytesIO(img_bytes), "sample.jpg")},
        content_type="multipart/form-data",
    )
    assert r2.status_code == 200
    wq = r2.get_json()
    assert wq["success"] is True
    assert "visibility_range_meters" in wq


def test_rag_agent_and_n8n_preview():
    client = api.app.test_client()

    r = client.post("/api/rag/query", json={"query": "shark turbidity", "top_k": 2})
    assert r.status_code == 200
    assert r.get_json()["success"] is True

    r2 = client.post(
        "/api/agent/brief",
        json={
            "detections": [{"display_class": "Reef Shark", "class": "reef_shark", "confidence": 0.85}],
            "threat_score": 24.0,
            "alert_level": "Yellow",
            "water": {"visibility_range_meters": 6.5, "turbidity_level": "Moderate", "environment_type": "Coastal Reef"},
        },
    )
    assert r2.status_code == 200
    brief = r2.get_json()
    assert brief["success"] is True
    assert len(brief["summary"]) > 20

    r3 = client.post(
        "/api/webhooks/n8n",
        json={"filename": "sample.jpg", "alert_level": "Yellow", "threat_score": 24.0, "detections": []},
    )
    assert r3.status_code == 200
    n8n = r3.get_json()
    assert n8n["success"] is True
    assert "payload" in n8n


def test_metrics_feedback_missions_and_rag_ask():
    client = api.app.test_client()

    rm = client.get("/metrics")
    assert rm.status_code == 200
    assert b"jaldrishti_requests_total" in rm.data

    rf = client.post(
        "/api/feedback",
        json={"filename": "shark.jpg", "predicted_label": "Reef Fish", "corrected_label": "Great White Shark", "confidence": 0.59},
    )
    assert rf.status_code == 200
    assert rf.get_json()["success"] is True

    rexp = client.get("/api/feedback/export")
    assert rexp.status_code == 200
    assert rexp.get_json()["count"] >= 1

    rmis = client.get("/api/missions")
    assert rmis.status_code == 200
    assert rmis.get_json()["success"] is True

    rask = client.post("/api/rag/ask", json={"question": "How should divers handle a reef shark in turbid water?"})
    assert rask.status_code == 200
    ask_body = rask.get_json()
    assert ask_body["success"] is True
    assert len(ask_body["answer"]) > 10

