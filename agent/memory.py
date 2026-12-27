"""
agent/memory.py — Reflexion Episodic Memory & Active Learning Store (MemGPT / Reflexion inspired).

Captures operator "Flag" corrections and recurring misclassifications into a
persistent episodic memory (`outputs/reflexion_memory.json`) so the Vision Agent
Orchestrator can warn operators about known edge cases and export hard-negative
training samples.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List

import config

_MEMORY_PATH = os.path.join(config.OUTPUT_DIR, "reflexion_memory.json")


def _load_memory() -> List[Dict[str, Any]]:
    if not os.path.isfile(_MEMORY_PATH):
        return []
    try:
        with open(_MEMORY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_memory(rows: List[Dict[str, Any]]) -> None:
    try:
        os.makedirs(os.path.dirname(_MEMORY_PATH), exist_ok=True)
        with open(_MEMORY_PATH, "w", encoding="utf-8") as f:
            json.dump(rows[-200:], f, indent=2)
    except Exception:
        pass


def record_reflexion_lesson(
    predicted_label: str,
    corrected_label: str,
    *,
    confidence: float = 0.0,
    note: str = "",
) -> Dict[str, Any]:
    rows = _load_memory()
    lesson = {
        "timestamp": round(time.time(), 2),
        "predicted": str(predicted_label or "").strip(),
        "corrected": str(corrected_label or "").strip(),
        "confidence": round(float(confidence or 0.0), 3),
        "note": str(note or "").strip()[:240],
        "rule": (
            f"Operator flagged '{predicted_label}' -> '{corrected_label}' "
            f"(conf {round(float(confidence or 0.0) * 100)}%). Verify visual anatomy before trusting."
        ),
    }
    rows.append(lesson)
    _save_memory(rows)
    return lesson


def query_relevant_lessons(detected_labels: List[str], limit: int = 3) -> List[Dict[str, Any]]:
    rows = _load_memory()
    if not rows or not detected_labels:
        return []
    norm = {str(lbl).strip().lower() for lbl in detected_labels if lbl}
    hits = [r for r in reversed(rows) if str(r.get("predicted", "")).strip().lower() in norm]
    return hits[:limit]


def get_memory_stats() -> Dict[str, Any]:
    rows = _load_memory()
    return {
        "total_lessons": len(rows),
        "recent": list(reversed(rows[-5:])),
    }
