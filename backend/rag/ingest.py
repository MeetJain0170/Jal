"""
rag/ingest.py — Ingest NOAA/IUCN Markdown/Text Docs & Past Mission Logs into JalDrishti RAG KB.

Usage:
  python rag/ingest.py --docs-dir data/maritime_docs
  python rag/ingest.py --sync-missions
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from db.store import get_store

KB_PATH = ROOT / "rag" / "knowledge.json"


def _load_kb() -> List[Dict[str, Any]]:
    if KB_PATH.exists():
        return json.loads(KB_PATH.read_text(encoding="utf-8"))
    return []


def _save_kb(entries: List[Dict[str, Any]]) -> None:
    KB_PATH.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def ingest_markdown_dir(docs_dir: Path, category: str = "Maritime Reference") -> int:
    if not docs_dir.exists():
        print(f"[skip] Docs directory not found: {docs_dir}")
        return 0
    kb = _load_kb()
    existing_ids = {str(e.get("id")) for e in kb}
    added = 0
    for fpath in sorted(docs_dir.rglob("*.md")):
        doc_id = "doc-" + re.sub(r"[^a-z0-9]+", "-", fpath.stem.lower()).strip("-")
        if doc_id in existing_ids:
            continue
        text = fpath.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        title = fpath.stem.replace("_", " ").replace("-", " ").title()
        words = sorted({w for w in re.findall(r"[a-z]{4,}", text.lower())})[:18]
        kb.append({
            "id": doc_id,
            "title": title,
            "category": category,
            "tags": words,
            "content": text[:1600],
        })
        existing_ids.add(doc_id)
        added += 1
    if added:
        _save_kb(kb)
    print(f"Ingested {added} markdown documents into {KB_PATH}.")
    return added


def sync_mission_logs(limit: int = 25) -> int:
    missions = get_store().list_missions(limit=limit)
    kb = _load_kb()
    existing_ids = {str(e.get("id")) for e in kb}
    added = 0
    for m in missions:
        doc_id = f"mission-{m['id']}"
        if doc_id in existing_ids:
            continue
        content = (
            f"Mission {m['id']} ({m['created_at']}): {m['filename']} [{m['media_type']}], "
            f"alert={m.get('alert_level')} ({m.get('threat_score')}/100), "
            f"detections={m.get('detection_count')}, visibility={m.get('visibility_m')}m. "
            f"{m.get('summary') or ''}"
        ).strip()
        kb.append({
            "id": doc_id,
            "title": f"Survey Log: {m['filename']}",
            "category": "Mission History",
            "tags": ["mission", "survey", str(m.get("alert_level") or "green").lower(), str(m.get("media_type") or "image")],
            "content": content,
        })
        existing_ids.add(doc_id)
        added += 1
    if added:
        _save_kb(kb)
    print(f"Synced {added} mission logs into {KB_PATH}.")
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest reference docs and mission logs into JalDrishti RAG.")
    parser.add_argument("--docs-dir", type=str, default="")
    parser.add_argument("--sync-missions", action="store_true")
    args = parser.parse_args()

    if args.docs_dir:
        ingest_markdown_dir(Path(args.docs_dir))
    if args.sync_missions:
        sync_mission_logs()


if __name__ == "__main__":
    main()
