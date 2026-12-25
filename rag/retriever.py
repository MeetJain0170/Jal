"""
rag/retriever.py — Strictly Word/Phrase-Matched Maritime & Underwater RAG Retriever.
Prevents spurious substring hits (e.g. matching "diver" against "visibility") and
separates subject-gated SOPs (diver/UXO/debris) from general ecological/optical guidance.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Set

_KB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge.json")
_KB_CACHE: Optional[List[Dict[str, Any]]] = None

# Docs that must ONLY appear when matching category subjects are actually present
_SUBJECT_GATED_IDS = {
    "ops-diver": {"diver", "scuba_diver", "person", "swimmer"},
    "sec-uxo-mine": {"naval_mine", "submarine", "torpedo", "security_threat"},
    "debris-ghost-gear": {"trash_net", "trash_wreckage", "trash_pipe", "debris", "fishing_net", "shipwreck", "subsea_pipe", "marine_debris"},
}


def load_knowledge_base() -> List[Dict[str, Any]]:
    global _KB_CACHE
    if _KB_CACHE is None:
        with open(_KB_PATH, "r", encoding="utf-8") as f:
            _KB_CACHE = json.load(f)
    return _KB_CACHE


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")


def retrieve_context(
    query: str,
    top_k: int = 4,
    detected_slugs: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Score knowledge entries cleanly by exact word/phrase tags without substring leakage."""
    kb = load_knowledge_base()
    q_low = (query or "").lower()
    q_tokens = set(re.findall(r"[a-z0-9_]+", q_low))
    slugs = {_slugify(s) for s in (detected_slugs or set()) if s}

    scored = []
    for doc in kb:
        doc_id = doc.get("id", "")
        gate = _SUBJECT_GATED_IDS.get(doc_id)
        if gate is not None and not (slugs & gate):
            continue

        tags = [t.lower() for t in doc.get("tags", [])]
        tag_hits = 0
        for tag in tags:
            if re.search(rf"\b{re.escape(tag)}\b", q_low):
                tag_hits += 4
            else:
                tag_words = set(re.findall(r"[a-z0-9_]+", tag))
                if tag_words and tag_words.issubset(q_tokens):
                    tag_hits += 3

        if doc_id == "optics-clear" and any(w in q_low for w in ("high", "severe", "low visibility", "murky", "cavern")):
            continue

        text_tokens = set(re.findall(r"[a-z0-9_]+", f"{doc.get('title', '')} {doc.get('guidance', '')}".lower()))
        term_hits = len(q_tokens & text_tokens)
        # Non-optical biology/SOP docs require at least 1 explicit tag match when subjects were given
        if slugs and doc.get("category") != "Water Optics" and tag_hits == 0:
            continue
        score = tag_hits * 2 + term_hits
        if score > 0:
            scored.append((score, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        # Never return subject-gated SOPs as blind fallbacks
        return [d for d in kb if d.get("id") not in _SUBJECT_GATED_IDS][:top_k]
    return [doc for _, doc in scored[:top_k]]
