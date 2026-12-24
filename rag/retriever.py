"""
rag/retriever.py — Lightweight Maritime & Underwater RAG Retriever.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List

_KB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge.json")
_KB_CACHE: List[Dict[str, Any]] | None = None


def load_knowledge_base() -> List[Dict[str, Any]]:
    global _KB_CACHE
    if _KB_CACHE is None:
        with open(_KB_PATH, "r", encoding="utf-8") as f:
            _KB_CACHE = json.load(f)
    return _KB_CACHE


def retrieve_context(query: str, top_k: int = 4) -> List[Dict[str, Any]]:
    """Score knowledge entries by tag + term overlap and return top_k matches."""
    kb = load_knowledge_base()
    q_tokens = set(re.findall(r"[a-z0-9_]+", (query or "").lower()))
    if not q_tokens:
        return kb[:top_k]

    scored = []
    for doc in kb:
        tags = {t.lower() for t in doc.get("tags", [])}
        text_tokens = set(re.findall(r"[a-z0-9_]+", f"{doc.get('title','')} {doc.get('guidance','')}".lower()))
        tag_hits = sum(3 for t in tags if t in (query or "").lower() or any(w in t for w in q_tokens))
        term_hits = len(q_tokens & text_tokens)
        score = tag_hits + term_hits
        if score > 0:
            scored.append((score, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return kb[:top_k]
    return [doc for _, doc in scored[:top_k]]
