"""
rag/retriever.py — Hybrid TF-IDF Cosine + Subject-Gated Maritime RAG Retriever.
Prevents spurious substring hits (e.g. matching "diver" against "visibility"),
separates subject-gated SOPs (diver/UXO/debris) from general ecological/optical
guidance, and scores semantic similarity across both knowledge.json and synced
mission survey logs.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set

_KB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge.json")
_KB_CACHE: Optional[List[Dict[str, Any]]] = None

# Docs that must ONLY appear when matching category subjects are actually present
_SUBJECT_GATED_IDS = {
    "ops-diver": {"diver", "scuba_diver", "person", "swimmer"},
    "sec-uxo-mine": {"naval_mine", "submarine", "torpedo", "security_threat"},
    "debris-ghost-gear": {"trash_net", "trash_wreckage", "trash_pipe", "debris", "fishing_net", "shipwreck", "subsea_pipe", "marine_debris"},
}


def load_knowledge_base(force_reload: bool = False) -> List[Dict[str, Any]]:
    global _KB_CACHE
    if _KB_CACHE is None or force_reload:
        with open(_KB_PATH, "r", encoding="utf-8") as f:
            _KB_CACHE = json.load(f)
    return _KB_CACHE


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]{2,}", (text or "").lower())


def _tfidf_cosine(query_tokens: List[str], doc_tokens_list: List[List[str]]) -> List[float]:
    if not query_tokens or not doc_tokens_list:
        return [0.0] * len(doc_tokens_list)
    n_docs = len(doc_tokens_list)
    df: Counter = Counter()
    for toks in doc_tokens_list:
        for t in set(toks):
            df[t] += 1

    def idf(t: str) -> float:
        return math.log((n_docs + 1.0) / (df.get(t, 0) + 1.0)) + 1.0

    q_tf = Counter(query_tokens)
    q_vec = {t: c * idf(t) for t, c in q_tf.items()}
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

    sims: List[float] = []
    for toks in doc_tokens_list:
        d_tf = Counter(toks)
        d_vec = {t: c * idf(t) for t, c in d_tf.items()}
        d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
        dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
        sims.append(dot / (q_norm * d_norm))
    return sims


def retrieve_context(
    query: str,
    top_k: int = 4,
    detected_slugs: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Hybrid score combining exact subject-gated tags + TF-IDF cosine similarity."""
    kb = load_knowledge_base()
    q_low = (query or "").lower()
    q_list = _tokenize(q_low)
    q_tokens = set(q_list)
    slugs = {_slugify(s) for s in (detected_slugs or set()) if s}

    doc_tokens = [
        _tokenize(f"{d.get('title', '')} {' '.join(d.get('tags', []))} {d.get('guidance', '')} {d.get('content', '')}")
        for d in kb
    ]
    cos_sims = _tfidf_cosine(q_list, doc_tokens)

    scored = []
    for doc, cos_sim in zip(kb, cos_sims):
        doc_id = doc.get("id", "")
        gate = _SUBJECT_GATED_IDS.get(doc_id)
        if gate is not None and slugs and not (slugs & gate):
            continue
        if gate is not None and not slugs and not (q_tokens & gate):
            continue

        tags = [t.lower() for t in doc.get("tags", [])]
        tag_hits = 0
        for tag in tags:
            if re.search(rf"\b{re.escape(tag)}\b", q_low):
                tag_hits += 4
            else:
                tag_words = set(_tokenize(tag))
                if tag_words and tag_words.issubset(q_tokens):
                    tag_hits += 3

        if doc_id == "optics-clear" and any(w in q_low for w in ("high", "severe", "low visibility", "murky", "cavern")):
            continue

        if slugs and doc.get("category") != "Water Optics" and tag_hits == 0:
            continue

        score = tag_hits * 2.0 + cos_sim * 8.0
        if score > 0.15:
            scored.append((score, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return [d for d in kb if d.get("id") not in _SUBJECT_GATED_IDS][:top_k]
    return [doc for _, doc in scored[:top_k]]
