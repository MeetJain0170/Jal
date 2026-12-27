"""
rag/retriever.py — JalDrishti v8 Hybrid BM25 + Trigram-Semantic + LightRAG + CRAG Retriever.

Upgrades over v7:
  1. Okapi BM25 lexical scoring fused via Reciprocal Rank Fusion (RRF) with
     character-trigram cosine similarity (handles plurals, scientific Latin names,
     and typos on CPU with zero extra model downloads).
  2. LightRAG / HippoRAG entity graph expansion (`rag/graph_store.py`) linking
     150+ marine species -> operational groups -> habitats -> IUCN -> SOPs.
  3. Corrective RAG (CRAG) relevance grader tagging every retrieved chunk as
     `correct`, `ambiguous`, or `incorrect` and returning structured retrieval
     diagnostics for the Developer Workbench.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

import config

_KB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge.json")
_KB_CACHE: Optional[List[Dict[str, Any]]] = None

# Docs that must ONLY appear when matching category subjects are actually present
_SUBJECT_GATED_IDS = {
    "ops-diver": {"diver", "scuba_diver", "person", "swimmer", "freediver", "commercial_diver"},
    "sec-uxo-mine": {"naval_mine", "submarine", "torpedo", "security_threat", "uxo_shell", "limpet_mine", "combat_diver"},
    "debris-ghost-gear": {
        "trash_net", "trash_wreckage", "trash_pipe", "debris", "fishing_net",
        "ghost_fishing_net", "shipwreck", "subsea_pipe", "marine_debris", "trash_tire", "trash_rope",
    },
    "ops-rov-infra": {"rov", "subsea_rov", "auv", "survey_grid", "subsea_pipeline", "pipeline_corrosion", "offshore_piling"},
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


def _char_trigrams(text: str) -> Counter:
    clean = re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())
    clean = re.sub(r"\s+", " ", clean).strip()
    if len(clean) < 3:
        return Counter([clean] if clean else [])
    return Counter(clean[i : i + 3] for i in range(len(clean) - 2))


def _cosine_counter(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values())) or 1.0
    nb = math.sqrt(sum(v * v for v in b.values())) or 1.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    return dot / (na * nb)


def _bm25_scores(
    query_tokens: List[str],
    doc_tokens_list: List[List[str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> List[float]:
    if not query_tokens or not doc_tokens_list:
        return [0.0] * len(doc_tokens_list)
    n_docs = len(doc_tokens_list)
    avg_dl = sum(len(d) for d in doc_tokens_list) / max(1, n_docs)
    df: Counter = Counter()
    for toks in doc_tokens_list:
        for t in set(toks):
            df[t] += 1

    scores: List[float] = []
    q_unique = set(query_tokens)
    for toks in doc_tokens_list:
        dl = len(toks)
        tf = Counter(toks)
        s = 0.0
        for t in q_unique:
            f = tf.get(t, 0)
            if f == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(1.0, avg_dl)))
        scores.append(s)
    return scores


def retrieve_with_crag(
    query: str,
    top_k: int = 4,
    detected_slugs: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Hybrid BM25 + Character-Trigram RRF + LightRAG Graph Expansion + CRAG Grading.
    Returns `(ranked_docs, retrieval_meta)`.
    """
    kb = load_knowledge_base()
    slugs = {_slugify(s) for s in (detected_slugs or set()) if s}

    # 1) LightRAG Entity Graph expansion
    graph_ctx: Dict[str, Any] = {"matched_entities": 0, "hops": 0, "triples": [], "species_cards": [], "expanded_tags": []}
    if getattr(config, "ENABLE_GRAPH_RAG", True):
        try:
            from rag.graph_store import get_marine_graph
            seed_terms = set(slugs) | set(_tokenize(query))
            graph_ctx = get_marine_graph().query_subgraph(seed_terms, max_hops=2)
        except Exception:
            pass

    expanded_query = f"{query or ''} {' '.join(graph_ctx.get('expanded_tags', []))}".strip()
    q_low = expanded_query.lower()
    q_list = _tokenize(q_low)
    q_tokens = set(q_list)
    q_tri = _char_trigrams(q_low)

    doc_texts = [
        f"{d.get('title', '')} {' '.join(d.get('tags', []))} {d.get('guidance', '')} {d.get('content', '')}"
        for d in kb
    ]
    doc_tokens = [_tokenize(t) for t in doc_texts]
    bm25 = _bm25_scores(q_list, doc_tokens)
    tri_sims = [_cosine_counter(q_tri, _char_trigrams(t)) for t in doc_texts]

    # Rank orders for Reciprocal Rank Fusion (RRF, k=30)
    bm25_order = {idx: rank for rank, idx in enumerate(sorted(range(len(kb)), key=lambda i: bm25[i], reverse=True), 1)}
    tri_order = {idx: rank for rank, idx in enumerate(sorted(range(len(kb)), key=lambda i: tri_sims[i], reverse=True), 1)}

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for i, doc in enumerate(kb):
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
        if slugs and doc.get("category") != "Water Optics" and tag_hits == 0 and bm25[i] < 1.2:
            continue

        rrf = (1.0 / (30.0 + bm25_order[i])) + (1.0 / (30.0 + tri_order[i]))
        raw_score = tag_hits * 2.0 + bm25[i] * 1.4 + tri_sims[i] * 5.0 + rrf * 25.0
        if raw_score > 0.35:
            doc_copy = dict(doc)
            # CRAG (Corrective RAG) chunk-level confidence grading
            crag_conf = round(min(0.99, raw_score / 18.0), 3)
            doc_copy["crag_grade"] = "correct" if crag_conf >= 0.45 else ("ambiguous" if crag_conf >= 0.22 else "incorrect")
            doc_copy["crag_score"] = crag_conf
            scored.append((raw_score, doc_copy))

    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        fallback = [dict(d, crag_grade="ambiguous", crag_score=0.25) for d in kb if d.get("id") not in _SUBJECT_GATED_IDS][:top_k]
        docs = fallback
    else:
        docs = [d for _, d in scored[:top_k]]

    correct_n = sum(1 for d in docs if d.get("crag_grade") == "correct")
    overall_grade = "correct" if correct_n >= 1 else "ambiguous"
    meta = {
        "mode": "hybrid_bm25_rrf_lightrag_crag",
        "crag_grade": overall_grade,
        "chunks_returned": len(docs),
        "chunks_correct": correct_n,
        "graph_entities_matched": graph_ctx.get("matched_entities", 0),
        "graph_hops": graph_ctx.get("hops", 0),
        "graph_total_nodes": graph_ctx.get("total_graph_nodes", 0),
        "graph_triples": graph_ctx.get("triples", [])[:8],
        "species_cards": graph_ctx.get("species_cards", [])[:4],
    }
    return docs, meta


def retrieve_context(
    query: str,
    top_k: int = 4,
    detected_slugs: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Backward-compatible wrapper returning ranked docs with CRAG metadata attached."""
    docs, _ = retrieve_with_crag(query, top_k=top_k, detected_slugs=detected_slugs)
    return docs
