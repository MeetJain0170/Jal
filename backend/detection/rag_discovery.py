"""
detection/rag_discovery.py — Boundless Zero-Shot Multimodal RAG Unknown-Object Resolver.

When Stage-2's Out-of-Distribution (OOD) Novelty Gate fires on an unfamiliar
underwater organism, deep-sea fauna, industrial asset, geological formation,
archaeological artifact, or uncatalogued naval hazard:
  1. Reuses the already-computed 512-D DFN-CLIP crop embedding (0 extra ViT cost!)
     to decompose 48 visual morphology & material traits (`< 0.2 ms`).
  2. Queries the 200+ Concept Ocean Atlas (`rag/ocean_atlas.py`) via Cross-Modal
     Reciprocal Rank Fusion (Visual Embedding Cosine + Trait BM25 + YOLOE-PF 4,585
     hint + Pinhole Metric Size Compatibility) in `< 2 ms`.
  3. Optionally enriches verified biological discoveries with WoRMS AphiaID lineage
     (strictly cached / non-blocking).
  4. Never silently drops or hallucinates: if certainty is moderate, transparently
     falls back to the highest verified Taxonomic Order/Family or Material Class!
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from detection.visual_traits import extract_visual_traits
from rag.ocean_atlas import get_ocean_atlas
from rag.worms_client import lookup_worms_taxon


def resolve_unknown_crop_via_rag(
    *,
    dfn_emb: Optional[np.ndarray],
    pf_raw_label: str = "",
    estimated_size_m: Optional[float] = None,
    stage1_prior: float = 0.50,
    allow_worms_net: bool = False,
) -> Dict[str, Any]:
    """
    Resolve an OOD / unmapped-PF underwater crop via Zero-Shot Cross-Modal Ocean Atlas RAG.
    Runs in < 5 ms locally on CPU.
    """
    atlas = get_ocean_atlas()
    trait_info = extract_visual_traits(dfn_emb, top_k=4)
    # Keep ONLY traits with genuine visual correlation (cosine >= 0.22) so sunlit fish
    # never pull random deep-sea or unrelated trait tags!
    traits = [t for t in (trait_info.get("traits") or []) if float(t.get("score", 0.0)) >= 0.22]
    super_dom = trait_info.get("super_domain", "unknown")

    pf_clean = str(pf_raw_label or "").replace("_", " ").strip()
    if pf_clean.lower() in {"marine fauna", "fathomnet object", "marine target", "object", "roi probe"}:
        pf_clean = ""

    # Only use verbose trait descriptions for lexical search when visual_emb is absent;
    # when visual_emb is present, let direct CLIP cosine similarity drive Atlas ranking cleanly!
    if dfn_emb is None:
        query_text = " ".join(p for p in ([pf_clean] + [t["description"] for t in traits[:3]]) if p)
    else:
        query_text = pf_clean

    candidates = atlas.search_cross_modal(
        query_text=query_text,
        visual_emb=dfn_emb,
        estimated_size_m=estimated_size_m,
        top_k=3,
    )

    if not candidates:
        fallback_name = pf_clean.title() if pf_clean else "Uncatalogued Subsea Contact"
        return {
            "resolved": False,
            "display_class": fallback_name,
            "class": fallback_name.lower().replace(" ", "_"),
            "category": "Object",
            "scientific_name": "Pending Taxonomic Review",
            "lineage": f"Open-World > {super_dom}",
            "confidence": round(max(0.22, min(0.55, stage1_prior * 0.65)), 4),
            "rag_discovery": True,
            "discovery_mode": "novel_uncatalogued",
            "matched_traits": [t["trait"] for t in traits[:4]],
            "atlas_candidates": [],
            "hazard_profile": {"security": 10.0, "safety": 15.0, "ecological": 25.0},
            "iucn_status": "DD",
        }

    top = candidates[0]
    score = float(top.get("atlas_score", 0.0))
    vis_sim = top.get("visual_sim")
    vis_gap = float(top.get("atlas_gap") or 0.0)
    vis_sm = float(top.get("atlas_softmax") or 0.0)
    if vis_sim is not None:
        # Require BOTH decent visual cosine AND a peaked distribution (not flat-entropy noise)
        is_strong = (float(vis_sim) >= 0.265 and (vis_gap >= 0.015 or vis_sm >= 0.14)) or (score >= 0.46)
    else:
        is_strong = score >= 0.44

    # Honest taxonomic fallback when the organism/object is truly novel
    lineage = str(top.get("lineage") or "")
    lineage_parts = [p.strip() for p in lineage.split(">") if p.strip()]
    higher_taxon = lineage_parts[-2] if len(lineage_parts) >= 2 else (lineage_parts[-1] if lineage_parts else top.get("category", "Marine Contact"))

    if is_strong:
        disp = str(top["title"])
        mode = "ocean_atlas_rag"
        conf = max(0.32, min(0.88, 0.42 * float(stage1_prior) + 0.58 * min(0.95, score * 1.15)))
    else:
        disp = f"{pf_clean.title()} ({higher_taxon})" if pf_clean else f"Novel Contact ({higher_taxon})"
        mode = "open_world_family_fallback"
        conf = max(0.24, min(0.62, 0.45 * float(stage1_prior) + 0.55 * min(0.75, score)))

    worms = None
    if top.get("category") == "Marine Life":
        worms = lookup_worms_taxon(str(top.get("scientific_name") or ""), allow_network=allow_worms_net)

    return {
        "resolved": is_strong,
        "display_class": disp,
        "class": str(top["title"]).lower().replace(" ", "_"),
        "category": str(top.get("category") or "Marine Life"),
        "scientific_name": (worms or {}).get("valid_name") or str(top.get("scientific_name") or ""),
        "lineage": (worms or {}).get("lineage") or lineage,
        "aphia_id": (worms or {}).get("aphia_id"),
        "confidence": round(float(conf), 4),
        "rag_discovery": True,
        "discovery_mode": mode,
        "atlas_id": top.get("id"),
        "atlas_guidance": top.get("guidance", ""),
        "matched_traits": [t["trait"] for t in traits[:4]],
        "super_domain": super_dom,
        "atlas_candidates": [
            {
                "title": c["title"],
                "scientific_name": c.get("scientific_name", ""),
                "score": c["atlas_score"],
                "visual_sim": c.get("visual_sim"),
                "atlas_softmax": c.get("atlas_softmax"),
                "atlas_gap": c.get("atlas_gap"),
            }
            for c in candidates
        ],
        "hazard_profile": top.get("hazard_profile") or {"security": 0.0, "safety": 10.0, "ecological": 25.0},
        "iucn_status": top.get("iucn", "N/A"),
    }
