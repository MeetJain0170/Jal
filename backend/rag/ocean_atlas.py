"""
rag/ocean_atlas.py — Boundless Ocean Encyclopedia & Taxonomic Atlas Index.

Combines:
  1. `rag/ocean_atlas.json` (Deep-sea, mesopelagic, polar, hydrothermal, naval MCM,
     offshore energy, scientific instrumentation, archaeological wrecks, and ghost gear)
  2. All 150+ hierarchical entries from `detection/taxonomy.json`
into ONE unified searchable Cross-Modal Ocean Atlas (~200+ rich diagnostic concepts
that grows dynamically whenever new discoveries are promoted).

Supports ultra-fast (< 2 ms) Cross-Modal Reciprocal Rank Fusion combining:
  - Direct CLIP/BioCLIP visual similarity to pre-cached concept text embeddings
  - BM25 lexical matching on extracted 48-trait visual morphology + YOLOE-PF tags
  - Physical Size Compatibility (pinhole `estimated_size_m` vs `typical_size_m`)
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

import config

logger = logging.getLogger("JalOceanAtlas")

_ATLAS_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ocean_atlas.json")
_TAXONOMY_JSON = os.path.join(config.BACKEND_DIR, "detection", "taxonomy.json")
_ATLAS_SINGLETON: Optional["OceanAtlasIndex"] = None

# Default typical metric size bounds [min_m, max_m] by taxonomy group when unspecified
_DEFAULT_SIZE_BY_GROUP: Dict[str, Tuple[float, float]] = {
    "Pelagic & Apex Predators": (0.8, 14.0),
    "Reef & Benthic Fauna": (0.04, 1.8),
    "Invasive & Venomous Species": (0.05, 1.5),
    "Marine Debris & Ghost Gear": (0.08, 12.0),
    "Subsea Infrastructure & ROV/AUV": (0.3, 18.0),
    "Maritime Security & UXO": (0.4, 25.0),
}

_DEFAULT_HAZARD_BY_RISK: Dict[str, Dict[str, float]] = {
    "critical": {"security": 92.0, "safety": 88.0, "ecological": 15.0},
    "high": {"security": 22.0, "safety": 55.0, "ecological": 45.0},
    "medium": {"security": 8.0, "safety": 24.0, "ecological": 30.0},
    "low": {"security": 0.0, "safety": 3.0, "ecological": 18.0},
}


def _tok(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]{2,}", (text or "").lower())


class OceanAtlasIndex:
    def __init__(self) -> None:
        self.entries: List[Dict[str, Any]] = []
        self.by_title: Dict[str, Dict[str, Any]] = {}
        self.by_slug: Dict[str, Dict[str, Any]] = {}
        self._doc_tokens: List[List[str]] = []
        self._df: Counter = Counter()
        self._avg_dl: float = 1.0
        self._dfn_embeds: Optional[torch.Tensor] = None
        self._dfn_hash: str = ""
        self._load_all()

    def _load_all(self) -> None:
        entries: List[Dict[str, Any]] = []
        seen_titles = set()

        # 1) Load rich deep-sea / naval / industrial / archaeological Atlas entries
        if os.path.isfile(_ATLAS_JSON):
            try:
                with open(_ATLAS_JSON, "r", encoding="utf-8") as f:
                    for row in json.load(f):
                        title = str(row.get("title") or "").strip()
                        if not title or title.lower() in seen_titles:
                            continue
                        seen_titles.add(title.lower())
                        entries.append(row)
            except Exception as exc:
                logger.warning("Failed reading ocean_atlas.json: %s", exc)

        # 2) Auto-merge every entry in detection/taxonomy.json so the Atlas covers 100% of taxonomy too
        if os.path.isfile(_TAXONOMY_JSON):
            try:
                with open(_TAXONOMY_JSON, "r", encoding="utf-8") as f:
                    tax = json.load(f)
                for row in tax.get("classes", []):
                    disp = str(row.get("display_class") or "").strip()
                    if not disp or disp.lower() in seen_titles:
                        continue
                    seen_titles.add(disp.lower())
                    grp = str(row.get("group") or "Reef & Benthic Fauna")
                    risk = str(row.get("risk") or "low").lower()
                    cat = str(row.get("category") or "Marine Life")
                    iucn = str(row.get("iucn") or "N/A").upper()
                    hab = str(row.get("habitat") or "reef").lower()
                    sci = str(row.get("scientific_name") or disp)
                    sz = list(_DEFAULT_SIZE_BY_GROUP.get(grp, (0.05, 3.0)))
                    hp = dict(_DEFAULT_HAZARD_BY_RISK.get(risk, {"security": 0.0, "safety": 4.0, "ecological": 15.0}))
                    if cat == "Security Threat":
                        hp["security"] = max(hp["security"], 85.0)
                    elif cat == "Marine Life" and iucn in {"CR", "EN"}:
                        hp["ecological"] = max(hp["ecological"], 75.0)
                    elif cat == "Marine Life" and iucn == "VU":
                        hp["ecological"] = max(hp["ecological"], 52.0)
                    if grp == "Invasive & Venomous Species":
                        hp["safety"] = max(hp["safety"], 58.0)
                        hp["ecological"] = max(hp["ecological"], 65.0)
                        hp["security"] = 0.0
                    entries.append({
                        "id": f"tax-{row.get('slug', disp.lower().replace(' ', '_'))}",
                        "title": disp,
                        "scientific_name": sci,
                        "lineage": f"{cat} > {grp} > {sci}",
                        "category": cat,
                        "realm": hab,
                        "typical_size_m": sz,
                        "diagnostic_traits": [disp.lower(), sci.lower(), grp.lower(), f"{hab} underwater", cat.lower()],
                        "hazard_profile": hp,
                        "iucn": iucn,
                        "guidance": f"{disp} ({sci}) typically inhabits {hab} zones ({grp}). Maintain safe observational standoff.",
                    })
            except Exception as exc:
                logger.warning("Failed merging taxonomy.json into OceanAtlas: %s", exc)

        self.entries = entries
        self.by_title = {e["title"].lower(): e for e in entries}
        self.by_slug = {
            re.sub(r"[^a-z0-9]+", "_", e["title"].lower()).strip("_"): e
            for e in entries
        }
        self._doc_tokens = [
            _tok(
                f"{e.get('title', '')} {e.get('scientific_name', '')} {e.get('lineage', '')} "
                f"{e.get('category', '')} {e.get('realm', '')} {' '.join(e.get('diagnostic_traits', []))} {e.get('guidance', '')}"
            )
            for e in entries
        ]
        self._df = Counter()
        for toks in self._doc_tokens:
            for t in set(toks):
                self._df[t] += 1
        self._avg_dl = sum(len(d) for d in self._doc_tokens) / max(1, len(self._doc_tokens))

    def lookup(self, name_or_slug: str) -> Optional[Dict[str, Any]]:
        if not name_or_slug:
            return None
        key = name_or_slug.strip().lower()
        if key in self.by_title:
            return self.by_title[key]
        sl = re.sub(r"[^a-z0-9]+", "_", key).strip("_")
        return self.by_slug.get(sl)

    def ensure_clip_embeddings(self, siglip_model: Any, tokenizer: Any, device: torch.device, model_id: str = "") -> Optional[torch.Tensor]:
        """Encode all Ocean Atlas diagnostic text embeddings once and cache to disk (<5ms reload)."""
        if siglip_model is None or tokenizer is None or not self.entries:
            return None
        sig = f"v2_neutral|{model_id}|{len(self.entries)}|" + ",".join(e["id"] for e in self.entries[:50])
        hsh = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]
        if self._dfn_embeds is not None and self._dfn_hash == hsh:
            return self._dfn_embeds

        cache_path = os.path.join(config.CHECKPOINT_DIR, "ocean_atlas_embeds.pt")
        if os.path.isfile(cache_path):
            try:
                blob = torch.load(cache_path, map_location=device, weights_only=True)
                if isinstance(blob, dict) and blob.get("hash") == hsh and blob.get("feats") is not None:
                    feats = blob["feats"].to(device)
                    if feats.shape[0] == len(self.entries):
                        self._dfn_embeds = feats
                        self._dfn_hash = hsh
                        return self._dfn_embeds
            except Exception:
                pass

        # Uniform neutral 2-prompt ensemble for ALL entries (eliminates length/verbosity bias
        # that previously inflated rare deep-sea/industrial entries over common marine fauna).
        prompts_a = [f"underwater photo of {e['title']}" for e in self.entries]
        prompts_b = [
            f"a photo of {e['title']}"
            + (f" ({e['scientific_name']})" if e.get("scientific_name") else "")
            + f", {str(e.get('category') or 'underwater').lower()}"
            for e in self.entries
        ]
        ctx_len = getattr(siglip_model, "context_length", 77)

        def _encode_list(plist: List[str]) -> torch.Tensor:
            chunks: List[torch.Tensor] = []
            for i in range(0, len(plist), 64):
                batch = plist[i : i + 64]
                try:
                    toks = tokenizer(batch, context_length=ctx_len).to(device)
                except TypeError:
                    toks = tokenizer(batch).to(device)
                f = siglip_model.encode_text(toks)
                f = f / f.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                chunks.append(f)
            return torch.cat(chunks, dim=0)

        with torch.no_grad():
            fa = _encode_list(prompts_a)
            fb = _encode_list(prompts_b)
            stacked = fa + fb
            stacked = stacked / stacked.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        self._dfn_embeds = stacked
        self._dfn_hash = hsh
        try:
            torch.save({"hash": hsh, "feats": stacked.detach().cpu()}, cache_path)
        except Exception:
            pass
        return self._dfn_embeds

    @staticmethod
    def _size_compatibility(estimated_size_m: Optional[float], bounds: List[float]) -> float:
        """Return [0.25 .. 1.0] compatibility factor between pinhole metric size and biological/asset bounds."""
        if estimated_size_m is None or not bounds or len(bounds) < 2:
            return 0.80
        lo, hi = float(bounds[0]), float(bounds[1])
        sz = float(estimated_size_m)
        if lo * 0.45 <= sz <= hi * 2.2:
            return 1.0
        if lo * 0.18 <= sz <= hi * 4.5:
            return 0.65
        return 0.30

    def search_cross_modal(
        self,
        *,
        query_text: str = "",
        visual_emb: Optional[np.ndarray] = None,
        estimated_size_m: Optional[float] = None,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Cross-Modal Reciprocal Rank Fusion (< 2 ms) combining:
          1. CLIP visual-to-atlas cosine similarity (when visual_emb + atlas embeds loaded)
          2. Okapi BM25 over diagnostic traits + PF hint + lineage
          3. Physical metric size compatibility
        """
        n = len(self.entries)
        if n == 0:
            return []

        q_toks = _tok(query_text)
        bm25_scores = np.zeros(n, dtype=np.float32)
        if q_toks:
            q_uniq = set(q_toks)
            for i, dtoks in enumerate(self._doc_tokens):
                tf = Counter(dtoks)
                dl = len(dtoks)
                s = 0.0
                for t in q_uniq:
                    f = tf.get(t, 0)
                    if f == 0:
                        continue
                    idf = math.log(1.0 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                    s += idf * (f * 2.5) / (f + 1.5 * (0.25 + 0.75 * dl / max(1.0, self._avg_dl)))
                bm25_scores[i] = s

        vis_scores = np.zeros(n, dtype=np.float32)
        vis_softmax = np.zeros(n, dtype=np.float32)
        vis_gap = 0.0
        has_vis = False
        if visual_emb is not None and self._dfn_embeds is not None:
            v = torch.as_tensor(visual_emb, dtype=self._dfn_embeds.dtype, device=self._dfn_embeds.device)
            v = v / v.norm().clamp(min=1e-6)
            sims = (v @ self._dfn_embeds.T).detach().cpu().numpy().astype(np.float32)
            vis_scores = sims
            shifted = (sims - float(np.max(sims))) * 25.0
            exps = np.exp(shifted)
            vis_softmax = (exps / max(1e-8, float(np.sum(exps)))).astype(np.float32)
            if len(sims) >= 2:
                top2 = np.partition(sims, -2)[-2:]
                vis_gap = float(max(top2) - min(top2))
            has_vis = True

        bm25_ranks = np.argsort(-bm25_scores)
        bm25_rank_pos = np.empty(n, dtype=np.int32)
        bm25_rank_pos[bm25_ranks] = np.arange(1, n + 1)

        vis_rank_pos = np.full(n, n, dtype=np.int32)
        if has_vis:
            vis_ranks = np.argsort(-vis_scores)
            vis_rank_pos[vis_ranks] = np.arange(1, n + 1)

        scored: List[Tuple[float, int]] = []
        for i, entry in enumerate(self.entries):
            sz_compat = self._size_compatibility(estimated_size_m, entry.get("typical_size_m", [0.05, 5.0]))
            rrf_lex = 1.0 / (25.0 + float(bm25_rank_pos[i])) if bm25_scores[i] > 0.0 else 0.0
            vis_raw = max(0.0, float(vis_scores[i])) if has_vis else 0.0
            lex_norm = min(1.0, float(bm25_scores[i]) / 12.0)
            if has_vis:
                # When visual CLIP embedding is present, trust direct visual similarity (0.85)
                # + mild explicit-hint lexical tie-breaker (0.15) so verbose deep-sea entries
                # NEVER overpower true visual matches via BM25 document-length bias!
                combined = (0.85 * vis_raw + 0.15 * lex_norm) * (0.82 + 0.18 * sz_compat)
            else:
                combined = (0.65 * lex_norm + 10.0 * rrf_lex) * (0.72 + 0.28 * sz_compat)
            scored.append((float(combined), i))

        scored.sort(key=lambda x: x[0], reverse=True)
        out: List[Dict[str, Any]] = []
        for sc, idx in scored[:top_k]:
            item = dict(self.entries[idx])
            item["atlas_score"] = round(min(0.99, sc), 4)
            item["visual_sim"] = round(float(vis_scores[idx]), 4) if has_vis else None
            item["atlas_softmax"] = round(float(vis_softmax[idx]), 4) if has_vis else None
            item["atlas_gap"] = round(float(vis_gap), 4) if has_vis else None
            item["size_compat"] = round(self._size_compatibility(estimated_size_m, item.get("typical_size_m", [])), 2)
            out.append(item)
        return out


def get_ocean_atlas(force_reload: bool = False) -> OceanAtlasIndex:
    global _ATLAS_SINGLETON
    if _ATLAS_SINGLETON is None or force_reload:
        _ATLAS_SINGLETON = OceanAtlasIndex()
    return _ATLAS_SINGLETON
