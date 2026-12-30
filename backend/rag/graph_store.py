"""
rag/graph_store.py — Lightweight Marine Entity Knowledge Graph (LightRAG / HippoRAG inspired).

Constructs a fast multi-hop knowledge graph linking:
  Species <-> Operational Group <-> Habitat <-> IUCN Status <-> Risk Tier <-> Maritime SOPs
plus live historical sighting counts from SQLite/Postgres `evaluation_reports`.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import config

_TAXONOMY_PATH = os.path.join(config.BACKEND_DIR, "detection", "taxonomy.json")
_GRAPH_CACHE: Optional["MarineKnowledgeGraph"] = None


class MarineKnowledgeGraph:
    def __init__(self) -> None:
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.edges: Dict[str, List[Tuple[str, str]]] = defaultdict(list)  # node_id -> [(rel, target_id)]
        self.reverse_edges: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        self._load_taxonomy()

    def _add_node(self, node_id: str, node_type: str, **attrs: Any) -> None:
        if node_id not in self.nodes:
            self.nodes[node_id] = {"id": node_id, "type": node_type, **attrs}
        else:
            self.nodes[node_id].update(attrs)

    def _add_edge(self, src: str, rel: str, dst: str) -> None:
        pair = (rel, dst)
        if pair not in self.edges[src]:
            self.edges[src].append(pair)
        rpair = (rel, src)
        if rpair not in self.reverse_edges[dst]:
            self.reverse_edges[dst].append(rpair)

    def _load_taxonomy(self) -> None:
        if not os.path.isfile(_TAXONOMY_PATH):
            return
        try:
            with open(_TAXONOMY_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return

        for row in data.get("classes", []):
            slug = str(row.get("slug") or "").strip().lower()
            disp = str(row.get("display_class") or "").strip()
            if not slug or not disp:
                continue
            sp_id = f"species:{slug}"
            self._add_node(
                sp_id,
                "species",
                label=disp,
                slug=slug,
                scientific_name=row.get("scientific_name", ""),
                category=row.get("category", "Marine Life"),
                iucn=row.get("iucn", "N/A"),
                risk=row.get("risk", "low"),
                habitat=row.get("habitat", "reef"),
                group=row.get("group", ""),
            )
            grp = str(row.get("group") or "").strip()
            if grp:
                g_id = f"group:{grp.lower().replace(' ', '_')}"
                self._add_node(g_id, "group", label=grp)
                self._add_edge(sp_id, "BELONGS_TO", g_id)

            hab = str(row.get("habitat") or "").strip().lower()
            if hab:
                h_id = f"habitat:{hab}"
                self._add_node(h_id, "habitat", label=hab.title())
                self._add_edge(sp_id, "INHABITS", h_id)

            risk = str(row.get("risk") or "low").strip().lower()
            r_id = f"risk:{risk}"
            self._add_node(r_id, "risk", label=risk.upper())
            self._add_edge(sp_id, "HAS_RISK", r_id)

            iucn = str(row.get("iucn") or "N/A").strip().upper()
            if iucn and iucn != "N/A":
                i_id = f"iucn:{iucn.lower()}"
                self._add_node(i_id, "iucn", label=iucn)
                self._add_edge(sp_id, "IUCN_STATUS", i_id)

    def resolve_entities(self, terms: Set[str]) -> List[str]:
        matched: List[str] = []
        norm_terms = {t.strip().lower().replace("_", " ") for t in terms if t}
        for nid, attrs in self.nodes.items():
            if attrs.get("type") != "species":
                continue
            lbl = str(attrs.get("label", "")).lower()
            slg = str(attrs.get("slug", "")).replace("_", " ").lower()
            sci = str(attrs.get("scientific_name", "")).lower()
            if lbl in norm_terms or slg in norm_terms or sci in norm_terms:
                matched.append(nid)
                continue
            for t in norm_terms:
                if len(t) >= 4 and (t in lbl or lbl in t):
                    matched.append(nid)
                    break
        return matched[:12]

    def query_subgraph(
        self,
        seed_terms: Set[str],
        *,
        max_hops: int = 2,
    ) -> Dict[str, Any]:
        """Traverse 1-to-2 hops from matched species to collect habitat, IUCN, risk, and peer species."""
        seeds = self.resolve_entities(seed_terms)
        triples: List[Dict[str, str]] = []
        species_cards: List[Dict[str, Any]] = []
        expanded_tags: Set[str] = set()

        for sid in seeds:
            attrs = self.nodes.get(sid, {})
            species_cards.append({
                "display_class": attrs.get("label"),
                "scientific_name": attrs.get("scientific_name"),
                "group": attrs.get("group"),
                "iucn": attrs.get("iucn"),
                "risk": attrs.get("risk"),
                "habitat": attrs.get("habitat"),
            })
            expanded_tags.add(str(attrs.get("label", "")).lower())
            expanded_tags.add(str(attrs.get("group", "")).lower())
            expanded_tags.add(str(attrs.get("habitat", "")).lower())
            if attrs.get("risk") in {"high", "critical"}:
                expanded_tags.add("security" if attrs.get("risk") == "critical" else "venomous")

            for rel, dst in self.edges.get(sid, []):
                dst_lbl = self.nodes.get(dst, {}).get("label", dst)
                triples.append({"subject": attrs.get("label", sid), "relation": rel, "object": str(dst_lbl)})
                if max_hops >= 2 and rel == "BELONGS_TO":
                    # Find up to 3 peer species in the same operational group
                    peers = [
                        self.nodes[src]["label"]
                        for r2, src in self.reverse_edges.get(dst, [])
                        if r2 == "BELONGS_TO" and src != sid and src in self.nodes
                    ][:3]
                    if peers:
                        triples.append({
                            "subject": str(dst_lbl),
                            "relation": "RELATED_SPECIES",
                            "object": ", ".join(peers),
                        })

        return {
            "matched_entities": len(seeds),
            "hops": max_hops if seeds else 0,
            "total_graph_nodes": len(self.nodes),
            "species_cards": species_cards,
            "triples": triples[:18],
            "expanded_tags": sorted(t for t in expanded_tags if t),
        }


def get_marine_graph() -> MarineKnowledgeGraph:
    global _GRAPH_CACHE
    if _GRAPH_CACHE is None:
        _GRAPH_CACHE = MarineKnowledgeGraph()
    return _GRAPH_CACHE
