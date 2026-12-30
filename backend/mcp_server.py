"""
mcp_server.py — JalDrishti v8 Model Context Protocol (MCP) Server.

Exposes JalDrishti's Maritime RAG Knowledge Graph, Evaluation Audit Log,
Reflexion Episodic Memory, and Tiered HITL Risk Evaluator over standard
JSON-RPC 2.0 stdio MCP so n8n MCP Client nodes or AI agents can orchestrate
JalDrishti bidirectionally.

Run:
    python mcp_server.py
"""
from __future__ import annotations

import json
import sys
from typing import Any, Dict, List

import config
from agent.memory import get_memory_stats
from agent.orchestrator import _tool_evaluate_hitl_routing
from db.store import get_store
from rag.graph_store import get_marine_graph
from rag.retriever import retrieve_with_crag

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "query_marine_graph_rag",
        "description": "Query JalDrishti's Hybrid BM25 + LightRAG Entity Graph + CRAG maritime SOP & ecology knowledge base.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural language marine ecology, species, or subsea safety query."},
                "top_k": {"type": "integer", "default": 4},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_audit_reports",
        "description": "Fetch recent persisted JalDrishti evaluation audit reports (detections, metrics, threat scores, AI briefs).",
        "inputSchema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "default": 10}},
        },
    },
    {
        "name": "get_reflexion_memory",
        "description": "Inspect JalDrishti's Reflexion episodic memory of operator-flagged detection corrections.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "query_ocean_atlas",
        "description": "Search JalDrishti's Boundless Ocean Encyclopedia & Taxonomic Atlas (deep-sea fauna, naval MCM, offshore energy, wrecks, scientific instruments) by visual morphology traits or name.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Visual traits, common name, or scientific name (e.g. 'elongated silver ribbon red crest' or 'stealth conical bottom mine')."},
                "estimated_size_m": {"type": "number"},
                "top_k": {"type": "integer", "default": 4},
            },
            "required": ["query"],
        },
    },
    {
        "name": "evaluate_hitl_tier",
        "description": "Evaluate whether a subsea detection alert requires Green Auto-Log, Yellow Advisory, or Red HITL Human Approval.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "threat_score": {"type": "number"},
                "alert_level": {"type": "string", "default": "Green"},
                "categories": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["threat_score"],
        },
    },
]


def handle_tool_call(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "query_marine_graph_rag":
        docs, meta = retrieve_with_crag(str(args.get("query", "")), top_k=int(args.get("top_k", 4)))
        return {"docs": docs, "rag_meta": meta}
    if name == "get_audit_reports":
        return {"reports": get_store().list_evaluation_reports(limit=max(1, min(50, int(args.get("limit", 10)))))}
    if name == "get_reflexion_memory":
        return get_memory_stats()
    if name == "query_ocean_atlas":
        from rag.ocean_atlas import get_ocean_atlas
        matches = get_ocean_atlas().search_cross_modal(
            query_text=str(args.get("query", "")),
            estimated_size_m=args.get("estimated_size_m"),
            top_k=int(args.get("top_k", 4)),
        )
        return {"concepts": matches}
    if name == "evaluate_hitl_tier":
        cats = args.get("categories") or []
        fake_dets = [{"category": c} for c in cats]
        return _tool_evaluate_hitl_routing(
            float(args.get("threat_score", 0.0)),
            str(args.get("alert_level", "Green")),
            fake_dets,
        )
    raise ValueError(f"Unknown MCP tool: {name}")


def _send(obj: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main() -> None:
    graph = get_marine_graph()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            req_id = req.get("id")
            method = req.get("method", "")
            params = req.get("params") or {}

            if method == "initialize":
                _send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {
                            "name": "jaldrishti-mcp",
                            "version": "8.0.0",
                            "graph_nodes": len(graph.nodes),
                            "profile": config.RUNTIME_PROFILE,
                        },
                    },
                })
            elif method == "tools/list":
                _send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
            elif method == "tools/call":
                res = handle_tool_call(str(params.get("name", "")), params.get("arguments") or {})
                _send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps(res, indent=2)}]},
                })
            elif req_id is not None:
                _send({"jsonrpc": "2.0", "id": req_id, "result": {}})
        except Exception as exc:
            _send({
                "jsonrpc": "2.0",
                "id": req.get("id") if isinstance(req, dict) else None,
                "error": {"code": -32000, "message": str(exc)},
            })


if __name__ == "__main__":
    main()
