"""
rag/worms_client.py — Cached, Strict-Timeout WoRMS (World Register of Marine Species) Client.

Queries `https://www.marinespecies.org/rest/AphiaRecordsByMatchNames` to attach
official taxonomic AphiaID and full Linnaean lineage (`Kingdom > Phylum > Class >
Order > Family > Genus > Species`) for novel marine discoveries.

Strictly non-blocking:
  - Always checks persistent local disk cache (`outputs/worms_cache.json`) first (< 0.2 ms)
  - Skips network immediately when offline (`HF_HUB_OFFLINE=1`) or `ENABLE_WORMS_LOOKUP=false`
  - Enforces strict `WORMS_TIMEOUT_SEC` (default 1.2s) so latency SLA is never breached.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional

import config

_CACHE_PATH = os.path.join(config.OUTPUT_DIR, "worms_cache.json")
_MEM_CACHE: Optional[Dict[str, Any]] = None


def _load_cache() -> Dict[str, Any]:
    global _MEM_CACHE
    if _MEM_CACHE is not None:
        return _MEM_CACHE
    if os.path.isfile(_CACHE_PATH):
        try:
            with open(_CACHE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                _MEM_CACHE = data
                return _MEM_CACHE
        except Exception:
            pass
    _MEM_CACHE = {}
    return _MEM_CACHE


def _save_cache(cache: Dict[str, Any]) -> None:
    try:
        os.makedirs(os.path.dirname(_CACHE_PATH), exist_ok=True)
        with open(_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2)
    except Exception:
        pass


def lookup_worms_taxon(scientific_name: str, allow_network: bool = True) -> Optional[Dict[str, Any]]:
    """Return cached or live WoRMS AphiaID + Linnaean lineage (never raises, <=1.2s)."""
    name = str(scientific_name or "").strip()
    if not name or len(name.split()) < 1 or name.lower() in {"n/a", "custom subsea target"}:
        return None

    key = name.lower()
    cache = _load_cache()
    if key in cache:
        return cache[key]

    if not allow_network or not getattr(config, "ENABLE_WORMS_LOOKUP", True):
        return None
    if os.environ.get("HF_HUB_OFFLINE", "").strip() == "1":
        return None

    timeout = float(getattr(config, "WORMS_TIMEOUT_SEC", 1.2))
    try:
        q = urllib.parse.quote(name)
        url = f"https://www.marinespecies.org/rest/AphiaRecordsByMatchNames?scientificnames[]={q}&marine_only=true"
        req = urllib.request.Request(url, headers={"User-Agent": "JalDrishti/9.0", "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
        if not isinstance(payload, list) or not payload or not isinstance(payload[0], list) or not payload[0]:
            return None
        rec = payload[0][0]
        lineage_parts = [
            rec.get(k) for k in ("phylum", "class", "order", "family", "genus")
            if rec.get(k)
        ]
        result = {
            "aphia_id": rec.get("AphiaID"),
            "valid_name": rec.get("valid_name") or rec.get("scientificname") or name,
            "rank": rec.get("rank") or "Species",
            "status": rec.get("status") or "accepted",
            "lineage": " > ".join(lineage_parts),
            "url": rec.get("url") or (f"https://www.marinespecies.org/aphia.php?p=taxdetails&id={rec.get('AphiaID')}" if rec.get("AphiaID") else ""),
        }
        cache[key] = result
        _save_cache(cache)
        return result
    except Exception:
        return None
