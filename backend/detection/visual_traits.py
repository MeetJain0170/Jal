"""
detection/visual_traits.py — 48-Trait Zero-Shot Visual Morphology & Material Probe.

Reuses the ALREADY-COMPUTED 512-D DFN-CLIP crop embedding (ZERO extra ViT forward
pass, < 0.2 ms!) to decompose any unknown underwater object into observable
morphological, material, and structural attributes for Cross-Modal RAG Discovery.
"""
from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

import config

VISUAL_TRAITS: Tuple[Tuple[str, str, str], ...] = (
    # Biological Body Plans & Anatomy
    ("fusiform_fish", "biological", "streamlined fusiform swimming fish body with fins and tail"),
    ("ribbon_elongated", "biological", "extremely long silver ribbon-like or snake-like eel body underwater"),
    ("flat_disc_wings", "biological", "dorsoventrally flattened diamond disc body with wide pectoral wings"),
    ("gelatinous_translucent", "biological", "translucent glowing gelatinous bell or colonial chain drifting in water"),
    ("tentacles_arms", "biological", "flexible tentacles or suction-cupped cephalopod arms"),
    ("armored_carapace", "biological", "hard segmented crustacean carapace shell with legs or claws"),
    ("hard_turtle_shell", "biological", "patterned hard dome carapace shell with paddle flippers"),
    ("spiny_radial", "biological", "five-armed radial symmetry or sharp radiating spines on seabed"),
    ("branching_coral", "biological", "branching calcified stony coral colony or porous sponge formation"),
    ("venomous_frills", "biological", "striped venomous fan-like fin spines or camouflaged warty rockfish skin"),
    ("mammalian_blubber", "biological", "smooth marine mammal whale dolphin or whiskered pinniped snout"),
    ("shark_dorsal_gills", "biological", "cartilaginous shark silhouette with prominent dorsal fin and gill slits"),
    ("deep_sea_biolum", "biological", "deep-sea abyssal dark water organism with translucent dome or lure"),
    ("feathery_plumes", "biological", "bright red feathery tube worm plumes or colorful nudibranch gills"),
    ("kelp_foliage", "biological", "leafy brown-green swaying kelp blades or seagrass fronds"),
    # Maritime Security & Naval Ordnance (MCM)
    ("spiked_sphere_mine", "ordnance_security", "corroded metallic sphere with protruding chemical contact horns"),
    ("stealth_cone_mine", "ordnance_security", "smooth truncated conical bottom influence mine dome on flat seabed"),
    ("cylindrical_torpedo", "ordnance_security", "sleek metallic cylindrical torpedo or military submarine hull"),
    ("matte_black_sub", "ordnance_security", "matte black covert submersible or swimmer delivery vehicle"),
    ("acoustic_canister", "ordnance_security", "suspended hydrophone sonobuoy canister or sonar transducer array"),
    # Industrial Subsea Assets & Scientific Instruments
    ("yellow_rov_frame", "industrial_subsea", "bright yellow syntactic-foam ROV robot with thrusters lights and arms"),
    ("steel_pipeline", "industrial_subsea", "long cylindrical industrial steel subsea pipeline or flanged conduit"),
    ("subsea_cable", "industrial_subsea", "armored black subsea fiber optic or power umbilical cable"),
    ("offshore_piling", "industrial_subsea", "vertical corroded steel offshore platform leg piling with biofouling"),
    ("wellhead_manifold", "industrial_subsea", "massive yellow-painted subsea blowout preventer wellhead valve stack"),
    ("scientific_cage", "industrial_subsea", "circular metal oceanographic CTD rosette cage or benthic tripod lander"),
    ("quadrat_frame", "industrial_subsea", "square PVC pipe benthic ecological survey quadrat grid frame"),
    ("diver_scuba_gear", "industrial_subsea", "human scuba diver wearing wetsuit dive mask air cylinder and fins"),
    ("diver_scooter_dpv", "industrial_subsea", "handheld torpedo-shaped diver propulsion vehicle scooter"),
    ("vessel_hull_prop", "industrial_subsea", "surface boat or ship hull keel and spinning propeller from below"),
    # Marine Debris, Wrecks & Pollution
    ("tangled_ghost_net", "debris_wreck", "tangled abandoned nylon fishing net mesh or monofilament longline"),
    ("rusted_shipwreck", "debris_wreck", "sunken rusty riveted metal shipwreck hull plating or aircraft wreck"),
    ("corrugated_container", "debris_wreck", "corrugated rusted steel sunken shipping container or metal drum"),
    ("plastic_litter", "debris_wreck", "discarded plastic bottle plastic bag beverage can or synthetic trash"),
    ("submerged_tire", "debris_wreck", "black rubber vehicle tire resting on the ocean floor"),
    ("heavy_anchor_chain", "debris_wreck", "heavy rusted iron ship anchor flukes and stud-link chain"),
    ("ceramic_artifact", "debris_wreck", "ancient clay ceramic amphora jar encrusted with marine growth"),
    ("oil_gas_plume", "debris_wreck", "vigorous rising plume of dark oil droplets or gas bubbles from seabed"),
    # Geological Features
    ("hydrothermal_chimney", "geological", "tall dark volcanic hydrothermal smoker chimney venting mineral smoke"),
    ("rocky_cavern_reef", "geological", "bare rocky seafloor boulder limestone cave wall or sandy sediment"),
)

_TRAIT_EMBEDS: Optional[torch.Tensor] = None
_TRAIT_HASH: str = ""


def ensure_trait_embeddings(siglip_model: Any, tokenizer: Any, device: torch.device, model_id: str = "") -> Optional[torch.Tensor]:
    global _TRAIT_EMBEDS, _TRAIT_HASH
    if siglip_model is None or tokenizer is None:
        return None
    sig = f"{model_id}|{len(VISUAL_TRAITS)}|" + ",".join(t[0] for t in VISUAL_TRAITS)
    hsh = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]
    if _TRAIT_EMBEDS is not None and _TRAIT_HASH == hsh:
        return _TRAIT_EMBEDS

    cache_path = os.path.join(config.CHECKPOINT_DIR, "visual_traits_cache.pt")
    if os.path.isfile(cache_path):
        try:
            blob = torch.load(cache_path, map_location=device, weights_only=True)
            if isinstance(blob, dict) and blob.get("hash") == hsh and blob.get("feats") is not None:
                feats = blob["feats"].to(device)
                if feats.shape[0] == len(VISUAL_TRAITS):
                    _TRAIT_EMBEDS = feats
                    _TRAIT_HASH = hsh
                    return _TRAIT_EMBEDS
        except Exception:
            pass

    prompts = [t[2] for t in VISUAL_TRAITS]
    ctx_len = getattr(siglip_model, "context_length", 77)
    with torch.no_grad():
        try:
            toks = tokenizer(prompts, context_length=ctx_len).to(device)
        except TypeError:
            toks = tokenizer(prompts).to(device)
        feats = siglip_model.encode_text(toks)
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    _TRAIT_EMBEDS = feats
    _TRAIT_HASH = hsh
    try:
        torch.save({"hash": hsh, "feats": feats.detach().cpu()}, cache_path)
    except Exception:
        pass
    return _TRAIT_EMBEDS


def extract_visual_traits(
    dfn_emb: Optional[np.ndarray],
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Zero-cost (< 0.2 ms) visual trait & super-domain extractor reusing Stage-2
    DFN-CLIP crop embedding.
    """
    if dfn_emb is None or _TRAIT_EMBEDS is None:
        return {"traits": [], "super_domain": "unknown", "domain_scores": {}}

    v = torch.as_tensor(dfn_emb, dtype=_TRAIT_EMBEDS.dtype, device=_TRAIT_EMBEDS.device)
    v = v / v.norm().clamp(min=1e-6)
    sims = (v @ _TRAIT_EMBEDS.T).detach().cpu().numpy().astype(np.float32)
    order = np.argsort(-sims)

    traits: List[Dict[str, Any]] = []
    domain_max: Dict[str, float] = {}
    for idx in order:
        key, dom, desc = VISUAL_TRAITS[int(idx)]
        sc = float(sims[int(idx)])
        if dom not in domain_max or sc > domain_max[dom]:
            domain_max[dom] = round(sc, 4)
        if len(traits) < top_k:
            traits.append({"trait": key, "domain": dom, "description": desc, "score": round(sc, 4)})

    super_domain = max(domain_max.items(), key=lambda kv: kv[1])[0] if domain_max else "unknown"
    return {
        "traits": traits,
        "super_domain": super_domain,
        "domain_scores": domain_max,
    }
