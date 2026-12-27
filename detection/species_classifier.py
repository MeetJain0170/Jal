"""
detection/species_classifier.py — Stage 2 Specialist Crop Classifier.

Two-Gate Local Classification Pipeline (CPU-friendly ViT-B/16, auto CUDA):
  Gate A — SigLIP-2 (`hf-hub:timm/ViT-B-16-SigLIP2`):
      Separates every segmented crop into:
        1. Background / Distractor (kelp, seaweed, rock, bubbles, sunlight rays,
           isolated diver flipper/gear fragment) -> SILENTLY REJECTED.
        2. Maritime Ops / Non-Biological Target (Scuba Diver, Survey Grid,
           Submarine, Naval Mine, Fishing Net, Shipwreck, Subsea Pipe, Vessel,
           Marine Debris) -> VERIFIED DIRECTLY.
        3. Marine Wildlife -> ROUTED TO GATE B.

  Gate B — BioCLIP (`hf-hub:imageomics/bioclip`, trained on TreeOfLife-10M):
      Fine-grained marine biology species identification using scientific +
      common name prompt ensembling (e.g. Carcharodon carcharias -> Great
      White Shark, Rhincodon typus -> Whale Shark, Zalophus californianus ->
      Sea Lion, Megaptera novaeangliae -> Humpback Whale, Sphyraena barracuda
      -> Great Barracuda). Also includes biological kelp/algae distractors so
      plant fronds never slip through.

Video-Ready Design:
  `classify_proposals(img_rgb, proposals, track_cache=None)` caches verified
  classifications by `track_id` so Phase 2 ByteTrack video only classifies new
  tracks or keyframes.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

import config

logger = logging.getLogger("JalSpeciesClassifier")


@dataclass(frozen=True)
class GateClassSpec:
    key: str
    bucket: str  # "distractor" | "maritime_ops" | "wildlife"
    display_class: str
    slug: str
    category: str
    prompts: Tuple[str, ...]
    min_prob: float = 0.05


@dataclass(frozen=True)
class BioSpeciesSpec:
    key: str
    display_class: str
    slug: str
    scientific_name: str
    category: str  # "Marine Life" or "Distractor"
    common_aliases: Tuple[str, ...]
    is_megafauna: bool = False


# ── Gate A: SigLIP-2 Domain, Distractor & Maritime Ops Prototypes ────────────
SIGLIP_SPECS: Tuple[GateClassSpec, ...] = (
    # 1) Background & Distractors (silently dropped)
    GateClassSpec(
        "dist_kelp", "distractor", "Kelp", "__distractor__", "Distractor",
        (
            "underwater kelp forest leaves and floating seaweed fronds",
            "brown and green marine kelp seaweed plant blades underwater",
            "seaweed algae stalks floating in green ocean water",
        ),
    ),
    GateClassSpec(
        "dist_rock", "distractor", "Rock", "__distractor__", "Distractor",
        (
            "bare underwater rock boulder and rocky seafloor",
            "empty dark underwater cave wall stone and coral rock",
            "sandy ocean floor sediment and underwater gravel without animals",
        ),
    ),
    GateClassSpec(
        "dist_water_light", "distractor", "Water Light", "__distractor__", "Distractor",
        (
            "open blue underwater sunlight rays sunbeams and water surface",
            "empty underwater ocean water surface ripples and reflections",
            "underwater air bubbles rising in empty blue water",
            "empty blue green open underwater ocean water column with no fish or animals",
        ),
    ),
    GateClassSpec(
        "dist_diver_part", "distractor", "Diver Gear Part", "__distractor__", "Distractor",
        (
            "close up of a single isolated scuba diving fin or flipper",
            "partial wetsuit limb arm or diving equipment strap underwater",
        ),
    ),
    GateClassSpec(
        "dist_shadow", "distractor", "Sand Shadow", "__distractor__", "Distractor",
        (
            "flat dark cast shadow oval on white sand seafloor underwater with no fish body or fins",
            "featureless dark shadow silhouette projected on ocean floor sand beneath an animal",
        ),
    ),
    GateClassSpec(
        "dist_hud_overlay", "distractor", "HUD Watermark", "__distractor__", "Distractor",
        (
            "white geometric star diamond watermark logo overlay in the corner of an image",
            "camera HUD text timestamp telemetry numbers overlay on underwater video frame",
            "digital reticle crosshair or white corner bracket text overlay on dark background",
        ),
    ),
    # 2) Maritime Ops & Security Targets
    GateClassSpec(
        "ops_rov", "maritime_ops", "Subsea ROV", "rov", "Equipment",
        (
            "yellow industrial underwater remotely operated vehicle ROV robot with thrusters and lights",
            "autonomous underwater vehicle AUV or subsea inspection drone with robotic manipulator arm",
        ),
        min_prob=0.10,
    ),
    GateClassSpec(
        "ops_diver", "maritime_ops", "Scuba Diver", "diver", "Diver",
        (
            "a human scuba diver swimming underwater wearing wetsuit mask and air tank",
            "underwater scuba diver person with diving gear and fins",
            "commercial or scientific diver underwater inspecting the seabed",
        ),
        min_prob=0.06,
    ),
    GateClassSpec(
        "ops_grid", "maritime_ops", "Survey Grid", "equipment", "Equipment",
        (
            "underwater scientific benthic quadrat survey grid frame on the seafloor",
            "striped yellow and red pvc pipe underwater survey grid square",
        ),
        min_prob=0.08,
    ),
    GateClassSpec(
        "ops_submarine", "maritime_ops", "Submarine", "submarine", "Security Threat",
        (
            "a military submarine hull cruising underwater",
            "underwater naval submarine vessel with conning tower",
        ),
        min_prob=0.24,
    ),
    GateClassSpec(
        "ops_naval_mine", "maritime_ops", "Naval Mine", "naval_mine", "Security Threat",
        (
            "a spiked spherical metal naval sea mine underwater",
            "underwater explosive maritime contact mine moored on a chain",
        ),
        min_prob=0.26,
    ),
    GateClassSpec(
        "ops_fishing_net", "maritime_ops", "Fishing Net", "trash_net", "Marine Debris",
        (
            "tangled abandoned ghost fishing net mesh debris underwater",
            "discarded nylon fishing net tangled on reef underwater",
        ),
        min_prob=0.24,
    ),
    GateClassSpec(
        "ops_shipwreck", "maritime_ops", "Shipwreck", "trash_wreckage", "Marine Debris",
        (
            "a sunken rusty metal shipwreck hull resting on the ocean floor",
            "submerged ship wreckage underwater",
        ),
        min_prob=0.26,
    ),
    GateClassSpec(
        "ops_pipe", "maritime_ops", "Subsea Pipe", "trash_pipe", "Marine Debris",
        (
            "an industrial underwater metal subsea pipeline on the seabed",
            "submerged cable or steel pipe lying on ocean floor",
        ),
        min_prob=0.26,
    ),
    GateClassSpec(
        "ops_vessel", "maritime_ops", "Surface Vessel", "boat", "Surface Vessel",
        (
            "the hull and propeller of a boat or ship seen from underwater",
            "surface vessel floating above underwater diver",
        ),
        min_prob=0.22,
    ),
    GateClassSpec(
        "ops_debris", "maritime_ops", "Marine Debris", "debris", "Marine Debris",
        (
            "discarded plastic bottle trash bag or garbage debris underwater",
            "man-made plastic litter pollution on the ocean floor",
        ),
        min_prob=0.12,
    ),
    # 3) Marine Wildlife (routed to BioCLIP when enabled, or used directly in lite profile)
    GateClassSpec(
        "wild_great_white", "wildlife", "Great White Shark", "shark", "Marine Life",
        (
            "a great white shark swimming underwater showing grey back white belly and jaws",
            "large predatory shark swimming in blue ocean water",
        ),
    ),
    GateClassSpec(
        "wild_reef_shark", "wildlife", "Reef Shark", "shark", "Marine Life",
        (
            "a grey reef shark, tiger shark, bull shark, or nurse shark swimming above sandy seabed",
            "underwater shark showing dorsal fin, pectoral fins, gill slits, and crescent tail",
        ),
    ),
    GateClassSpec(
        "wild_whale_shark", "wildlife", "Whale Shark", "whale_shark", "Marine Life",
        (
            "a giant spotted whale shark with white dots and stripes swimming underwater",
            "whale shark swimming in open ocean surrounded by small remora fish",
        ),
    ),
    GateClassSpec(
        "wild_whale", "wildlife", "Humpback Whale", "whale", "Marine Life",
        (
            "a giant humpback whale with long pectoral fins swimming in deep blue ocean",
            "a whale or whale calf swimming underwater",
        ),
    ),
    GateClassSpec(
        "wild_dolphin_orca", "wildlife", "Bottlenose Dolphin", "dolphin", "Marine Life",
        (
            "a dolphin or orca killer whale swimming underwater",
            "sleek marine dolphin swimming in clear blue ocean",
        ),
    ),
    GateClassSpec(
        "wild_sea_lion", "wildlife", "Sea Lion", "sea_lion", "Marine Life",
        (
            "a sea lion or harbor seal underwater with whiskers nose and big dark eyes",
            "close up portrait of a brown sea lion swimming in a kelp forest",
            "underwater marine mammal seal with furry snout and flippers",
        ),
    ),
    GateClassSpec(
        "wild_sea_turtle", "wildlife", "Sea Turtle", "sea_turtle", "Marine Life",
        (
            "a sea turtle with patterned hard shell carapace and flippers swimming underwater",
            "green sea turtle gliding over a coral reef",
        ),
    ),
    GateClassSpec(
        "wild_ray", "wildlife", "Manta Ray", "ray", "Marine Life",
        (
            "a giant manta ray or stingray with wide flat diamond wings swimming underwater",
            "underwater stingray gliding over the seabed",
        ),
    ),
    GateClassSpec(
        "wild_barracuda", "wildlife", "Great Barracuda", "barracuda", "Marine Life",
        (
            "a long slender silver barracuda fish swimming underwater",
            "elongated predatory barracuda fish with forked tail over rocky seabed",
        ),
    ),
    GateClassSpec(
        "wild_fish", "wildlife", "Reef Fish", "fish", "Marine Life",
        (
            "a swimming underwater fish in the ocean",
            "small remora or reef fish swimming underwater",
            "tropical saltwater fish swimming in blue or green water",
        ),
    ),
    GateClassSpec(
        "wild_jellyfish", "wildlife", "Jellyfish", "jellyfish", "Marine Life",
        (
            "a translucent glowing jellyfish with bell and trailing tentacles underwater",
            "marine jellyfish floating in ocean water",
        ),
    ),
    GateClassSpec(
        "wild_cephalopod", "wildlife", "Octopus", "octopus", "Marine Life",
        (
            "an underwater octopus or squid with tentacles and suckers",
            "marine cephalopod octopus on a reef",
        ),
    ),
    GateClassSpec(
        "wild_eel", "wildlife", "Moray Eel", "eel", "Marine Life",
        (
            "a snake-like moray eel emerging from underwater reef rocks",
            "underwater moray eel fish",
        ),
    ),
    GateClassSpec(
        "wild_crustacean", "wildlife", "Crab", "crab", "Marine Life",
        (
            "an underwater marine crab or spiny lobster with claws on the seafloor",
            "crustacean crab crawling on reef rock",
        ),
    ),
    GateClassSpec(
        "wild_echinoderm", "wildlife", "Starfish", "starfish", "Marine Life",
        (
            "a five-armed sea star starfish or spiky sea urchin on the ocean floor",
            "marine starfish or sea cucumber on rocky seabed",
        ),
    ),
    GateClassSpec(
        "wild_coral", "wildlife", "Coral", "coral", "Marine Life",
        (
            "colorful branching staghorn coral or brain coral formation underwater",
            "distinct marine coral colony underwater",
        ),
    ),
)

# ── Gate B: BioCLIP TreeOfLife-10M Marine Species Prototypes ─────────────────
BIOCLIP_SPECS: Tuple[BioSpeciesSpec, ...] = (
    # Sharks & Rays
    BioSpeciesSpec("great_white_shark", "Great White Shark", "shark", "Carcharodon carcharias", "Marine Life", ("great white shark", "white pointer shark", "shark swimming underwater", "pelagic shark pectoral fins snout"), is_megafauna=True),
    BioSpeciesSpec("whale_shark", "Whale Shark", "whale_shark", "Rhincodon typus", "Marine Life", ("whale shark", "spotted whale shark"), is_megafauna=True),
    BioSpeciesSpec("hammerhead_shark", "Hammerhead Shark", "shark", "Sphyrna mokarran", "Marine Life", ("great hammerhead shark", "hammerhead shark"), is_megafauna=True),
    BioSpeciesSpec("reef_shark", "Reef Shark", "shark", "Carcharhinus amblyrhynchos", "Marine Life", ("gray reef shark", "blacktip reef shark", "carcharhinus reef shark"), is_megafauna=True),
    BioSpeciesSpec("tiger_shark", "Tiger Shark", "shark", "Galeocerdo cuvier", "Marine Life", ("tiger shark",), is_megafauna=True),
    BioSpeciesSpec("manta_ray", "Manta Ray", "ray", "Mobula birostris", "Marine Life", ("giant oceanic manta ray", "manta ray"), is_megafauna=True),
    BioSpeciesSpec("stingray", "Stingray", "ray", "Taeniura lymma", "Marine Life", ("bluespotted ribbontail ray", "stingray"), is_megafauna=False),
    # Marine Mammals
    BioSpeciesSpec("sea_lion", "Sea Lion", "sea_lion", "Zalophus californianus", "Marine Life", ("California sea lion", "sea lion"), is_megafauna=True),
    BioSpeciesSpec("harbor_seal", "Harbor Seal", "seal", "Phoca vitulina", "Marine Life", ("harbor seal", "common seal"), is_megafauna=True),
    BioSpeciesSpec("humpback_whale", "Humpback Whale", "whale", "Megaptera novaeangliae", "Marine Life", ("humpback whale", "whale"), is_megafauna=True),
    BioSpeciesSpec("orca", "Orca", "orca", "Orcinus orca", "Marine Life", ("orca", "killer whale"), is_megafauna=True),
    BioSpeciesSpec("dolphin", "Bottlenose Dolphin", "dolphin", "Tursiops truncatus", "Marine Life", ("bottlenose dolphin", "dolphin"), is_megafauna=True),
    BioSpeciesSpec("manatee", "Manatee", "manatee", "Trichechus manatus", "Marine Life", ("West Indian manatee", "manatee"), is_megafauna=True),
    # Reptiles
    BioSpeciesSpec("sea_turtle", "Sea Turtle", "sea_turtle", "Chelonia mydas", "Marine Life", ("green sea turtle", "hawksbill sea turtle", "sea turtle"), is_megafauna=False),
    # Bony Fish
    BioSpeciesSpec("barracuda", "Great Barracuda", "barracuda", "Sphyraena barracuda", "Marine Life", ("great barracuda", "barracuda fish"), is_megafauna=False),
    BioSpeciesSpec("remora", "Remora", "fish", "Echeneis naucrates", "Marine Life", ("live sharksucker remora", "remora fish"), is_megafauna=False),
    BioSpeciesSpec("clownfish", "Clownfish", "fish", "Amphiprion ocellaris", "Marine Life", ("ocellaris clownfish", "anemonefish"), is_megafauna=False),
    BioSpeciesSpec("lionfish", "Lionfish", "fish", "Pterois volitans", "Marine Life", ("red lionfish", "lionfish"), is_megafauna=False),
    BioSpeciesSpec("moray_eel", "Moray Eel", "eel", "Gymnothorax javanicus", "Marine Life", ("giant moray eel", "moray eel"), is_megafauna=False),
    BioSpeciesSpec("reef_fish", "Reef Fish", "fish", "Actinopterygii", "Marine Life", ("ray-finned reef fish", "marine fish", "saltwater fish"), is_megafauna=False),
    # Invertebrates
    BioSpeciesSpec("jellyfish", "Jellyfish", "jellyfish", "Aurelia aurita", "Marine Life", ("moon jellyfish", "jellyfish"), is_megafauna=False),
    BioSpeciesSpec("octopus", "Octopus", "octopus", "Octopus vulgaris", "Marine Life", ("common octopus", "octopus"), is_megafauna=False),
    BioSpeciesSpec("squid", "Squid", "squid", "Sepioteuthis sepioidea", "Marine Life", ("Caribbean reef squid", "squid"), is_megafauna=False),
    BioSpeciesSpec("crab", "Crab", "crab", "Brachyura", "Marine Life", ("marine crab", "reef crab"), is_megafauna=False),
    BioSpeciesSpec("lobster", "Lobster", "lobster", "Panulirus argus", "Marine Life", ("spiny lobster", "marine lobster"), is_megafauna=False),
    BioSpeciesSpec("starfish", "Starfish", "starfish", "Asteroidea", "Marine Life", ("sea star", "starfish"), is_megafauna=False),
    BioSpeciesSpec("sea_urchin", "Sea Urchin", "echinus", "Echinoidea", "Marine Life", ("sea urchin",), is_megafauna=False),
    BioSpeciesSpec("sea_cucumber", "Sea Cucumber", "holothurian", "Holothuroidea", "Marine Life", ("sea cucumber",), is_megafauna=False),
    BioSpeciesSpec("coral", "Coral", "coral", "Anthozoa", "Marine Life", ("stony coral", "reef coral"), is_megafauna=False),
    # Biological Distractors (plant/algae/kelp fronds -> silently rejected!)
    BioSpeciesSpec("bio_kelp", "Giant Kelp", "__distractor__", "Macrocystis pyrifera", "Distractor", ("giant kelp", "kelp seaweed blade")),
    BioSpeciesSpec("bio_seaweed", "Brown Seaweed", "__distractor__", "Phaeophyceae", "Distractor", ("brown algae", "seaweed frond")),
    BioSpeciesSpec("bio_algae", "Marine Algae", "__distractor__", "Chlorophyta", "Distractor", ("green marine algae", "sea lettuce algae")),
)

# Curated open-world non-biological underwater objects allowed to pass through
# directly from YOLOE Prompt-Free (4,585 classes) without being collapsed into generic debris.
_OPEN_WORLD_PF_ALLOWLIST: Dict[str, Tuple[str, str, str]] = {
    "anchor": ("Ship Anchor", "anchor", "Marine Debris"),
    "tire": ("Submerged Tire", "trash_tire", "Marine Debris"),
    "tyre": ("Submerged Tire", "trash_tire", "Marine Debris"),
    "barrel": ("Submerged Drum / Barrel", "trash_can", "Marine Debris"),
    "drum": ("Submerged Drum / Barrel", "trash_can", "Marine Debris"),
    "bottle": ("Plastic Bottle Debris", "trash_plastic_bottle", "Marine Debris"),
    "can": ("Metal Can Debris", "trash_can", "Marine Debris"),
    "camera": ("Underwater Camera", "equipment", "Equipment"),
    "helmet": ("Diving Helmet", "equipment", "Equipment"),
    "buoy": ("Subsurface Buoy", "sensor_buoy", "Equipment"),
    "chain": ("Anchor Chain", "anchor_scar", "Marine Debris"),
    "propeller": ("Vessel Propeller", "boat", "Surface Vessel"),
    "crate": ("Submerged Crate", "debris", "Marine Debris"),
    "cage": ("Aquaculture / Shark Cage", "aquaculture_cage", "Equipment"),
    "kayak": ("Surface Kayak", "boat", "Surface Vessel"),
    "surfboard": ("Surface Surfboard", "boat", "Surface Vessel"),
    "flashlight": ("Dive Torch", "equipment", "Equipment"),
    "bicycle": ("Submerged Bicycle", "debris", "Marine Debris"),
    "car": ("Submerged Vehicle", "trash_wreckage", "Marine Debris"),
    "airplane": ("Sunken Aircraft", "trash_wreckage", "Marine Debris"),
    "plane": ("Sunken Aircraft", "trash_wreckage", "Marine Debris"),
    "robot": ("Subsea ROV", "rov", "Equipment"),
    "drone": ("Subsea ROV", "rov", "Equipment"),
}


def _infer_family_slug(slug: str, display_class: str) -> str:
    """Map fine-grained taxonomy species to Gate-A broad family slug for hierarchical fusion."""
    s = f"{slug} {display_class}".lower()
    if "whale shark" in s:
        return "whale_shark"
    if "shark" in s:
        return "shark"
    if "ray" in s or "manta" in s:
        return "ray"
    if "whale" in s:
        return "whale"
    if "orca" in s:
        return "orca"
    if "dolphin" in s:
        return "dolphin"
    if "sea lion" in s or "seal" in s:
        return "sea_lion"
    if "manatee" in s or "dugong" in s:
        return "manatee"
    if "turtle" in s:
        return "sea_turtle"
    if "barracuda" in s:
        return "barracuda"
    if "eel" in s or "snake" in s or "krait" in s:
        return "eel"
    if "jellyfish" in s or "man o' war" in s:
        return "jellyfish"
    if "octopus" in s or "cuttlefish" in s or "squid" in s or "nautilus" in s:
        return "octopus"
    if "crab" in s or "lobster" in s or "shrimp" in s:
        return "crab"
    if "starfish" in s or "urchin" in s or "cucumber" in s or "feather star" in s or "clam" in s or "snail" in s or "nudibranch" in s or "worm" in s:
        return "starfish"
    if "coral" in s or "sponge" in s or "anemone" in s or "sea fan" in s:
        return "coral"
    return "fish"


def _load_expanded_bioclip_specs() -> Tuple[BioSpeciesSpec, ...]:
    """
    Dynamically merge all Marine Life species from `detection/taxonomy.json`
    into `BIOCLIP_SPECS` so Stage 2 actively recognizes 120-500+ species instead
    of only the 29 core tuples.
    """
    specs: List[BioSpeciesSpec] = list(BIOCLIP_SPECS)
    seen_disp = {s.display_class.strip().lower() for s in specs}
    tax_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "taxonomy.json")
    if os.path.isfile(tax_path):
        try:
            with open(tax_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for row in data.get("classes", []):
                if row.get("category") != "Marine Life":
                    continue
                disp = str(row.get("display_class") or "").strip()
                sci = str(row.get("scientific_name") or "").strip()
                slug = str(row.get("slug") or "").strip().lower()
                if not disp or not sci or disp.lower() in seen_disp:
                    continue
                seen_disp.add(disp.lower())
                fam_slug = _infer_family_slug(slug, disp)
                is_mega = fam_slug in {"shark", "whale_shark", "whale", "orca", "dolphin", "sea_lion", "manatee", "ray"}
                specs.append(
                    BioSpeciesSpec(
                        key=slug,
                        display_class=disp,
                        slug=fam_slug,
                        scientific_name=sci,
                        category="Marine Life",
                        common_aliases=(disp.lower(), f"{disp.lower()} underwater"),
                        is_megafauna=is_mega,
                    )
                )
        except Exception as exc:
            logger.warning("Failed to expand BioCLIP specs from taxonomy.json: %s", exc)
    return tuple(specs)


BIOCLIP_SPECS = _load_expanded_bioclip_specs()


def _extract_crop_pair(img_rgb: np.ndarray, det: Dict[str, Any]) -> Tuple[Image.Image, Optional[Image.Image]]:
    """
    Extract two complementary crops for high-accuracy classification:
      1) Context crop (14% padding around bbox) -> full silhouette & surroundings.
      2) Softly mask-focused crop (4% padding, background dimmed toward mean water
         color outside the polygon) -> isolates the subject from kelp/other fish.
    """
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in det.get("bbox", [0, 0, w, h])]
    bw = max(4.0, x2 - x1)
    bh = max(4.0, y2 - y1)

    # 1) Context-padded square-friendly crop
    pad_x = bw * 0.14
    pad_y = bh * 0.14
    cx1 = max(0, int(round(x1 - pad_x)))
    cy1 = max(0, int(round(y1 - pad_y)))
    cx2 = min(w, int(round(x2 + pad_x)))
    cy2 = min(h, int(round(y2 + pad_y)))
    if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
        cx1, cy1, cx2, cy2 = 0, 0, w, h
    ctx_crop = Image.fromarray(img_rgb[cy1:cy2, cx1:cx2])

    # 2) Tight mask-focused crop when we have a crisp pixel polygon on a non-tiny subject
    poly = det.get("polygon")
    if not poly or len(poly) < 4 or bw < 24 or bh < 24:
        return ctx_crop, None

    tx1 = max(0, int(round(x1 - bw * 0.04)))
    ty1 = max(0, int(round(y1 - bh * 0.04)))
    tx2 = min(w, int(round(x2 + bw * 0.04)))
    ty2 = min(h, int(round(y2 + bh * 0.04)))
    if tx2 <= tx1 + 4 or ty2 <= ty1 + 4:
        return ctx_crop, None

    sub = img_rgb[ty1:ty2, tx1:tx2].copy()
    sh, sw = sub.shape[:2]
    pts = np.array(
        [[int(round(p[0] * w)) - tx1, int(round(p[1] * h)) - ty1] for p in poly],
        dtype=np.int32,
    )
    mask = np.zeros((sh, sw), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    # Dilate slightly so fins/whiskers on the mask boundary aren't clipped
    k = max(3, int(round(min(sh, sw) * 0.03)) | 1)
    mask = cv2.dilate(mask, np.ones((k, k), np.uint8), iterations=1)
    mask_f = (cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32) / 255.0)[..., None]

    # Blend outside pixels gently (65% neutral border color + 35% original) to retain edge cues
    bg_color = np.median(sub.reshape(-1, 3), axis=0).astype(np.float32)
    focused = sub.astype(np.float32) * (0.35 + 0.65 * mask_f) + bg_color * (0.65 * (1.0 - mask_f))
    focused_u8 = np.clip(focused, 0, 255).astype(np.uint8)
    return ctx_crop, Image.fromarray(focused_u8)


def _extract_square_letterbox_pair(
    img_rgb: np.ndarray,
    det: Dict[str, Any],
) -> Tuple[Image.Image, Optional[Image.Image]]:
    """
    Aspect-preserving square-letterboxed crop for tiny (<1.5% frame) targets.
    Preserves silhouette proportions on a neutral 128-gray canvas instead of
    squishing or center-cropping thin marine vertebrates during 224px ViT resize.
    """
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in det.get("bbox", [0, 0, w, h])]
    bw = max(2.0, x2 - x1)
    bh = max(2.0, y2 - y1)
    pad = max(6, int(round(0.18 * max(bw, bh))))

    cx1 = max(0, int(round(x1)) - pad)
    cy1 = max(0, int(round(y1)) - pad)
    cx2 = min(w, int(round(x2)) + pad)
    cy2 = min(h, int(round(y2)) + pad)
    if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
        cx1, cy1, cx2, cy2 = 0, 0, w, h

    crop = img_rgb[cy1:cy2, cx1:cx2]
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    sq = np.full((side, side, 3), 128, dtype=np.uint8)
    oy = (side - ch) // 2
    ox = (side - cw) // 2
    sq[oy : oy + ch, ox : ox + cw] = crop
    pil = Image.fromarray(sq)
    return pil, pil


class MarineSpeciesClassifier:
    """
    Batched Stage-2 crop classifier combining:
      - SigLIP-2 ViT-B/16 (Domain & Distractor Gate + Maritime Ops)
      - BioCLIP ViT-B/16 (TreeOfLife-10M Marine Species Specialist)
    """

    def __init__(self) -> None:
        self.device = config.DEVICE
        self.siglip_model = None
        self.siglip_preprocess = None
        self.siglip_text_feats: Optional[torch.Tensor] = None
        self.siglip_has_bias: bool = False
        self.siglip_logit_scale: float = 18.0
        self.siglip_logit_bias: float = -10.0
        self.gate_short_name: str = "DFN-CLIP"

        self.bioclip_model = None
        self.bioclip_preprocess = None
        self.bioclip_text_feats: Optional[torch.Tensor] = None

        self._load_models()

    def _load_models(self) -> None:
        import open_clip

        # 1) Load Gate A (DFN2B-CLIP ViT-B/16 default — 599 MB, 76.2% ImageNet; or SigLIP-2)
        siglip_id = getattr(config, "SIGLIP2_MODEL_ID", "hf-hub:apple/DFN2B-CLIP-ViT-B-16")
        self.gate_short_name = "SigLIP-2" if "siglip" in siglip_id.lower() else "DFN-CLIP"
        try:
            logger.info("Loading Gate-A Domain Classifier (%s) — first run downloads ~600 MB once...", siglip_id)
            model, preprocess = open_clip.create_model_from_pretrained(siglip_id)
            tokenizer = open_clip.get_tokenizer(siglip_id)
            model = model.to(self.device).eval()

            # Pre-compute averaged L2-normalized text prototypes for every gate class
            proto_list: List[torch.Tensor] = []
            ctx_len = getattr(model, "context_length", 77)
            with torch.no_grad():
                for spec in SIGLIP_SPECS:
                    try:
                        toks = tokenizer(list(spec.prompts), context_length=ctx_len).to(self.device)
                    except TypeError:
                        toks = tokenizer(list(spec.prompts)).to(self.device)
                    feats = model.encode_text(toks)
                    feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    mean_feat = feats.mean(dim=0)
                    mean_feat = mean_feat / mean_feat.norm().clamp(min=1e-6)
                    proto_list.append(mean_feat)
            self.siglip_text_feats = torch.stack(proto_list, dim=0)  # [C, D]
            if hasattr(model, "logit_bias") and model.logit_bias is not None:
                self.siglip_has_bias = True
                self.siglip_logit_bias = float(model.logit_bias.item())
                if hasattr(model, "logit_scale"):
                    self.siglip_logit_scale = float(model.logit_scale.exp().item())
            else:
                self.siglip_has_bias = False
                self.siglip_logit_scale = 20.0
            self.siglip_model = model
            self.siglip_preprocess = preprocess
            self._siglip_tokenizer = tokenizer
            self._siglip_id = siglip_id
            # Pre-load/cache 48 Visual Traits & 200+ Ocean Atlas embeddings for <2ms OOD RAG discovery
            try:
                from detection.visual_traits import ensure_trait_embeddings
                from rag.ocean_atlas import get_ocean_atlas
                ensure_trait_embeddings(model, tokenizer, self.device, model_id=siglip_id)
                get_ocean_atlas().ensure_clip_embeddings(model, tokenizer, self.device, model_id=siglip_id)
            except Exception as _atlas_exc:
                logger.debug("Ocean Atlas / Trait cache init deferred: %s", _atlas_exc)
            logger.info("Loaded Gate-A (%s) on %s", self.gate_short_name, self.device)
        except Exception as exc:
            logger.warning("Gate-A (%s) failed to load (%s); domain gate unavailable.", siglip_id, exc)

        # 2) Load BioCLIP (prefers BioCLIP 2 TreeOfLife-200M if configured/cached, else BioCLIP 1 TreeOfLife-10M)
        if getattr(config, "ENABLE_BIOCLIP", True):
            bio_id = getattr(config, "BIOCLIP_MODEL_ID", "hf-hub:imageomics/bioclip")
            self.bioclip_tag = "BioCLIP-2" if "bioclip-2" in bio_id.lower() else "BioCLIP"
            try:
                bmodel, _, bpreprocess = open_clip.create_model_and_transforms(bio_id)
                btokenizer = open_clip.get_tokenizer(bio_id)
                bmodel = bmodel.to(self.device).eval()

                self.bioclip_model = bmodel
                self.bioclip_preprocess = bpreprocess
                self._btokenizer = btokenizer
                self._bio_id = bio_id
                self._build_or_load_bioclip_prototypes()
                logger.info(
                    "Loaded %s Marine Species Specialist (%d active species): %s on %s",
                    self.bioclip_tag,
                    len(BIOCLIP_SPECS),
                    bio_id,
                    self.device,
                )
            except Exception as exc:
                logger.warning("%s failed to load (%s); using Gate-A wildlife labels.", self.bioclip_tag, exc)

    def _taxonomy_cache_hash(self) -> str:
        sig = f"{getattr(self, '_bio_id', '')}|{len(BIOCLIP_SPECS)}|" + ",".join(s.key for s in BIOCLIP_SPECS)
        return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]

    def _build_or_load_bioclip_prototypes(self, force_rebuild: bool = False) -> None:
        """Encode 120-500+ species prototypes once and cache to disk for <15 ms startup."""
        if self.bioclip_model is None:
            return
        cache_path = os.path.join(config.CHECKPOINT_DIR, "taxonomy_prototypes.pt")
        cur_hash = self._taxonomy_cache_hash()
        if not force_rebuild and os.path.isfile(cache_path):
            try:
                blob = torch.load(cache_path, map_location=self.device, weights_only=True)
                if isinstance(blob, dict) and blob.get("hash") == cur_hash and blob.get("feats") is not None:
                    feats = blob["feats"].to(self.device)
                    if feats.shape[0] == len(BIOCLIP_SPECS):
                        self.bioclip_text_feats = feats
                        logger.info("Loaded %d cached BioCLIP prototypes from disk (<15ms)", len(BIOCLIP_SPECS))
                        return
            except Exception:
                pass

        bio_protos: List[torch.Tensor] = []
        with torch.no_grad():
            for spec in BIOCLIP_SPECS:
                prompts = [
                    f"a photo of {spec.scientific_name}",
                    f"a photo of {spec.scientific_name} ({spec.display_class})",
                ]
                for alias in spec.common_aliases:
                    prompts.append(f"an underwater photo of {alias}, {spec.scientific_name}")
                toks = self._btokenizer(prompts).to(self.device)
                feats = self.bioclip_model.encode_text(toks)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                mean_feat = feats.mean(dim=0)
                mean_feat = mean_feat / mean_feat.norm().clamp(min=1e-6)
                bio_protos.append(mean_feat)
        stacked = torch.stack(bio_protos, dim=0)
        self.bioclip_text_feats = stacked
        try:
            torch.save({"hash": cur_hash, "feats": stacked.detach().cpu()}, cache_path)
        except Exception:
            pass

    def reload_taxonomy_prototypes(self) -> int:
        """Hot-reload taxonomy.json into active BioCLIP prototypes without server restart."""
        global BIOCLIP_SPECS
        BIOCLIP_SPECS = _load_expanded_bioclip_specs()
        self._build_or_load_bioclip_prototypes(force_rebuild=True)
        return len(BIOCLIP_SPECS)

    @property
    def is_ready(self) -> bool:
        return self.siglip_model is not None or self.bioclip_model is not None

    @property
    def active_tag(self) -> str:
        parts = []
        if self.siglip_model is not None:
            parts.append(self.gate_short_name)
        if self.bioclip_model is not None:
            parts.append(getattr(self, "bioclip_tag", "BioCLIP"))
        return "+".join(parts) if parts else "none"

    def _encode_batch(
        self,
        model: Any,
        preprocess: Any,
        crop_pairs: List[Tuple[Image.Image, Optional[Image.Image]]],
    ) -> torch.Tensor:
        """Encode all (context, focused) crop pairs in ONE batched vision forward pass."""
        tensors: List[torch.Tensor] = []
        mapping: List[Tuple[int, Optional[int]]] = []
        for ctx_im, foc_im in crop_pairs:
            idx_a = len(tensors)
            tensors.append(preprocess(ctx_im))
            idx_b: Optional[int] = None
            if foc_im is not None:
                idx_b = len(tensors)
                tensors.append(preprocess(foc_im))
            mapping.append((idx_a, idx_b))

        batch = torch.stack(tensors, dim=0).to(self.device)
        with torch.no_grad():
            feats = model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)

        merged: List[torch.Tensor] = []
        for idx_a, idx_b in mapping:
            if idx_b is not None:
                # 55% context + 45% mask-focused balances surroundings with clean subject anatomy
                v = 0.55 * feats[idx_a] + 0.45 * feats[idx_b]
                v = v / v.norm().clamp(min=1e-6)
                merged.append(v)
            else:
                merged.append(feats[idx_a])
        return torch.stack(merged, dim=0)

    @staticmethod
    def _boosting_couple(stage1_prior: float, stage2_score: float, alpha: float = 0.38) -> float:
        """
        Boosting R-CNN multiplicative probabilistic coupling:
            P_final = (P_stage1 ^ alpha) * (P_stage2 ^ (1 - alpha))
        Prevents fragmented low-prior reef/kelp masks from reaching high
        confidence via additive sums while keeping crisp high-certainty hits strong.
        """
        p1 = max(0.05, min(0.99, float(stage1_prior)))
        p2 = max(0.05, min(0.99, float(stage2_score)))
        return float(min(0.99, (p1 ** alpha) * (p2 ** (1.0 - alpha))))

    def classify_smoothed_embeddings(
        self,
        dfn_emb: Optional[np.ndarray],
        bio_emb: Optional[np.ndarray],
        *,
        stage1_prior: float = 0.65,
        area_ratio: float = 0.05,
        raw_class: str = "",
        is_pf: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """
        Project temporally-smoothed 512-D DFN-CLIP + BioCLIP track hidden states
        directly onto cached text prototypes (<0.1 ms, zero vision-encoder cost!).
        Used by `video/temporal_rnn.py` after forward & bidirectional passes.
        """
        if dfn_emb is None and bio_emb is None:
            return None

        fg_idxs = [j for j, s in enumerate(SIGLIP_SPECS) if s.bucket != "distractor"]

        siglip_spec: Optional[GateClassSpec] = None
        siglip_sm = 0.0
        sm_row = None

        if dfn_emb is not None and self.siglip_text_feats is not None:
            ev = torch.as_tensor(dfn_emb, dtype=self.siglip_text_feats.dtype, device=self.siglip_text_feats.device)
            ev = ev / ev.norm().clamp(min=1e-6)
            sims_row = (ev @ self.siglip_text_feats.T).cpu()
            sm_row = torch.softmax(sims_row * 20.0, dim=-1)
            top_idx = int(torch.argmax(sims_row).item())
            if SIGLIP_SPECS[top_idx].bucket == "distractor":
                return {"rejected": True, "distractor": SIGLIP_SPECS[top_idx].display_class}
            best_fg_idx = max(fg_idxs, key=lambda j: float(sims_row[j].item()))
            siglip_spec = SIGLIP_SPECS[best_fg_idx]
            siglip_sm = float(sm_row[best_fg_idx].item())

            if siglip_spec.bucket == "maritime_ops":
                # Enforce minimum certainty for Security Threats / Vessels / Pipes (prevents reef caustics -> Pipe/Wreck)
                raw_low = (raw_class or "").lower().strip()
                if siglip_sm < siglip_spec.min_prob:
                    if siglip_spec.slug in {"naval_mine", "submarine", "boat"} and raw_low in {"diver", "scuba diver", "person", "swimmer"}:
                        siglip_spec = next(s for s in SIGLIP_SPECS if s.slug == "diver")
                    else:
                        return {"rejected": True, "distractor": "weak_ops_prior"}
                if siglip_spec.slug in {"trash_pipe", "trash_wreckage", "trash_net"} and siglip_sm < 0.34 and raw_low in {
                    "fish", "reef fish", "remora", "coral", "rock", "kelp", "backdrop", "still life", ""
                }:
                    return {"rejected": True, "distractor": "caustic_structure_guard"}
                stage2_p = min(0.98, siglip_sm * 1.45)
                cal = max(0.18, self._boosting_couple(stage1_prior, stage2_p, alpha=0.38))
                return {
                    "rejected": False,
                    "display_class": siglip_spec.display_class,
                    "class": siglip_spec.slug,
                    "category": siglip_spec.category,
                    "scientific_name": None,
                    "confidence": round(cal, 4),
                    "classifier_source": "temporal_rnn_dfn",
                }

        if bio_emb is not None and self.bioclip_text_feats is not None:
            bv = torch.as_tensor(bio_emb, dtype=self.bioclip_text_feats.dtype, device=self.bioclip_text_feats.device)
            bv = bv / bv.norm().clamp(min=1e-6)
            bsims = (bv @ self.bioclip_text_feats.T).cpu()
            bprobs = torch.softmax(bsims * 22.0, dim=-1)
            top_b = int(torch.argmax(bprobs).item())
            if BIOCLIP_SPECS[top_b].category == "Distractor":
                return {"rejected": True, "distractor": BIOCLIP_SPECS[top_b].display_class}

            siglip_slug_to_idx: Dict[str, List[int]] = {}
            for j, spec in enumerate(SIGLIP_SPECS):
                if spec.bucket == "wildlife":
                    siglip_slug_to_idx.setdefault(spec.slug, []).append(j)

            best_joint = -1.0
            best_spec = BIOCLIP_SPECS[top_b]
            best_d, best_b = siglip_sm, float(bprobs[top_b].item())
            for s_idx, bspec in enumerate(BIOCLIP_SPECS):
                if bspec.category == "Distractor":
                    continue
                b_p = float(bprobs[s_idx].item())
                d_p = 0.0
                if sm_row is not None:
                    exact = [j for j in siglip_slug_to_idx.get(bspec.slug, []) if SIGLIP_SPECS[j].display_class == bspec.display_class]
                    cands = exact or siglip_slug_to_idx.get(bspec.slug, [])
                    if cands:
                        d_p = max(float(sm_row[j].item()) for j in cands)
                joint = (0.62 * d_p + 0.38 * b_p) if sm_row is not None else b_p
                if joint > best_joint:
                    best_joint = joint
                    best_spec = bspec
                    best_d, best_b = d_p, b_p

            disp_cls = best_spec.display_class
            slug = best_spec.slug
            sci_name = best_spec.scientific_name
            used_p = max(best_joint, 0.5 * best_d + 0.5 * best_b)
            if siglip_spec is not None and best_d < siglip_sm and siglip_sm >= 0.22 and best_b < 0.35:
                disp_cls = siglip_spec.display_class
                slug = siglip_spec.slug
                sci_name = self._lookup_sci_name(disp_cls)
                used_p = 0.6 * siglip_sm + 0.4 * best_b

            raw_low = (raw_class or "").lower().strip()
            shark_dfn_sum = (
                sum(float(sm_row[j].item()) for j, s in enumerate(SIGLIP_SPECS) if s.slug == "shark")
                if sm_row is not None else 0.0
            )
            shark_bio_sum = sum(float(bprobs[j].item()) for j, s in enumerate(BIOCLIP_SPECS) if s.slug == "shark")
            if raw_low in {"fish", "reef fish", "remora"} and area_ratio < 0.06:
                strong_mega = (
                    (slug in {"whale", "whale_shark", "dolphin", "orca"} and (siglip_sm >= 0.22 or best_b >= 0.32))
                    or (slug == "shark" and (shark_dfn_sum >= 0.16 or shark_bio_sum >= 0.20))
                )
                if not strong_mega and best_b < 0.30 and best_d < 0.24:
                    disp_cls, slug, sci_name = "Reef Fish", "fish", "Actinopterygii"
                    used_p = max(used_p, 0.25)

            stage2_p = min(0.98, max(0.22, used_p * 1.55 + 0.14 * siglip_sm))
            cal = max(0.32, self._boosting_couple(stage1_prior, stage2_p, alpha=0.38))
            return {
                "rejected": False,
                "display_class": disp_cls,
                "class": slug,
                "category": "Marine Life",
                "scientific_name": sci_name,
                "confidence": round(cal, 4),
                "classifier_source": "temporal_rnn_bioclip",
            }

        if siglip_spec is not None:
            stage2_p = min(0.96, max(0.22, siglip_sm * 1.5))
            cal = max(0.30, self._boosting_couple(stage1_prior, stage2_p, alpha=0.38))
            return {
                "rejected": False,
                "display_class": siglip_spec.display_class,
                "class": siglip_spec.slug,
                "category": siglip_spec.category,
                "scientific_name": self._lookup_sci_name(siglip_spec.display_class),
                "confidence": round(cal, 4),
                "classifier_source": "temporal_rnn_dfn",
            }
        return None

    def classify_proposals(
        self,
        img_rgb: np.ndarray,
        proposals: List[Dict[str, Any]],
        *,
        track_cache: Optional[Dict[int, Dict[str, Any]]] = None,
        return_embeddings: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Verify & re-classify every mask proposal in one batched pass.
        Drops distractors (kelp, rocks, sunbeams, isolated diver flippers) and
        upgrades marine wildlife labels with BioCLIP scientific species names.
        """
        if not proposals or not self.is_ready:
            return proposals

        img_h, img_w = img_rgb.shape[:2]
        img_area = max(1.0, float(img_h * img_w))

        # Video-ready track_id cache shortcut: skip vision pass for recently verified tracks
        pending_indices: List[int] = []
        verified_out: List[Optional[Dict[str, Any]]] = [None] * len(proposals)
        for idx, prop in enumerate(proposals):
            tid = prop.get("track_id")
            if track_cache is not None and tid is not None and tid in track_cache:
                cached = track_cache[tid]
                if cached.get("rejected"):
                    continue
                item = dict(prop)
                item.update({
                    "display_class": cached["display_class"],
                    "class": cached["class"],
                    "category": cached["category"],
                    "scientific_name": cached.get("scientific_name"),
                    "confidence": cached["confidence"],
                    "classifier_source": cached.get("classifier_source", "track_cache"),
                })
                verified_out[idx] = item
            else:
                pending_indices.append(idx)

        if not pending_indices:
            return [d for d in verified_out if d is not None]

        # Smart Dual-Crop Gating: on CPU with dense schools (>6 boxes), build the 2nd
        # mask-focused crop ONLY for the top-4 largest/foreground boxes (~50% faster ViT!).
        is_cpu = getattr(self.device, "type", "cpu") == "cpu"
        dual_allowed: set = set(range(len(pending_indices)))
        if is_cpu and len(pending_indices) > 6:
            areas = []
            for li, oi in enumerate(pending_indices):
                b = proposals[oi].get("bbox", [0, 0, 0, 0])
                areas.append(((float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])), li))
            areas.sort(reverse=True)
            dual_allowed = {li for _, li in areas[:4]}

        crop_pairs = []
        for li, oi in enumerate(pending_indices):
            ctx_im, foc_im = _extract_crop_pair(img_rgb, proposals[oi])
            crop_pairs.append((ctx_im, foc_im if li in dual_allowed else None))

        # ── GATE A: Domain & Distractor Gate (DFN-CLIP or SigLIP-2) ──────────
        siglip_img_feats = None
        siglip_sims = None
        siglip_sigmoids = None
        siglip_softmax = None
        if self.siglip_model is not None and self.siglip_text_feats is not None:
            siglip_img_feats = self._encode_batch(self.siglip_model, self.siglip_preprocess, crop_pairs)
            siglip_sims = (siglip_img_feats @ self.siglip_text_feats.T).cpu()  # [N, C]
            siglip_softmax = torch.softmax(siglip_sims * 20.0, dim=-1)
            if self.siglip_has_bias:
                siglip_sigmoids = torch.sigmoid(siglip_sims * self.siglip_logit_scale + self.siglip_logit_bias)
            else:
                # For standard contrastive CLIP (DFN2B), use softmax probability directly as calibrated confidence
                siglip_sigmoids = siglip_softmax

        # Indices into `pending_indices` that pass Gate A as Marine Wildlife -> send to BioCLIP
        bio_sub_indices: List[int] = []
        gate_decisions: List[Optional[Dict[str, Any]]] = [None] * len(pending_indices)

        dist_idxs = [j for j, s in enumerate(SIGLIP_SPECS) if s.bucket == "distractor"]
        fg_idxs = [j for j, s in enumerate(SIGLIP_SPECS) if s.bucket != "distractor"]

        for local_i, orig_idx in enumerate(pending_indices):
            prop = proposals[orig_idx]
            x1, y1, x2, y2 = [float(v) for v in prop.get("bbox", [0, 0, 0, 0])]
            area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / img_area
            det_conf = float(prop.get("det_confidence", prop.get("confidence", 0.3)))
            is_pf = prop.get("source") == "yoloe_pf_seg"

            if siglip_sims is None:
                # SigLIP unavailable -> send directly to BioCLIP
                bio_sub_indices.append(local_i)
                continue

            sims_row = siglip_sims[local_i]
            sig_row = siglip_sigmoids[local_i]
            sm_row = siglip_softmax[local_i]

            top_idx = int(torch.argmax(sims_row).item())
            top_spec = SIGLIP_SPECS[top_idx]
            top_sig = float(sig_row[top_idx].item())
            top_sm = float(sm_row[top_idx].item())

            best_dist_idx = max(dist_idxs, key=lambda j: float(sims_row[j].item()))
            best_dist_sim = float(sims_row[best_dist_idx].item())
            best_dist_sig = float(sig_row[best_dist_idx].item())

            best_fg_idx = max(fg_idxs, key=lambda j: float(sims_row[j].item()))
            best_fg_spec = SIGLIP_SPECS[best_fg_idx]
            best_fg_sim = float(sims_row[best_fg_idx].item())
            best_fg_sig = float(sig_row[best_fg_idx].item())
            best_fg_sm = float(sm_row[best_fg_idx].item())

            # 1) Distractor Rejection Gate
            if top_spec.bucket == "distractor":
                # Tiny prompted marine-fish silhouettes (<1.5% frame) over dark/mossy rocks often
                # get low-confidence Kelp/Rock hits solely from the surrounding rectangular pad.
                # Re-probe once with a mask-attenuated square letterbox crop before dropping.
                raw_low_gate = str(prop.get("raw_class", "")).lower().strip()
                if (
                    not is_pf
                    and raw_low_gate in {"fish", "reef fish", "shark", "sea turtle"}
                    and area_ratio < 0.015
                    and det_conf >= 0.22
                    and best_dist_sim < 0.21
                ):
                    iso_pair = _extract_square_letterbox_pair(img_rgb, prop)
                    iso_feat = self._encode_batch(self.siglip_model, self.siglip_preprocess, [iso_pair])[0]
                    iso_sims = (iso_feat @ self.siglip_text_feats.T).cpu()
                    iso_sm = torch.softmax(iso_sims * 20.0, dim=-1)
                    iso_sig = (
                        torch.sigmoid(iso_sims * self.siglip_logit_scale + self.siglip_logit_bias)
                        if self.siglip_has_bias
                        else iso_sm
                    )
                    iso_top_idx = int(torch.argmax(iso_sims).item())
                    if SIGLIP_SPECS[iso_top_idx].bucket != "distractor":
                        sims_row = iso_sims
                        sm_row = iso_sm
                        sig_row = iso_sig
                        top_idx = iso_top_idx
                        top_spec = SIGLIP_SPECS[top_idx]
                        best_dist_idx = max(dist_idxs, key=lambda j: float(sims_row[j].item()))
                        best_dist_sim = float(sims_row[best_dist_idx].item())
                        best_dist_sig = float(sig_row[best_dist_idx].item())
                        best_fg_idx = max(fg_idxs, key=lambda j: float(sims_row[j].item()))
                        best_fg_spec = SIGLIP_SPECS[best_fg_idx]
                        best_fg_sim = float(sims_row[best_fg_idx].item())
                        best_fg_sig = float(sig_row[best_fg_idx].item())
                        best_fg_sm = float(sm_row[best_fg_idx].item())
                        crop_pairs[local_i] = iso_pair
                        if siglip_img_feats is not None:
                            siglip_img_feats[local_i] = iso_feat

                if top_spec.bucket == "distractor":
                    logger.debug(
                        "SigLIP-2 rejected distractor '%s' (was %s, sim=%.3f vs fg=%s %.3f)",
                        top_spec.display_class, prop.get("raw_class"), best_dist_sim, best_fg_spec.display_class, best_fg_sim,
                    )
                    self._cache_reject(track_cache, prop)
                    continue

            # Reject if distractor cosine similarity closely rivals a weak foreground guess
            margin = best_fg_sim - best_dist_sim
            if best_dist_sig > 0.08 and margin < 0.015 and best_fg_sig < 0.18:
                logger.debug(
                    "SigLIP-2 rejected low-margin ghost '%s' (margin=%.4f, fg_sig=%.3f, dist=%s %.3f)",
                    best_fg_spec.display_class, margin, best_fg_sig, SIGLIP_SPECS[best_dist_idx].display_class, best_dist_sig,
                )
                self._cache_reject(track_cache, prop)
                continue

            # Prompt-free proposals need a clean positive signal so random reef clutter is dropped
            if is_pf and best_fg_sig < 0.025 and best_fg_sm < 0.14:
                self._cache_reject(track_cache, prop)
                continue

            # 2a) User-typed Custom Open-Vocabulary Prompt Match (unmapped novel target):
            # If user explicitly prompted a custom object (e.g. 'sunken anchor', 'treasure chest')
            # and Gate-A confirmed it is NOT bare water/rock/kelp, preserve their custom target!
            if (
                prop.get("custom_prompt_match")
                and prop.get("custom_unmapped")
                and det_conf >= 0.20
                and (best_fg_sim - best_dist_sim) >= -0.015
            ):
                gate_decisions[local_i] = {
                    "display_class": str(prop.get("display_class") or prop.get("raw_class") or "Custom Target"),
                    "class": str(prop.get("class") or "custom_target"),
                    "category": str(prop.get("category") or "Object"),
                    "scientific_name": None,
                    "confidence": round(min(0.95, max(0.32, det_conf * 1.15)), 4),
                    "classifier_source": "custom_open_vocab",
                }
                continue

            # 2) Maritime Ops / Non-Biological Target -> verified directly by DFN-CLIP / SigLIP-2
            raw_low = str(prop.get("raw_class", "")).lower().strip()
            # Preserve high-confidence silhouetted scuba divers (often near edge/camera rig)
            # from being routed to BioCLIP where animal-only classes turn them into Remora.
            if (
                raw_low in {"diver", "scuba diver", "person", "swimmer"}
                and det_conf >= 0.45
                and area_ratio >= 0.012
                and top_spec.bucket != "distractor"
                and (best_fg_spec.bucket == "wildlife" or best_fg_spec.slug == "diver")
            ):
                best_fg_spec = next(s for s in SIGLIP_SPECS if s.slug == "diver")
                best_fg_idx = SIGLIP_SPECS.index(best_fg_spec)
                best_fg_sig = max(float(sig_row[best_fg_idx].item()), 0.12)
                best_fg_sm = max(float(sm_row[best_fg_idx].item()), 0.22)

            # Prevent small Stage-1 fish (<3.5% frame) over dark sand from
            # being mislabeled as Shipwreck / Subsea Pipe / Boat / Survey Grid in Gate A.
            if (
                best_fg_spec.bucket == "maritime_ops"
                and raw_low in {"fish", "reef fish", "shark", "sea turtle"}
                and area_ratio < 0.035
                and best_fg_spec.slug in {"trash_wreckage", "trash_pipe", "trash_net", "debris", "boat", "equipment", "submarine"}
                and best_fg_sm < 0.55
            ):
                wild_idxs = [j for j in fg_idxs if SIGLIP_SPECS[j].bucket == "wildlife"]
                if wild_idxs:
                    w_idx = max(wild_idxs, key=lambda j: float(sims_row[j].item()))
                    best_fg_spec = SIGLIP_SPECS[w_idx]
                    best_fg_sim = float(sims_row[w_idx].item())
                    best_fg_sig = float(sig_row[w_idx].item())
                    best_fg_sm = float(sm_row[w_idx].item())

            if best_fg_spec.bucket == "maritime_ops":
                # Prevent dark scuba gear + tank silhouettes from flipping a YOLOE diver/person into Pipe/Wreck/Vessel/Mine
                if best_fg_spec.slug in {"boat", "naval_mine", "submarine", "trash_pipe", "trash_wreckage", "trash_net"} and best_fg_sm < max(best_fg_spec.min_prob, 0.36):
                    if raw_low in {"diver", "scuba diver", "person", "swimmer"} and det_conf >= 0.35:
                        best_fg_spec = next(s for s in SIGLIP_SPECS if s.slug == "diver")
                # Guard against false Scuba Diver or Security Threats on murky kelp/shadows
                if best_fg_spec.slug == "diver" and best_fg_sig < 0.04 and det_conf < 0.35:
                    self._cache_reject(track_cache, prop)
                    continue
                if best_fg_spec.category == "Security Threat" and best_fg_sig < best_fg_spec.min_prob:
                    self._cache_reject(track_cache, prop)
                    continue
                if best_fg_spec.slug in {"trash_pipe", "trash_wreckage", "trash_net"} and best_fg_sig < best_fg_spec.min_prob:
                    self._cache_reject(track_cache, prop)
                    continue
                if best_fg_sig < best_fg_spec.min_prob and det_conf < 0.40:
                    self._cache_reject(track_cache, prop)
                    continue

                # Boosting R-CNN multiplicative probabilistic coupling: P_final = P_s1^0.38 * P_s2^0.62
                s1_prior = float(prop.get("stage1_prior", det_conf))
                s2_score = min(0.98, best_fg_sm * 1.25 + best_fg_sig * 0.40)
                cal_conf = max(0.18, self._boosting_couple(s1_prior, s2_score, alpha=0.38))
                gate_decisions[local_i] = {
                    "display_class": best_fg_spec.display_class,
                    "class": best_fg_spec.slug,
                    "category": best_fg_spec.category,
                    "scientific_name": None,
                    "confidence": round(cal_conf, 4),
                    "stage2_score": round(s2_score, 4),
                    "classifier_source": "dfn_clip" if not self.siglip_has_bias else "siglip2",
                    "siglip_label": best_fg_spec.display_class,
                    "siglip_score": round(best_fg_sig, 4),
                    "_dfn_emb": siglip_img_feats[local_i].detach().cpu().numpy() if (return_embeddings and siglip_img_feats is not None) else None,
                    "_bio_emb": None,
                }
                continue

            # 2b) Open-World Pass-Through for YOLOE-PF (4,585 built-in classes):
            # Preserve valid non-biological submerged objects (anchor, tire, bottle, camera, buoy, etc.)
            raw_pf = str(prop.get("raw_class", "")).lower().strip()
            if prop.get("source") == "yoloe_pf_seg" and det_conf >= 0.40 and raw_pf in _OPEN_WORLD_PF_ALLOWLIST:
                ow_disp, ow_slug, ow_cat = _OPEN_WORLD_PF_ALLOWLIST[raw_pf]
                gate_decisions[local_i] = {
                    "display_class": ow_disp,
                    "class": ow_slug,
                    "category": ow_cat,
                    "scientific_name": None,
                    "confidence": round(min(0.95, max(0.35, det_conf * 0.92)), 4),
                    "classifier_source": "open_world_pf_passthrough",
                }
                continue

            # 2c) Boundless OOD Novelty & Unmapped Open-World RAG Discovery (< 3 ms, 0 extra ViT cost!):
            # Only trigger BEFORE Gate-B BioCLIP for genuinely unmapped PF-4585 candidates OR
            # when Gate-A is truly flat across all 72 known classes (never bypass BioCLIP on interactive ROI probes!).
            dist_margin = float(best_fg_sim - best_dist_sim)
            is_open_world_cand = bool(prop.get("open_world_candidate"))
            is_interactive_probe = prop.get("source") == "interactive_roi_probe"
            ood_low_certainty = (
                not is_interactive_probe
                and best_fg_sm < 0.11
                and best_fg_sim < 0.245
                and dist_margin >= 0.028
                and det_conf >= 0.42
            )
            if (
                getattr(config, "ENABLE_OOD_RAG_DISCOVERY", True)
                and siglip_img_feats is not None
                and ((is_open_world_cand and det_conf >= 0.34 and dist_margin >= 0.015) or ood_low_certainty)
            ):
                from detection.rag_discovery import resolve_unknown_crop_via_rag
                emb_np = siglip_img_feats[local_i].detach().cpu().numpy()
                rag_res = resolve_unknown_crop_via_rag(
                    dfn_emb=emb_np,
                    pf_raw_label=str(prop.get("pf_raw_label") or prop.get("raw_class") or ""),
                    estimated_size_m=prop.get("estimated_size_m"),
                    stage1_prior=float(prop.get("stage1_prior", det_conf)),
                    allow_worms_net=False,
                )
                if rag_res and (rag_res.get("resolved") or (is_open_world_cand and det_conf >= 0.42)):
                    gate_decisions[local_i] = {
                        "display_class": rag_res["display_class"],
                        "class": rag_res["class"],
                        "category": rag_res["category"],
                        "scientific_name": rag_res.get("scientific_name"),
                        "confidence": rag_res["confidence"],
                        "classifier_source": rag_res.get("discovery_mode", "ocean_atlas_rag"),
                        "rag_discovery": True,
                        "discovery_mode": rag_res.get("discovery_mode"),
                        "lineage": rag_res.get("lineage"),
                        "aphia_id": rag_res.get("aphia_id"),
                        "matched_traits": rag_res.get("matched_traits", []),
                        "atlas_candidates": rag_res.get("atlas_candidates", []),
                        "atlas_guidance": rag_res.get("atlas_guidance", ""),
                        "hazard_profile": rag_res.get("hazard_profile"),
                        "iucn_status": rag_res.get("iucn_status", "N/A"),
                        "_dfn_emb": emb_np if return_embeddings else None,
                        "_bio_emb": None,
                    }
                    continue

            # 3) Marine Wildlife -> route to BioCLIP (or accept SigLIP-2 directly if BioCLIP disabled)
            if self.bioclip_model is not None and self.bioclip_text_feats is not None:
                # Save SigLIP-2 prior to fuse with BioCLIP
                gate_decisions[local_i] = {
                    "_route_bio": True,
                    "siglip_spec": best_fg_spec,
                    "siglip_sig": best_fg_sig,
                    "siglip_sm": best_fg_sm,
                    "dist_margin": float(best_fg_sim - best_dist_sim),
                    "area_ratio": area_ratio,
                    "det_conf": det_conf,
                }
                bio_sub_indices.append(local_i)
            else:
                # Lite profile fallback: SigLIP-2 wildlife label directly
                disp = best_fg_spec.display_class
                slug = best_fg_spec.slug
                if area_ratio < 0.015 and slug in {"shark", "whale_shark", "whale", "sea_lion"} and best_fg_sm < 0.55:
                    disp, slug = "Reef Fish", "fish"
                cal_conf = min(0.97, max(0.28, 0.40 * det_conf + 0.60 * min(0.96, best_fg_sm * 1.15 + best_fg_sig * 0.40)))
                gate_decisions[local_i] = {
                    "display_class": disp,
                    "class": slug,
                    "category": "Marine Life",
                    "scientific_name": None,
                    "confidence": round(cal_conf, 4),
                    "classifier_source": "siglip2",
                }

        # ── GATE B: BioCLIP Fine-Grained Marine Species Classifier ───────────
        if bio_sub_indices and self.bioclip_model is not None and self.bioclip_text_feats is not None:
            bio_crops = [crop_pairs[i] for i in bio_sub_indices]
            bio_feats = self._encode_batch(self.bioclip_model, self.bioclip_preprocess, bio_crops)
            bio_sims = (bio_feats @ self.bioclip_text_feats.T).cpu()  # [M, S]
            bio_probs = torch.softmax(bio_sims * 22.0, dim=-1)

            # Optional calibrated MarineCLIPProbe head (`outputs/checkpoints/clip_probe.pt`)
            from detection.learned_probe import get_learned_probe
            probe = get_learned_probe([s.key for s in BIOCLIP_SPECS], device=self.device)
            if probe is not None:
                sub_dfn = siglip_img_feats[bio_sub_indices] if siglip_img_feats is not None else None
                probe_probs = probe.predict_probs(sub_dfn, bio_feats, len(BIOCLIP_SPECS))
                if float(probe_probs.sum().item()) > 0.0:
                    w_p = probe.blend_weight
                    bio_probs = (1.0 - w_p) * bio_probs + w_p * probe_probs

            # Build slug -> best Gate-A softmax probability lookup for true joint consensus
            siglip_slug_to_idx: Dict[str, List[int]] = {}
            for j, spec in enumerate(SIGLIP_SPECS):
                if spec.bucket == "wildlife":
                    siglip_slug_to_idx.setdefault(spec.slug, []).append(j)

            for b_i, local_i in enumerate(bio_sub_indices):
                orig_idx = pending_indices[local_i]
                prop = proposals[orig_idx]
                prior = gate_decisions[local_i] or {}
                area_ratio = float(prior.get("area_ratio", 0.05))
                det_conf = float(prior.get("det_conf", prop.get("confidence", 0.3)))
                siglip_spec: Optional[GateClassSpec] = prior.get("siglip_spec")
                siglip_sig = float(prior.get("siglip_sig", 0.1))
                siglip_sm = float(prior.get("siglip_sm", 0.2))
                is_pf = prop.get("source") == "yoloe_pf_seg"
                raw_low = str(prop.get("raw_class", "")).lower().strip()
                mapped_known = prop.get("class") not in {None, "marine_fauna", "__distractor__"}

                probs_row = bio_probs[b_i]
                top_bio_idx = int(torch.argmax(probs_row).item())
                top_bio = BIOCLIP_SPECS[top_bio_idx]
                top_bio_prob = float(probs_row[top_bio_idx].item())

                # 1) Reject if BioCLIP itself identifies the crop as Giant Kelp / Seaweed / Algae,
                #    unless Gate A strongly confirmed Reef Fish / fish well above distractors
                #    (green-cyan schooling water often nudges BioCLIP toward Marine Algae).
                dist_margin = float(prior.get("dist_margin", 0.0))
                dfn_strong_fish = (
                    (siglip_spec is not None and siglip_spec.slug in {"fish", "barracuda"} and dist_margin >= 0.050 and siglip_sm >= 0.14)
                    or (raw_low in {"fish", "reef fish"} and dist_margin >= 0.085)
                )
                if top_bio.category == "Distractor" and not dfn_strong_fish:
                    logger.debug("BioCLIP rejected biological distractor '%s' (p=%.3f)", top_bio.display_class, top_bio_prob)
                    gate_decisions[local_i] = None
                    self._cache_reject(track_cache, prop)
                    continue

                # 2) Compute joint DFN-CLIP + BioCLIP consensus score across all marine species
                best_joint_score = -1.0
                best_joint_spec: BioSpeciesSpec = top_bio
                best_joint_dfn = siglip_sm
                best_joint_bio = top_bio_prob

                sm_row = siglip_softmax[local_i] if siglip_softmax is not None else None
                for s_idx, bspec in enumerate(BIOCLIP_SPECS):
                    if bspec.category == "Distractor":
                        continue
                    b_p = float(probs_row[s_idx].item())
                    d_p = 0.0
                    if sm_row is not None:
                        # Prefer exact display_class match in Gate A, else slug match
                        exact_idxs = [j for j in siglip_slug_to_idx.get(bspec.slug, []) if SIGLIP_SPECS[j].display_class == bspec.display_class]
                        cand_idxs = exact_idxs or siglip_slug_to_idx.get(bspec.slug, [])
                        if cand_idxs:
                            d_p = max(float(sm_row[j].item()) for j in cand_idxs)
                    joint = (0.62 * d_p + 0.38 * b_p) if sm_row is not None else b_p
                    if joint > best_joint_score:
                        best_joint_score = joint
                        best_joint_spec = bspec
                        best_joint_dfn = d_p
                        best_joint_bio = b_p

                # 3) Prompt-Free unknown-token precision gate (kills shadows & reef clutter)
                if is_pf and not mapped_known:
                    if best_joint_score < 0.21 and best_joint_dfn < 0.25 and best_joint_bio < 0.34:
                        gate_decisions[local_i] = None
                        self._cache_reject(track_cache, prop)
                        continue
                if is_pf and best_joint_dfn < 0.12 and best_joint_bio < 0.14:
                    gate_decisions[local_i] = None
                    self._cache_reject(track_cache, prop)
                    continue

                # Reject weak generic Coral slabs on large low-confidence blobs
                if best_joint_spec.slug == "coral" and area_ratio > 0.45 and best_joint_bio < 0.70:
                    gate_decisions[local_i] = None
                    self._cache_reject(track_cache, prop)
                    continue

                disp_cls = best_joint_spec.display_class
                slug = best_joint_spec.slug
                sci_name: Optional[str] = best_joint_spec.scientific_name
                used_prob = max(best_joint_score, 0.5 * best_joint_dfn + 0.5 * best_joint_bio)

                # Compute combined family probability for multi-species sharks so 5 shark
                # sub-species splitting softmax mass still outvote tiny-fish overwrites.
                shark_dfn_sum = (
                    sum(float(sm_row[j].item()) for j, s in enumerate(SIGLIP_SPECS) if s.slug == "shark")
                    if sm_row is not None else 0.0
                )
                shark_bio_sum = sum(float(probs_row[j].item()) for j, s in enumerate(BIOCLIP_SPECS) if s.slug == "shark")

                # 4) Preserve strong DFN-CLIP species ID when BioCLIP is uncertain on low-res/tinted/benthic crops
                dfn_thresh = 0.14 if (siglip_spec is not None and siglip_spec.slug == "shark") else 0.22
                if (
                    siglip_spec is not None
                    and (
                        (best_joint_dfn < siglip_sm and siglip_sm >= dfn_thresh and best_joint_bio < 0.35)
                        or (siglip_spec.slug == "shark" and siglip_sm >= 0.15 and best_joint_spec.slug in {"coral", "manatee", "holothurian"} and best_joint_bio < 0.18)
                    )
                ):
                    disp_cls = siglip_spec.display_class
                    slug = siglip_spec.slug
                    sci_name = self._lookup_sci_name(disp_cls)
                    used_prob = 0.6 * siglip_sm + 0.4 * best_joint_bio

                # 5) Truthful small-fish guard: don't hallucinate Clownfish/Squid/Coral/Manta Ray
                # on tiny (<6%) `raw='fish'` crops when uncertain — while NEVER erasing verified Sharks.
                if raw_low in {"fish", "reef fish", "remora"} and area_ratio < 0.06:
                    strong_megafauna = (
                        (slug in {"whale", "whale_shark", "dolphin", "orca"} and (siglip_sm >= 0.22 or best_joint_bio >= 0.32))
                        or (slug == "shark" and (shark_dfn_sum >= 0.16 or shark_bio_sum >= 0.20) and (area_ratio >= 0.018 or not is_pf))
                    )
                    if not strong_megafauna and best_joint_bio < 0.30 and best_joint_dfn < 0.24:
                        disp_cls, slug, sci_name = "Reef Fish", "fish", "Actinopterygii"
                        used_prob = max(used_prob, 0.25)

                # 6) Tiny crop megafauna guard (<1.5% area specks, e.g. 0.7% PF remoras next to whale shark)
                elif (
                    area_ratio < 0.015
                    and best_joint_spec.is_megafauna
                    and best_joint_bio < 0.55
                    and siglip_sm < 0.24
                    and (is_pf or not (slug == "shark" and shark_dfn_sum >= 0.22))
                ):
                    disp_cls, slug, sci_name = "Fish", "fish", "Actinopterygii"
                    used_prob = max(used_prob, 0.22)

                # Boosting R-CNN multiplicative probabilistic coupling: P_final = P_s1^0.38 * P_s2^0.62
                s1_prior = float(prop.get("stage1_prior", det_conf))
                s2_score = min(0.98, max(0.22, used_prob * 1.55 + 0.14 * siglip_sm + 0.08 * siglip_sig))
                cal_conf = max(0.32, self._boosting_couple(s1_prior, s2_score, alpha=0.38))
                gate_decisions[local_i] = {
                    "display_class": disp_cls,
                    "class": slug,
                    "category": "Marine Life",
                    "scientific_name": sci_name,
                    "confidence": round(cal_conf, 4),
                    "stage2_score": round(s2_score, 4),
                    "classifier_source": "dfn_bioclip",
                    "bioclip_prob": round(best_joint_bio, 4),
                    "dfn_prob": round(best_joint_dfn, 4),
                    "siglip_label": siglip_spec.display_class if siglip_spec else None,
                    "_dfn_emb": siglip_img_feats[local_i].detach().cpu().numpy() if (return_embeddings and siglip_img_feats is not None) else None,
                    "_bio_emb": bio_feats[b_i].detach().cpu().numpy() if return_embeddings else None,
                }

        # Merge verified decisions back onto proposals
        for local_i, orig_idx in enumerate(pending_indices):
            dec = gate_decisions[local_i]
            if dec is None or dec.get("_route_bio"):
                continue
            item = dict(proposals[orig_idx])
            item["display_class"] = dec["display_class"]
            item["class"] = dec["class"]
            item["category"] = dec["category"]
            if dec.get("scientific_name"):
                item["scientific_name"] = dec["scientific_name"]
            item["confidence"] = dec["confidence"]
            item["stage2_score"] = dec.get("stage2_score", dec["confidence"])
            item["classifier_source"] = dec["classifier_source"]
            for extra_k in (
                "rag_discovery", "discovery_mode", "lineage", "aphia_id",
                "matched_traits", "atlas_candidates", "atlas_guidance",
                "hazard_profile", "iucn_status",
            ):
                if dec.get(extra_k) is not None:
                    item[extra_k] = dec[extra_k]
            if return_embeddings:
                item["_dfn_emb"] = dec.get("_dfn_emb")
                item["_bio_emb"] = dec.get("_bio_emb")
            verified_out[orig_idx] = item

            tid = item.get("track_id")
            if track_cache is not None and tid is not None:
                track_cache[tid] = {
                    "rejected": False,
                    "display_class": item["display_class"],
                    "class": item["class"],
                    "category": item["category"],
                    "scientific_name": item.get("scientific_name"),
                    "confidence": item["confidence"],
                    "classifier_source": item["classifier_source"],
                }

        return [d for d in verified_out if d is not None]

    def probe_single_roi(
        self,
        img_rgb: np.ndarray,
        bbox: List[float],
        *,
        depth_norm: Optional[np.ndarray] = None,
        visibility_m: float = 12.0,
        allow_worms_net: bool = True,
        is_point_click: bool = False,
    ) -> Dict[str, Any]:
        """
        Accurate Interactive Click/Drag 'Probe Anywhere' ROI Engine (< 400 ms on CPU):
          0. Featureless Water Pre-Check (<1 ms): immediately flags flat empty blue/green
             water patches before any CLIP hallucination can happen.
          1. Smart Point-Click Auto-Framing: if the user single-clicked inside a textured
             subject (e.g. a fish's mid-body) and the small click patch is ambiguous,
             evaluates a 2.2x context box in the same ViT space and auto-frames the full subject.
          2. Gate-A Distractor Check: honestly identifies bare water/rock/sand/kelp.
          3. Proven Stage-2 Joint DFN-CLIP + 122-Species BioCLIP Classification.
          4. Peak-Gated Open-World Ocean Atlas RAG: only triggers when Ocean Atlas has a
             razor-sharp visual peak (`top_vis >= 0.275`, `gap >= 0.022`, `softmax >= 0.16`),
             preventing flat-entropy random deep-sea/industrial hallucinations.
        """
        from depth.depth_estimator import estimate_target_geometry
        from detection.rag_discovery import resolve_unknown_crop_via_rag
        from detection.visual_traits import extract_visual_traits
        from rag.ocean_atlas import get_ocean_atlas
        from rag.worms_client import lookup_worms_taxon

        h, w = img_rgb.shape[:2]
        active_bbox = [
            max(0.0, min(float(w - 1), float(bbox[0]))),
            max(0.0, min(float(h - 1), float(bbox[1]))),
            max(1.0, min(float(w), float(bbox[2]))),
            max(1.0, min(float(h), float(bbox[3]))),
        ]
        if active_bbox[2] <= active_bbox[0] + 4:
            active_bbox[2] = min(float(w), active_bbox[0] + 16.0)
        if active_bbox[3] <= active_bbox[1] + 4:
            active_bbox[3] = min(float(h), active_bbox[1] + 16.0)

        # 0) Fast OpenCV visual energy check (catches flat open water in < 1 ms!)
        px1, py1, px2, py2 = [int(round(v)) for v in active_bbox]
        patch = img_rgb[max(0, py1):max(py1 + 1, py2), max(0, px1):max(px1 + 1, px2)]
        sobel_mean = 20.0
        lap_var = 50.0
        if patch.size > 0:
            gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            sobel_mean = float(np.mean(np.abs(sx) + np.abs(sy)))

        geom = estimate_target_geometry(depth_norm, active_bbox, w, h, visibility_m=visibility_m) if depth_norm is not None else {
            "distance_m": None, "bearing_deg": 0.0, "depth_zone": "Mid", "estimated_size_m": None
        }

        if sobel_mean < 6.0 and lap_var < 12.0:
            return {
                "resolved": False,
                "is_background": True,
                "probe_engine_version": "v9.2",
                "display_class": "Background (Open Water)",
                "class": "__background__",
                "category": "Background",
                "scientific_name": "Featureless open water column",
                "lineage": "Environment > Water Column",
                "confidence": 0.90,
                "rag_discovery": False,
                "discovery_mode": "background_gate",
                "atlas_guidance": "Selected patch is smooth open water with no distinct marine subject. Click directly on an animal or drag a tight box around it.",
                "matched_traits": [],
                **geom,
                "bbox": [round(float(v), 1) for v in active_bbox],
            }

        prop = {
            "bbox": list(active_bbox),
            "confidence": 0.72,
            "det_confidence": 0.72,
            "stage1_prior": 0.72,
            "raw_class": "roi_probe",
            "source": "interactive_roi_probe",
        }
        ctx_im, _ = _extract_crop_pair(img_rgb, prop)

        dfn_emb = None
        best_dist_spec = None
        best_dist_sim = -1.0
        best_fg_sim = -1.0
        if self.siglip_model is not None and self.siglip_preprocess is not None and self.siglip_text_feats is not None:
            dist_idxs = [j for j, s in enumerate(SIGLIP_SPECS) if s.bucket == "distractor"]
            fg_idxs = [j for j, s in enumerate(SIGLIP_SPECS) if s.bucket != "distractor"]

            # 1) If single-click on a textured patch, also batch-check a 2.4x wider context window
            #    so clicking on the middle flank of an undetected fish frames the whole animal!
            bw = active_bbox[2] - active_bbox[0]
            bh = active_bbox[3] - active_bbox[1]
            area_frac = (bw * bh) / max(1.0, float(w * h))
            check_expanded = bool(is_point_click and sobel_mean >= 14.0 and area_frac < 0.14)
            crop_batch = [(ctx_im, None)]
            exp_bbox = None
            if check_expanded:
                cx = 0.5 * (active_bbox[0] + active_bbox[2])
                cy = 0.5 * (active_bbox[1] + active_bbox[3])
                ew = min(float(w) * 0.85, max(bw * 2.6, float(w) * 0.36))
                eh = min(float(h) * 0.85, max(bh * 2.4, float(h) * 0.32))
                exp_bbox = [
                    max(0.0, cx - ew * 0.5),
                    max(0.0, cy - eh * 0.5),
                    min(float(w), cx + ew * 0.5),
                    min(float(h), cy + eh * 0.5),
                ]
                exp_im, _ = _extract_crop_pair(img_rgb, {"bbox": exp_bbox})
                crop_batch.append((exp_im, None))

            feats = self._encode_batch(self.siglip_model, self.siglip_preprocess, crop_batch)
            sims0 = (feats[0] @ self.siglip_text_feats.T).detach().cpu()
            top_d0 = max(dist_idxs, key=lambda j: float(sims0[j].item()))
            top_f0 = max(fg_idxs, key=lambda j: float(sims0[j].item()))
            d_sim0, f_sim0 = float(sims0[top_d0].item()), float(sims0[top_f0].item())
            margin0 = f_sim0 - d_sim0

            chosen_idx = 0
            if check_expanded and feats.shape[0] > 1 and (f_sim0 < 0.270 or margin0 < 0.045):
                sims1 = (feats[1] @ self.siglip_text_feats.T).detach().cpu()
                top_d1 = max(dist_idxs, key=lambda j: float(sims1[j].item()))
                top_f1 = max(fg_idxs, key=lambda j: float(sims1[j].item()))
                d_sim1, f_sim1 = float(sims1[top_d1].item()), float(sims1[top_f1].item())
                margin1 = f_sim1 - d_sim1
                if f_sim1 >= 0.270 and margin1 >= 0.055 and margin1 > margin0 + 0.025:
                    chosen_idx = 1
                    active_bbox = exp_bbox  # type: ignore[assignment]
                    prop["bbox"] = list(active_bbox)
                    geom = estimate_target_geometry(depth_norm, active_bbox, w, h, visibility_m=visibility_m) if depth_norm is not None else geom
                    top_d0, top_f0, d_sim0, f_sim0 = top_d1, top_f1, d_sim1, f_sim1

            dfn_emb = feats[chosen_idx].detach().cpu().numpy()
            best_dist_spec = SIGLIP_SPECS[top_d0]
            best_dist_sim = d_sim0
            best_fg_sim = f_sim0

        traits_info = extract_visual_traits(dfn_emb, top_k=5)
        matched_traits = [t["trait"] for t in (traits_info.get("traits") or []) if float(t.get("score", 0.0)) >= 0.22][:4]

        # 2) Honest Background / Terrain detection (stops hallucinating fish on bare rock/water!)
        if best_dist_spec is not None and best_dist_sim >= best_fg_sim - 0.008:
            return {
                "resolved": False,
                "is_background": True,
                "probe_engine_version": "v9.2",
                "display_class": f"Background ({best_dist_spec.display_class})",
                "class": "__background__",
                "category": "Background",
                "scientific_name": "Non-target underwater terrain / water column",
                "lineage": "Environment > Background",
                "confidence": round(max(0.50, min(0.95, 0.55 + max(0.0, best_dist_sim - best_fg_sim) * 4.0)), 4),
                "rag_discovery": False,
                "discovery_mode": "background_gate",
                "atlas_guidance": "Clicked patch matches open water, seabed terrain, or kelp rather than a distinct marine subject. Click directly on an animal or drag a tight box around it.",
                "matched_traits": [],
                **geom,
                "bbox": [round(float(v), 1) for v in active_bbox],
            }

        # 3) Run proven Stage-2 DFN-CLIP + 122-Species BioCLIP consensus on active_bbox
        verified = self.classify_proposals(img_rgb, [prop], track_cache=None)
        atlas = get_ocean_atlas()

        if verified:
            top = verified[0]
            disp = str(top.get("display_class") or "Target")
            sci = str(top.get("scientific_name") or "")
            cat = str(top.get("category") or "Marine Life")
            conf = float(top.get("confidence") or 0.5)
            entry = atlas.lookup(disp) or atlas.lookup(str(top.get("class") or ""))

            # Low-signal terrain / sparse water edge guard: reject weak guesses (<40%) when
            # foreground barely edges out rock/water distractors (eliminates rock -> Batfish/Eel)
            fg_margin = best_fg_sim - best_dist_sim
            if (conf < 0.40 and fg_margin < 0.042) or (conf < 0.37 and sobel_mean < 14.0 and fg_margin < 0.055):
                bg_lbl = best_dist_spec.display_class if best_dist_spec is not None else "Terrain / Water"
                return {
                    "resolved": False,
                    "is_background": True,
                    "probe_engine_version": "v9.2",
                    "display_class": f"Background ({bg_lbl})",
                    "class": "__background__",
                    "category": "Background",
                    "scientific_name": "Low-signal seabed terrain / open water",
                    "lineage": "Environment > Background",
                    "confidence": 0.72,
                    "rag_discovery": False,
                    "discovery_mode": "background_gate",
                    "atlas_guidance": "No clear marine subject verified in this patch. Click directly on an animal or drag a tight box around the full target.",
                    "matched_traits": [],
                    **geom,
                    "bbox": [round(float(v), 1) for v in active_bbox],
                }

            # Peak-Gated Open-World Ocean Atlas override: ONLY override closed-set when
            # Ocean Atlas exhibits a genuinely sharp visual peak (never flat-entropy noise!)
            if conf < 0.44 and dfn_emb is not None:
                rag_alt = resolve_unknown_crop_via_rag(
                    dfn_emb=dfn_emb,
                    pf_raw_label="",
                    estimated_size_m=geom.get("estimated_size_m"),
                    stage1_prior=0.72,
                    allow_worms_net=allow_worms_net,
                )
                top_cand = (rag_alt.get("atlas_candidates") or [{}])[0]
                top_vis = float(top_cand.get("visual_sim") or 0.0)
                top_gap = float(top_cand.get("atlas_gap") or 0.0)
                top_sm = float(top_cand.get("atlas_softmax") or 0.0)
                if (
                    rag_alt.get("resolved")
                    and top_vis >= 0.275
                    and top_gap >= 0.022
                    and top_sm >= 0.16
                    and top_vis > (best_fg_sim + 0.025)
                ):
                    return {
                        **rag_alt,
                        "is_background": False,
                        "probe_engine_version": "v9.2",
                        **geom,
                        "bbox": [round(float(v), 1) for v in active_bbox],
                        "matched_traits": matched_traits,
                    }

            worms = lookup_worms_taxon(sci, allow_network=allow_worms_net) if (cat == "Marine Life" and sci) else None
            return {
                "resolved": True,
                "is_background": False,
                "probe_engine_version": "v9.2",
                "display_class": disp,
                "class": str(top.get("class") or disp.lower().replace(" ", "_")),
                "category": cat,
                "scientific_name": (worms or {}).get("valid_name") or sci or (entry or {}).get("scientific_name", ""),
                "lineage": (worms or {}).get("lineage") or (entry or {}).get("lineage", f"{cat}"),
                "aphia_id": (worms or {}).get("aphia_id"),
                "confidence": round(conf, 4),
                "rag_discovery": bool(top.get("rag_discovery", False)),
                "discovery_mode": str(top.get("classifier_source") or "dfn_bioclip_verified"),
                "atlas_guidance": (entry or {}).get("guidance", ""),
                "matched_traits": matched_traits,
                "iucn_status": (entry or {}).get("iucn", "N/A"),
                **geom,
                "bbox": [round(float(v), 1) for v in active_bbox],
            }

        # 4) If Stage-2 rejected the ROI, ONLY promote an Ocean Atlas discovery if it has
        #    a sharp visual peak cleanly beating every background distractor.
        rag_res = resolve_unknown_crop_via_rag(
            dfn_emb=dfn_emb,
            pf_raw_label="",
            estimated_size_m=geom.get("estimated_size_m"),
            stage1_prior=0.65,
            allow_worms_net=allow_worms_net,
        )
        top_cand = (rag_res.get("atlas_candidates") or [{}])[0]
        top_vis = float(top_cand.get("visual_sim") or 0.0)
        top_gap = float(top_cand.get("atlas_gap") or 0.0)
        top_sm = float(top_cand.get("atlas_softmax") or 0.0)
        if not rag_res.get("resolved") or top_vis < 0.270 or top_gap < 0.020 or top_sm < 0.14 or top_vis <= (best_dist_sim + 0.020):
            bg_name = best_dist_spec.display_class if best_dist_spec is not None else "Seabed / Water"
            return {
                "resolved": False,
                "is_background": True,
                "probe_engine_version": "v9.2",
                "display_class": f"Background ({bg_name})",
                "class": "__background__",
                "category": "Background",
                "scientific_name": "Non-target underwater terrain / water column",
                "lineage": "Environment > Background",
                "confidence": round(max(0.50, min(0.92, 0.55 + max(0.0, best_dist_sim - top_vis) * 4.0)), 4),
                "rag_discovery": False,
                "discovery_mode": "background_gate",
                "atlas_guidance": "No distinct marine organism or subsea object verified in this patch. Click directly on a subject or drag a tight box around it.",
                "matched_traits": [],
                **geom,
                "bbox": [round(float(v), 1) for v in active_bbox],
            }

        return {
            **rag_res,
            "is_background": False,
            "probe_engine_version": "v9.2",
            **geom,
            "bbox": [round(float(v), 1) for v in active_bbox],
            "matched_traits": matched_traits,
        }

    @staticmethod
    def _cache_reject(track_cache: Optional[Dict[int, Dict[str, Any]]], prop: Dict[str, Any]) -> None:
        tid = prop.get("track_id")
        if track_cache is not None and tid is not None:
            track_cache[tid] = {"rejected": True}

    @staticmethod
    def _lookup_sci_name(display_class: str) -> Optional[str]:
        low = display_class.lower().strip()
        for s in BIOCLIP_SPECS:
            if s.display_class.lower() == low:
                return s.scientific_name
        return None


_CLASSIFIER_SINGLETON: Optional[MarineSpeciesClassifier] = None
_CLASSIFIER_FAILED = False


def get_species_classifier() -> Optional[MarineSpeciesClassifier]:
    global _CLASSIFIER_SINGLETON, _CLASSIFIER_FAILED
    if _CLASSIFIER_SINGLETON is not None:
        return _CLASSIFIER_SINGLETON
    if _CLASSIFIER_FAILED or not getattr(config, "ENABLE_SPECIES_CLASSIFIER", True):
        return None

    try:
        clf = MarineSpeciesClassifier()
        if clf.is_ready:
            _CLASSIFIER_SINGLETON = clf
            return _CLASSIFIER_SINGLETON
        _CLASSIFIER_FAILED = True
        return None
    except Exception as exc:
        logger.warning("MarineSpeciesClassifier unavailable (%s); using Stage-1 labels.", exc)
        _CLASSIFIER_FAILED = True
        return None
