"""
detection/learned_probe.py — Pure-PyTorch Calibrated CLIP Linear/Cosine Probe Head.

Sits on top of frozen DFN2B-CLIP + BioCLIP embeddings (`1024`-dim concatenated L2
features) to replace zero-shot cosine heuristics whenever a trained checkpoint exists
at `outputs/checkpoints/clip_probe.pt` (produced by `scripts/train_clip_probe.py`).
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import config

logger = logging.getLogger("JalCLIPProbe")


class MarineCLIPProbe(nn.Module):
    """Residual L2-Cosine classification head over fused DFN-CLIP + BioCLIP embeddings."""

    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int = 256, scale: float = 16.0):
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_classes = int(num_classes)
        self.scale = float(scale)
        self.norm = nn.LayerNorm(in_dim)
        self.adapter = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, in_dim),
        )
        self.classifier = nn.Linear(in_dim, num_classes, bias=True)

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        x = F.normalize(emb, dim=-1)
        x = F.normalize(x + 0.25 * self.adapter(self.norm(x)), dim=-1)
        w = F.normalize(self.classifier.weight, dim=-1)
        return self.scale * F.linear(x, w, self.classifier.bias)


class LoadedMarineProbe:
    """Inference wrapper aligning trained class indices to BIOCLIP_SPECS indices."""

    def __init__(self, ckpt_path: str, spec_slugs: List[str], device: torch.device):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        class_names: List[str] = list(ckpt["class_names"])
        if len(class_names) < 6:
            raise ValueError(
                f"Probe at {ckpt_path} only covers {len(class_names)} classes ({class_names}); "
                "need >=6 classes to avoid biasing unrelated species."
            )
        in_dim = int(ckpt["in_dim"])
        hidden_dim = int(ckpt.get("hidden_dim", 256))
        scale = float(ckpt.get("scale", 16.0))
        self.blend_weight = float(ckpt.get("blend_weight", 0.65))

        model = MarineCLIPProbe(in_dim=in_dim, num_classes=len(class_names), hidden_dim=hidden_dim, scale=scale)
        model.load_state_dict(ckpt["state_dict"])
        model.to(device).eval()
        self.model = model
        self.device = device
        self.class_names = class_names
        # Map probe output index -> BIOCLIP_SPECS index (if matching key/display_class)
        slug_map: Dict[str, int] = {k: i for i, k in enumerate(spec_slugs)}
        self.to_spec_idx: List[Optional[int]] = [slug_map.get(c) for c in class_names]
        logger.info("Loaded calibrated MarineCLIPProbe (%d classes, blend=%.2f) from %s", len(class_names), self.blend_weight, ckpt_path)

    @torch.inference_mode()
    def predict_probs(self, dfn_feats: Optional[torch.Tensor], bio_feats: torch.Tensor, num_specs: int) -> torch.Tensor:
        if dfn_feats is not None and dfn_feats.shape[0] == bio_feats.shape[0]:
            joint = torch.cat([F.normalize(dfn_feats, dim=-1), F.normalize(bio_feats, dim=-1)], dim=-1)
        else:
            joint = F.normalize(bio_feats, dim=-1)
        joint = joint.to(self.device)
        if joint.shape[-1] != self.model.in_dim:
            return torch.zeros((bio_feats.shape[0], num_specs), dtype=torch.float32)

        logits = self.model(joint)
        probs = torch.softmax(logits, dim=-1).cpu()
        aligned = torch.zeros((probs.shape[0], num_specs), dtype=torch.float32)
        for p_idx, s_idx in enumerate(self.to_spec_idx):
            if s_idx is not None and 0 <= s_idx < num_specs:
                aligned[:, s_idx] = torch.maximum(aligned[:, s_idx], probs[:, p_idx])
        return aligned


_PROBE_SINGLETON: Optional[LoadedMarineProbe] = None
_PROBE_CHECKED = False


def get_learned_probe(spec_keys: List[str], device: Optional[torch.device] = None) -> Optional[LoadedMarineProbe]:
    """Load `outputs/checkpoints/clip_probe.pt` once if trained and present on disk."""
    global _PROBE_SINGLETON, _PROBE_CHECKED
    if _PROBE_CHECKED:
        return _PROBE_SINGLETON
    _PROBE_CHECKED = True

    ckpt_path = getattr(config, "CLIP_PROBE_PATH", os.path.join(config.CHECKPOINT_DIR, "clip_probe.pt"))
    if ckpt_path and not os.path.exists(ckpt_path):
        url = getattr(config, "CLIP_PROBE_URL", "")
        if url:
            from model_loader import ensure_checkpoint
            ensure_checkpoint(ckpt_path, url, label="MarineCLIPProbe checkpoint")
    if not ckpt_path or not os.path.exists(ckpt_path):
        return None
    try:
        dev = device or getattr(config, "DEVICE", torch.device("cpu"))
        _PROBE_SINGLETON = LoadedMarineProbe(ckpt_path, spec_keys, dev)
    except Exception as exc:
        logger.warning("MarineCLIPProbe skipped (%s).", exc)
        _PROBE_SINGLETON = None
    return _PROBE_SINGLETON
