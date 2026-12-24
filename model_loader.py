from __future__ import annotations

import logging
import os
import urllib.request
from typing import Optional

import torch

import config
from train.model import UNet

logger = logging.getLogger("JalModelLoader")

_MODEL: Optional[UNet] = None


def get_checkpoint_path() -> str:
    env_path = os.environ.get("MODEL_PATH", "").strip()
    if env_path:
        return env_path
    path_ckpt = os.path.join(config.CHECKPOINT_DIR, "best_model.ckpt")
    path_pth = os.path.join(config.CHECKPOINT_DIR, "best_model.pth")
    if os.path.exists(path_pth):
        return path_pth
    if os.path.exists(path_ckpt):
        return path_ckpt
    return path_pth


def _maybe_download_checkpoint(target_path: str) -> bool:
    """Optionally download model weights from MODEL_URL for cloud deployments."""
    url = os.environ.get("MODEL_URL", "").strip()
    if not url:
        return False
    try:
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        tmp_path = target_path + ".downloading"
        logger.info("Downloading U-Net checkpoint from MODEL_URL -> %s", target_path)
        urllib.request.urlretrieve(url, tmp_path)
        os.replace(tmp_path, target_path)
        logger.info("Checkpoint downloaded successfully.")
        return True
    except Exception as exc:
        logger.warning("Failed to download checkpoint from MODEL_URL: %s", exc)
        return False


def load_model() -> Optional[UNet]:
    global _MODEL

    if _MODEL is not None:
        return _MODEL

    path = get_checkpoint_path()
    if not os.path.exists(path):
        _maybe_download_checkpoint(path)

    if not os.path.exists(path):
        logger.warning("No U-Net checkpoint found at %s (using classical fallback).", path)
        return None

    try:
        base = getattr(config, "UNET_BASE_FEATURES", 64)

        # encoder_weights=None avoids downloading ImageNet weights on cold start
        model = UNet(
            in_channels=3,
            out_channels=3,
            base=base,
            encoder_weights=None,
        ).to(config.DEVICE)

        try:
            ckpt = torch.load(path, map_location=config.DEVICE, weights_only=False)
        except TypeError:
            ckpt = torch.load(path, map_location=config.DEVICE)

        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state = {
                k.replace("net.", "", 1): v
                for k, v in ckpt["state_dict"].items()
                if k.startswith("net.")
            }
            if not state:
                state = ckpt["state_dict"]
        elif isinstance(ckpt, dict):
            state = ckpt.get("model_state_dict", ckpt)
        else:
            state = ckpt

        model.load_state_dict(state)
        model.eval()

        _MODEL = model
        logger.info("Loaded U-Net checkpoint from %s on %s", path, config.DEVICE)
        return _MODEL

    except Exception as exc:
        logger.error("Model load error (%s): %s", path, exc)
        return None
