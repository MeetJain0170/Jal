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


def ensure_checkpoint(target_path: str, url: str, label: str = "checkpoint") -> bool:
    """Download a model checkpoint atomically from an HTTPS URL if missing."""
    url = (url or "").strip()
    if not url:
        return False
    if os.path.exists(target_path):
        return True
    try:
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        tmp_path = target_path + ".downloading"
        headers = {"User-Agent": "JalDrishti/1.0"}
        hf_token = os.environ.get("HF_TOKEN", "").strip()
        if hf_token and "huggingface.co" in url:
            headers["Authorization"] = f"Bearer {hf_token}"
        logger.info("Downloading %s from %s -> %s", label, url, target_path)
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp_path, target_path)
        logger.info("%s downloaded successfully.", label)
        return True
    except Exception as exc:
        logger.warning("Failed to download %s from %s: %s", label, url, exc)
        try:
            if os.path.exists(target_path + ".downloading"):
                os.remove(target_path + ".downloading")
        except OSError:
            pass
        return False


def _maybe_download_checkpoint(target_path: str) -> bool:
    """Optionally download model weights from MODEL_URL for cloud deployments."""
    return ensure_checkpoint(
        target_path,
        os.environ.get("MODEL_URL", "").strip(),
        label="U-Net checkpoint",
    )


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
