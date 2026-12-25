from __future__ import annotations
from typing import Tuple
import numpy as np
import torch
import io
import base64
import os
from PIL import Image
import config

_midas_model = None
_midas_transform = None


def _load_model():
    global _midas_model, _midas_transform

    if _midas_model is not None:
        return _midas_model, _midas_transform

    # Compatibility shims for non-interactive containers & newer PyTorch wheels
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn, *args, **kwargs: fn
    torch.hub._check_repo_is_trusted = lambda *args, **kwargs: True

    repo_or_name = "intel-isl/MiDaS"
    hub_kwargs = {"trust_repo": True}
    hub_dir = torch.hub.get_dir()
    local_repo = os.path.join(hub_dir, "intel-isl_MiDaS_master")
    if os.path.isdir(local_repo):
        repo_or_name = local_repo
        hub_kwargs["source"] = "local"

    model = torch.hub.load(repo_or_name, config.MIDAS_MODEL_TYPE, **hub_kwargs)
    transforms = torch.hub.load(repo_or_name, "transforms", **hub_kwargs)

    transform = transforms.small_transform if "small" in config.MIDAS_MODEL_TYPE else transforms.dpt_transform

    model.eval()

    _midas_model = model
    _midas_transform = transform

    return _midas_model, _midas_transform


def _guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 8, eps: float = 0.008) -> np.ndarray:
    """Fast O(1) box-filter Guided Image Filtering (He et al.) snapping coarse neural depth to RGB edges."""
    import cv2

    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_I = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, ksize)
    corr_I = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    corr_Ip = cv2.boxFilter(guide * src, cv2.CV_32F, ksize)

    var_I = np.maximum(1e-6, corr_I - mean_I * mean_I)
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    return mean_a * guide + mean_b


def _predict_midas(model, transform, rgb_np: np.ndarray, out_hw: Tuple[int, int], device) -> np.ndarray:
    input_tensor = transform(rgb_np).to(device)
    with torch.no_grad():
        pred = model(input_tensor)
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1),
            size=out_hw,
            mode="bicubic",
            align_corners=False,
        ).squeeze()
    return pred.cpu().numpy().astype(np.float32)


def estimate_depth_tensor(img_np):
    import cv2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, transform = _load_model()
    model = model.to(device)

    h, w = img_np.shape[:2]
    # 1) Global pass captures overall macro near-to-far scene layout
    global_raw = _predict_midas(model, transform, img_np, (h, w), device)

    # 2) Overlapping 2x2 high-res tile pass doubles effective MiDaS resolution so midground
    #    sharks, divers, and fish separate crisply from open water and seabed behind them.
    accum = np.zeros((h, w), dtype=np.float32)
    w_sum = np.zeros((h, w), dtype=np.float32)
    tile_frac = 0.62
    windows = [
        (0, 0, int(w * tile_frac), int(h * tile_frac)),
        (w - int(w * tile_frac), 0, w, int(h * tile_frac)),
        (0, h - int(h * tile_frac), int(w * tile_frac), h),
        (w - int(w * tile_frac), h - int(h * tile_frac), w, h),
    ]
    for wx1, wy1, wx2, wy2 in windows:
        tw, th = wx2 - wx1, wy2 - wy1
        if tw < 48 or th < 48:
            continue
        tile_raw = _predict_midas(model, transform, img_np[wy1:wy2, wx1:wx2], (th, tw), device)
        g_slice = global_raw[wy1:wy2, wx1:wx2]

        # Least-squares affine alignment (scale + shift) locks tile into global scale seamlessly
        t_mean, t_std = float(np.mean(tile_raw)), max(1e-4, float(np.std(tile_raw)))
        g_mean, g_std = float(np.mean(g_slice)), max(1e-4, float(np.std(g_slice)))
        scale = float(np.clip(g_std / t_std, 0.35, 2.8))
        aligned = (tile_raw - t_mean) * scale + g_mean

        # Smooth cosine taper weights eliminate tile boundary seams
        wx = np.hanning(tw + 2)[1:-1].astype(np.float32)
        wy = np.hanning(th + 2)[1:-1].astype(np.float32)
        mask = np.outer(wy, wx) + 0.05
        accum[wy1:wy2, wx1:wx2] += aligned * mask
        w_sum[wy1:wy2, wx1:wx2] += mask

    tiled_raw = np.where(w_sum > 1e-4, accum / np.maximum(1e-4, w_sum), global_raw)
    fused_raw = 0.42 * global_raw + 0.58 * tiled_raw

    # 3) Robust 2nd-98th percentile normalization + guided RGB edge refinement
    lo, hi = np.percentile(fused_raw, [2.0, 98.0])
    if (hi - lo) < 1e-4:
        lo, hi = float(fused_raw.min()), float(fused_raw.max())
    depth = np.clip((fused_raw - lo) / max(1e-6, hi - lo), 0.0, 1.0)

    guide_gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    depth = np.clip(_guided_filter(guide_gray, depth.astype(np.float32), radius=10, eps=0.008), 0.0, 1.0)

    # Mild perceptual curve + gentle local CLAHE relief
    depth = np.power(depth, 0.88).astype(np.float32)
    depth_u8 = np.clip(depth * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(6, 6))
    enhanced_u8 = clahe.apply(depth_u8)
    blended = 0.55 * (depth_u8.astype(np.float32) / 255.0) + 0.45 * (enhanced_u8.astype(np.float32) / 255.0)
    return np.clip(blended, 0.0, 1.0)


def estimate_depth(img_np):
    import cv2

    try:
        depth = estimate_depth_tensor(img_np)

        depth_u8 = np.clip(depth * 255.0, 0, 255).astype(np.uint8)
        # Perceptual Inferno heatmap makes near vs midground vs open-water relief crisp and legible
        depth_bgr = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)
        depth_rgb = cv2.cvtColor(depth_bgr, cv2.COLOR_BGR2RGB)
        depth_img = Image.fromarray(depth_rgb)

        buf = io.BytesIO()
        depth_img.save(buf, format="PNG")

        depth_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

        near_mask = depth >= 0.65
        mid_mask = (depth >= 0.35) & (depth < 0.65)
        far_mask = depth < 0.35

        return {
            "status": "ok",
            "depth_map": depth_b64,
            "average_depth": float(depth.mean()),
            "depth_range": [float(depth.min()), float(depth.max())],
            "object_distances": [
                {"zone": "Near", "pixels": int(np.sum(near_mask))},
                {"zone": "Mid", "pixels": int(np.sum(mid_mask))},
                {"zone": "Far", "pixels": int(np.sum(far_mask))},
            ],
            "depth_source": "midas",
        }

    except Exception as e:

        return {
            "status": "error",
            "error": str(e)
        }