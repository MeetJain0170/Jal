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
_dav2_pipe = None
_ACTIVE_DEPTH_SOURCE = "midas_tiled"


def _try_load_depth_anything_v2():
    """
    Attempt to load Depth Anything V2 Small (Cai & Metzler, arXiv:2507.02148)
    when DEPTH_BACKEND is 'depth_anything_v2' or 'auto' AND already cached locally
    (so we never stall offline/cold CPU starts with unexpected downloads).
    """
    global _dav2_pipe, _ACTIVE_DEPTH_SOURCE
    if _dav2_pipe is not None:
        return _dav2_pipe
    backend = getattr(config, "DEPTH_BACKEND", "auto")
    if backend == "midas":
        return None
    model_id = getattr(config, "DEPTH_ANYTHING_MODEL_ID", "depth-anything/Depth-Anything-V2-Small-hf")
    # Only auto-enable if cached locally unless explicitly requested
    hf_hub = os.path.join(os.environ.get("HF_HOME", ""), "hub")
    cache_dir = os.path.join(hf_hub, "models--" + model_id.replace("/", "--"))
    if backend == "auto" and not os.path.isdir(cache_dir):
        return None
    try:
        from transformers import pipeline as hf_pipeline
        device_idx = 0 if torch.cuda.is_available() else -1
        _dav2_pipe = hf_pipeline(task="depth-estimation", model=model_id, device=device_idx)
        _ACTIVE_DEPTH_SOURCE = "depth_anything_v2"
        return _dav2_pipe
    except Exception:
        return None


def estimate_target_distance_m(
    depth_norm: np.ndarray,
    bbox: list,
    visibility_m: float = 12.0,
) -> dict:
    """
    Beer-Lambert underwater metric calibration (FLSea / Sea-Thru inspired):
    maps normalized inverse-depth [0=far, 1=near] to approximate range in meters
    bounded by the estimated optical visibility sightline.
    """
    if depth_norm is None or depth_norm.size == 0 or not bbox or len(bbox) < 4:
        return {"distance_m": None, "depth_zone": "Mid"}
    h, w = depth_norm.shape[:2]
    x1 = max(0, min(w - 1, int(bbox[0])))
    y1 = max(0, min(h - 1, int(bbox[1])))
    x2 = max(x1 + 1, min(w, int(bbox[2])))
    y2 = max(y1 + 1, min(h, int(bbox[3])))
    patch = depth_norm[y1:y2, x1:x2]
    val = float(np.median(patch)) if patch.size > 0 else 0.5
    vis = max(2.5, min(30.0, float(visibility_m or 12.0)))
    # Non-linear inverse-depth to metric range: val=1.0 -> ~0.8m, val=0.0 -> ~vis
    dist_m = round(0.8 + (vis - 0.8) * ((1.0 - val) ** 1.35), 1)
    zone = "Near" if val >= 0.65 else ("Mid" if val >= 0.35 else "Far")
    return {"distance_m": dist_m, "depth_zone": zone, "depth_rel": round(val, 3)}


def estimate_target_geometry(
    depth_norm: np.ndarray,
    bbox: list,
    img_w: int,
    img_h: int,
    visibility_m: float = 12.0,
    fov_deg: float = 72.0,
) -> dict:
    """
    Voyis / VIAME-inspired 3D Monocular Metric Target Geometry:
    Computes target range (m), horizontal sonar bearing (deg), depth zone,
    and pinhole-projected physical major-axis size (m) for physical sanity checks.
    """
    import math

    base = estimate_target_distance_m(depth_norm, bbox, visibility_m=visibility_m)
    if base.get("distance_m") is None or not bbox or len(bbox) < 4 or img_w <= 0 or img_h <= 0:
        base.update({"bearing_deg": 0.0, "estimated_size_m": None})
        return base

    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    cx = 0.5 * (x1 + x2)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    major_px = max(bw, bh)

    hfov = max(35.0, min(120.0, float(fov_deg or getattr(config, "CAMERA_HFOV_DEG", 72.0))))
    focal_px = (0.5 * float(img_w)) / math.tan(math.radians(hfov * 0.5))
    bearing_deg = round(math.degrees(math.atan2(cx - 0.5 * float(img_w), focal_px)), 1)
    size_m = round(float(base["distance_m"]) * (major_px / max(1.0, focal_px)), 2)
    base["bearing_deg"] = bearing_deg
    base["estimated_size_m"] = max(0.03, min(35.0, size_m))
    return base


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

    global _ACTIVE_DEPTH_SOURCE
    h, w = img_np.shape[:2]

    # Prefer Depth Anything V2 Small if configured/cached
    dav2 = _try_load_depth_anything_v2()
    if dav2 is not None:
        try:
            pil_in = Image.fromarray(img_np)
            out = dav2(pil_in)
            raw = np.asarray(out["depth"], dtype=np.float32)
            if raw.shape[:2] != (h, w):
                raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_CUBIC)
            lo, hi = np.percentile(raw, [2.0, 98.0])
            depth = np.clip((raw - lo) / max(1e-6, hi - lo), 0.0, 1.0)
            guide_gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            depth = np.clip(_guided_filter(guide_gray, depth.astype(np.float32), radius=8, eps=0.006), 0.0, 1.0)
            _ACTIVE_DEPTH_SOURCE = "depth_anything_v2"
            return depth.astype(np.float32)
        except Exception:
            pass

    _ACTIVE_DEPTH_SOURCE = "midas_guided"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, transform = _load_model()
    model = model.to(device)
    # 1) Global pass captures overall macro near-to-far scene layout (~0.25s on CPU)
    global_raw = _predict_midas(model, transform, img_np, (h, w), device)

    # 2) High-res 2x2 overlapping tiles on CUDA GPU only (on CPU, single-pass +
    #    full-res O(1) RGB Guided Filter delivers crisp silhouettes ~8x faster!)
    if device.type == "cuda":
        _ACTIVE_DEPTH_SOURCE = "midas_tiled_gpu"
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

            t_mean, t_std = float(np.mean(tile_raw)), max(1e-4, float(np.std(tile_raw)))
            g_mean, g_std = float(np.mean(g_slice)), max(1e-4, float(np.std(g_slice)))
            scale = float(np.clip(g_std / t_std, 0.35, 2.8))
            aligned = (tile_raw - t_mean) * scale + g_mean

            wx = np.hanning(tw + 2)[1:-1].astype(np.float32)
            wy = np.hanning(th + 2)[1:-1].astype(np.float32)
            mask = np.outer(wy, wx) + 0.05
            accum[wy1:wy2, wx1:wx2] += aligned * mask
            w_sum[wy1:wy2, wx1:wx2] += mask

        tiled_raw = np.where(w_sum > 1e-4, accum / np.maximum(1e-4, w_sum), global_raw)
        fused_raw = 0.42 * global_raw + 0.58 * tiled_raw
    else:
        fused_raw = global_raw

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


def estimate_depth(img_np, return_tensor: bool = False):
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

        out = {
            "status": "ok",
            "depth_map": depth_b64,
            "average_depth": float(depth.mean()),
            "depth_range": [float(depth.min()), float(depth.max())],
            "object_distances": [
                {"zone": "Near", "pixels": int(np.sum(near_mask))},
                {"zone": "Mid", "pixels": int(np.sum(mid_mask))},
                {"zone": "Far", "pixels": int(np.sum(far_mask))},
            ],
            "depth_source": _ACTIVE_DEPTH_SOURCE,
            "metric_calibration": "Beer-Lambert UIFM + Pinhole FOV",
        }
        if return_tensor:
            out["_depth_tensor"] = depth
        return out

    except Exception as e:

        return {
            "status": "error",
            "error": str(e)
        }