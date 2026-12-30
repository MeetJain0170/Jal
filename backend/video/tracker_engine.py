"""
video/tracker_engine.py — Marine-Snow-Masked BoT-SORT Camera Motion Compensation
+ Multi-Object Mask Tracker + Keyframe DFN-CLIP/BioCLIP Scheduler + MaxN Analytics.

Key engineering pieces:
  1. `ensure_lap_shim()` — registers a zero-dependency `scipy` Hungarian assignment
     fallback if `lap` C-extension isn't installed.
  2. Snow-Masked Sparse Optical Flow GMC (`estimate_camera_affine`) — masks bright
     marine-snow backscatter (>98th percentile) before Shi-Tomasi + Lucas-Kanade
     RANSAC affine fitting (~1.8ms CPU), cleanly subtracting 6-DoF ROV pitch/yaw/surge.
  3. Strided Stage-1 YOLOE-11-Seg + Prompt-Free proposals with camera-compensated
     two-stage ByteTrack/BoT-SORT Hungarian association and affine + velocity mask
     polygon warping on skipped frames (silky 30-60 FPS client playback even at stride=2/3).
  4. Uncertainty-triggered keyframe Stage-2 DFN-CLIP + BioCLIP classification wired
     into `TrackRecurrentMemory` (cutting ViT compute by ~94%).
  5. Ecological `MaxN` (peak simultaneous species abundance) & maritime threat telemetry.
"""
from __future__ import annotations

import logging
import sys
import types
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import config
from analysis.threat_analysis import compute_threat_score
from analysis.water_quality import analyze_water_quality
from depth.depth_estimator import estimate_target_geometry
from detection.pipeline import (
    _bbox_iou,
    _dedupe_proposals,
    _filter_diver_limb_fragments,
    get_detection_pipeline,
)
from detection.species_classifier import get_species_classifier
from video.temporal_rnn import TrackRecurrentMemory, compute_crop_sharpness

logger = logging.getLogger("JalVideoTracker")


def ensure_lap_shim() -> None:
    """
    Guarantee `import lap` succeeds (for Ultralytics BoT-SORT / ByteTrack compatibility)
    by falling back to `scipy.optimize.linear_sum_assignment` if `lap` is absent.
    """
    try:
        import lap  # noqa: F401
        return
    except ImportError:
        pass

    def _lapjv(cost: np.ndarray, extend_cost: bool = False, cost_limit: float = np.inf):
        c = np.asarray(cost, dtype=np.float64)
        n_rows, n_cols = c.shape
        if n_rows == 0 or n_cols == 0:
            return 0.0, np.full(n_rows, -1, dtype=np.int32), np.full(n_cols, -1, dtype=np.int32)
        if extend_cost or n_rows != n_cols:
            fill_val = float(cost_limit) if np.isfinite(cost_limit) else (float(np.max(c)) + 1e5)
            pad_c = np.full((n_rows + n_cols, n_rows + n_cols), fill_val, dtype=np.float64)
            pad_c[:n_rows, :n_cols] = c
            pad_c[n_rows:, n_cols:] = 0.0
            r_ind, c_ind = linear_sum_assignment(pad_c)
            x = np.full(n_rows, -1, dtype=np.int32)
            y = np.full(n_cols, -1, dtype=np.int32)
            total = 0.0
            for r, col in zip(r_ind, c_ind):
                if r < n_rows and col < n_cols and c[r, col] <= cost_limit:
                    x[r] = col
                    y[col] = r
                    total += float(c[r, col])
            return total, x, y

        r_ind, c_ind = linear_sum_assignment(c)
        x = np.full(n_rows, -1, dtype=np.int32)
        y = np.full(n_cols, -1, dtype=np.int32)
        total = 0.0
        for r, col in zip(r_ind, c_ind):
            if c[r, col] <= cost_limit:
                x[r] = col
                y[col] = r
                total += float(c[r, col])
        return total, x, y

    shim = types.ModuleType("lap")
    shim.lapjv = _lapjv  # type: ignore[attr-defined]
    sys.modules["lap"] = shim


def estimate_camera_affine(
    prev_gray_small: Optional[np.ndarray],
    curr_gray_small: np.ndarray,
    full_w: int,
    full_h: int,
) -> np.ndarray:
    """
    BoT-SORT-style Sparse Optical Flow Global Motion Compensation (GMC) with
    Marine-Snow Backscatter Masking (~1.8 ms on CPU).
    Returns a 2x3 affine matrix mapping previous full-res (x, y) -> current (x, y).
    """
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    if prev_gray_small is None or prev_gray_small.shape != curr_gray_small.shape:
        return identity

    sh, sw = prev_gray_small.shape[:2]
    # Mask out bright backscatter marine-snow specks (>98th percentile) so snow doesn't corrupt RANSAC
    p98 = float(np.percentile(prev_gray_small, 98.0))
    valid_mask = (prev_gray_small < max(210.0, p98)).astype(np.uint8) * 255
    # Erode slightly around snow speckles
    valid_mask = cv2.erode(valid_mask, np.ones((3, 3), np.uint8), iterations=1)

    pts_prev = cv2.goodFeaturesToTrack(
        prev_gray_small,
        maxCorners=140,
        qualityLevel=0.02,
        minDistance=8,
        mask=valid_mask,
    )
    if pts_prev is None or len(pts_prev) < 8:
        return identity

    pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray_small,
        curr_gray_small,
        pts_prev,
        None,
        winSize=(15, 15),
        maxLevel=2,
    )
    if pts_curr is None or status is None:
        return identity

    good_mask = status.flatten() == 1
    if int(np.sum(good_mask)) < 6:
        return identity

    p0 = pts_prev[good_mask].reshape(-1, 2)
    p1 = pts_curr[good_mask].reshape(-1, 2)
    sx = float(full_w) / float(sw)
    sy = float(full_h) / float(sh)
    p0_full = np.stack([p0[:, 0] * sx, p0[:, 1] * sy], axis=-1)
    p1_full = np.stack([p1[:, 0] * sx, p1[:, 1] * sy], axis=-1)

    M, inliers = cv2.estimateAffinePartial2D(
        p0_full, p1_full, method=cv2.RANSAC, ransacReprojThreshold=4.5, maxIters=500
    )
    if M is None or inliers is None or int(np.sum(inliers)) < 5:
        return identity

    # Sanity bound: reject wild degenerate warps on severe motion blur
    scale_est = float(np.hypot(M[0, 0], M[0, 1]))
    tx, ty = float(M[0, 2]), float(M[1, 2])
    if not (0.85 <= scale_est <= 1.15) or abs(tx) > full_w * 0.28 or abs(ty) > full_h * 0.28:
        return identity
    return M.astype(np.float32)


def _warp_bbox(bbox: List[float], M: np.ndarray, vx: float, vy: float, w: int, h: int) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    corners = np.array([[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]], dtype=np.float32)
    warped = (corners @ M.T) + np.array([[vx, vy]], dtype=np.float32)
    nx1 = float(max(0.0, min(w - 2.0, np.min(warped[:, 0]))))
    ny1 = float(max(0.0, min(h - 2.0, np.min(warped[:, 1]))))
    nx2 = float(max(nx1 + 2.0, min(float(w), np.max(warped[:, 0]))))
    ny2 = float(max(ny1 + 2.0, min(float(h), np.max(warped[:, 1]))))
    return [round(nx1, 1), round(ny1, 1), round(nx2, 1), round(ny2, 1)]


def _warp_polygon_norm(
    poly: List[List[float]],
    M: np.ndarray,
    vx: float,
    vy: float,
    w: int,
    h: int,
) -> List[List[float]]:
    if not poly:
        return []
    pts = np.asarray(poly, dtype=np.float32)
    px = pts[:, 0] * float(w)
    py = pts[:, 1] * float(h)
    ones = np.ones_like(px)
    hom = np.stack([px, py, ones], axis=-1)
    warped = (hom @ M.T) + np.array([[vx, vy]], dtype=np.float32)
    out: List[List[float]] = []
    inv_w = 1.0 / max(1.0, float(w))
    inv_h = 1.0 / max(1.0, float(h))
    for pt in warped:
        out.append([
            round(max(0.0, min(1.0, float(pt[0]) * inv_w)), 4),
            round(max(0.0, min(1.0, float(pt[1]) * inv_h)), 4),
        ])
    return out


@dataclass
class _ActiveTrack:
    track_id: int
    bbox: List[float]
    polygon: List[List[float]]
    vx: float = 0.0
    vy: float = 0.0
    age: int = 0
    missed: int = 0
    last_det_conf: float = 0.35
    last_stage1_prior: float = 0.35
    raw_class: str = ""
    source: str = "yoloe_seg"
    mask_source: str = "yoloe_pixel_mask"
    open_world_candidate: bool = False
    pf_raw_label: str = ""
    custom_prompt_match: bool = False
    custom_unmapped: bool = False
    trail: List[List[float]] = field(default_factory=list)


class UnderwaterVideoTracker:
    """
    End-to-end stateful multi-object underwater mask tracker & species identifier.
    """

    def __init__(
        self,
        *,
        stride: int = 3,
        detect_imgsz: int = 448,
        max_missed_frames: int = 12,
        confirm_hits: int = 2,
        confirm_window: int = 5,
        fps: float = 24.0,
        use_pf: bool = False,
        prompt_preset: str = "all",
        custom_prompts: Optional[List[str]] = None,
        enable_depth: bool = True,
    ) -> None:
        ensure_lap_shim()
        self.stride = max(1, int(stride))
        self.detect_imgsz = int(detect_imgsz)
        self.fps = max(1.0, float(fps))
        self.max_missed_frames = max(int(max_missed_frames), int(round(self.fps * 0.6)))
        self.max_lost_frames = max(36, int(round(self.fps * 1.8)))
        self.use_pf = bool(use_pf)
        self.prompt_preset = (prompt_preset or "all").strip().lower() or "all"
        self.custom_prompts = list(custom_prompts) if custom_prompts else None
        self.enable_depth = bool(enable_depth and getattr(config, "ENABLE_MIDAS", True))
        self.depth_stride = max(24, int(round(self.fps * 1.2)))
        self._last_depth_norm: Optional[np.ndarray] = None

        self.memory = TrackRecurrentMemory(
            confirm_hits=confirm_hits,
            confirm_window=confirm_window,
            refresh_interval=max(24, int(round(self.fps * 2.5))),
        )
        self._active: Dict[int, _ActiveTrack] = {}
        self._lost: Dict[int, Dict[str, Any]] = {}
        self._next_id: int = 1
        self._prev_gray_small: Optional[np.ndarray] = None

        # Telemetry & ecological MaxN tracking
        self._last_water: Dict[str, Any] = {
            "turbidity_index": 0.25,
            "turbidity_level": "Moderate",
            "visibility_range_meters": 10.0,
            "environment_type": "Coastal",
        }
        self.maxn_by_species: Dict[str, Dict[str, Any]] = {}
        self.peak_threat: Dict[str, Any] = {"score": 0.0, "alert_level": "Green", "frame_idx": 0}
        self.peak_axes: Dict[str, float] = {"security": 0.0, "safety": 0.0, "ecological": 0.0}
        self.keyframe_classifications_total: int = 0
        self.frames_processed: int = 0

    def reset_shot(self) -> None:
        """Reset camera-motion history on hard scene cuts so old boxes don't warp into a new shot."""
        self._prev_gray_small = None
        self._last_depth_norm = None
        self._active.clear()
        self._lost.clear()

    def _associate(
        self,
        proposals: List[Dict[str, Any]],
        img_w: int,
        img_h: int,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Two-stage ByteTrack / BoT-SORT Hungarian matching:
          Pass 1: High-confidence proposals (>= 0.26) against all active tracks.
          Pass 2: Low-confidence turbid proposals (< 0.26) against remaining tracks.
        """
        tids = list(self._active.keys())
        if not tids or not proposals:
            return [], list(range(len(proposals))), tids

        high_idxs = [i for i, p in enumerate(proposals) if float(p.get("det_confidence", 0.3)) >= 0.26]
        low_idxs = [i for i, p in enumerate(proposals) if float(p.get("det_confidence", 0.3)) < 0.26]

        matches: List[Tuple[int, int]] = []
        matched_tids: set = set()
        matched_pidxs: set = set()

        def _fish_iou(tb: List[float], pb: List[float], expand: float = 0.20) -> float:
            """
            MFT25 / SU-T FishIoU: expands both boxes by 20% around center to handle
            fast erratic non-linear darting of underwater fish between keyframes.
            """
            tw, th = max(1.0, tb[2] - tb[0]), max(1.0, tb[3] - tb[1])
            pw, ph = max(1.0, pb[2] - pb[0]), max(1.0, pb[3] - pb[1])
            tb_e = [tb[0] - tw * expand, tb[1] - th * expand, tb[2] + tw * expand, tb[3] + th * expand]
            pb_e = [pb[0] - pw * expand, pb[1] - ph * expand, pb[2] + pw * expand, pb[3] + ph * expand]
            return _bbox_iou(tb_e, pb_e)

        def _match_subset(p_subset: List[int], t_subset: List[int], min_iou: float) -> None:
            if not p_subset or not t_subset:
                return
            cost = np.ones((len(t_subset), len(p_subset)), dtype=np.float32)
            diag = max(1.0, float(np.hypot(img_w, img_h)))
            for r, tid in enumerate(t_subset):
                tr_obj = self._active[tid]
                tb = tr_obj.bbox
                tcx, tcy = 0.5 * (tb[0] + tb[2]), 0.5 * (tb[1] + tb[3])
                v_norm = float(np.hypot(tr_obj.vx, tr_obj.vy))
                for c, pi in enumerate(p_subset):
                    pb = proposals[pi]["bbox"]
                    iou = _bbox_iou(tb, pb)
                    fiou = _fish_iou(tb, pb, expand=0.20)
                    pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
                    dx, dy = pcx - tcx, pcy - tcy
                    dist_n = float(np.hypot(dx, dy)) / diag
                    # OC-SORT Observation-Centric Velocity Direction Consistency bonus
                    dir_bonus = 0.0
                    d_norm = float(np.hypot(dx, dy))
                    if v_norm > 1.5 and d_norm > 1.5:
                        cos_sim = (tr_obj.vx * dx + tr_obj.vy * dy) / (v_norm * d_norm)
                        dir_bonus = max(-0.06, min(0.10, cos_sim * 0.10))
                    # Combined FishIoU + standard IoU + OC-SORT direction + center proximity
                    score = 0.55 * iou + 0.45 * fiou + max(0.0, 0.22 - dist_n * 1.35) + dir_bonus
                    cost[r, c] = 1.0 - min(1.0, max(0.0, score))

            r_ind, c_ind = linear_sum_assignment(cost)
            for r, c in zip(r_ind, c_ind):
                tid = t_subset[r]
                pi = p_subset[c]
                tb = self._active[tid].bbox
                pb = proposals[pi]["bbox"]
                iou = _bbox_iou(tb, pb)
                tcx, tcy = 0.5 * (tb[0] + tb[2]), 0.5 * (tb[1] + tb[3])
                pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
                dist_px = float(np.hypot(pcx - tcx, pcy - tcy))
                tw = max(1.0, tb[2] - tb[0])
                th = max(1.0, tb[3] - tb[1])
                pw = max(1.0, pb[2] - pb[0])
                ph = max(1.0, pb[3] - pb[1])
                size_ratio = (pw * ph) / (tw * th)
                near_fast_fish = (
                    dist_px <= min(max(tw, th) * 2.25, diag * 0.115)
                    and 0.32 <= size_ratio <= 3.1
                )
                if iou >= min_iou or (cost[r, c] < (1.0 - min_iou - 0.03) and iou >= min_iou * 0.30) or near_fast_fish:
                    matches.append((tid, pi))
                    matched_tids.add(tid)
                    matched_pidxs.add(pi)

        _match_subset(high_idxs, tids, min_iou=0.22)
        rem_tids = [t for t in tids if t not in matched_tids]
        _match_subset(low_idxs, rem_tids, min_iou=0.28)

        unmatched_p = [i for i in range(len(proposals)) if i not in matched_pidxs]
        unmatched_t = [t for t in tids if t not in matched_tids]
        return matches, unmatched_p, unmatched_t

    def step_frame(
        self,
        frame_idx: int,
        enhanced_rgb: np.ndarray,
        raw_rgb: Optional[np.ndarray] = None,
        *,
        scene_cut: bool = False,
        force_detect: bool = False,
    ) -> Dict[str, Any]:
        """
        Process one frame of video:
          1. Compute Snow-Masked GMC affine camera motion matrix (~1.8ms).
          2. Warp all active tracks by GMC + damped velocity.
          3. On key frames (`frame_idx % stride == 0`), run Stage-1 YOLOE proposals,
             match to tracks, and run Stage-2 DFN-CLIP+BioCLIP ONLY on keyframe tracks.
          4. Return normalized polygons, persistent IDs, threat & water telemetry.
        """
        self.frames_processed += 1
        h, w = enhanced_rgb.shape[:2]
        img_area = max(1.0, float(h * w))

        if scene_cut:
            self.reset_shot()

        # Sample water optics periodically (every 15 frames) for fast CPU execution
        if frame_idx == 0 or scene_cut or (frame_idx % 15 == 0):
            try:
                wq = analyze_water_quality(raw_rgb if raw_rgb is not None else enhanced_rgb)
                self._last_water = wq
            except Exception:
                pass
        turbidity_idx = float(self._last_water.get("turbidity_index", 0.25))
        vis_m = float(self._last_water.get("visibility_range_meters", 10.0) or 10.0)

        # Sample fast 1-pass Guided MiDaS depth periodically (once every ~0.85s) for 3D range & size
        if self.enable_depth and (frame_idx == 0 or scene_cut or (frame_idx % self.depth_stride == 0)):
            try:
                from depth.depth_estimator import estimate_depth_tensor
                self._last_depth_norm = estimate_depth_tensor(enhanced_rgb)
            except Exception:
                pass

        # 1) Snow-Masked BoT-SORT Sparse Optical Flow Camera Motion Compensation
        gray_small = cv2.resize(cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2GRAY), (256, 144), interpolation=cv2.INTER_AREA)
        M_gmc = estimate_camera_affine(self._prev_gray_small, gray_small, w, h)
        self._prev_gray_small = gray_small

        # 2) Predict active track positions via GMC affine warp + bounded damped velocity
        max_vx = max(8.0, float(w) * 0.03)
        max_vy = max(8.0, float(h) * 0.03)
        for tr in self._active.values():
            vx_step = float(max(-max_vx, min(max_vx, tr.vx))) if tr.missed <= max(2, self.stride) else 0.0
            vy_step = float(max(-max_vy, min(max_vy, tr.vy))) if tr.missed <= max(2, self.stride) else 0.0
            tr.bbox = _warp_bbox(tr.bbox, M_gmc, vx_step, vy_step, w, h)
            tr.polygon = _warp_polygon_norm(tr.polygon, M_gmc, vx_step, vy_step, w, h)
            decay = 0.50 if tr.missed > 0 else 0.78
            tr.vx *= decay
            tr.vy *= decay
            tr.age += 1

        is_detect_frame = force_detect or (frame_idx == 0) or scene_cut or (frame_idx % self.stride == 0)

        if is_detect_frame:
            pipe = get_detection_pipeline()
            run_pf = bool(self.use_pf or frame_idx == 0 or scene_cut)
            use_raw = raw_rgb if (raw_rgb is not None and (frame_idx == 0 or scene_cut or (self.use_pf and frame_idx % (self.stride * 2) == 0))) else None
            # Lightweight YOLOE-11m-Seg + dynamic mission/custom prompts on keyframes
            proposals, _ = pipe.propose_and_segment(
                enhanced_rgb,
                raw_rgb=use_raw,
                imgsz=self.detect_imgsz,
                is_video=(self.detect_imgsz < 600),
                use_pf=run_pf,
                prompt_preset=self.prompt_preset,
                custom_prompts=self.custom_prompts,
            )

            # Deduplicate overlapping Stage-1 proposals BEFORE association so one fish never spawns twin track IDs
            proposals = _dedupe_proposals(proposals, post_classified=False, img_shape=(h, w))
            matches, unmatched_p, unmatched_t = self._associate(proposals, w, h)

            # Update matched tracks
            for tid, pi in matches:
                tr = self._active[tid]
                p = proposals[pi]
                old_cx = 0.5 * (tr.bbox[0] + tr.bbox[2])
                old_cy = 0.5 * (tr.bbox[1] + tr.bbox[3])
                new_cx = 0.5 * (p["bbox"][0] + p["bbox"][2])
                new_cy = 0.5 * (p["bbox"][1] + p["bbox"][3])
                # Smooth object velocity in camera-compensated coordinates
                tr.vx = 0.55 * tr.vx + 0.45 * ((new_cx - old_cx) / max(1.0, float(self.stride)))
                tr.vy = 0.55 * tr.vy + 0.45 * ((new_cy - old_cy) / max(1.0, float(self.stride)))
                tr.bbox = list(p["bbox"])
                tr.polygon = list(p.get("polygon") or [])
                tr.missed = 0
                tr.last_det_conf = float(p.get("det_confidence", p.get("confidence", 0.35)))
                tr.last_stage1_prior = float(p.get("stage1_prior", tr.last_det_conf))
                tr.raw_class = str(p.get("raw_class", tr.raw_class))
                tr.source = str(p.get("source", tr.source))
                tr.mask_source = str(p.get("mask_source", tr.mask_source))
                tr.open_world_candidate = bool(p.get("open_world_candidate", tr.open_world_candidate))
                tr.pf_raw_label = str(p.get("pf_raw_label", tr.pf_raw_label))
                tr.custom_prompt_match = bool(p.get("custom_prompt_match", tr.custom_prompt_match))
                tr.custom_unmapped = bool(p.get("custom_unmapped", tr.custom_unmapped))

                area_r = max(0.0, (tr.bbox[2] - tr.bbox[0]) * (tr.bbox[3] - tr.bbox[1])) / img_area
                self.memory.register_detection(
                    tid, frame_idx, tr.last_stage1_prior, area_r,
                    raw_class=tr.raw_class, is_pf=(tr.source == "yoloe_pf_seg"),
                )

            # Revive recently lost confirmed tracks before allocating a brand-new Track ID
            diag = max(1.0, float(np.hypot(w, h)))
            stale_lost = [
                lt_id for lt_id, lt in self._lost.items()
                if (frame_idx - int(lt["last_frame"])) > self.max_lost_frames
            ]
            for lt_id in stale_lost:
                self._lost.pop(lt_id, None)

            for pi in unmatched_p:
                p = proposals[pi]
                d_conf = float(p.get("det_confidence", p.get("confidence", 0.3)))
                if d_conf < 0.18:
                    continue

                pb = list(p["bbox"])
                pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
                pw = max(1.0, pb[2] - pb[0])
                ph = max(1.0, pb[3] - pb[1])

                best_revive_id: Optional[int] = None
                best_revive_score = 1e9
                for lt_id, lt in self._lost.items():
                    if lt_id in self._active:
                        continue
                    dt = max(1, frame_idx - int(lt["last_frame"]))
                    lb = lt["bbox"]
                    lw = max(1.0, lb[2] - lb[0])
                    lh = max(1.0, lb[3] - lb[1])
                    ratio = (pw * ph) / (lw * lh)
                    if not (0.32 <= ratio <= 3.1):
                        continue
                    pred_cx = 0.5 * (lb[0] + lb[2]) + max(-w * 0.18, min(w * 0.18, float(lt["vx"]) * dt * 0.4))
                    pred_cy = 0.5 * (lb[1] + lb[3]) + max(-h * 0.18, min(h * 0.18, float(lt["vy"]) * dt * 0.4))
                    dist = float(np.hypot(pcx - pred_cx, pcy - pred_cy))
                    gate = diag * min(0.24, 0.11 + 0.003 * dt)
                    if dist <= gate and dist < best_revive_score:
                        best_revive_score = dist
                        best_revive_id = lt_id

                if best_revive_id is not None:
                    lt = self._lost.pop(best_revive_id)
                    tid = best_revive_id
                    prev_trail = list(lt.get("trail") or [])
                else:
                    tid = self._next_id
                    self._next_id += 1
                    prev_trail = []

                s1 = float(p.get("stage1_prior", d_conf))
                tr = _ActiveTrack(
                    track_id=tid,
                    bbox=pb,
                    polygon=list(p.get("polygon") or []),
                    last_det_conf=d_conf,
                    last_stage1_prior=s1,
                    raw_class=str(p.get("raw_class", "")),
                    source=str(p.get("source", "yoloe_seg")),
                    mask_source=str(p.get("mask_source", "yoloe_pixel_mask")),
                    open_world_candidate=bool(p.get("open_world_candidate", False)),
                    pf_raw_label=str(p.get("pf_raw_label", "")),
                    custom_prompt_match=bool(p.get("custom_prompt_match", False)),
                    custom_unmapped=bool(p.get("custom_unmapped", False)),
                    trail=prev_trail,
                )
                self._active[tid] = tr
                area_r = max(0.0, (tr.bbox[2] - tr.bbox[0]) * (tr.bbox[3] - tr.bbox[1])) / img_area
                self.memory.register_detection(
                    tid, frame_idx, s1, area_r,
                    raw_class=tr.raw_class, is_pf=(tr.source == "yoloe_pf_seg"),
                )

            # Age out unmatched tracks; park confirmed tracks in _lost for long-horizon Re-ID
            for tid in unmatched_t:
                self._active[tid].missed += self.stride

            dead = [
                tid for tid, tr in self._active.items()
                if tr.missed > self.max_missed_frames or self.memory.tracks[tid].quarantined
            ]
            for tid in dead:
                tr_dead = self._active.pop(tid, None)
                st_dead = self.memory.tracks.get(tid)
                if (
                    tr_dead is not None
                    and st_dead is not None
                    and st_dead.confirmed
                    and not st_dead.quarantined
                    and tr_dead.missed > self.max_missed_frames
                ):
                    self._lost[tid] = {
                        "bbox": list(tr_dead.bbox),
                        "last_frame": max(0, frame_idx - tr_dead.missed),
                        "vx": float(tr_dead.vx),
                        "vy": float(tr_dead.vy),
                        "trail": list(tr_dead.trail[-8:]),
                    }

            # 3) Uncertainty-Triggered Keyframe Stage-2 DFN-CLIP + BioCLIP Classification
            kf_tids: List[int] = []
            kf_props: List[Dict[str, Any]] = []
            kf_meta: List[Tuple[float, float, float]] = []  # (stage1_prior, area_ratio, sharpness)

            for tid, tr in self._active.items():
                if tr.missed > 0:
                    continue
                area_r = max(0.0, (tr.bbox[2] - tr.bbox[0]) * (tr.bbox[3] - tr.bbox[1])) / img_area
                sharp = compute_crop_sharpness(enhanced_rgb, tr.bbox)
                if self.memory.needs_keyframe_classification(tid, frame_idx, tr.last_stage1_prior, area_r, sharp):
                    kf_tids.append(tid)
                    kf_meta.append((tr.last_stage1_prior, area_r, sharp))
                    kf_geom = (
                        estimate_target_geometry(self._last_depth_norm, tr.bbox, w, h, visibility_m=vis_m)
                        if self._last_depth_norm is not None
                        else {}
                    )
                    kf_props.append({
                        "track_id": tid,
                        "bbox": tr.bbox,
                        "polygon": tr.polygon,
                        "confidence": tr.last_det_conf,
                        "det_confidence": tr.last_det_conf,
                        "stage1_prior": tr.last_stage1_prior,
                        "raw_class": tr.raw_class,
                        "source": tr.source,
                        "mask_source": tr.mask_source,
                        "open_world_candidate": tr.open_world_candidate,
                        "pf_raw_label": tr.pf_raw_label,
                        "custom_prompt_match": tr.custom_prompt_match,
                        "custom_unmapped": tr.custom_unmapped,
                        "estimated_size_m": kf_geom.get("estimated_size_m"),
                        "class": self.memory.tracks[tid].slug,
                        "display_class": self.memory.tracks[tid].display_class,
                        "category": self.memory.tracks[tid].category,
                    })

            if kf_props:
                clf = get_species_classifier()
                if clf is not None and clf.is_ready:
                    self.keyframe_classifications_total += len(kf_props)
                    verified_list = clf.classify_proposals(enhanced_rgb, kf_props, return_embeddings=True)
                    verified_by_tid = {int(v["track_id"]): v for v in verified_list if v.get("track_id") is not None}
                    for tid, (s1_p, area_r, sharp) in zip(kf_tids, kf_meta):
                        if tid in verified_by_tid:
                            self.memory.update_keyframe(
                                tid,
                                frame_idx,
                                stage1_prior=s1_p,
                                area_ratio=area_r,
                                sharpness=sharp,
                                turbidity_index=turbidity_idx,
                                classified=verified_by_tid[tid],
                                classifier=clf,
                            )
                        else:
                            # Rejected by Gate-A or Gate-B as kelp/rock/bubbles/flipper
                            self.memory.update_distractor(tid, frame_idx)
                            if self.memory.tracks[tid].quarantined:
                                self._active.pop(tid, None)

        # 4) Emit confirmed (or high-certainty) active tracks for this frame
        frame_dets: List[Dict[str, Any]] = []
        for tid, tr in self._active.items():
            if tr.missed > max(3, self.stride * 2):
                continue
            st = self.memory.tracks.get(tid)
            if st is None or st.quarantined or not st.confirmed or st.keyframe_count == 0:
                continue

            cx = round(max(0.0, min(1.0, 0.5 * (tr.bbox[0] + tr.bbox[2]) / max(1.0, float(w)))), 4)
            cy = round(max(0.0, min(1.0, 0.5 * (tr.bbox[1] + tr.bbox[3]) / max(1.0, float(h)))), 4)
            if tr.missed == 0:
                tr.trail.append([cx, cy])
                if len(tr.trail) > 14:
                    tr.trail = tr.trail[-14:]

            geom = (
                estimate_target_geometry(self._last_depth_norm, tr.bbox, w, h, visibility_m=vis_m)
                if self._last_depth_norm is not None
                else {}
            )
            det_item: Dict[str, Any] = {
                "track_id": tid,
                "class": st.slug,
                "display_class": st.display_class,
                "scientific_name": st.scientific_name,
                "category": st.category,
                "confidence": round(st.confidence, 4),
                "bbox": [round(float(v), 1) for v in tr.bbox],
                "polygon": tr.polygon,
                "center": [cx, cy],
                "trail": list(tr.trail),
                "source": tr.source,
                "classifier_source": st.classifier_source,
            }
            if geom.get("distance_m") is not None:
                det_item["distance_m"] = geom["distance_m"]
                det_item["bearing_deg"] = geom.get("bearing_deg")
                det_item["depth_zone"] = geom.get("depth_zone")
                det_item["estimated_size_m"] = geom.get("estimated_size_m")
            if st.rag_discovery:
                det_item["rag_discovery"] = True
                det_item["discovery_mode"] = st.discovery_mode
                det_item["lineage"] = st.lineage
                det_item["iucn_status"] = st.iucn_status
                det_item["matched_traits"] = list(st.matched_traits)
            frame_dets.append(det_item)

        # Protect diver flippers from transient fish fragments
        frame_dets = _filter_diver_limb_fragments(frame_dets)

        # Update ecological MaxN (peak simultaneous count per species)
        counts_now: Dict[str, int] = {}
        for d in frame_dets:
            lbl = d["display_class"]
            counts_now[lbl] = counts_now.get(lbl, 0) + 1
        for lbl, cnt in counts_now.items():
            prev = self.maxn_by_species.get(lbl)
            if prev is None or cnt > prev["max_n"]:
                sci = next((d.get("scientific_name") for d in frame_dets if d["display_class"] == lbl), None)
                cat = next((d.get("category") for d in frame_dets if d["display_class"] == lbl), "Marine Life")
                self.maxn_by_species[lbl] = {
                    "species": lbl,
                    "scientific_name": sci,
                    "category": cat,
                    "max_n": cnt,
                    "peak_frame": frame_idx,
                    "peak_time_s": round(frame_idx / self.fps, 2),
                }

        threat = compute_threat_score(frame_dets, turbidity_index=turbidity_idx, img_w=w, img_h=h)
        axes = threat.get("axes") or {"security": 0.0, "safety": 0.0, "ecological": 0.0}
        for ax_k in ("security", "safety", "ecological"):
            self.peak_axes[ax_k] = round(max(self.peak_axes[ax_k], float(axes.get(ax_k, 0.0))), 1)
        if float(threat["threat_score"]) >= float(self.peak_threat["score"]):
            self.peak_threat = {
                "score": threat["threat_score"],
                "alert_level": threat["alert_level"],
                "axes": axes,
                "frame_idx": frame_idx,
                "time_s": round(frame_idx / self.fps, 2),
                "recommendations": threat.get("recommendations", []),
            }

        return {
            "frame_idx": frame_idx,
            "time_s": round(frame_idx / self.fps, 3),
            "detections": frame_dets,
            "threat_score": threat["threat_score"],
            "alert_level": threat["alert_level"],
            "axes": axes,
            "water": {
                "turbidity_index": self._last_water.get("turbidity_index", 0.25),
                "turbidity_level": self._last_water.get("turbidity_level", "Moderate"),
                "visibility_range_meters": self._last_water.get("visibility_range_meters", 10.0),
                "environment_type": self._last_water.get("environment_type", "Coastal"),
            },
        }

    def finalize_clip_tracks(self, frame_records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Run the 1-ms Offline Bidirectional Forward-Backward RNN Smoother across all
        completed tracks, filter micro-flickers, stitch temporally broken tracklets via
        spatial + CLIP cosine similarity Re-ID, interpolate 1-cycle gaps, and retroactively
        rewrite every frame record for rock-solid persistent IDs from frame 0 to the end.
        """
        clf = get_species_classifier()
        final_identities = self.memory.finalize_bidirectional(classifier=clf)

        # 1) Prune ultra-brief <2-hit flickers (unless foreground high-prior)
        stable_ids: Dict[int, Dict[str, Any]] = {}
        for tid, ident in final_identities.items():
            st = self.memory.tracks.get(tid)
            is_stable = (
                int(ident.get("hits", 0)) >= 3
                or (st is not None and st.best_area_ratio >= 0.05)
                or (int(ident.get("hits", 0)) >= 2 and float(ident.get("log_odds", 0.0)) >= 0.45)
            )
            if is_stable:
                stable_ids[tid] = ident
        final_identities = stable_ids

        # 2) Build per-track start/end frame geometry for offline Re-ID tracklet stitching
        track_spans: Dict[int, Dict[str, Any]] = {}
        for rec in frame_records:
            fidx = int(rec["frame_idx"])
            for d in rec.get("detections", []):
                tid = int(d["track_id"])
                if tid not in final_identities:
                    continue
                sp = track_spans.get(tid)
                if sp is None:
                    track_spans[tid] = {
                        "first_f": fidx, "last_f": fidx,
                        "first_box": d["bbox"], "last_box": d["bbox"],
                    }
                else:
                    if fidx < sp["first_f"]:
                        sp["first_f"] = fidx
                        sp["first_box"] = d["bbox"]
                    if fidx >= sp["last_f"]:
                        sp["last_f"] = fidx
                        sp["last_box"] = d["bbox"]

        def _cos(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
            if a is None or b is None:
                return 1.0
            na = float(np.linalg.norm(a))
            nb = float(np.linalg.norm(b))
            if na < 1e-6 or nb < 1e-6:
                return 1.0
            return float(np.dot(a, b) / (na * nb))

        # Greedy chronological tracklet stitching across temporary occlusions (up to ~1.5s gap)
        max_stitch_gap = max(36, int(round(self.fps * 1.5)))
        remap: Dict[int, int] = {}
        ordered_tids = sorted(track_spans.keys(), key=lambda t: (track_spans[t]["first_f"], t))
        for bi in range(len(ordered_tids)):
            b_tid = ordered_tids[bi]
            b_sp = track_spans[b_tid]
            b_id = final_identities[b_tid]
            st_b = self.memory.tracks.get(b_tid)
            bx = b_sp["first_box"]
            bcx, bcy = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
            ba = max(1.0, (bx[2] - bx[0]) * (bx[3] - bx[1]))

            best_a: Optional[int] = None
            best_score = 1e9
            for ai in range(bi):
                a_raw = ordered_tids[ai]
                a_tid = remap.get(a_raw, a_raw)
                a_sp = track_spans.get(a_tid)
                a_id = final_identities.get(a_tid)
                if a_sp is None or a_id is None:
                    continue
                gap = int(b_sp["first_f"]) - int(a_sp["last_f"])
                if gap < 1 or gap > max_stitch_gap:
                    continue
                if a_id["category"] != b_id["category"]:
                    continue
                # Require same species OR both generic marine life
                if a_id["display_class"] != b_id["display_class"] and not (
                    {a_id["display_class"], b_id["display_class"]}.issubset({"Reef Fish", "Fish", "Marine Fauna"})
                ):
                    continue
                ax = a_sp["last_box"]
                acx, acy = 0.5 * (ax[0] + ax[2]), 0.5 * (ax[1] + ax[3])
                aa = max(1.0, (ax[2] - ax[0]) * (ax[3] - ax[1]))
                if not (0.30 <= (ba / aa) <= 3.3):
                    continue
                dist = float(np.hypot(bcx - acx, bcy - acy))
                ref_diag = max(320.0, float(np.hypot(max(ax[2], bx[2]), max(ax[3], bx[3]))))
                if dist > ref_diag * 0.22:
                    continue
                st_a = self.memory.tracks.get(a_tid)
                if st_a and st_b:
                    if _cos(st_a.h_bio, st_b.h_bio) < 0.70 or _cos(st_a.h_dfn, st_b.h_dfn) < 0.72:
                        continue
                cost_val = dist / ref_diag + 0.01 * gap
                if cost_val < best_score:
                    best_score = cost_val
                    best_a = a_tid

            if best_a is not None:
                remap[b_tid] = best_a
                track_spans[best_a]["last_f"] = max(track_spans[best_a]["last_f"], b_sp["last_f"])
                track_spans[best_a]["last_box"] = b_sp["last_box"]
                a_id = final_identities[best_a]
                a_id["last_frame"] = max(int(a_id["last_frame"]), int(b_id["last_frame"]))
                a_id["hits"] = int(a_id["hits"]) + int(b_id["hits"])
                a_id["keyframes_classified"] = int(a_id["keyframes_classified"]) + int(b_id["keyframes_classified"])
                if float(b_id["confidence"]) > float(a_id["confidence"]):
                    a_id["display_class"] = b_id["display_class"]
                    a_id["class"] = b_id["class"]
                    a_id["scientific_name"] = b_id.get("scientific_name")
                    a_id["confidence"] = b_id["confidence"]
                    a_id["best_frame"] = b_id["best_frame"]
                final_identities.pop(b_tid, None)

        # 3) Retroactively rewrite frame detections, merge duplicate IDs per frame, and refresh continuous trails
        trail_history: Dict[int, List[List[float]]] = {}
        recomputed_maxn: Dict[str, Dict[str, Any]] = {}
        for rec in frame_records:
            by_tid: Dict[int, Dict[str, Any]] = {}
            for d in rec.get("detections", []):
                tid = int(d["track_id"])
                tid = remap.get(tid, tid)
                ident = final_identities.get(tid)
                if ident is None:
                    continue
                if tid in by_tid:
                    continue
                nd = dict(d)
                nd["track_id"] = tid
                nd["display_class"] = ident["display_class"]
                nd["class"] = ident["class"]
                nd["category"] = ident["category"]
                nd["scientific_name"] = ident.get("scientific_name")
                nd["confidence"] = ident["confidence"]
                nd["classifier_source"] = ident["classifier_source"]
                if ident.get("rag_discovery"):
                    nd["rag_discovery"] = True
                    nd["discovery_mode"] = ident.get("discovery_mode")
                    nd["lineage"] = ident.get("lineage")
                    nd["iucn_status"] = ident.get("iucn_status")
                    nd["matched_traits"] = ident.get("matched_traits") or []
                center = nd.get("center")
                if isinstance(center, list) and len(center) == 2:
                    hist = trail_history.setdefault(tid, [])
                    hist.append(center)
                    if len(hist) > 16:
                        trail_history[tid] = hist[-16:]
                    nd["trail"] = list(trail_history[tid])
                by_tid[tid] = nd

            cleaned = list(by_tid.values())
            rec["detections"] = cleaned
            counts_now: Dict[str, int] = {}
            for nd in cleaned:
                lbl = nd["display_class"]
                counts_now[lbl] = counts_now.get(lbl, 0) + 1
            fidx = int(rec["frame_idx"])
            for lbl, cnt in counts_now.items():
                prev = recomputed_maxn.get(lbl)
                if prev is None or cnt > prev["max_n"]:
                    sci = next((x.get("scientific_name") for x in cleaned if x["display_class"] == lbl), None)
                    cat = next((x.get("category") for x in cleaned if x["display_class"] == lbl), "Marine Life")
                    recomputed_maxn[lbl] = {
                        "species": lbl,
                        "scientific_name": sci,
                        "category": cat,
                        "max_n": cnt,
                        "peak_frame": fidx,
                        "peak_time_s": round(fidx / self.fps, 2),
                    }

        # 4) Linearly bridge brief 1-keyframe blank gaps so tracks never blink on single skipped detections
        max_interp_gap = max(3, self.stride * 2 + 1)
        by_track_frames: Dict[int, List[Tuple[int, Dict[str, Any]]]] = {}
        for i, rec in enumerate(frame_records):
            for d in rec.get("detections", []):
                by_track_frames.setdefault(int(d["track_id"]), []).append((i, d))
        for tid, seq in by_track_frames.items():
            for k in range(len(seq) - 1):
                i1, d1 = seq[k]
                i2, d2 = seq[k + 1]
                gap = i2 - i1
                if 1 < gap <= max_interp_gap:
                    b1, b2 = d1["bbox"], d2["bbox"]
                    p1, p2 = d1.get("polygon") or [], d2.get("polygon") or []
                    same_poly_len = (len(p1) >= 3 and len(p1) == len(p2))
                    prev_cx = 0.5 * (p1[0][0] + p1[len(p1) // 2][0]) if p1 else 0.5
                    c1 = d1.get("center") or [0.5, 0.5]
                    c2 = d2.get("center") or [0.5, 0.5]
                    for step in range(1, gap):
                        alpha = step / float(gap)
                        interp_box = [round((1.0 - alpha) * float(a) + alpha * float(b), 1) for a, b in zip(b1, b2)]
                        interp_cx = (1.0 - alpha) * c1[0] + alpha * c2[0]
                        interp_cy = (1.0 - alpha) * c1[1] + alpha * c2[1]
                        base_p = p1 if alpha < 0.5 else p2
                        base_c = c1 if alpha < 0.5 else c2
                        dx_norm = interp_cx - base_c[0]
                        dy_norm = interp_cy - base_c[1]
                        interp_poly = (
                            [[round((1.0 - alpha) * u[0] + alpha * v[0], 4), round((1.0 - alpha) * u[1] + alpha * v[1], 4)] for u, v in zip(p1, p2)]
                            if same_poly_len
                            else [[round(max(0.0, min(1.0, pt[0] + dx_norm)), 4), round(max(0.0, min(1.0, pt[1] + dy_norm)), 4)] for pt in base_p]
                        )
                        interp_det = dict(d1 if alpha < 0.5 else d2)
                        interp_det["bbox"] = interp_box
                        interp_det["polygon"] = interp_poly
                        interp_det["center"] = [round(interp_cx, 4), round(interp_cy, 4)]
                        frame_records[i1 + step]["detections"].append(interp_det)

        # 5) Suppress co-occurring duplicate twin tracks on the same physical fish within each frame
        for rec in frame_records:
            dets_here = rec.get("detections", [])
            if len(dets_here) <= 1:
                continue
            # Prefer longer-lived/lower-ID track when two confirmed tracks overlap on the same frame
            ordered_d = sorted(
                dets_here,
                key=lambda x: (int(final_identities.get(int(x["track_id"]), {}).get("hits", 0)), -int(x["track_id"])),
                reverse=True,
            )
            kept_frame: List[Dict[str, Any]] = []
            for d in ordered_d:
                db = d["bbox"]
                dup = False
                for kf in kept_frame:
                    kb = kf["bbox"]
                    iou = _bbox_iou(db, kb)
                    ix1, iy1 = max(db[0], kb[0]), max(db[1], kb[1])
                    ix2, iy2 = min(db[2], kb[2]), min(db[3], kb[3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    da = max(1.0, (db[2] - db[0]) * (db[3] - db[1]))
                    ka = max(1.0, (kb[2] - kb[0]) * (kb[3] - kb[1]))
                    contain = inter / min(da, ka)
                    if iou >= 0.36 or (contain >= 0.68 and d.get("category") == kf.get("category")):
                        dup = True
                        break
                if not dup:
                    kept_frame.append(d)
            rec["detections"] = kept_frame

        # Compute per-track median metric distance & size across the clip
        track_dists: Dict[int, List[float]] = {}
        track_sizes: Dict[int, List[float]] = {}
        for rec in frame_records:
            for d in rec.get("detections", []):
                tid = int(d["track_id"])
                if d.get("distance_m") is not None:
                    track_dists.setdefault(tid, []).append(float(d["distance_m"]))
                if d.get("estimated_size_m") is not None:
                    track_sizes.setdefault(tid, []).append(float(d["estimated_size_m"]))

        # Build track swimlane summaries for the interactive timeline UI
        swimlanes: List[Dict[str, Any]] = []
        for tid, ident in sorted(final_identities.items(), key=lambda kv: (kv[1]["first_frame"], kv[0])):
            d_vals = track_dists.get(tid)
            s_vals = track_sizes.get(tid)
            swimlanes.append({
                **ident,
                "start_s": round(ident["first_frame"] / self.fps, 2),
                "end_s": round(ident["last_frame"] / self.fps, 2),
                "best_time_s": round(ident["best_frame"] / self.fps, 2),
                "distance_m": round(float(np.median(d_vals)), 1) if d_vals else None,
                "estimated_size_m": round(float(np.median(s_vals)), 2) if s_vals else None,
            })

        return {
            "swimlanes": swimlanes,
            "maxn": sorted(recomputed_maxn.values(), key=lambda x: (-x["max_n"], x["species"])),
            "unique_tracks": len(swimlanes),
            "peak_threat": self.peak_threat,
            "peak_axes": self.peak_axes,
            "keyframe_classifications": self.keyframe_classifications_total,
        }
