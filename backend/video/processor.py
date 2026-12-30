"""
video/processor.py — Async Underwater Video Job Manager, FFmpeg H.264 Pipe,
Live Webcam/ROV Session, and 1-Click Built-in Subsea ROV Demo Clip Generator.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import queue
import shutil
import subprocess
import threading
import time
import uuid
from typing import Any, Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np

import config
from analysis.image_quality import compute_uiqm
from video.temporal_enhancer import TemporalVideoEnhancer
from video.tracker_engine import UnderwaterVideoTracker

logger = logging.getLogger("JalVideoProc")


class _FFmpegPipeWriter:
    """
    Streams RGB24 numpy frames straight into `ffmpeg -c:v libx264 -pix_fmt yuv420p -movflags +faststart`
    for universal browser/LinkedIn MP4 playback (avoiding OpenCV's Windows OpenH264 DLL failure).
    Falls back cleanly to OpenCV mp4v if `ffmpeg` is not available.
    """

    def __init__(self, out_path: str, width: int, height: int, fps: float) -> None:
        self.out_path = out_path
        # H.264 yuv420p requires even width & height
        self.width = int(width) - (int(width) % 2)
        self.height = int(height) - (int(height) % 2)
        self.fps = max(1.0, float(fps))
        self._proc: Optional[subprocess.Popen] = None
        self._cv_writer: Optional[cv2.VideoWriter] = None

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel", "error",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", f"{self.width}x{self.height}",
                "-r", f"{self.fps:.3f}",
                "-i", "-",
                "-an",
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "22",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                self.out_path,
            ]
            try:
                self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            except Exception as exc:
                logger.warning("FFmpeg pipe failed (%s); falling back to OpenCV VideoWriter.", exc)
                self._proc = None

        if self._proc is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(self.out_path, fourcc, self.fps, (self.width, self.height))

    def write(self, frame_rgb: np.ndarray) -> None:
        if frame_rgb.shape[1] != self.width or frame_rgb.shape[0] != self.height:
            frame_rgb = cv2.resize(frame_rgb, (self.width, self.height), interpolation=cv2.INTER_AREA)
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(np.ascontiguousarray(frame_rgb).tobytes())
        elif self._cv_writer is not None:
            self._cv_writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=30)
            except Exception:
                self._proc.kill()
            self._proc = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


def ensure_demo_video() -> Optional[str]:
    """
    Create a curated, realistic 5-second (100-frame, 20 FPS, 768x432) underwater
    ROV pan/drift demo MP4 from our built-in subsea samples if not already present.
    Simulates real ROV camera sway, gentle marine snow specks, and a shot cut
    between Subsea Divers & Reef Barracuda so 1-click Video Mode tests every
    feature (flicker suppression, scene-cut reset, BoT-SORT GMC, MaxN & RNN!).
    """
    samples_dir = os.path.join(config.FRONTEND_DIR, "samples")
    out_path = os.path.join(samples_dir, "subsea_rov_demo.mp4")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 50_000:
        return out_path

    img1_p = os.path.join(samples_dir, "subsea_divers.jpg")
    img2_p = os.path.join(samples_dir, "barracuda_reef.jpg")
    if not (os.path.exists(img1_p) and os.path.exists(img2_p)):
        return None

    try:
        os.makedirs(samples_dir, exist_ok=True)
        im1 = cv2.cvtColor(cv2.imread(img1_p), cv2.COLOR_BGR2RGB)
        im2 = cv2.cvtColor(cv2.imread(img2_p), cv2.COLOR_BGR2RGB)
        W, H = 768, 432
        im1_hi = cv2.resize(im1, (int(W * 1.18), int(H * 1.18)), interpolation=cv2.INTER_CUBIC)
        im2_hi = cv2.resize(im2, (int(W * 1.18), int(H * 1.18)), interpolation=cv2.INTER_CUBIC)

        rng = np.random.default_rng(42)
        snow_x = rng.uniform(0, W, size=24)
        snow_y = rng.uniform(0, H, size=24)
        snow_r = rng.integers(1, 3, size=24)

        writer = _FFmpegPipeWriter(out_path, W, H, fps=20.0)
        total = 100  # 5.0 seconds @ 20 FPS (2.5s divers + 2.5s barracuda)
        for i in range(total):
            src = im1_hi if i < 50 else im2_hi
            t = (i % 50) / 49.0
            sh, sw = src.shape[:2]
            max_dx = sw - W
            max_dy = sh - H
            # Smooth ROV pan + subtle buoyancy sway
            dx = int(round(max_dx * (0.1 + 0.8 * t)))
            dy = int(round(max_dy * (0.5 + 0.25 * np.sin(t * np.pi * 2.0))))
            crop = src[dy : dy + H, dx : dx + W].copy()

            # Mild realistic underwater brightness drift + drifting marine snow
            gain = 0.96 + 0.06 * np.sin(i * 0.25)
            crop = np.clip(crop.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            for sx, sy, sr in zip(snow_x, snow_y, snow_r):
                px = int((sx + i * 2.1) % W)
                py = int((sy - i * 1.4) % H)
                cv2.circle(crop, (px, py), int(sr), (195, 228, 225), -1)

            writer.write(crop)
        writer.close()
        logger.info("Generated built-in ROV demo video: %s", out_path)
        return out_path
    except Exception as exc:
        logger.warning("Could not generate built-in demo video: %s", exc)
        return None


def _frame_to_jpeg_b64(frame_rgb: np.ndarray, max_w: int = 480) -> str:
    h, w = frame_rgb.shape[:2]
    if w > max_w:
        nh = max(16, int(round(h * (max_w / float(w)))))
        frame_rgb = cv2.resize(frame_rgb, (max_w, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 74])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


_CAT_COLORS_RGB: Dict[str, Tuple[int, int, int]] = {
    "Diver": (245, 158, 11),
    "Security Threat": (251, 113, 133),
    "Surface Vessel": (56, 189, 248),
    "Marine Debris": (167, 139, 250),
    "Equipment": (96, 165, 250),
    "Marine Life": (52, 211, 153),
}


def _render_annotated_video(
    enhanced_path: str,
    annotated_path: str,
    frame_records: List[Dict[str, Any]],
    fps: float,
    width: int,
    height: int,
) -> bool:
    """
    Composite final Bi-RNN smoothed polygons, motion trails, and persistent #ID pills
    onto the zero-flicker restored video stream into a standalone downloadable MP4.
    """
    if not os.path.exists(enhanced_path):
        return False
    cap = cv2.VideoCapture(enhanced_path)
    if not cap.isOpened():
        return False
    writer = _FFmpegPipeWriter(annotated_path, width, height, fps=fps)
    try:
        idx = 0
        font = cv2.FONT_HERSHEY_SIMPLEX
        f_scale = max(0.38, min(0.55, float(min(width, height)) / 1050.0))
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if bgr.shape[1] != width or bgr.shape[0] != height:
                bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            dets = frame_records[idx].get("detections", []) if idx < len(frame_records) else []

            if dets:
                overlay = rgb.copy()
                has_fill = False
                for d in dets:
                    col = _CAT_COLORS_RGB.get(str(d.get("category", "Marine Life")), (52, 211, 153))
                    poly = d.get("polygon") or []
                    if len(poly) >= 3:
                        pts = np.array(
                            [[int(round(pt[0] * width)), int(round(pt[1] * height))] for pt in poly],
                            dtype=np.int32,
                        )
                        cv2.fillPoly(overlay, [pts], col)
                        has_fill = True
                if has_fill:
                    cv2.addWeighted(overlay, 0.16, rgb, 0.84, 0, dst=rgb)

                placed_pills: List[Tuple[int, int, int, int]] = []
                for d in dets:
                    col = _CAT_COLORS_RGB.get(str(d.get("category", "Marine Life")), (52, 211, 153))
                    poly = d.get("polygon") or []
                    trail = d.get("trail") or []

                    if len(trail) >= 2:
                        seg: List[List[int]] = []
                        for k_t, pt in enumerate(trail[-10:]):
                            if k_t > 0:
                                prev_t = trail[-10:][k_t - 1]
                                if abs(pt[0] - prev_t[0]) + abs(pt[1] - prev_t[1]) > 0.12:
                                    if len(seg) >= 2:
                                        cv2.polylines(rgb, [np.array(seg, dtype=np.int32).reshape(-1, 1, 2)], False, col, 1, cv2.LINE_AA)
                                    seg = []
                            seg.append([int(round(pt[0] * width)), int(round(pt[1] * height))])
                        if len(seg) >= 2:
                            cv2.polylines(rgb, [np.array(seg, dtype=np.int32).reshape(-1, 1, 2)], False, col, 1, cv2.LINE_AA)

                    anchor_x, anchor_y = width // 2, height // 2
                    if len(poly) >= 3:
                        pts = np.array(
                            [[int(round(pt[0] * width)), int(round(pt[1] * height))] for pt in poly],
                            dtype=np.int32,
                        )
                        cv2.polylines(rgb, [pts.reshape(-1, 1, 2)], True, col, 2, cv2.LINE_AA)
                        anchor_x = int(np.mean(pts[:, 0]))
                        anchor_y = int(np.min(pts[:, 1]))
                    elif len(d.get("bbox") or []) == 4:
                        bx1, by1, bx2, by2 = [int(round(v)) for v in d["bbox"]]
                        cv2.rectangle(rgb, (bx1, by1), (bx2, by2), col, 2, cv2.LINE_AA)
                        anchor_x = (bx1 + bx2) // 2
                        anchor_y = by1

                    conf_pct = int(round(float(d.get("confidence", 0.0)) * 100))
                    tid = d.get("track_id")
                    name = d.get("display_class") or d.get("class") or "Target"
                    dist_tag = f" {float(d['distance_m']):.1f}m" if d.get("distance_m") is not None else ""
                    label = f"#{tid} {name} {conf_pct}%{dist_tag}" if tid is not None else f"{name} {conf_pct}%{dist_tag}"
                    (tw, th), _ = cv2.getTextSize(label, font, f_scale, 1)
                    pw, ph = tw + 10, th + 10
                    px = max(4, min(width - pw - 4, anchor_x - pw // 2))
                    py = max(4, anchor_y - ph - 5)
                    for _ in range(5):
                        clash = any(
                            px < rx + rw + 4 and px + pw + 4 > rx and py < ry + rh + 3 and py + ph + 3 > ry
                            for (rx, ry, rw, rh) in placed_pills
                        )
                        if not clash:
                            break
                        py += ph + 3
                        if py + ph > height - 4:
                            py = 4
                    placed_pills.append((px, py, pw, ph))

                    cv2.rectangle(rgb, (px, py), (px + pw, py + ph), (6, 13, 20), -1)
                    cv2.rectangle(rgb, (px, py), (px + pw, py + ph), col, 1, cv2.LINE_AA)
                    cv2.putText(
                        rgb, label, (px + 5, py + ph - 5), font, f_scale, (237, 245, 249), 1, cv2.LINE_AA
                    )

            writer.write(rgb)
            idx += 1
        return idx > 0
    finally:
        cap.release()
        writer.close()


class VideoJobManager:
    """Thread-safe async video job runner with SSE progress streaming."""

    def __init__(self, output_root: Optional[str] = None) -> None:
        self.output_root = output_root or getattr(config, "VIDEO_OUTPUT_DIR", os.path.join(config.OUTPUT_DIR, "videos"))
        os.makedirs(self.output_root, exist_ok=True)
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def _push_event(self, job_id: str, event_type: str, payload: Dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            msg = {"event": event_type, "data": payload}
            job["last_event"] = msg
            for q in list(job["subscribers"]):
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    pass

    def start_job(
        self,
        input_path: str,
        filename: str,
        *,
        speed_profile: str = "balanced",
        unet_model: Any = None,
        prompt_preset: str = "all",
        custom_prompts: Optional[List[str]] = None,
    ) -> str:
        job_id = uuid.uuid4().hex[:12]
        job_dir = os.path.join(self.output_root, job_id)
        os.makedirs(job_dir, exist_ok=True)

        profile = (speed_profile or "balanced").strip().lower()
        if profile == "fast":
            stride, det_imgsz, max_side, use_pf, enable_flow, enable_depth = 4, 416, 640, False, False, False
        elif profile == "precision":
            stride, det_imgsz, max_side, use_pf, enable_flow, enable_depth = 2, 640, 720, True, True, True
        else:
            stride, det_imgsz, max_side, use_pf, enable_flow, enable_depth = 3, 512, 720, False, True, True

        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "filename": filename,
                "status": "queued",
                "profile": profile,
                "job_dir": job_dir,
                "enhanced_path": os.path.join(job_dir, "enhanced.mp4"),
                "annotated_path": os.path.join(job_dir, "annotated.mp4"),
                "raw_path": os.path.join(job_dir, "raw.mp4"),
                "tracks_path": os.path.join(job_dir, "tracks.json"),
                "created_at": time.time(),
                "cancel_event": threading.Event(),
                "subscribers": [],
                "last_event": None,
                "result": None,
                "error": None,
            }

        th = threading.Thread(
            target=self._run_job,
            args=(
                job_id, input_path, stride, det_imgsz, max_side,
                use_pf, enable_flow, enable_depth, unet_model, prompt_preset, custom_prompts,
            ),
            daemon=True,
        )
        th.start()
        return job_id

    def _run_job(
        self,
        job_id: str,
        input_path: str,
        stride: int,
        det_imgsz: int,
        max_side: int,
        use_pf: bool,
        enable_flow: bool,
        enable_depth: bool,
        unet_model: Any,
        prompt_preset: str = "all",
        custom_prompts: Optional[List[str]] = None,
    ) -> None:
        t_start = time.perf_counter()
        cap = None
        enh_writer = None
        raw_writer = None
        try:
            with self._lock:
                self._jobs[job_id]["status"] = "running"

            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                raise RuntimeError("Could not decode uploaded video file.")

            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
            if not (1.0 <= src_fps <= 120.0):
                src_fps = 24.0
            src_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
            src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)

            max_frames = int(getattr(config, "VIDEO_MAX_FRAMES", 360))
            target_total = min(src_total, max_frames) if src_total > 0 else max_frames

            # Fit working frame within max_side with even H.264 dimensions
            scale = min(1.0, float(max_side) / float(max(src_w, src_h)))
            out_w = max(64, int(round(src_w * scale)))
            out_h = max(64, int(round(src_h * scale)))
            out_w -= out_w % 2
            out_h -= out_h % 2

            job = self._jobs[job_id]
            enh_writer = _FFmpegPipeWriter(job["enhanced_path"], out_w, out_h, fps=src_fps)
            raw_writer = _FFmpegPipeWriter(job["raw_path"], out_w, out_h, fps=src_fps)

            enhancer = TemporalVideoEnhancer(
                unet_model=unet_model,
                enable_optical_flow=enable_flow,
            )
            tracker = UnderwaterVideoTracker(
                stride=stride,
                detect_imgsz=det_imgsz,
                confirm_hits=2,
                confirm_window=5,
                fps=src_fps,
                use_pf=use_pf,
                prompt_preset=prompt_preset,
                custom_prompts=custom_prompts,
                enable_depth=enable_depth,
            )

            self._push_event(job_id, "started", {
                "job_id": job_id,
                "width": out_w,
                "height": out_h,
                "fps": round(src_fps, 2),
                "total_frames": target_total,
                "stride": stride,
            })
            self._push_event(job_id, "progress", {
                "frame": 0,
                "total_frames": target_total,
                "progress_pct": 3,
                "processing_fps": 0.0,
                "active_tracks": 0,
                "maxn": [],
                "mean_delta_uiqm": 0.0,
                "stage": "Loading marine vision & tracking models...",
            })

            frame_records: List[Dict[str, Any]] = []
            uiqm_deltas: List[float] = []
            scene_cuts = 0
            fidx = 0
            cancel_ev = job.get("cancel_event")

            while fidx < max_frames:
                if cancel_ev is not None and cancel_ev.is_set():
                    with self._lock:
                        if job_id in self._jobs:
                            self._jobs[job_id]["status"] = "cancelled"
                    self._push_event(job_id, "cancelled", {"job_id": job_id})
                    return

                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break

                if frame_bgr.shape[1] != out_w or frame_bgr.shape[0] != out_h:
                    frame_bgr = cv2.resize(frame_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
                raw_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

                # Stage A: Zero-Flicker Temporal Enhancement
                enh_rgb, estats = enhancer.enhance_frame(raw_rgb)
                if estats.scene_cut:
                    scene_cuts += 1

                # Stream both raw & enhanced H.264 MP4s for frame-locked Before/After scrubbing
                raw_writer.write(raw_rgb)
                enh_writer.write(enh_rgb)

                # Stage B: Snow-Masked BoT-SORT GMC + Keyframe DFN-CLIP/BioCLIP + Forward Track RNN
                rec = tracker.step_frame(fidx, enh_rgb, raw_rgb=raw_rgb, scene_cut=estats.scene_cut)
                frame_records.append(rec)

                # Sample UIQM improvement every 24 frames on a compact thumbnail (~4x faster)
                if fidx == 0 or (fidx % 24 == 0):
                    try:
                        r_sm = cv2.resize(raw_rgb, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                        e_sm = cv2.resize(enh_rgb, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                        u_raw = compute_uiqm(r_sm)
                        u_enh = compute_uiqm(e_sm)
                        uiqm_deltas.append(round(float(u_enh - u_raw), 3))
                    except Exception:
                        pass

                fidx += 1
                elapsed = max(0.05, time.perf_counter() - t_start)
                proc_fps = fidx / elapsed
                pct = min(98, int(round((fidx / max(1, target_total)) * 100)))

                if fidx == 1 or (fidx % 5 == 0) or fidx == target_total:
                    evt: Dict[str, Any] = {
                        "frame": fidx,
                        "total_frames": max(target_total, fidx),
                        "progress_pct": pct,
                        "processing_fps": round(proc_fps, 2),
                        "active_tracks": len(rec["detections"]),
                        "maxn": list(tracker.maxn_by_species.values()),
                        "mean_delta_uiqm": round(float(np.mean(uiqm_deltas)), 3) if uiqm_deltas else 0.0,
                        "threat_score": rec["threat_score"],
                        "alert_level": rec["alert_level"],
                    }
                    if fidx == 1 or (fidx % 15 == 0):
                        evt["preview_b64"] = _frame_to_jpeg_b64(enh_rgb, max_w=440)
                    self._push_event(job_id, "progress", evt)

            enh_writer.close()
            raw_writer.close()
            cap.release()
            enh_writer = raw_writer = cap = None

            if fidx == 0:
                raise RuntimeError("Video contained 0 readable frames.")

            # Stage C: 1-ms Offline Bidirectional Track RNN + Tracklet Re-ID Stitcher
            summary = tracker.finalize_clip_tracks(frame_records)

            # Persist any Boundless Open-World RAG discoveries from video into SQLite `discoveries`
            try:
                from db.store import get_store
                for lane in summary.get("swimlanes", []):
                    if lane.get("rag_discovery"):
                        get_store().record_discovery(
                            filename=job["filename"],
                            display_class=str(lane.get("display_class") or "Unknown"),
                            scientific_name=str(lane.get("scientific_name") or ""),
                            lineage=str(lane.get("lineage") or ""),
                            discovery_mode=str(lane.get("discovery_mode") or "ocean_atlas_rag"),
                            confidence=float(lane.get("confidence") or 0.0),
                            distance_m=lane.get("distance_m"),
                            estimated_size_m=lane.get("estimated_size_m"),
                            traits=lane.get("matched_traits") or [],
                        )
            except Exception:
                pass

            # Stage D: Composite standalone tracked+restored MP4 download alongside plain restored MP4
            self._push_event(job_id, "progress", {
                "frame": fidx,
                "total_frames": fidx,
                "progress_pct": 99,
                "processing_fps": round(fidx / max(0.05, time.perf_counter() - t_start), 2),
                "active_tracks": summary.get("unique_tracks", 0),
                "maxn": summary.get("maxn", []),
                "mean_delta_uiqm": round(float(np.mean(uiqm_deltas)), 3) if uiqm_deltas else 0.0,
                "stage": "Encoding tracked + restored MP4...",
            })
            _render_annotated_video(
                job["enhanced_path"],
                job["annotated_path"],
                frame_records,
                fps=src_fps,
                width=out_w,
                height=out_h,
            )
            total_time = round(time.perf_counter() - t_start, 2)
            enh_eng = getattr(enhancer, "_shot_engine", "ancuti_temporal")

            result_payload = {
                "success": True,
                "job_id": job_id,
                "filename": job["filename"],
                "width": out_w,
                "height": out_h,
                "fps": round(src_fps, 3),
                "total_frames": fidx,
                "duration_s": round(fidx / src_fps, 2),
                "processing_time_s": total_time,
                "processing_fps": round(fidx / max(0.1, total_time), 2),
                "stride": stride,
                "scene_cuts": scene_cuts,
                "enhancement_engine": enh_eng,
                "mean_delta_uiqm": round(float(np.mean(uiqm_deltas)), 3) if uiqm_deltas else 0.0,
                "enhanced_video_url": f"/api/video/file/{job_id}/enhanced",
                "annotated_video_url": f"/api/video/file/{job_id}/annotated",
                "raw_video_url": f"/api/video/file/{job_id}/raw",
                "engine": f"{enh_eng}+HaarWavelet+DISFlow -> OC-SORT(FishIoU)+YOLOE -> BiRNN(DFN-CLIP+BioCLIP+OceanAtlas)",
                "summary": summary,
                "frames": frame_records,
            }

            with open(job["tracks_path"], "w", encoding="utf-8") as tf:
                json.dump(result_payload, tf)

            with self._lock:
                job["status"] = "completed"
                job["result"] = result_payload

            self._push_event(job_id, "complete", {
                "job_id": job_id,
                "progress_pct": 100,
                "total_frames": fidx,
                "processing_time_s": total_time,
                "processing_fps": round(fidx / max(0.1, total_time), 2),
                "unique_tracks": summary["unique_tracks"],
                "maxn": summary["maxn"],
                "enhanced_video_url": result_payload["enhanced_video_url"],
                "annotated_video_url": result_payload["annotated_video_url"],
                "raw_video_url": result_payload["raw_video_url"],
            })
        except Exception as exc:
            logger.exception("Video job %s failed: %s", job_id, exc)
            with self._lock:
                if job_id in self._jobs:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["error"] = str(exc)
            self._push_event(job_id, "error", {"job_id": job_id, "error": str(exc)})
        finally:
            if cap is not None:
                cap.release()
            if enh_writer is not None:
                enh_writer.close()
            if raw_writer is not None:
                raw_writer.close()

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return False
            ev = job.get("cancel_event")
            if ev is not None:
                ev.set()
            if job.get("status") in {"queued", "running"}:
                job["status"] = "cancelled"
        self._push_event(job_id, "cancelled", {"job_id": job_id})
        return True

    def stream_sse(self, job_id: str) -> Generator[str, None, None]:
        q: queue.Queue = queue.Queue(maxsize=64)
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                yield f"event: error\ndata: {json.dumps({'error': 'Unknown video job ID'})}\n\n"
                return
            job["subscribers"].append(q)
            last_evt = job.get("last_event")
            status = job.get("status")

        try:
            if last_evt is not None:
                yield f"event: {last_evt['event']}\ndata: {json.dumps(last_evt['data'])}\n\n"
                if last_evt["event"] in {"complete", "error", "cancelled"}:
                    return
            if status in {"completed", "failed", "cancelled"}:
                return

            while True:
                try:
                    msg = q.get(timeout=15.0)
                    yield f"event: {msg['event']}\ndata: {json.dumps(msg['data'])}\n\n"
                    if msg["event"] in {"complete", "error", "cancelled"}:
                        break
                except queue.Empty:
                    yield ": keep-alive\n\n"
                    with self._lock:
                        cur = self._jobs.get(job_id)
                        if not cur or cur["status"] in {"completed", "failed", "cancelled"}:
                            break
        finally:
            with self._lock:
                job = self._jobs.get(job_id)
                if job and q in job["subscribers"]:
                    job["subscribers"].remove(q)


class LiveWebcamSession:
    """Stateful low-latency browser webcam / virtual ROV feed processor."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.enhancer = TemporalVideoEnhancer(enable_optical_flow=False, ema_beta=0.12)
        self.tracker = UnderwaterVideoTracker(
            stride=1,
            detect_imgsz=384,
            confirm_hits=2,
            confirm_window=4,
            fps=8.0,
        )
        self.frame_idx = 0
        self.last_used = time.time()

    def process(self, frame_rgb: np.ndarray) -> Dict[str, Any]:
        self.last_used = time.time()
        h, w = frame_rgb.shape[:2]
        if max(w, h) > 540:
            scale = 540.0 / float(max(w, h))
            frame_rgb = cv2.resize(frame_rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        t0 = time.perf_counter()
        enh_rgb, estats = self.enhancer.enhance_frame(frame_rgb)
        rec = self.tracker.step_frame(self.frame_idx, enh_rgb, raw_rgb=None, scene_cut=estats.scene_cut, force_detect=True)
        self.frame_idx += 1
        dt = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "success": True,
            "session_id": self.session_id,
            "frame_idx": rec["frame_idx"],
            "latency_ms": dt,
            "enhanced_frame": _frame_to_jpeg_b64(enh_rgb, max_w=540),
            "detections": rec["detections"],
            "threat_score": rec["threat_score"],
            "alert_level": rec["alert_level"],
            "water": rec["water"],
            "maxn": list(self.tracker.maxn_by_species.values()),
        }


_JOB_MANAGER: Optional[VideoJobManager] = None
_LIVE_SESSIONS: Dict[str, LiveWebcamSession] = {}
_LIVE_LOCK = threading.Lock()


def get_video_job_manager() -> VideoJobManager:
    global _JOB_MANAGER
    if _JOB_MANAGER is None:
        _JOB_MANAGER = VideoJobManager()
    return _JOB_MANAGER


def get_or_create_live_session(session_id: str) -> LiveWebcamSession:
    with _LIVE_LOCK:
        # Evict idle sessions older than 5 minutes
        now = time.time()
        stale = [k for k, v in _LIVE_SESSIONS.items() if now - v.last_used > 300.0]
        for k in stale:
            _LIVE_SESSIONS.pop(k, None)
        if session_id not in _LIVE_SESSIONS:
            _LIVE_SESSIONS[session_id] = LiveWebcamSession(session_id)
        return _LIVE_SESSIONS[session_id]
