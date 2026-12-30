"""
video/live_ingest.py — Live RTSP / ROV Stream Consumer with Auto Incident Clipping.

Connects to an RTSP stream (e.g. BlueROV2 `rtsp://192.168.2.2:8554/video` or a local
ffmpeg test loop), runs zero-flicker enhancement + tracking, and writes an H.264
incident clip automatically whenever threat score crosses Yellow/Red threshold.

Usage:
  python video/live_ingest.py --url rtsp://127.0.0.1:8554/rov --out outputs/incidents
"""
from __future__ import annotations

import argparse
import collections
import logging
import os
import time
from pathlib import Path
from typing import Deque, Optional

import cv2
import numpy as np

import config
from video.processor import _FFmpegPipeWriter, get_or_create_live_session

logger = logging.getLogger("JalLiveIngest")


class RTSPLiveIngestor:
    """Consumes RTSP/video streams with ring-buffered automatic incident recording."""

    def __init__(
        self,
        stream_url: str,
        *,
        session_id: str = "rov-main",
        out_dir: str = os.path.join(config.OUTPUT_DIR, "incidents"),
        alert_threshold: float = 20.0,
        pre_buffer_frames: int = 30,
        post_alert_frames: int = 60,
    ) -> None:
        self.stream_url = stream_url
        self.session_id = session_id
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.alert_threshold = float(alert_threshold)
        self.pre_buffer: Deque[np.ndarray] = collections.deque(maxlen=pre_buffer_frames)
        self.post_alert_frames = int(post_alert_frames)

    def run(self, max_frames: int = 0) -> int:
        cap = cv2.VideoCapture(self.stream_url)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open RTSP/video stream: {self.stream_url}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        sess = get_or_create_live_session(self.session_id)
        writer: Optional[_FFmpegPipeWriter] = None
        remaining_post = 0
        processed = 0

        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                res = sess.process(frame_rgb)
                threat_score = float(res.get("threat_score", 0.0))
                self.pre_buffer.append(frame_rgb)
                processed += 1

                if threat_score >= self.alert_threshold:
                    remaining_post = self.post_alert_frames
                    if writer is None:
                        ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
                        clip_path = str(self.out_dir / f"incident_{self.session_id}_{ts}.mp4")
                        h, w = frame_rgb.shape[:2]
                        writer = _FFmpegPipeWriter(clip_path, w, h, fps)
                        for buffered in self.pre_buffer:
                            writer.write(buffered)
                        logger.warning("Incident clip started (threat=%.1f) -> %s", threat_score, clip_path)
                elif writer is not None:
                    writer.write(frame_rgb)
                    remaining_post -= 1
                    if remaining_post <= 0:
                        writer.close()
                        writer = None

                if max_frames > 0 and processed >= max_frames:
                    break
        finally:
            if writer is not None:
                writer.close()
            cap.release()
        return processed


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest live RTSP/ROV stream with auto incident clipping.")
    parser.add_argument("--url", required=True, help="RTSP URL or local video path for loop testing.")
    parser.add_argument("--session-id", default="rov-main")
    parser.add_argument("--threshold", type=float, default=20.0)
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    ingestor = RTSPLiveIngestor(args.url, session_id=args.session_id, alert_threshold=args.threshold)
    n = ingestor.run(max_frames=args.max_frames)
    print(f"Processed {n} live stream frames.")


if __name__ == "__main__":
    main()
