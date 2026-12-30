"""
workers/video_worker.py — Optional Redis + RQ Video Inference Worker.

When `REDIS_URL` is configured, web API nodes enqueue heavy video jobs onto the
`jaldrishti` RQ queue and stream progress via Redis Pub/Sub (`jaldrishti:job:<id>`).
Run worker nodes with:
  rq worker jaldrishti --url $REDIS_URL
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger("JalWorker")


def is_rq_enabled() -> bool:
    return bool(os.environ.get("REDIS_URL", "").strip())


def get_rq_queue():
    redis_url = os.environ.get("REDIS_URL", "").strip()
    if not redis_url:
        return None
    import redis
    from rq import Queue

    conn = redis.from_url(redis_url)
    return Queue("jaldrishti", connection=conn, default_timeout=900)


def publish_job_event(job_id: str, event: Dict[str, Any]) -> None:
    redis_url = os.environ.get("REDIS_URL", "").strip()
    if not redis_url:
        return
    try:
        import redis
        r = redis.from_url(redis_url)
        r.publish(f"jaldrishti:job:{job_id}", json.dumps(event))
    except Exception as exc:
        logger.debug("Redis publish skipped for %s: %s", job_id, exc)


def run_video_job_task(
    job_id: str,
    src_path: str,
    filename: str,
    speed_profile: str = "balanced",
) -> Dict[str, Any]:
    """Entrypoint executed inside an RQ worker container."""
    from model_loader import load_model
    from storage.backend import get_storage
    from video.processor import get_video_job_manager

    mgr = get_video_job_manager()
    unet = load_model()
    publish_job_event(job_id, {"stage": "worker_started", "progress": 0.02})

    # Run synchronously inside the worker process
    out_job_id = mgr.start_job(src_path, filename, speed_profile=speed_profile, unet_model=unet)
    # Wait for worker thread completion
    while True:
        job = mgr.get_job(out_job_id)
        if not job or job["status"] in {"completed", "failed", "cancelled"}:
            break
        import time
        time.sleep(0.5)

    job = mgr.get_job(out_job_id) or {}
    storage = get_storage()
    if job.get("status") == "completed" and storage.mode == "s3":
        import config
        job_dir = os.path.join(config.VIDEO_OUTPUT_DIR, out_job_id)
        for kind in ("enhanced.mp4", "annotated.mp4", "tracks.json"):
            fpath = os.path.join(job_dir, kind)
            if os.path.exists(fpath):
                ctype = "video/mp4" if kind.endswith(".mp4") else "application/json"
                storage.put_file(fpath, f"videos/{out_job_id}/{kind}", content_type=ctype)

    publish_job_event(job_id, {"stage": job.get("status", "completed"), "progress": 1.0})
    return job.get("result") or {"status": job.get("status", "failed"), "error": job.get("error")}
