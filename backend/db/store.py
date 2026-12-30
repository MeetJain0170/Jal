"""
db/store.py — Persistent Telemetry, Job, Survey & Active-Learning Feedback Store.

Uses SQLite (`outputs/jaldrishti.db`) by default for zero-config local/cloud runs,
and upgrades automatically to PostgreSQL (+ pgvector if available) when `DATABASE_URL`
is configured with `postgresql://...`.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional

import config

logger = logging.getLogger("JalDB")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS missions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    media_type TEXT NOT NULL,
    filename TEXT NOT NULL,
    alert_level TEXT,
    threat_score REAL,
    detection_count INTEGER DEFAULT 0,
    uiqm REAL,
    visibility_m REAL,
    summary TEXT,
    telemetry_json TEXT
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    filename TEXT NOT NULL,
    predicted_label TEXT NOT NULL,
    corrected_label TEXT NOT NULL,
    confidence REAL,
    bbox_json TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    filename TEXT NOT NULL,
    status TEXT NOT NULL,
    progress REAL DEFAULT 0.0,
    result_json TEXT,
    error TEXT
);

CREATE TABLE IF NOT EXISTS evaluation_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    filename TEXT NOT NULL,
    image_path TEXT,
    detector_engine TEXT,
    alert_level TEXT,
    threat_score REAL DEFAULT 0.0,
    detection_count INTEGER DEFAULT 0,
    psnr REAL,
    ssim REAL,
    uiqm REAL,
    visibility_m REAL,
    markdown_report TEXT NOT NULL,
    payload_json TEXT
);

CREATE TABLE IF NOT EXISTS discoveries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    filename TEXT NOT NULL,
    display_class TEXT NOT NULL,
    scientific_name TEXT,
    lineage TEXT,
    discovery_mode TEXT,
    confidence REAL DEFAULT 0.0,
    distance_m REAL,
    estimated_size_m REAL,
    traits_json TEXT
);
"""


class TelemetryStore:
    """Thread-safe persistence layer (SQLite default; Postgres via psycopg if DATABASE_URL is postgres)."""

    def __init__(self, db_url: Optional[str] = None) -> None:
        self.db_url = (db_url or os.environ.get("DATABASE_URL", "")).strip()
        self._lock = threading.Lock()
        self._pg_mode = self.db_url.startswith(("postgres://", "postgresql://"))
        self.sqlite_path = os.path.join(config.OUTPUT_DIR, "jaldrishti.db")
        self._init_schema()

    def _connect_sqlite(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(self.sqlite_path), exist_ok=True)
        conn = sqlite3.connect(self.sqlite_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        if self._pg_mode:
            try:
                import psycopg
                pg_schema = _SCHEMA_SQL.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY")
                with psycopg.connect(self.db_url, autocommit=True) as conn:
                    with conn.cursor() as cur:
                        for stmt in pg_schema.strip().split(";"):
                            if stmt.strip():
                                cur.execute(stmt)
                logger.info("Connected to PostgreSQL telemetry store.")
                return
            except Exception as exc:
                logger.warning("PostgreSQL init failed (%s); falling back to SQLite.", exc)
                self._pg_mode = False

        with self._lock, self._connect_sqlite() as conn:
            conn.executescript(_SCHEMA_SQL)
            conn.commit()

    def _now(self) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def record_mission(
        self,
        *,
        media_type: str,
        filename: str,
        alert_level: str = "Green",
        threat_score: float = 0.0,
        detection_count: int = 0,
        uiqm: Optional[float] = None,
        visibility_m: Optional[float] = None,
        summary: str = "",
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> int:
        ts = self._now()
        payload = json.dumps(telemetry or {})
        if self._pg_mode:
            import psycopg
            with psycopg.connect(self.db_url, autocommit=True) as conn, conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO missions (created_at, media_type, filename, alert_level, threat_score, "
                    "detection_count, uiqm, visibility_m, summary, telemetry_json) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                    (ts, media_type, filename, alert_level, threat_score, detection_count, uiqm, visibility_m, summary, payload),
                )
                return int(cur.fetchone()[0])

        with self._lock, self._connect_sqlite() as conn:
            cur = conn.execute(
                "INSERT INTO missions (created_at, media_type, filename, alert_level, threat_score, "
                "detection_count, uiqm, visibility_m, summary, telemetry_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (ts, media_type, filename, alert_level, threat_score, detection_count, uiqm, visibility_m, summary, payload),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_missions(self, limit: int = 50) -> List[Dict[str, Any]]:
        if self._pg_mode:
            import psycopg
            with psycopg.connect(self.db_url) as conn, conn.cursor() as cur:
                cur.execute(
                    "SELECT id, created_at, media_type, filename, alert_level, threat_score, "
                    "detection_count, uiqm, visibility_m, summary FROM missions ORDER BY id DESC LIMIT %s",
                    (limit,),
                )
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, row)) for row in cur.fetchall()]

        with self._lock, self._connect_sqlite() as conn:
            rows = conn.execute(
                "SELECT id, created_at, media_type, filename, alert_level, threat_score, "
                "detection_count, uiqm, visibility_m, summary FROM missions ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def record_feedback(
        self,
        *,
        filename: str,
        predicted_label: str,
        corrected_label: str,
        confidence: Optional[float] = None,
        bbox: Optional[List[float]] = None,
        notes: str = "",
    ) -> int:
        ts = self._now()
        bbox_str = json.dumps(bbox or [])
        if self._pg_mode:
            import psycopg
            with psycopg.connect(self.db_url, autocommit=True) as conn, conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO feedback (created_at, filename, predicted_label, corrected_label, confidence, bbox_json, notes) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                    (ts, filename, predicted_label, corrected_label, confidence, bbox_str, notes),
                )
                return int(cur.fetchone()[0])

        with self._lock, self._connect_sqlite() as conn:
            cur = conn.execute(
                "INSERT INTO feedback (created_at, filename, predicted_label, corrected_label, confidence, bbox_json, notes) "
                "VALUES (?,?,?,?,?,?,?)",
                (ts, filename, predicted_label, corrected_label, confidence, bbox_str, notes),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_feedback(self, limit: int = 500) -> List[Dict[str, Any]]:
        if self._pg_mode:
            import psycopg
            with psycopg.connect(self.db_url) as conn, conn.cursor() as cur:
                cur.execute(
                    "SELECT id, created_at, filename, predicted_label, corrected_label, confidence, bbox_json, notes "
                    "FROM feedback ORDER BY id DESC LIMIT %s",
                    (limit,),
                )
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, row)) for row in cur.fetchall()]

        with self._lock, self._connect_sqlite() as conn:
            rows = conn.execute(
                "SELECT id, created_at, filename, predicted_label, corrected_label, confidence, bbox_json, notes "
                "FROM feedback ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def record_evaluation_report(
        self,
        *,
        filename: str,
        image_path: str = "",
        detector_engine: str = "",
        alert_level: str = "Green",
        threat_score: float = 0.0,
        detection_count: int = 0,
        psnr: Optional[float] = None,
        ssim: Optional[float] = None,
        uiqm: Optional[float] = None,
        visibility_m: Optional[float] = None,
        markdown_report: str = "",
        payload: Optional[Dict[str, Any]] = None,
    ) -> int:
        ts = self._now()
        payload_str = json.dumps(payload or {})
        if self._pg_mode:
            import psycopg
            with psycopg.connect(self.db_url, autocommit=True) as conn, conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO evaluation_reports (created_at, filename, image_path, detector_engine, "
                    "alert_level, threat_score, detection_count, psnr, ssim, uiqm, visibility_m, "
                    "markdown_report, payload_json) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                    (ts, filename, image_path, detector_engine, alert_level, threat_score, detection_count,
                     psnr, ssim, uiqm, visibility_m, markdown_report, payload_str),
                )
                return int(cur.fetchone()[0])

        with self._lock, self._connect_sqlite() as conn:
            cur = conn.execute(
                "INSERT INTO evaluation_reports (created_at, filename, image_path, detector_engine, "
                "alert_level, threat_score, detection_count, psnr, ssim, uiqm, visibility_m, "
                "markdown_report, payload_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ts, filename, image_path, detector_engine, alert_level, threat_score, detection_count,
                 psnr, ssim, uiqm, visibility_m, markdown_report, payload_str),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_evaluation_reports(self, limit: int = 100) -> List[Dict[str, Any]]:
        if self._pg_mode:
            import psycopg
            with psycopg.connect(self.db_url) as conn, conn.cursor() as cur:
                cur.execute(
                    "SELECT id, created_at, filename, image_path, detector_engine, alert_level, "
                    "threat_score, detection_count, psnr, ssim, uiqm, visibility_m, markdown_report "
                    "FROM evaluation_reports ORDER BY id DESC LIMIT %s",
                    (limit,),
                )
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, row)) for row in cur.fetchall()]

        with self._lock, self._connect_sqlite() as conn:
            rows = conn.execute(
                "SELECT id, created_at, filename, image_path, detector_engine, alert_level, "
                "threat_score, detection_count, psnr, ssim, uiqm, visibility_m, markdown_report "
                "FROM evaluation_reports ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_evaluation_report(self, report_id: int) -> Optional[Dict[str, Any]]:
        if self._pg_mode:
            import psycopg
            with psycopg.connect(self.db_url) as conn, conn.cursor() as cur:
                cur.execute(
                    "SELECT id, created_at, filename, image_path, detector_engine, alert_level, "
                    "threat_score, detection_count, psnr, ssim, uiqm, visibility_m, markdown_report, payload_json "
                    "FROM evaluation_reports WHERE id = %s",
                    (report_id,),
                )
                row = cur.fetchone()
                if not row:
                    return None
                cols = [d[0] for d in cur.description]
                return dict(zip(cols, row))

        with self._lock, self._connect_sqlite() as conn:
            row = conn.execute(
                "SELECT id, created_at, filename, image_path, detector_engine, alert_level, "
                "threat_score, detection_count, psnr, ssim, uiqm, visibility_m, markdown_report, payload_json "
                "FROM evaluation_reports WHERE id = ?",
                (report_id,),
            ).fetchone()
            return dict(row) if row else None

    def record_discovery(
        self,
        *,
        filename: str,
        display_class: str,
        scientific_name: str = "",
        lineage: str = "",
        discovery_mode: str = "ocean_atlas_rag",
        confidence: float = 0.0,
        distance_m: Optional[float] = None,
        estimated_size_m: Optional[float] = None,
        traits: Optional[List[str]] = None,
    ) -> int:
        ts = self._now()
        traits_str = json.dumps(traits or [])
        with self._lock, self._connect_sqlite() as conn:
            cur = conn.execute(
                "INSERT INTO discoveries (created_at, filename, display_class, scientific_name, lineage, "
                "discovery_mode, confidence, distance_m, estimated_size_m, traits_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (ts, filename, display_class, scientific_name, lineage, discovery_mode,
                 confidence, distance_m, estimated_size_m, traits_str),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_discoveries(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock, self._connect_sqlite() as conn:
            rows = conn.execute(
                "SELECT id, created_at, filename, display_class, scientific_name, lineage, "
                "discovery_mode, confidence, distance_m, estimated_size_m, traits_json "
                "FROM discoveries ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]


_STORE_SINGLETON: Optional[TelemetryStore] = None


def get_store() -> TelemetryStore:
    global _STORE_SINGLETON
    if _STORE_SINGLETON is None:
        _STORE_SINGLETON = TelemetryStore()
    return _STORE_SINGLETON
