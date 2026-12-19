from __future__ import annotations

import csv
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ALERT_CSV_COLUMNS = [
    "id",
    "run_id",
    "created_at_utc",
    "video_name",
    "frame_idx",
    "timestamp_sec",
    "alert_type",
    "risk_level",
    "label",
    "confidence",
    "track_id",
    "details_json",
    "snapshot_path",
]


class SurveillanceLogger:
    def __init__(self, output_dir: str | Path = "outputs") -> None:
        self.output_dir = Path(output_dir)
        self.videos_dir = self.output_dir / "videos"
        self.snapshots_dir = self.output_dir / "snapshots"
        self.logs_dir = self.output_dir / "logs"

        for folder in (self.videos_dir, self.snapshots_dir, self.logs_dir):
            folder.mkdir(parents=True, exist_ok=True)

        self.db_path = self.logs_dir / "alerts.db"
        self.csv_path = self.logs_dir / "alerts.csv"

        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_db()
        self._ensure_csv_header()

    def _init_db(self) -> None:
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_name TEXT NOT NULL,
                started_at_utc TEXT NOT NULL,
                finished_at_utc TEXT,
                total_frames INTEGER DEFAULT 0,
                avg_fps REAL DEFAULT 0.0,
                avg_latency_ms REAL DEFAULT 0.0,
                alert_count INTEGER DEFAULT 0,
                status TEXT DEFAULT 'running'
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                created_at_utc TEXT NOT NULL,
                video_name TEXT NOT NULL,
                frame_idx INTEGER NOT NULL,
                timestamp_sec REAL NOT NULL,
                alert_type TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                track_id INTEGER,
                details_json TEXT,
                snapshot_path TEXT,
                FOREIGN KEY (run_id) REFERENCES runs(id)
            )
            """
        )
        self.conn.commit()

    def _ensure_csv_header(self) -> None:
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(ALERT_CSV_COLUMNS)

    @staticmethod
    def _now_utc() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def start_run(self, video_name: str) -> int:
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO runs (video_name, started_at_utc, status)
            VALUES (?, ?, 'running')
            """,
            (video_name, self._now_utc()),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def save_snapshot(
        self,
        frame: np.ndarray,
        run_id: int,
        frame_idx: int,
        alert_type: str,
        track_id: int | None = None,
    ) -> str:
        safe_type = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in alert_type)
        track_part = f"id{track_id}" if track_id is not None else "noid"
        filename = f"run{run_id}_f{frame_idx:06d}_{safe_type}_{track_part}.jpg"
        snap_path = self.snapshots_dir / filename
        cv2.imwrite(str(snap_path), frame)
        return str(snap_path)

    def log_alert(
        self,
        run_id: int,
        video_name: str,
        frame_idx: int,
        timestamp_sec: float,
        alert_type: str,
        risk_level: str,
        label: str,
        confidence: float,
        track_id: int | None = None,
        details: dict[str, Any] | None = None,
        frame: np.ndarray | None = None,
    ) -> int:
        created_at = self._now_utc()
        snapshot_path = ""
        if frame is not None:
            snapshot_path = self.save_snapshot(frame, run_id, frame_idx, alert_type, track_id)

        details_json = json.dumps(details or {}, ensure_ascii=True)

        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO alerts (
                run_id, created_at_utc, video_name, frame_idx, timestamp_sec,
                alert_type, risk_level, label, confidence, track_id,
                details_json, snapshot_path
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                created_at,
                video_name,
                int(frame_idx),
                round(float(timestamp_sec), 3),
                alert_type,
                risk_level,
                label,
                round(float(confidence), 4),
                track_id,
                details_json,
                snapshot_path,
            ),
        )
        alert_id = int(cur.lastrowid)
        self.conn.commit()

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    alert_id,
                    run_id,
                    created_at,
                    video_name,
                    int(frame_idx),
                    round(float(timestamp_sec), 3),
                    alert_type,
                    risk_level,
                    label,
                    round(float(confidence), 4),
                    track_id if track_id is not None else "",
                    details_json,
                    snapshot_path,
                ]
            )

        return alert_id

    def finish_run(
        self,
        run_id: int,
        total_frames: int,
        avg_fps: float,
        avg_latency_ms: float,
        status: str = "completed",
    ) -> None:
        cur = self.conn.cursor()
        cur.execute("SELECT COUNT(*) FROM alerts WHERE run_id = ?", (run_id,))
        alert_count = int(cur.fetchone()[0])

        cur.execute(
            """
            UPDATE runs
            SET finished_at_utc = ?,
                total_frames = ?,
                avg_fps = ?,
                avg_latency_ms = ?,
                alert_count = ?,
                status = ?
            WHERE id = ?
            """,
            (
                self._now_utc(),
                int(total_frames),
                round(float(avg_fps), 2),
                round(float(avg_latency_ms), 2),
                alert_count,
                status,
                run_id,
            ),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()