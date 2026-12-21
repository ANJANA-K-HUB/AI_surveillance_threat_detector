from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from src.detector import SurveillanceDetector
from src.logger import SurveillanceLogger
from src.rules import AlertEvent, Detection, ThreatRuleEngine


RISK_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "Normal": (60, 180, 75),
    "Warning": (0, 190, 255),
    "Critical": (0, 0, 230),
}


def load_config(config_path: str | Path = "configs/default_config.json") -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _draw_overlays(
    frame: np.ndarray,
    detections: list[Detection],
    alerts: list[AlertEvent],
    frame_risk: str,
    rois: list[dict[str, Any]],
    timestamp_sec: float,
    fps: float,
) -> np.ndarray:
    canvas = frame.copy()

    # 1. Draw ROI polygons
    for roi in rois:
        pts = np.array(roi.get("polygon", []), dtype=np.int32)
        if len(pts) >= 3:
            roi_color = RISK_COLORS_BGR.get(roi.get("risk", "Critical"), (0, 0, 230))
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [pts], roi_color)
            cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0, canvas)
            cv2.polylines(canvas, [pts], isClosed=True, color=roi_color, thickness=2)
            x0, y0 = int(pts[0][0]), max(20, int(pts[0][1]) - 8)
            cv2.putText(
                canvas,
                str(roi.get("name", "ROI")),
                (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                roi_color,
                2,
            )

    # 2. Draw detections
    alert_tracks = {a.track_id for a in alerts if a.track_id is not None}
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        is_flagged = det.source == "hazard" or (det.track_id is not None and det.track_id in alert_tracks)
        color = (0, 0, 230) if is_flagged else (255, 190, 0)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        id_txt = f" #{det.track_id}" if det.track_id is not None else ""
        caption = f"{det.label}{id_txt} {det.confidence:.2f}"
        cv2.putText(
            canvas,
            caption,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
        )

    # 3. Top status banner
    banner_color = RISK_COLORS_BGR.get(frame_risk, (60, 180, 75))
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 38), banner_color, -1)
    headline = f"RISK: {frame_risk.upper()} | t={timestamp_sec:.1f}s | FPS={fps:.1f}"
    if alerts:
        latest = ", ".join(sorted({a.alert_type for a in alerts}))
        headline += f" | ALERTS: {latest}"
    cv2.putText(
        canvas,
        headline,
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
    )

    return canvas


def run_video_pipeline(
    video_path: str | Path,
    config: dict[str, Any],
    progress_callback: Callable[[int, int, np.ndarray, list[AlertEvent]], None] | None = None,
) -> dict[str, Any]:
    video_file = Path(video_path)
    if not video_file.exists():
        raise FileNotFoundError(f"Video not found: {video_file}")

    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_file}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    out_fps = src_fps if src_fps and src_fps > 1.0 else 20.0
    total_frames_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    logger = SurveillanceLogger(config.get("output_dir", "outputs"))
    detector = SurveillanceDetector(config)
    rule_engine = ThreatRuleEngine(config)

    run_id = logger.start_run(video_file.name)
    out_video_path = logger.videos_dir / f"run{run_id}_{video_file.stem}_annotated.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, out_fps, (width, height))

    disable_roi = bool(config.get("disable_roi", False))
    rois = [] if disable_roi else config.get("rois", [])
    frame_idx = 0
    latencies_ms: list[float] = []
    alert_records: list[dict[str, Any]] = []
    risk_counts = {"Normal": 0, "Warning": 0, "Critical": 0}

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            t0 = time.perf_counter()
            frame_idx += 1
            timestamp_sec = frame_idx / out_fps

            detections = detector.detect_and_track(frame)
            alerts, frame_risk = rule_engine.evaluate(
                detections,
                timestamp_sec,
                disable_roi=disable_roi,
            )
            risk_counts[frame_risk] = risk_counts.get(frame_risk, 0) + 1

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            inst_fps = 1000.0 / max(elapsed_ms, 1e-3)

            annotated = _draw_overlays(
                frame=frame,
                detections=detections,
                alerts=alerts,
                frame_risk=frame_risk,
                rois=rois,
                timestamp_sec=timestamp_sec,
                fps=inst_fps,
            )
            writer.write(annotated)

            for alert in alerts:
                snap_path = logger.save_snapshot(annotated, run_id, frame_idx, alert.alert_type, alert.track_id)
                alert_id = logger.log_alert(
                    run_id=run_id,
                    video_name=video_file.name,
                    frame_idx=frame_idx,
                    timestamp_sec=timestamp_sec,
                    alert_type=alert.alert_type,
                    risk_level=alert.risk_level,
                    label=alert.label,
                    confidence=alert.confidence,
                    track_id=alert.track_id,
                    details=alert.details,
                    frame=None,
                )
                # Update snapshot_path in DB/record consistently
                logger.conn.execute(
                    "UPDATE alerts SET snapshot_path = ? WHERE id = ?",
                    (snap_path, alert_id),
                )
                logger.conn.commit()
                alert_records.append(
                    {
                        "id": alert_id,
                        "frame_idx": frame_idx,
                        "timestamp_sec": round(timestamp_sec, 2),
                        "alert_type": alert.alert_type,
                        "risk_level": alert.risk_level,
                        "label": alert.label,
                        "confidence": round(alert.confidence, 3),
                        "track_id": alert.track_id,
                        "snapshot_path": snap_path,
                    }
                )

            if progress_callback is not None:
                progress_callback(frame_idx, total_frames_est, annotated, alerts)

        avg_latency = float(np.mean(latencies_ms)) if latencies_ms else 0.0
        avg_fps = 1000.0 / max(avg_latency, 1e-3) if latencies_ms else 0.0
        logger.finish_run(run_id, frame_idx, avg_fps, avg_latency, status="completed")

        return {
            "run_id": run_id,
            "video_name": video_file.name,
            "output_video": str(out_video_path),
            "db_path": str(logger.db_path),
            "csv_path": str(logger.csv_path),
            "total_frames": frame_idx,
            "avg_fps": round(avg_fps, 2),
            "avg_latency_ms": round(avg_latency, 2),
            "alert_count": len(alert_records),
            "risk_counts": risk_counts,
            "alerts": alert_records,
        }
    except Exception:
        avg_latency = float(np.mean(latencies_ms)) if latencies_ms else 0.0
        avg_fps = 1000.0 / max(avg_latency, 1e-3) if latencies_ms else 0.0
        logger.finish_run(run_id, frame_idx, avg_fps, avg_latency, status="failed")
        raise
    finally:
        cap.release()
        writer.release()
        logger.close()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run AI Surveillance & Threat Detection pipeline.")
    parser.add_argument("--video", required=True, help="Path to pre-recorded surveillance video.")
    parser.add_argument("--config", default="configs/default_config.json", help="Path to JSON config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary = run_video_pipeline(args.video, cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()