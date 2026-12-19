from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from ultralytics import YOLO

from src.rules import Detection


KEEP_BASE_LABELS = {"person", "backpack", "handbag", "suitcase", "knife", "scissors"}


class SurveillanceDetector:
    def __init__(self, config: dict[str, Any]) -> None:
        models_cfg = config.get("models", {})
        self.base_model_name = str(models_cfg.get("base_model", "yolov8n.pt"))
        hazard_path = models_cfg.get("hazard_model")
        self.hazard_model_path = str(hazard_path) if hazard_path else None

        self.person_conf = float(models_cfg.get("person_conf", 0.45))
        self.hazard_conf = float(models_cfg.get("hazard_conf", 0.55))
        self.iou = float(models_cfg.get("iou", 0.5))
        self.tracker = str(models_cfg.get("tracker", "bytetrack.yaml"))

        self.base_model = YOLO(self.base_model_name)
        self.hazard_model: YOLO | None = None
        if self.hazard_model_path and Path(self.hazard_model_path).exists():
            self.hazard_model = YOLO(self.hazard_model_path)

        ab_classes = {
            c.lower() for c in config.get("abandoned_item", {}).get("classes", ["backpack", "handbag", "suitcase"])
        }
        self.allowed_base_labels = KEEP_BASE_LABELS | ab_classes

    def reset_tracker(self) -> None:
        if getattr(self.base_model, "predictor", None) is not None:
            tracker = getattr(self.base_model.predictor, "trackers", None)
            if tracker:
                for tr in tracker:
                    tr.reset()

    def detect_and_track(self, frame: np.ndarray) -> list[Detection]:
        detections: list[Detection] = []

        # 1. Base model with persistent tracking
        base_min_conf = min(self.person_conf, self.hazard_conf)
        results = self.base_model.track(
            source=frame,
            conf=base_min_conf,
            iou=self.iou,
            tracker=self.tracker,
            persist=True,
            verbose=False,
        )

        if results:
            res = results[0]
            names = res.names or {}
            boxes = res.boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                track_ids = (
                    boxes.id.cpu().numpy().astype(int)
                    if boxes.id is not None
                    else [None] * len(boxes)
                )

                for box, conf, cls_id, tid in zip(xyxy, confs, clss, track_ids):
                    label = str(names.get(cls_id, cls_id)).lower()
                    if label not in self.allowed_base_labels:
                        continue
                    if label == "person" and float(conf) < self.person_conf:
                        continue
                    if label in {"knife", "scissors"} and float(conf) < self.hazard_conf:
                        continue

                    x1, y1, x2, y2 = [float(v) for v in box]
                    detections.append(
                        Detection(
                            label=label,
                            confidence=float(conf),
                            bbox=(x1, y1, x2, y2),
                            track_id=int(tid) if tid is not None else None,
                            source="base",
                        )
                    )

        # 2. Optional fine-tuned hazard/weapon model
        if self.hazard_model is not None:
            h_results = self.hazard_model.predict(
                source=frame,
                conf=self.hazard_conf,
                iou=self.iou,
                verbose=False,
            )
            if h_results:
                h_res = h_results[0]
                h_names = h_res.names or {}
                h_boxes = h_res.boxes
                if h_boxes is not None and len(h_boxes) > 0:
                    xyxy = h_boxes.xyxy.cpu().numpy()
                    confs = h_boxes.conf.cpu().numpy()
                    clss = h_boxes.cls.cpu().numpy().astype(int)

                    for box, conf, cls_id in zip(xyxy, confs, clss):
                        label = str(h_names.get(cls_id, cls_id)).lower()
                        x1, y1, x2, y2 = [float(v) for v in box]
                        detections.append(
                            Detection(
                                label=label,
                                confidence=float(conf),
                                bbox=(x1, y1, x2, y2),
                                track_id=None,
                                source="hazard",
                            )
                        )

        return detections