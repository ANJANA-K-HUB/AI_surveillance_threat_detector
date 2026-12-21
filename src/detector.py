from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from ultralytics import YOLO

from src.rules import Detection


KEEP_BASE_LABELS = {"person", "backpack", "handbag", "suitcase"}


class SurveillanceDetector:
    def __init__(self, config: dict[str, Any]) -> None:
        models_cfg = config.get("models", {})
        ab_cfg = config.get("abandoned_item", {})

        self.project_root = Path(__file__).resolve().parent.parent

        self.base_model_name = str(models_cfg.get("base_model", "yolov8s.pt"))
        hazard_path = models_cfg.get("hazard_model")
        self.hazard_model_path = str(hazard_path) if hazard_path else None

        self.person_conf = float(models_cfg.get("person_conf", 0.45))
        self.hazard_conf = float(models_cfg.get("hazard_conf", 0.25))
        self.bag_conf = float(ab_cfg.get("bag_conf", 0.25))
        self.iou = float(models_cfg.get("iou", 0.5))
        self.imgsz = int(models_cfg.get("imgsz", 640))
        self.tracker = str(models_cfg.get("tracker", "bytetrack.yaml"))

        base_file = Path(self.base_model_name)
        if not base_file.is_absolute() and (self.project_root / base_file).exists():
            base_source = str(self.project_root / base_file)
        else:
            base_source = self.base_model_name

        self.base_model = YOLO(base_source)
        self.hazard_model: YOLO | None = None
        if self.hazard_model_path:
            hazard_file = Path(self.hazard_model_path)
            if not hazard_file.is_absolute():
                hazard_file = self.project_root / hazard_file
            if hazard_file.exists():
                self.hazard_model = YOLO(str(hazard_file))

        self.abandoned_classes = {
            c.lower() for c in ab_cfg.get("classes", ["backpack", "handbag", "suitcase"])
        }
        self.allowed_base_labels = KEEP_BASE_LABELS | self.abandoned_classes

    def reset_tracker(self) -> None:
        if getattr(self.base_model, "predictor", None) is not None:
            tracker = getattr(self.base_model.predictor, "trackers", None)
            if tracker:
                for tr in tracker:
                    tr.reset()

    def detect_and_track(self, frame: np.ndarray) -> list[Detection]:
        detections: list[Detection] = []

        # 1. Base model with persistent tracking
        base_min_conf = min(self.person_conf, self.bag_conf)
        results = self.base_model.track(
            source=frame,
            conf=base_min_conf,
            imgsz=self.imgsz,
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
                    if label in self.abandoned_classes and float(conf) < self.bag_conf:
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

        # 2. Fine-tuned hazard/weapon model (firearm, knife)
        if self.hazard_model is not None:
            h_results = self.hazard_model.predict(
                source=frame,
                conf=self.hazard_conf,
                imgsz=self.imgsz,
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