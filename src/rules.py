from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


RISK_ORDER = {"Normal": 0, "Warning": 1, "Critical": 2}


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    track_id: int | None = None
    source: str = "base"  # "base" or "hazard"

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def foot_point(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)


@dataclass
class AlertEvent:
    alert_type: str
    risk_level: str
    label: str
    confidence: float
    track_id: int | None
    cooldown_key: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class _ItemState:
    anchor_center: tuple[float, float]
    stationary_since_sec: float
    unattended_since_sec: float | None = None


class ThreatRuleEngine:
    def __init__(self, config: dict[str, Any]) -> None:
        self.rois: list[dict[str, Any]] = config.get("rois", [])
        ab_cfg = config.get("abandoned_item", {})
        self.abandoned_classes = {c.lower() for c in ab_cfg.get("classes", ["backpack", "handbag", "suitcase"])}
        self.stationary_px_tol = float(ab_cfg.get("stationary_px_tolerance", 25.0))
        self.owner_proximity_px = float(ab_cfg.get("owner_proximity_px", 140.0))
        self.unattended_seconds = float(ab_cfg.get("unattended_seconds", 15.0))
        self.abandoned_risk = str(ab_cfg.get("risk", "Warning"))
        self.hazard_conf_min = float(config.get("models", {}).get("hazard_conf", 0.55))
        self.cooldown_sec = float(config.get("alert_cooldown_seconds", 10.0))

        self._item_states: dict[int, _ItemState] = {}
        self._last_alert_time: dict[str, float] = {}

    @staticmethod
    def _point_in_polygon(pt: tuple[float, float], polygon: list[list[float]]) -> bool:
        if len(polygon) < 3:
            return False
        contour = np.array(polygon, dtype=np.float32).reshape((-1, 1, 2))
        return cv2.pointPolygonTest(contour, (float(pt[0]), float(pt[1])), False) >= 0

    @staticmethod
    def _distance(p1: tuple[float, float], p2: tuple[float, float]) -> float:
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def _allow_alert(self, key: str, timestamp_sec: float) -> bool:
        last_t = self._last_alert_time.get(key)
        if last_t is None or (timestamp_sec - last_t) >= self.cooldown_sec:
            self._last_alert_time[key] = timestamp_sec
            return True
        return False

    def evaluate(self, detections: list[Detection], timestamp_sec: float) -> tuple[list[AlertEvent], str]:
        alerts: list[AlertEvent] = []
        persons = [d for d in detections if d.label.lower() == "person"]

        # 1. Restricted-zone intrusion (person foot point inside ROI polygon)
        for person in persons:
            foot = person.foot_point
            for roi in self.rois:
                roi_name = roi.get("name", "ROI")
                polygon = roi.get("polygon", [])
                risk = roi.get("risk", "Critical")
                if self._point_in_polygon(foot, polygon):
                    key = f"roi:{roi_name}:id:{person.track_id}"
                    if self._allow_alert(key, timestamp_sec):
                        alerts.append(
                            AlertEvent(
                                alert_type="roi_intrusion",
                                risk_level=risk,
                                label=person.label,
                                confidence=person.confidence,
                                track_id=person.track_id,
                                cooldown_key=key,
                                details={"roi": roi_name, "foot_point": [round(foot[0], 1), round(foot[1], 1)]},
                            )
                        )

        # 2. Weapon / hazard detection
        for det in detections:
            lbl = det.label.lower()
            is_hazard = det.source == "hazard" or lbl in {"knife", "gun", "firearm", "weapon", "scissors"}
            if is_hazard and det.confidence >= self.hazard_conf_min:
                key = f"hazard:{lbl}:id:{det.track_id}"
                if self._allow_alert(key, timestamp_sec):
                    alerts.append(
                        AlertEvent(
                            alert_type="weapon_hazard",
                            risk_level="Critical",
                            label=det.label,
                            confidence=det.confidence,
                            track_id=det.track_id,
                            cooldown_key=key,
                            details={"source": det.source},
                        )
                    )

        # 3. Unattended / abandoned objects
        seen_item_ids: set[int] = set()
        for det in detections:
            lbl = det.label.lower()
            if lbl not in self.abandoned_classes or det.track_id is None:
                continue

            tid = det.track_id
            seen_item_ids.add(tid)
            center = det.center

            state = self._item_states.get(tid)
            if state is None:
                self._item_states[tid] = _ItemState(anchor_center=center, stationary_since_sec=timestamp_sec)
                continue

            moved = self._distance(center, state.anchor_center)
            if moved > self.stationary_px_tol:
                # Item moved: reset stationary & unattended timers
                state.anchor_center = center
                state.stationary_since_sec = timestamp_sec
                state.unattended_since_sec = None
                continue

            # Check distance to nearest tracked person
            nearest_person_dist = min(
                (self._distance(center, p.center) for p in persons),
                default=float("inf"),
            )
            has_nearby_owner = nearest_person_dist <= self.owner_proximity_px

            if has_nearby_owner:
                state.unattended_since_sec = None
            else:
                if state.unattended_since_sec is None:
                    state.unattended_since_sec = state.stationary_since_sec
                elapsed = timestamp_sec - state.unattended_since_sec
                if elapsed >= self.unattended_seconds:
                    key = f"abandoned:{lbl}:id:{tid}"
                    if self._allow_alert(key, timestamp_sec):
                        alerts.append(
                            AlertEvent(
                                alert_type="abandoned_item",
                                risk_level=self.abandoned_risk,
                                label=det.label,
                                confidence=det.confidence,
                                track_id=tid,
                                cooldown_key=key,
                                details={
                                    "unattended_sec": round(elapsed, 1),
                                    "nearest_person_px": None if math.isinf(nearest_person_dist) else round(nearest_person_dist, 1),
                                },
                            )
                        )

        # Clean up stale items not seen in this frame
        for stale_id in list(self._item_states.keys()):
            if stale_id not in seen_item_ids:
                del self._item_states[stale_id]

        frame_risk = "Normal"
        for alert in alerts:
            if RISK_ORDER.get(alert.risk_level, 0) > RISK_ORDER.get(frame_risk, 0):
                frame_risk = alert.risk_level

        return alerts, frame_risk