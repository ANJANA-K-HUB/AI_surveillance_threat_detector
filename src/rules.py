from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


RISK_ORDER = {"Normal": 0, "Warning": 1, "Critical": 2}
WEAPON_LABELS = {"knife", "gun", "firearm", "weapon"}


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
    last_seen_sec: float
    unattended_since_sec: float | None = None
    missed_frames: int = 0
    label: str = "backpack"


class ThreatRuleEngine:
    def __init__(self, config: dict[str, Any]) -> None:
        self.rois: list[dict[str, Any]] = config.get("rois", [])
        self.disable_roi: bool = bool(config.get("disable_roi", False))

        ab_cfg = config.get("abandoned_item", {})
        self.abandoned_classes = {
            c.lower() for c in ab_cfg.get("classes", ["backpack", "handbag", "suitcase"])
        }
        self.stationary_px_tol = float(ab_cfg.get("stationary_px_tolerance", 40.0))
        self.owner_proximity_px = float(ab_cfg.get("owner_proximity_px", 140.0))
        self.unattended_seconds = float(ab_cfg.get("unattended_seconds", 15.0))
        self.abandoned_risk = str(ab_cfg.get("risk", "Warning"))
        self.missed_frame_grace = int(ab_cfg.get("missed_frame_grace", 8))
        self.anchor_hold_seconds = float(ab_cfg.get("anchor_hold_seconds", 15.0))

        self.hazard_conf_min = float(config.get("models", {}).get("hazard_conf", 0.25))
        self.cooldown_sec = float(config.get("alert_cooldown_seconds", 10.0))

        self._item_states: dict[int, _ItemState] = {}
        self._next_anon_id: int = -1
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

    def _match_existing_anchor(self, center: tuple[float, float], tol_multiplier: float = 1.5) -> int | None:
        best_id: int | None = None
        best_dist = self.stationary_px_tol * tol_multiplier
        for state_id, state in self._item_states.items():
            dist = self._distance(center, state.anchor_center)
            if dist <= best_dist:
                best_dist = dist
                best_id = state_id
        return best_id

    def evaluate(
        self,
        detections: list[Detection],
        timestamp_sec: float,
        disable_roi: bool | None = None,
    ) -> tuple[list[AlertEvent], str]:
        alerts: list[AlertEvent] = []
        persons = [d for d in detections if d.label.lower() == "person"]
        skip_roi = self.disable_roi if disable_roi is None else bool(disable_roi)

        # 1. Restricted-zone intrusion
        if not skip_roi and self.rois:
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
                                    details={
                                        "roi": roi_name,
                                        "foot_point": [round(foot[0], 1), round(foot[1], 1)],
                                    },
                                )
                            )

        # 2. Weapon / hazard detection
        for det in detections:
            lbl = det.label.lower()
            is_hazard = lbl in WEAPON_LABELS or (
                det.source == "hazard" and lbl not in {"person", "backpack", "handbag", "suitcase"}
            )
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

        # 3. Unattended / abandoned objects (with time-based anchor hold)
        matched_state_ids: set[int] = set()
        for det in detections:
            lbl = det.label.lower()
            if lbl not in self.abandoned_classes:
                continue

            center = det.center
            state_id: int | None = None

            if det.track_id is not None and det.track_id in self._item_states:
                state_id = det.track_id
            else:
                anchor_match = self._match_existing_anchor(center)
                if anchor_match is not None and anchor_match not in matched_state_ids:
                    if det.track_id is not None and det.track_id not in self._item_states:
                        self._item_states[det.track_id] = self._item_states.pop(anchor_match)
                        state_id = det.track_id
                    else:
                        state_id = anchor_match
                elif det.track_id is not None:
                    state_id = det.track_id
                else:
                    state_id = self._next_anon_id
                    self._next_anon_id -= 1

            matched_state_ids.add(state_id)
            state = self._item_states.get(state_id)
            if state is None:
                self._item_states[state_id] = _ItemState(
                    anchor_center=center,
                    stationary_since_sec=timestamp_sec,
                    last_seen_sec=timestamp_sec,
                    missed_frames=0,
                    label=det.label,
                )
                continue

            gap_sec = max(0.0, timestamp_sec - state.last_seen_sec)
            state.missed_frames = 0
            state.last_seen_sec = timestamp_sec
            state.label = det.label

            moved = self._distance(center, state.anchor_center)
            if moved > self.stationary_px_tol and gap_sec <= 2.0:
                state.anchor_center = center
                state.stationary_since_sec = timestamp_sec
                state.unattended_since_sec = None
                continue

            nearest_person_dist = min(
                (self._distance(center, p.center) for p in persons),
                default=float("inf"),
            )
            has_nearby_owner = nearest_person_dist <= self.owner_proximity_px

            if has_nearby_owner:
                if state.unattended_since_sec is None:
                    state.stationary_since_sec = timestamp_sec
            else:
                if state.unattended_since_sec is None:
                    state.unattended_since_sec = state.stationary_since_sec
                elapsed = timestamp_sec - state.unattended_since_sec
                if elapsed >= self.unattended_seconds:
                    key = f"abandoned:item:id:{state_id}"
                    if self._allow_alert(key, timestamp_sec):
                        alerts.append(
                            AlertEvent(
                                alert_type="abandoned_item",
                                risk_level=self.abandoned_risk,
                                label=det.label,
                                confidence=det.confidence,
                                track_id=det.track_id,
                                cooldown_key=key,
                                details={
                                    "unattended_sec": round(elapsed, 1),
                                    "nearest_person_px": (
                                        None
                                        if math.isinf(nearest_person_dist)
                                        else round(nearest_person_dist, 1)
                                    ),
                                },
                            )
                        )

        for stale_id in list(self._item_states.keys()):
            if stale_id not in matched_state_ids:
                stale_state = self._item_states[stale_id]
                stale_state.missed_frames += 1
                time_since_seen = timestamp_sec - stale_state.last_seen_sec
                if (
                    stale_state.missed_frames > self.missed_frame_grace
                    and time_since_seen > self.anchor_hold_seconds
                ):
                    del self._item_states[stale_id]

        frame_risk = "Normal"
        for alert in alerts:
            if RISK_ORDER.get(alert.risk_level, 0) > RISK_ORDER.get(frame_risk, 0):
                frame_risk = alert.risk_level

        return alerts, frame_risk