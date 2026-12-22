# AI Surveillance and Threat Detection System

A modular computer vision application built with **Python**, **OpenCV**, **Ultralytics YOLOv8**, and **Streamlit** that analyzes pre-recorded surveillance videos frame by frame to detect concrete security threats in real time—without using facial recognition or biometric identification.

---

## 1. Project Overview & Problem Statement

Continuous video monitoring across campuses, entrances, transit hubs, and commercial facilities is essential for early security response. However, manual monitoring often misses brief or subtle threats across multiple feeds.

This project solves that problem with a focused, reproducible pipeline that processes pre-recorded surveillance clips sequentially and flags three core threat scenarios:

1. **Restricted-Zone Intrusion (`roi_intrusion` — `Critical`):** Detects and tracks persons (`person`) entering user-defined polygonal Regions of Interest (ROIs).
2. **Weapon / Hazard Detection (`weapon_hazard` — `Critical`):** Uses a fine-tuned custom YOLOv8 model (`weapon_yolov8s_best.pt`) to detect `firearm` and `knife` threats above a tuned confidence threshold.
3. **Unattended / Abandoned Objects (`abandoned_item` — `Warning`):** Tracks stationary left-behind items (`backpack`, `handbag`, `suitcase`) that remain unattended without a nearby owner over a configured duration.

Every detected event assigns a risk level (`Normal`, `Warning`, `Critical`), displays live visual alerts on the video feed, saves event snapshots/annotated videos, and logs incidents persistently to both **CSV** and **SQLite**.

---

## 2. System Architecture

The repository is organized into clean, modular components so you can easily understand, debug, and extend each stage of the pipeline:

```text
ai_surveillance_threat_detector/
├── app.py                      # Main Streamlit web dashboard & user controls
├── configs/
│   └── default_config.json     # Model paths, confidence thresholds, ROIs, & rule settings
├── src/
│   ├── detector.py             # Dual-model inference (Base YOLOv8s + ByteTrack & Custom Weapon Model)
│   ├── rules.py                # Spatial-temporal rule engine (ROI, weapons, abandoned items, cooldowns)
│   ├── pipeline.py             # Frame-by-frame video processing, annotation, and output rendering
│   └── logger.py               # Persistent event logging to SQLite database and CSV reports
├── outputs/
│   └── videos/                 # Saved raw test clips and annotated output videos
├── weapon_yolov8s_best.pt      # Fine-tuned custom weapon weights (local / Google Drive backup; not tracked in Git)
├── requirements.txt            # Python package dependencies
└── README.md                   # Project documentation
```

### How the Dual-Model Pipeline Works

1. **Base Model + Persistent Tracking (`yolov8s.pt` + ByteTrack):**
   * Runs frame-by-frame tracking for `person`, `backpack`, `handbag`, and `suitcase`.
   * Maintains persistent `track_id`s so the system knows how long a specific bag has been stationary or which person crossed a restricted boundary.
   * **Important Design Choice:** `knife` and `scissors` are intentionally filtered out of the base model (`KEEP_BASE_LABELS` in `src/detector.py`) so they do not duplicate or conflict with the custom weapon model.
2. **Custom Hazard Model (`weapon_yolov8s_best.pt`):**
   * Fine-tuned for **25 epochs** on custom firearm/knife data with two classes: `0: firearm` and `1: knife`.
   * Runs directly on every frame to emit high-priority detections tagged with `source: "hazard"`.
3. **Rule Engine (`src/rules.py`):**
   * Evaluates detections using geometric and time-based logic:
     * **Point-in-Polygon Check:** Checks if a tracked person's `foot_point` falls inside any configured ROI polygon.
     * **Hazard Filtering:** Flags `firearm`, `knife`, `gun`, or `weapon` detections meeting `hazard_conf` as `Critical`.
     * **Abandoned-Item Anchor Hold:** Tracks stationary items using center-distance tolerance and nearest-person proximity, holding the timer across brief occlusions/missed frames.
     * **Alert Cooldown:** Prevents duplicate alert spam for the same threat within `alert_cooldown_seconds`.
4. **Logger (`src/logger.py`):**
   * Writes every triggered `AlertEvent` to SQLite (`alerts.db`) and allows one-click CSV report and database backup downloads directly from the Streamlit dashboard.

---

## 3. Model & Inference Configuration

The finalized v1 parameters are stored in `configs/default_config.json`:

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `base_model` | `yolov8s.pt` | Pretrained COCO model for person & bag tracking |
| `hazard_model` | `weapon_yolov8s_best.pt` | Custom fine-tuned model (`0: firearm`, `1: knife`) |
| `imgsz` | `640` | Input inference image resolution |
| `iou` | `0.50` | Intersection-over-Union threshold for NMS |
| `hazard_conf` | `0.25` | Finalized confidence threshold for weapon/hazard detection |
| `person_conf` | `0.45` | Minimum confidence threshold for person detection |
| `bag_conf` | `0.25` | Minimum confidence threshold for abandoned-item candidates |
| `tracker` | `bytetrack.yaml` | Multi-object tracker used for persistent IDs |

> **Where to get `weapon_yolov8s_best.pt`:** Because trained weight files are large, `weapon_yolov8s_best.pt` is excluded from Git via `.gitignore`. Download it from the project's **Google Drive backup** and place it in the **project root folder** (`ai_surveillance_threat_detector/weapon_yolov8s_best.pt`). `src/detector.py` automatically resolves the path relative to the project root.

---

## 4. Step-by-Step Setup Guide (VS Code / Windows PowerShell)

### Prerequisites
* Python 3.10+ installed
* Git installed
* `weapon_yolov8s_best.pt` placed in the project root directory

### Installation & Running

1. **Clone the repository:**
   ```powershell
   git clone <repository-url>
   cd ai_surveillance_threat_detector
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Verify model placement:**
   Ensure `weapon_yolov8s_best.pt` is sitting in the root folder alongside `app.py` and `requirements.txt`.

5. **Launch the Streamlit dashboard:**
   ```powershell
   streamlit run app.py
   ```

6. **Using the app:**
   * Upload a pre-recorded surveillance video (`.mp4`, `.avi`, etc.) from the dashboard.
   * Adjust detection sensitivity, left-behind wait time, repeat alert gap, or ROI presets in the sidebar.
   * Watch live annotated frames with risk banners (`Normal`, `Warning`, `Critical`).
   * Use the export buttons to download the **CSV Report** or **SQLite Database Backup**.

---

## 5. Verified Evaluation & Test Runs

All core threat scenarios were tested end-to-end inside the Streamlit dashboard and verified against the exported CSV/SQLite logs.

| Run / Clip | Scenario | Observed Last Frame / Time (CSV) | Total Frames | Duration (s) | Video FPS | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `run8_tmp2g8ixut7_annotated.mp4` | Restricted-zone intrusion | — | 1173 | 39.10 | 30.00 | Confirmed `roi_intrusion` (`Critical`) |
| `run27_bagwatch1_annotated.mp4` | Abandoned item / ROI | Frame 861 @ 28.729s | 1088 | 36.30 | 29.97 | Confirmed `abandoned_item` (`Warning`) & `roi_intrusion` |
| `run30_tmpbl9nz4aw_annotated.mp4` | Knife (pre-fix baseline) | Frame 288 @ 14.367s | 288 | 14.37 | 20.05 | Base tracker run prior to duplicate filtering |
| `run31_tmpnhfrnhjl_annotated.mp4` | Firearm (`hazard`) | Frame 33 @ 1.375s | 240 | 10.00 | 24.00 | Confirmed `firearm` (`source: "hazard"`, `Critical`) |
| `run32_tmp3h0d556a_annotated` | Knife + firearm (`hazard`) | Frame 218 @ 10.875s | — | — | — | Confirmed both `knife` & `firearm` with `source: "hazard"` (~3.3 FPS UI banner) |

---

## 6. Known Limitations & Privacy Notice

* **Privacy by Design:** This system performs threat/object detection and anonymous tracking IDs only—no facial recognition, identity storage, or biometric profiling is implemented.
* **Blade False Positives:** Because the v1 custom model was trained for 25 epochs, everyday kitchen blades/cleavers can trigger `Critical` `knife` alerts.
* **Label Overlap:** When a tracked person holds a weapon near the top edge of the person bounding box, text labels may slightly overlap on the rendered frame.
* **Offline Video Scope:** The current v1 baseline processes pre-recorded video clips sequentially; live RTSP/CCTV streams are outside v1 scope.

---

## 7. Future Enhancements (v1.1 / v2 Roadmap)

* Expand the custom weapon dataset with hard-negative examples (e.g., cooking utensils, tools) to reduce false positives on non-weapon blades.
* Add solid label background pills or vertical offsets in `src/pipeline.py` to prevent overlapping bounding-box text.
* Integrate live webcam and CCTV/RTSP stream ingestion.
* Add automated SMS, email, or webhook notifications for `Critical` alerts.
* Optimize inference speed for edge hardware deployment (e.g., ONNX/TensorRT export).


