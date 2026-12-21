from __future__ import annotations

import json
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import streamlit as st

from src.pipeline import load_config, run_video_pipeline


PRESET_CONFIGS: dict[str, dict[str, Any]] = {
    "Restricted Entry": {
        "disable_roi": False,
        "rois": [
            {
                "name": "Restricted Area",
                "polygon": [[100, 100], [500, 100], [500, 400], [100, 400]],
                "risk": "Critical",
            }
        ],
    },
    "Bag Watch": {
        "disable_roi": True,
        "rois": [],
    },
    "Full Check": {
        "disable_roi": False,
        "rois": [
            {
                "name": "Main Gate",
                "polygon": [[120, 90], [520, 90], [520, 410], [120, 410]],
                "risk": "Critical",
            }
        ],
    },
}

ALERT_LABELS = {
    "roi_intrusion": "Entered Restricted Area",
    "weapon_hazard": "Danger Object",
    "abandoned_item": "Left-Behind Item",
}

RISK_LABELS = {
    "Normal": "Safe",
    "Warning": "Warning",
    "Critical": "Urgent",
}


st.set_page_config(
    page_title="AI Surveillance and Threat Detection System",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 2.8rem; padding-bottom: 2.2rem; max-width: 1320px; }
    .soc-hero {
        text-align: center;
        padding: 28px 28px 24px 28px;
        border-radius: 18px;
        background:
            radial-gradient(circle at 50% 0%, rgba(59, 130, 246, 0.22), transparent 62%),
            linear-gradient(180deg, #101b30 0%, #0b1322 100%);
        border: 1px solid #263c63;
        margin-bottom: 22px;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    }
    .soc-kicker {
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #60a5fa;
        margin: 0 0 8px 0;
    }
    .soc-title {
        font-size: 2.35rem;
        font-weight: 800;
        line-height: 1.1;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0 auto 10px auto;
    }
    .soc-sub {
        font-size: 1.02rem;
        color: #cbd5e1;
        max-width: 780px;
        margin: 0 auto 14px auto;
    }
    .status-pill {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        background: rgba(34, 197, 94, 0.14);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.38);
    }
    .kpi-card {
        background: linear-gradient(180deg, #111d33 0%, #0d1626 100%);
        border: 1px solid #213557;
        border-radius: 14px;
        padding: 16px 18px;
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #93a9c7;
    }
    .kpi-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #f8fafc;
        margin-top: 6px;
    }
    .kpi-note {
        font-size: 0.82rem;
        color: #7b90ad;
        margin-top: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="soc-hero">
        <p class="soc-kicker">Computer Vision Security Monitor</p>
        <h1 class="soc-title">AI Surveillance and Threat Detection System</h1>
        <p class="soc-sub">Checks recorded videos for people entering restricted zones, left-behind bags, and dangerous objects</p>
        <span class="status-pill">Privacy Mode On &bull; No Face Storage</span>
    </div>
    """,
    unsafe_allow_html=True,
)


def _load_db_table(db_path: Path, query: str, params: tuple[Any, ...] = ()) -> pd.DataFrame:
    if not db_path.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(db_path)
    try:
        return pd.read_sql_query(query, conn, params=params)
    finally:
        conn.close()


def _render_kpi(col, label: str, value: Any, note: str) -> None:
    col.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _extract_video_frame_rgb(video_path: Path) -> Any | None:
    if not video_path.exists():
        return None
    cap = cv2.VideoCapture(str(video_path))
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


base_cfg = load_config("configs/default_config.json")

for key, default_val in {
    "sensitivity": float(base_cfg["models"]["person_conf"]),
    "wait_sec": float(base_cfg["abandoned_item"]["unattended_seconds"]),
    "gap_sec": float(base_cfg["alert_cooldown_seconds"]),
    "preset_name": "Restricted Entry",
    "live_active": False,
    "live_frames": 0,
    "live_fps": 0.0,
    "live_latency": 0.0,
    "live_alerts": 0,
    "last_frame_t": None,
    "last_summary": None,
    "current_run_id": None,
    "show_all_runs": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default_val

with st.sidebar:
    st.markdown("### Check Settings")
    preset_name = st.selectbox(
        "Area Preset",
        options=list(PRESET_CONFIGS.keys()),
        key="preset_name",
    )
    if preset_name == "Bag Watch":
        st.caption("Zone-entry alerts are paused in Bag Watch so focus stays on left-behind items.")
    sensitivity = st.slider(
        "Detection Sensitivity",
        min_value=0.15,
        max_value=0.90,
        step=0.05,
        key="sensitivity",
        help="Higher means fewer false alarms; lower catches more objects.",
    )
    wait_sec = st.slider(
        "Left-Behind Wait Time (sec)",
        min_value=3.0,
        max_value=60.0,
        step=1.0,
        key="wait_sec",
        help="How long a bag must stay alone before showing a warning.",
    )
    gap_sec = st.slider(
        "Repeat Alert Gap (sec)",
        min_value=1.0,
        max_value=30.0,
        step=1.0,
        key="gap_sec",
        help="Minimum wait before logging the same alert again.",
    )

    if st.button("Reset Settings", use_container_width=True):
        st.session_state.preset_name = "Restricted Entry"
        st.session_state.sensitivity = float(base_cfg["models"]["person_conf"])
        st.session_state.wait_sec = float(base_cfg["abandoned_item"]["unattended_seconds"])
        st.session_state.gap_sec = float(base_cfg["alert_cooldown_seconds"])
        st.rerun()


def _draw_kpi_row(container, frames: int, fps: float, latency_ms: float, alerts: int, note: str) -> None:
    with container.container():
        k1, k2, k3, k4 = st.columns(4)
        speed_note = "Live during check" if st.session_state.live_active else "Run average"
        _render_kpi(k1, "Frames Checked", frames, note)
        _render_kpi(k2, "Playback Speed", f"{fps:.1f} FPS", speed_note)
        _render_kpi(k3, "Delay per Frame", f"{latency_ms:.1f} ms", "Average check time")
        _render_kpi(k4, "Alerts Found", alerts, "This check only")


kpi_slot = st.empty()
if st.session_state.last_summary is not None:
    s = st.session_state.last_summary
    _draw_kpi_row(
        kpi_slot,
        s["total_frames"],
        s["avg_fps"],
        s["avg_latency_ms"],
        s["alert_count"],
        f"Clip: {s['video_name']}",
    )
else:
    _draw_kpi_row(kpi_slot, 0, 0.0, 0.0, 0, "Ready — start a check")

st.markdown("")

# Video selection
left_vid, right_vid = st.columns([1.3, 1])
with left_vid:
    uploaded_file = st.file_uploader("Upload a video clip", type=["mp4", "avi", "mov", "mkv"])
with right_vid:
    local_videos = sorted(
        [str(p) for p in Path("outputs/videos").glob("*.mp4") if "_annotated" not in p.name]
    )
    selected_local = st.selectbox("Or pick a sample clip", [""] + local_videos)

btn_run, btn_clear = st.columns([1, 0.35])
run_btn = btn_run.button("Start Safety Check", type="primary")
if btn_clear.button("Clear View", use_container_width=True):
    st.session_state.last_summary = None
    st.session_state.current_run_id = None
    st.session_state.show_all_runs = False
    st.session_state.live_frames = 0
    st.session_state.live_fps = 0.0
    st.session_state.live_latency = 0.0
    st.session_state.live_alerts = 0
    st.rerun()

prog_bar = st.progress(0.0)
status_text = st.empty()

if run_btn:
    preset_cfg = PRESET_CONFIGS[preset_name]
    cfg = json.loads(json.dumps(base_cfg))
    cfg["models"]["person_conf"] = float(sensitivity)
    cfg["models"]["hazard_conf"] = max(float(sensitivity), float(base_cfg["models"]["hazard_conf"]))
    cfg["abandoned_item"]["unattended_seconds"] = float(wait_sec)
    cfg["alert_cooldown_seconds"] = float(gap_sec)
    cfg["rois"] = preset_cfg["rois"]
    cfg["disable_roi"] = preset_cfg["disable_roi"]

    temp_path: Path | None = None
    if uploaded_file is not None:
        suffix = Path(uploaded_file.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getbuffer())
            temp_path = Path(tmp.name)
        video_to_run = temp_path
        display_name = uploaded_file.name
    elif selected_local:
        video_to_run = Path(selected_local)
        display_name = video_to_run.name
    else:
        st.warning("Please upload a video clip or pick a sample clip first.")
        st.stop()

    st.session_state.live_active = True
    st.session_state.live_frames = 0
    st.session_state.live_fps = 0.0
    st.session_state.live_latency = 0.0
    st.session_state.live_alerts = 0
    st.session_state.last_frame_t = time.perf_counter()

    def on_frame(frame_idx: int, total_est: int, annotated_bgr, alerts):
        now = time.perf_counter()
        prev_t = st.session_state.last_frame_t or now
        dt_ms = max((now - prev_t) * 1000.0, 1e-3) if frame_idx > 1 else 0.0
        st.session_state.last_frame_t = now

        st.session_state.live_frames = frame_idx
        st.session_state.live_alerts += len(alerts)
        if dt_ms > 0:
            st.session_state.live_latency = dt_ms
            st.session_state.live_fps = 1000.0 / dt_ms

        _draw_kpi_row(
            kpi_slot,
            st.session_state.live_frames,
            st.session_state.live_fps,
            st.session_state.live_latency,
            st.session_state.live_alerts,
            f"Checking: {display_name}",
        )

        denom = max(total_est, frame_idx, 1)
        prog_bar.progress(min(frame_idx / denom, 1.0))
        note = f" — {len(alerts)} alert(s) spotted" if alerts else ""
        status_text.info(f"Checking {display_name} (frame {frame_idx}){note}")

    try:
        with st.spinner("Checking video for safety alerts..."):
            summary = run_video_pipeline(video_to_run, cfg, progress_callback=on_frame)
    finally:
        st.session_state.live_active = False
        if temp_path and temp_path.exists():
            temp_path.unlink(missing_ok=True)

    st.session_state.last_summary = summary
    st.session_state.current_run_id = summary.get("run_id")
    st.session_state.show_all_runs = False
    _draw_kpi_row(
        kpi_slot,
        summary["total_frames"],
        summary["avg_fps"],
        summary["avg_latency_ms"],
        summary["alert_count"],
        f"Clip: {summary['video_name']}",
    )
    prog_bar.progress(1.0)
    status_text.success(f"Done checking {summary['video_name']} — {summary['alert_count']} alert(s) logged.")

# Simple-language results section
st.divider()
hdr_left, hdr_right = st.columns([2.2, 1])
with hdr_left:
    st.markdown("### Results & Saved Evidence")
with hdr_right:
    show_all_runs = st.toggle(
        "Show All Past Runs",
        key="show_all_runs",
        help="Off shows only the latest check; on shows every run saved in the database.",
    )

db_path = Path(base_cfg.get("output_dir", "outputs")) / "logs" / "alerts.db"
csv_path = Path(base_cfg.get("output_dir", "outputs")) / "logs" / "alerts.csv"
runs_df = _load_db_table(db_path, "SELECT * FROM runs ORDER BY id DESC")
alerts_df = _load_db_table(db_path, "SELECT * FROM alerts ORDER BY id DESC")

active_run_id = st.session_state.current_run_id
if not show_all_runs and not alerts_df.empty:
    if active_run_id is not None:
        scoped_alerts_df = alerts_df[alerts_df["run_id"] == active_run_id].copy()
    else:
        scoped_alerts_df = alerts_df.iloc[0:0].copy()
else:
    scoped_alerts_df = alerts_df.copy()

tab_alerts, tab_snaps, tab_runs = st.tabs(["Alert List", "Saved Snapshots", "Run History"])

with tab_alerts:
    if scoped_alerts_df.empty:
        if not show_all_runs and active_run_id is None:
            st.info("Start a safety check to view alerts for the current run, or toggle Show All Past Runs.")
        else:
            st.info("No safety alerts recorded for this view.")
    else:
        friendly_df = scoped_alerts_df.copy()
        friendly_df["What Happened"] = friendly_df["alert_type"].map(lambda x: ALERT_LABELS.get(x, x))
        friendly_df["Severity"] = friendly_df["risk_level"].map(lambda x: RISK_LABELS.get(x, x))
        friendly_df["Object"] = friendly_df["label"]
        friendly_df["Time (sec)"] = friendly_df["timestamp_sec"]
        friendly_df["Clip"] = friendly_df["video_name"]

        severity_options = sorted(friendly_df["Severity"].dropna().unique().tolist())
        chosen = st.multiselect("Show severity levels", options=severity_options, default=severity_options)
        view_df = friendly_df[friendly_df["Severity"].isin(chosen)] if chosen else friendly_df

        cols_to_show = ["Clip", "Time (sec)", "What Happened", "Severity", "Object", "confidence", "snapshot_path"]
        st.dataframe(view_df[cols_to_show], use_container_width=True)

with tab_snaps:
    last_summary = st.session_state.last_summary
    if last_summary and last_summary.get("output_video"):
        out_vid = Path(str(last_summary["output_video"]))
        sample_rgb = _extract_video_frame_rgb(out_vid)
        if sample_rgb is not None:
            st.caption(f"Annotated video preview: {out_vid.name}")
            st.image(sample_rgb, caption=f"Sample frame from {last_summary['video_name']}", use_container_width=True)
            st.divider()

    if scoped_alerts_df.empty:
        if not show_all_runs and active_run_id is None:
            st.info("Start a safety check to view snapshots for the current run, or toggle Show All Past Runs.")
        else:
            st.info("No alert snapshots saved for this view.")
    else:
        snap_rows = scoped_alerts_df[
            scoped_alerts_df["snapshot_path"].notna() & (scoped_alerts_df["snapshot_path"] != "")
        ].head(12)
        if snap_rows.empty:
            st.info("No alert snapshot images found.")
        else:
            cols = st.columns(3)
            for idx, (_, row) in enumerate(snap_rows.iterrows()):
                p = Path(str(row["snapshot_path"]))
                if p.exists():
                    what = ALERT_LABELS.get(row["alert_type"], row["alert_type"])
                    sev = RISK_LABELS.get(row["risk_level"], row["risk_level"])
                    with cols[idx % 3]:
                        st.image(
                            str(p),
                            caption=f"{what} ({sev}) at {row['timestamp_sec']}s",
                            use_container_width=True,
                        )

with tab_runs:
    if runs_df.empty:
        st.info("No video checks recorded yet.")
    else:
        run_view = runs_df.rename(
            columns={
                "video_name": "Clip",
                "total_frames": "Frames Checked",
                "avg_fps": "Avg FPS",
                "avg_latency_ms": "Avg Delay (ms)",
                "alert_count": "Alerts",
                "status": "Status",
            }
        )
        st.dataframe(
            run_view[["id", "Clip", "Frames Checked", "Avg FPS", "Avg Delay (ms)", "Alerts", "Status"]],
            use_container_width=True,
        )

dl1, dl2 = st.columns(2)
if csv_path.exists():
    dl1.download_button(
        "Download Report (CSV)",
        data=csv_path.read_bytes(),
        file_name="safety_alerts.csv",
        mime="text/csv",
    )
if db_path.exists():
    dl2.download_button(
        "Download Database Backup",
        data=db_path.read_bytes(),
        file_name="alerts.db",
        mime="application/octet-stream",
    )