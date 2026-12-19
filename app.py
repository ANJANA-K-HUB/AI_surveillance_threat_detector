from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import streamlit as st

from src.pipeline import load_config, run_video_pipeline


PRESET_ROIS: dict[str, list[dict[str, Any]]] = {
    "Restricted Entry": [
        {
            "name": "Restricted Area",
            "polygon": [[100, 100], [500, 100], [500, 400], [100, 400]],
            "risk": "Critical",
        }
    ],
    "Bag Watch": [
        {
            "name": "Lobby Watch Zone",
            "polygon": [[80, 120], [560, 120], [560, 430], [80, 430]],
            "risk": "Warning",
        }
    ],
    "Full Check": [
        {
            "name": "Main Gate",
            "polygon": [[120, 90], [520, 90], [520, 410], [120, 410]],
            "risk": "Critical",
        }
    ],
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
        font-size: 2.75rem;
        font-weight: 800;
        line-height: 1.08;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0 auto 10px auto;
    }
    .soc-sub {
        font-size: 1.02rem;
        color: #cbd5e1;
        max-width: 760px;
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


base_cfg = load_config("configs/default_config.json")

if "sensitivity" not in st.session_state:
    st.session_state.sensitivity = float(base_cfg["models"]["person_conf"])
if "wait_sec" not in st.session_state:
    st.session_state.wait_sec = float(base_cfg["abandoned_item"]["unattended_seconds"])
if "gap_sec" not in st.session_state:
    st.session_state.gap_sec = float(base_cfg["alert_cooldown_seconds"])
if "preset_name" not in st.session_state:
    st.session_state.preset_name = "Restricted Entry"

with st.sidebar:
    st.markdown("### Check Settings")
    preset_name = st.selectbox(
        "Area Preset",
        options=list(PRESET_ROIS.keys()),
        key="preset_name",
    )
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

# Top KPI strip from latest run (or zeros before first run)
db_path = Path(base_cfg.get("output_dir", "outputs")) / "logs" / "alerts.db"
csv_path = Path(base_cfg.get("output_dir", "outputs")) / "logs" / "alerts.csv"
runs_df = _load_db_table(db_path, "SELECT * FROM runs ORDER BY id DESC")
alerts_df = _load_db_table(db_path, "SELECT * FROM alerts ORDER BY id DESC")

latest_run = runs_df.iloc[0] if not runs_df.empty else None
k1, k2, k3, k4 = st.columns(4)
_render_kpi(
    k1,
    "Frames Checked",
    int(latest_run["total_frames"]) if latest_run is not None else 0,
    f"Last clip: {latest_run['video_name']}" if latest_run is not None else "No clip checked yet",
)
_render_kpi(
    k2,
    "Playback Speed",
    f"{float(latest_run['avg_fps']):.1f} FPS" if latest_run is not None else "0.0 FPS",
    "Higher is smoother",
)
_render_kpi(
    k3,
    "Delay per Frame",
    f"{float(latest_run['avg_latency_ms']):.1f} ms" if latest_run is not None else "0.0 ms",
    "Average check time",
)
_render_kpi(
    k4,
    "Alerts Found",
    len(alerts_df) if not alerts_df.empty else 0,
    "Saved to report log",
)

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

run_btn = st.button("Start Safety Check", type="primary")

prog_bar = st.progress(0.0)
status_text = st.empty()
preview_slot = st.empty()

if run_btn:
    cfg = json.loads(json.dumps(base_cfg))
    cfg["models"]["person_conf"] = float(sensitivity)
    cfg["models"]["hazard_conf"] = max(float(sensitivity), float(base_cfg["models"]["hazard_conf"]))
    cfg["abandoned_item"]["unattended_seconds"] = float(wait_sec)
    cfg["alert_cooldown_seconds"] = float(gap_sec)
    cfg["rois"] = PRESET_ROIS[preset_name]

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

    def on_frame(frame_idx: int, total_est: int, annotated_bgr, alerts):
        denom = max(total_est, frame_idx, 1)
        prog_bar.progress(min(frame_idx / denom, 1.0))
        note = f" — {len(alerts)} alert(s) spotted" if alerts else ""
        status_text.info(f"Checking {display_name} (frame {frame_idx}){note}")
        if frame_idx % 5 == 0 or frame_idx == 1:
            rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            preview_slot.image(rgb, caption=f"Frame {frame_idx}", use_container_width=True)

    with st.spinner("Checking video for safety alerts..."):
        summary = run_video_pipeline(video_to_run, cfg, progress_callback=on_frame)

    if temp_path and temp_path.exists():
        temp_path.unlink(missing_ok=True)

    prog_bar.progress(1.0)
    status_text.success(f"Done checking {summary['video_name']} — {summary['alert_count']} alert(s) logged.")
    st.rerun()

# Simple-language results section
st.divider()
st.markdown("### Results & Saved Evidence")

runs_df = _load_db_table(db_path, "SELECT * FROM runs ORDER BY id DESC")
alerts_df = _load_db_table(db_path, "SELECT * FROM alerts ORDER BY id DESC")

tab_alerts, tab_snaps, tab_runs = st.tabs(["Alert List", "Saved Snapshots", "Run History"])

with tab_alerts:
    if alerts_df.empty:
        st.info("No safety alerts recorded yet.")
    else:
        friendly_df = alerts_df.copy()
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
    if alerts_df.empty:
        st.info("No snapshots saved yet.")
    else:
        snap_rows = alerts_df[alerts_df["snapshot_path"].notna() & (alerts_df["snapshot_path"] != "")].head(12)
        if snap_rows.empty:
            st.info("No snapshot images found.")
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