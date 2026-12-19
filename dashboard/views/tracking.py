"""Object Tracking — Track continuity, directions, and image-plane trajectories."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from crossguard.demo import DemoFrame, DemoRunner
from demo_controls import render_demo_walkthrough_bar
from ui_services import get_cached_detections_df
from ui_theme import render_badge, render_html, render_ops_table
from ui_visuals import render_track_continuity_svg, render_track_trajectory_svg


def render_tracking(
    *,
    demo_mode: bool,
    runner: DemoRunner | None,
    scenario: str,
    step: int,
    frame: DemoFrame | None,
    current_m1_result,
) -> None:
    if demo_mode:
        render_demo_walkthrough_bar(runner=runner, scenario=scenario, step=step, frame=frame)
        render_html(
            f'<div style="margin-bottom:8px;">{render_badge("SIMULATED TRACKS — NOT REAL BYTETRACK OUTPUT", tone="amber", icon="⚠")}</div>'
        )
        if frame is None:
            st.info("No active demo frame.")
            return
        rows = [
            {
                "track_id": 101,
                "object_class": "person (simulated)",
                "direction": "CROSSING" if frame.pedestrian_state == "CROSSING" else frame.pedestrian_state,
                "observations": "Deterministic step",
                "missed_frames": 0,
                "continuity": "N/A (synthetic)" if "CAMERA FAILURE" not in frame.health else "LOST",
                "observed_speed": "N/A",
                "eta": "N/A",
                "last_observation": f"Demo step {frame.step}",
            },
            {
                "track_id": 202,
                "object_class": "car (simulated)",
                "direction": frame.vehicle_state.upper(),
                "observations": getattr(frame.speed_estimate, "sample_count", 0),
                "missed_frames": 0 if "TRACKING DEGRADED" not in frame.health else 1,
                "continuity": "DEGRADED" if "TRACKING DEGRADED" in frame.health else ("LOST" if "CAMERA FAILURE" in frame.health else "CONTINUOUS (SIM)"),
                "observed_speed": f"{frame.speed_kmh:.1f} km/h" if frame.speed_kmh is not None else "UNKNOWN",
                "eta": f"{frame.eta_seconds:.2f} s" if frame.eta_seconds is not None else "N/A",
                "last_observation": f"Demo step {frame.step}",
            },
        ]
        render_ops_table(rows)
        st.caption(
            "In Demo Simulation, synthetic tracks 101 and 202 feed M3–M5 components. Switch to Recorded Video mode in the sidebar to inspect actual ByteTrack trajectories."
        )
        return

    # --- Recorded-Video Mode (Strictly Real ByteTrack Output, Never Synthetic) ---
    if current_m1_result is None:
        render_html(
            """
            <div class="cg-panel" style="padding:26px;text-align:center;">
              <div style="font-size:1.0rem;font-weight:700;color:#E2E8F0;margin-bottom:6px;">No Recorded Tracking Data Available</div>
              <div style="font-size:0.84rem;color:#94A3B8;max-width:520px;margin:0 auto;line-height:1.45;">
                Process a recorded <code>.mp4</code> or <code>.avi</code> file on the <strong>Live Monitoring</strong> page to inspect
                actual ByteTrack IDs, class associations, directions, continuity, and image-plane trajectories.
                Synthetic tracking statistics are never generated in recorded-video mode.
              </div>
            </div>
            """
        )
        return

    tracks_dict = current_m1_result.tracks or {}
    df_det = get_cached_detections_df(current_m1_result.detections_csv)

    if not tracks_dict:
        st.info("The processed video produced 0 tracked object IDs.")
        return

    class_by_id: dict[int, str] = {}
    last_ts_by_id: dict[int, float] = {}
    if df_det is not None and not df_det.empty:
        for tid, grp in df_det.groupby("track_id"):
            mode_series = grp["class_name"].mode()
            class_by_id[int(tid)] = str(mode_series.iloc[0]) if not mode_series.empty else "UNKNOWN"
            last_ts_by_id[int(tid)] = float(grp["timestamp"].max())

    rows = []
    for tid_str, meta in tracks_dict.items():
        tid = int(tid_str)
        obs = int(meta.get("observations", 0))
        missed = int(meta.get("missed_frames", 0))
        last_frame = int(meta.get("last_seen_frame", 0))
        denom = obs + missed
        continuity_pct = f"{(obs / denom) * 100.0:.1f}%" if denom > 0 else "N/A"
        last_ts = last_ts_by_id.get(tid)
        rows.append(
            {
                "track_id": tid,
                "object_class": class_by_id.get(tid, "UNKNOWN"),
                "direction": meta.get("direction", "UNKNOWN"),
                "observations": obs,
                "missed_frames": missed,
                "continuity": continuity_pct,
                "observed_speed": "N/A (uncalibrated)",
                "eta": "N/A (uncalibrated)",
                "last_seen_frame": last_frame,
                "last_observation_s": round(last_ts, 3) if last_ts is not None else "N/A",
            }
        )
    tracks_df = pd.DataFrame(rows)

    f1, f2, f3 = st.columns([1.2, 1.2, 2.0])
    cls_opts = ["All"] + sorted(tracks_df["object_class"].unique().tolist())
    sel_cls = f1.selectbox("Object Class", cls_opts, key="trk_cls_filter")
    dir_opts = ["All"] + sorted(tracks_df["direction"].unique().tolist())
    sel_dir = f2.selectbox("Direction", dir_opts, key="trk_dir_filter")
    f3.caption(
        f"Showing real ByteTrack outputs: {len(tracks_df):,} unique IDs across {int(current_m1_result.total_frames):,} processed frames."
    )

    filtered_tracks = tracks_df
    if sel_cls != "All":
        filtered_tracks = filtered_tracks[filtered_tracks["object_class"] == sel_cls]
    if sel_dir != "All":
        filtered_tracks = filtered_tracks[filtered_tracks["direction"] == sel_dir]

    render_ops_table(filtered_tracks)

    # Prominent Trajectory & Continuity Visualizations
    c1, c2 = st.columns([1.25, 1.0], gap="medium")
    with c1:
        render_html('<div class="cg-sec-hdr"><span>Image-Plane Trajectory Visualization</span></div>')
        if df_det is not None and not df_det.empty and not filtered_tracks.empty:
            sel_tid = st.selectbox(
                "Inspect Track ID Path (px)",
                filtered_tracks["track_id"].tolist(),
                key="trk_path_tid",
            )
            render_html(render_track_trajectory_svg(df_det, int(sel_tid)))
            st.caption("Image-pixel center trajectory across frames. Speed/ETA remain N/A without calibrated homography.")
        else:
            st.info("Per-frame coordinates unavailable for trajectory plotting.")

    with c2:
        render_html('<div class="cg-sec-hdr"><span>Track Observations vs Missed Frames</span></div>')
        if not filtered_tracks.empty:
            render_html(render_track_continuity_svg(filtered_tracks))
        else:
            st.info("No tracks match the current filter.")
