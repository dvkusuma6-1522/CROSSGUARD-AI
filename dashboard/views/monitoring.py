"""Live Monitoring — Large video viewport with compact top toolbar and M1 telemetry."""
from __future__ import annotations

import hashlib
import html
from pathlib import Path

import streamlit as st

from crossguard.dashboard_state import (
    has_inference_failure,
    mark_inference_failed,
    mark_inference_succeeded,
)
from ui_services import (
    get_cached_detections_df,
    list_workspace_files,
    run_m1_video_pipeline,
)
from ui_theme import render_badge, render_html, render_ops_table, status_icon, status_tone


def render_monitoring(*, demo_mode: bool, inference_enabled: bool = True) -> tuple[object, tuple | None]:
    if demo_mode:
        st.info(
            "Demo Simulation is active. Switch operating mode to Recorded Video in the sidebar to run CPU YOLOv8 + ByteTrack on `.mp4` / `.avi` files."
        )

    current_result = st.session_state.get("recorded_m1_result")
    current_key = st.session_state.get("recorded_m1_key")

    # --- Compact Top Configuration Toolbar ---
    with st.container():
        render_html('<div class="cg-sec-hdr"><span>Video Input & M1 Pipeline Toolbar</span></div>')
        workspace_clips = list_workspace_files("data/videos", (".mp4", ".avi"))
        t1, t2, t3, t4, t5 = st.columns([2.2, 1.1, 0.9, 1.0, 0.8], gap="small")

        video_bytes: bytes | None = None
        video_name: str | None = None
        with t1:
            if workspace_clips:
                src_choice = st.radio(
                    "Source",
                    ["Upload", "Workspace"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="mon_src_mode",
                )
            else:
                src_choice = "Upload"

            if src_choice == "Upload":
                uploaded = st.file_uploader(
                    "Recorded Video (.mp4 / .avi)",
                    type=["mp4", "avi"],
                    key="monitoring_uploader",
                    label_visibility="collapsed",
                )
                if uploaded is not None:
                    video_bytes = bytes(uploaded.getbuffer())
                    video_name = uploaded.name
            else:
                selected_path = st.selectbox(
                    "Workspace Clip",
                    workspace_clips,
                    format_func=lambda p: p.name,
                    label_visibility="collapsed",
                )
                if selected_path is not None:
                    try:
                        video_bytes = selected_path.read_bytes()
                        video_name = selected_path.name
                    except OSError as exc:
                        st.error(f"Could not read selected video '{selected_path.name}': {exc}")

        with t2:
            model_presets = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "Custom..."]
            preset_choice = st.selectbox("YOLOv8 Model", model_presets, index=0)
            model_name = (
                st.text_input("Checkpoint path", value="yolov8n.pt", label_visibility="collapsed")
                if preset_choice == "Custom..."
                else preset_choice
            )

        with t3:
            image_size = st.selectbox("Image Size", [640, 960, 1280], index=0)

        input_error = None
        if video_name is not None:
            if Path(video_name).suffix.lower() not in {".mp4", ".avi"}:
                input_error = "Unsupported video format. Choose a readable .mp4 or .avi file."
            elif not video_bytes:
                input_error = "The selected video is empty. Choose a non-empty .mp4 or .avi file."
        if input_error:
            st.error(input_error)

        inference_key = None
        if video_bytes is not None and video_name is not None:
            sha = hashlib.sha256(video_bytes).hexdigest()
            inference_key = (sha, model_name, int(image_size))
            current_key = inference_key
            current_result = (
                st.session_state.get("recorded_m1_result")
                if st.session_state.get("recorded_m1_key") == inference_key
                else None
            )

        with t4:
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            start_clicked = st.button(
                "▶ Start Processing",
                type="primary",
                use_container_width=True,
                disabled=(video_bytes is None or demo_mode or not inference_enabled or input_error is not None),
                help="Runs existing M1 YOLOv8 + ByteTrack + VideoPipeline on CPU when local inference is enabled.",
            )
        with t5:
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            reset_clicked = st.button(
                "↺ Reset",
                use_container_width=True,
                disabled=(st.session_state.get("recorded_m1_result") is None),
            )

    if reset_clicked:
        if inference_key is not None:
            mark_inference_succeeded(st.session_state, inference_key)
        st.session_state.pop("recorded_m1_result", None)
        st.session_state.pop("recorded_m1_key", None)
        current_result = None
        st.rerun()

    if start_clicked and inference_enabled and video_bytes is not None and video_name is not None and inference_key is not None:
        st.session_state.pop("recorded_m1_result", None)
        st.session_state.pop("recorded_m1_key", None)
        mark_inference_failed(st.session_state, inference_key)
        st.session_state["m1_processing_active"] = True
        try:
            with st.spinner("Running YOLOv8 → ByteTrack → VideoPipeline on CPU…"):
                result = run_m1_video_pipeline(
                    video_bytes,
                    video_name,
                    Path("outputs"),
                    model_name,
                    int(image_size),
                )
            st.session_state["recorded_m1_result"] = result
            st.session_state["recorded_m1_key"] = inference_key
            mark_inference_succeeded(st.session_state, inference_key)
            current_result = result
            st.success("M1 recorded-video processing completed (raw detections & ByteTrack IDs).")
        except Exception as exc:
            current_result = None
            st.error(f"MODEL FAILURE / pipeline execution failed: {exc}")
        finally:
            st.session_state["m1_processing_active"] = False

    # --- Main Split: Dominant Video Viewport (Left 72%) + Status/Gates (Right 28%) ---
    view_col, side_col = st.columns([2.5, 1.0], gap="medium")

    failed = has_inference_failure(st.session_state, inference_key, demo_mode=demo_mode)
    if demo_mode:
        proc_status, proc_note = "NOT CONFIGURED", "Disabled while Demo Simulation is active."
    elif not inference_enabled:
        proc_status, proc_note = "LOCAL ONLY", "Recorded-video M1 inference is disabled in this deployment. Install the optional local inference dependencies and opt in to enable it."
    elif failed:
        proc_status, proc_note = "FAILURE", "Last run failed for this video/model/resolution."
    elif current_result is not None:
        proc_status, proc_note = "READY", "Annotated video and tracking outputs ready."
    elif video_bytes is not None:
        proc_status, proc_note = "UNKNOWN", "Clip loaded; press Start Processing."
    else:
        proc_status, proc_note = "NOT CONFIGURED", "Upload or select a .mp4/.avi clip."

    with view_col:
        render_html(
            f"""
            <div class="cg-viewport-bar">
              <span><strong>Video Monitoring Viewport</strong> · <span class="cg-mono">{html.escape(video_name or 'No file loaded')}</span></span>
              <span class="cg-mono">Model: {html.escape(model_name)} @ {image_size}px &nbsp;|&nbsp; Status: {html.escape(proc_status)}</span>
            </div>
            """
        )
        if video_bytes is not None and not inference_enabled:
            st.caption("Source preview only. Inference is not run in this deployment; hosted CPU inference can be slow and GPU acceleration is unavailable.")
        if current_result is not None:
            view_choice = st.radio(
                "Viewport Stream",
                ["Annotated M1 Output (Boxes + Track IDs + Direction)", "Original Source Video"],
                horizontal=True,
                disabled=(video_bytes is None),
                label_visibility="collapsed",
            )
            if view_choice.startswith("Annotated") or video_bytes is None:
                st.video(current_result.output_video)
            else:
                st.video(video_bytes)
        elif video_bytes is not None:
            st.video(video_bytes)
            st.caption(f"Loaded input preview: **{video_name}**. Press **Start Processing** to execute YOLOv8 + ByteTrack.")
        else:
            render_html(
                """
                <div class="cg-viewport-body" style="min-height:360px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:28px;">
                  <div style="font-size:1.05rem;font-weight:700;color:#E2E8F0;margin-bottom:8px;">Video Monitoring Viewport Ready</div>
                  <div style="font-size:0.84rem;color:#94A3B8;max-width:480px;line-height:1.5;">
                    Upload a recorded <code>.mp4</code> or <code>.avi</code> file in the toolbar above to run YOLOv8 detection,
                    ByteTrack association, and directional overlays.
                  </div>
                </div>
                """
            )

    with side_col:
        render_html(
            f"""
            <div class="cg-panel">
              <div class="cg-sec-hdr"><span>Processing Status</span>{render_badge(proc_status, tone=status_tone(proc_status), icon=status_icon(proc_status))}</div>
              <div style="font-size:0.80rem;color:#94A3B8;line-height:1.4;">{html.escape(proc_note)}</div>
            </div>
            <div class="cg-panel">
              <div class="cg-sec-hdr"><span>Ground-Plane Telemetry (M3–M5)</span><span class="cg-mono" style="font-size:0.70rem;color:#94A3B8;">UNCALIBRATED</span></div>
              <div class="cg-kv-grid">
                <div class="cg-kv"><div class="cg-kv-label">Vehicle Speed</div><div class="cg-kv-val">N/A</div><div class="cg-kv-sub">Calibration not linked</div></div>
                <div class="cg-kv"><div class="cg-kv-label">Vehicle ETA</div><div class="cg-kv-val">N/A</div><div class="cg-kv-sub">Distance path N/A</div></div>
                <div class="cg-kv"><div class="cg-kv-label">Pedestrian State</div><div class="cg-kv-val">UNKNOWN</div><div class="cg-kv-sub">No zone feed</div></div>
                <div class="cg-kv"><div class="cg-kv-label">Conflict Engine</div><div class="cg-kv-val">UNEVALUABLE</div><div class="cg-kv-sub">Prerequisites absent</div></div>
              </div>
            </div>
            """
        )

    # --- Below Video: Detection & Tracking Summary, Inspector, Exports ---
    if current_result is not None:
        render_html('<div class="cg-sec-hdr" style="margin-top:8px;"><span>Detection & Tracking Run Summary</span></div>')
        s1, s2, s3, s4, s5 = st.columns(5, gap="small")
        s1.metric("Frames", f"{current_result.total_frames:,}")
        s2.metric("Raw Detections", f"{current_result.total_detections:,}")
        s3.metric("Tracked Obs", f"{current_result.tracked_observations:,}")
        s4.metric("Unique Track IDs", f"{current_result.unique_tracking_ids:,}")
        s5.metric("Processing FPS", f"{current_result.processing_fps:.2f}")
        st.caption(
            f"Resolution: {current_result.frame_width}×{current_result.frame_height}px · "
            f"Source FPS: {current_result.video_fps:.2f} · Raw counts are not detection accuracy metrics."
        )

        df_det = get_cached_detections_df(current_result.detections_csv)
        if df_det is not None and not df_det.empty:
            with st.expander("Detection & Tracking Inspector (detections.csv)", expanded=False):
                f_col1, f_col2 = st.columns(2)
                classes = ["All"] + sorted(df_det["class_name"].dropna().unique().tolist())
                sel_cls = f_col1.selectbox("Filter Class", classes, key="mon_cls_filter")
                track_ids = ["All"] + [str(x) for x in sorted(df_det["track_id"].dropna().unique().tolist())]
                sel_tid = f_col2.selectbox("Filter Track ID", track_ids, key="mon_tid_filter")

                filtered = df_det
                if sel_cls != "All":
                    filtered = filtered[filtered["class_name"] == sel_cls]
                if sel_tid != "All":
                    filtered = filtered[filtered["track_id"].astype(str) == sel_tid]
                render_ops_table(filtered, max_rows=200)

        dl1, dl2 = st.columns(2)
        csv_path = Path(current_result.detections_csv)
        sum_path = Path(current_result.tracking_summary)
        if csv_path.is_file():
            dl1.download_button(
                "⬇ Export detections.csv",
                data=csv_path.read_bytes(),
                file_name="detections.csv",
                mime="text/csv",
                use_container_width=True,
            )
        if sum_path.is_file():
            dl2.download_button(
                "⬇ Export tracking_summary.json",
                data=sum_path.read_bytes(),
                file_name="tracking_summary.json",
                mime="application/json",
                use_container_width=True,
            )

    return current_result, current_key
