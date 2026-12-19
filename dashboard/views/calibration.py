"""Camera Calibration — M2 homography solver, overlay preview, warp, and coordinate tester."""
from __future__ import annotations

from datetime import datetime, timezone
import html
import json

import pandas as pd
import streamlit as st

from crossguard.calibration.homography import (
    calibration_from_dict,
    calibrate_camera,
    to_dict,
    transform_image_to_ground,
)
from crossguard.calibration.models import (
    CalibrationMetadata,
    CoordinateSpace,
    DistanceProvenance,
    Polygon,
)
from media_bridge import (
    decode_image_bytes_to_bgr,
    extract_video_first_frame_bgr,
    generate_synthetic_calibration_canvas,
    render_calibration_preview_rgb,
    render_ground_warp_rgb,
)
from ui_theme import render_badge, render_html, render_ops_table


def _blank_control_points_df(count: int = 4) -> pd.DataFrame:
    """Prepare empty input rows; never invent image or ground coordinates."""
    return pd.DataFrame([
        {"label": f"P{i + 1}", "x_px": None, "y_px": None, "x_m": None, "y_m": None}
        for i in range(count)
    ])


def render_calibration() -> None:
    calibration = st.session_state.get("active_calibration")
    cal_error = st.session_state.get("active_calibration_error")
    cal_frame_bgr = st.session_state.get("calibration_frame_bgr")
    cal_frame_source = st.session_state.get("calibration_frame_source", "None")

    if cal_error:
        status_label, status_tone_name, status_icon_char = "INVALID", "red", "⛔"
        status_desc = f"Calibration solver/validation rejected inputs: {cal_error}"
    elif calibration is not None:
        if calibration.metadata.distance_provenance is DistanceProvenance.APPROXIMATE:
            status_label, status_tone_name, status_icon_char = "APPROXIMATE", "amber", "⚠"
            status_desc = (
                "Calibration homography solved using APPROXIMATE distance references. "
                "Approximate calibration is never equivalent to measured site calibration."
            )
        else:
            status_label, status_tone_name, status_icon_char = "VALID", "green", "✓"
            status_desc = "Calibration homography solved using MEASURED ground references."
    else:
        status_label, status_tone_name, status_icon_char = "NO CALIBRATION CONFIGURED", "slate", "◌"
        status_desc = (
            "Required: a fixed-camera frame; at least four paired, non-collinear image and ground-plane points; "
            "measured ground distances; a valid calibration region; and reprojection-error assessment. "
            "Until these are supplied, measured speed and ETA are unavailable."
        )

    render_html(
        f"""
        <div class="cg-panel" style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;padding:10px 14px;">
          <div>
            <div style="font-size:0.74rem;font-weight:700;color:#94A3B8;">Calibration Status</div>
            <div style="font-size:0.84rem;color:#E2E8F0;margin-top:2px;">{html.escape(status_desc)}</div>
          </div>
          <div>{render_badge(status_label, tone=status_tone_name, icon=status_icon_char)}</div>
        </div>
        """
    )

    # --- Main Layout: Left (Image + Overlay + Point Input) | Right (Point Table + Quality + Region) ---
    left_col, right_col = st.columns([1.3, 1.0], gap="medium")

    with left_col:
        render_html('<div class="cg-sec-hdr"><span>1 · Calibration Image & Overlay Preview</span></div>')
        in_tab_img, in_tab_json = st.tabs(["Image / Video Frame", "Load Calibration JSON"])

        with in_tab_img:
            u1, u2 = st.columns(2)
            img_upload = u1.file_uploader(
                "Camera reference image (.png, .jpg)",
                type=["png", "jpg", "jpeg"],
                key="cal_img_upload",
            )
            vid_upload = u2.file_uploader(
                "Or extract Frame 0 (.mp4, .avi)",
                type=["mp4", "avi"],
                key="cal_vid_upload",
            )
            btn_col1, btn_col2 = st.columns(2)
            if img_upload is not None:
                try:
                    decoded = decode_image_bytes_to_bgr(bytes(img_upload.getbuffer()))
                    st.session_state["calibration_frame_bgr"] = decoded
                    st.session_state["calibration_frame_source"] = f"Uploaded image: {img_upload.name}"
                    cal_frame_bgr = decoded
                    cal_frame_source = st.session_state["calibration_frame_source"]
                except Exception as exc:
                    st.error(f"Could not decode calibration image: {exc}")
            elif vid_upload is not None:
                try:
                    suffix = ".avi" if vid_upload.name.lower().endswith(".avi") else ".mp4"
                    decoded = extract_video_first_frame_bgr(bytes(vid_upload.getbuffer()), suffix=suffix)
                    st.session_state["calibration_frame_bgr"] = decoded
                    st.session_state["calibration_frame_source"] = f"Video Frame 0: {vid_upload.name}"
                    cal_frame_bgr = decoded
                    cal_frame_source = st.session_state["calibration_frame_source"]
                except Exception as exc:
                    st.error(f"Could not extract frame from video: {exc}")

            if btn_col1.button("Load Test Grid Canvas", use_container_width=True, help="Loads a synthetic perspective grid for UI testing only."):
                canvas = generate_synthetic_calibration_canvas()
                st.session_state["calibration_frame_bgr"] = canvas
                st.session_state["calibration_frame_source"] = "Synthetic Test Canvas (not real camera)"
                st.session_state.pop("cal_points_df", None)
                st.rerun()

            if btn_col2.button("Clear Calibration", use_container_width=True, disabled=(calibration is None and cal_error is None)):
                st.session_state.pop("active_calibration", None)
                st.session_state.pop("active_calibration_error", None)
                st.rerun()

        with in_tab_json:
            json_upload = st.file_uploader("Upload M2 Calibration JSON", type=["json"], key="cal_json_upload")
            if json_upload is not None and st.button("Apply Uploaded Calibration JSON", type="primary", use_container_width=True):
                try:
                    raw = json.loads(bytes(json_upload.getbuffer()).decode("utf-8"))
                    loaded_cal = calibration_from_dict(raw)
                    st.session_state["active_calibration"] = loaded_cal
                    st.session_state.pop("active_calibration_error", None)
                    st.session_state["cal_points_df"] = pd.DataFrame(
                        [
                            {
                                "label": cp.label or f"P{i+1}",
                                "x_px": cp.image_xy[0],
                                "y_px": cp.image_xy[1],
                                "x_m": cp.ground_xy_m[0],
                                "y_m": cp.ground_xy_m[1],
                            }
                            for i, cp in enumerate(loaded_cal.control_points)
                        ]
                    )
                    st.rerun()
                except Exception as exc:
                    st.session_state["active_calibration_error"] = str(exc)
                    st.session_state.pop("active_calibration", None)
                    st.rerun()

        if cal_frame_bgr is not None:
            img_h, img_w = cal_frame_bgr.shape[:2]
            grid_step = st.slider("Ground-Plane Grid Spacing (m)", 1.0, 10.0, 5.0, 1.0)
            active_for_overlay = (
                calibration
                if (
                    calibration is not None
                    and (calibration.image_width, calibration.image_height) == (img_w, img_h)
                )
                else None
            )
            if calibration is not None and active_for_overlay is None:
                st.warning(
                    f"Loaded calibration dimensions ({calibration.image_width}×{calibration.image_height}) do not match preview frame ({img_w}×{img_h})."
                )

            ref_pts = ()
            if active_for_overlay is None and "cal_points_df" in st.session_state:
                df_pts = st.session_state["cal_points_df"].dropna(subset=["x_px", "y_px"])
                ref_pts = [(float(r["x_px"]), float(r["y_px"])) for _, r in df_pts.iterrows()]

            try:
                overlay_rgb = render_calibration_preview_rgb(
                    cal_frame_bgr,
                    calibration=active_for_overlay,
                    zones=active_for_overlay.zones if active_for_overlay else (),
                    grid_spacing_m=float(grid_step),
                    reference_points_px=ref_pts,
                )
                st.image(
                    overlay_rgb,
                    caption=f"{cal_frame_source} ({img_w}×{img_h}px) · Valid Region + Ground Grid + Zones",
                    width="stretch",
                )
            except Exception as exc:
                st.error(f"Overlay render error: {exc}")
        else:
            render_html(
                """
                <div class="cg-panel" style="min-height:240px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;">
                  <div style="font-size:0.96rem;font-weight:600;color:#E2E8F0;margin-bottom:6px;">No Calibration Frame Loaded</div>
                  <div style="font-size:0.82rem;color:#94A3B8;max-width:420px;">
                    Upload a camera reference image, extract Frame 0 from a video, or click <strong>Load Test Grid Canvas</strong> to begin point correspondence calibration.
                  </div>
                </div>
                """
            )

    with right_col:
        render_html('<div class="cg-sec-hdr"><span>2 · Control Points & Quality Diagnostics</span></div>')
        if calibration is not None:
            q = calibration.quality
            k1, k2, k3, k4 = st.columns(4, gap="small")
            k1.metric("Dimensions", f"{calibration.image_width}×{calibration.image_height}")
            k2.metric("Reproj RMSE", f"{q.reprojection_rmse_m:.4f} m")
            k3.metric("Max Error", f"{q.reprojection_max_error_m:.4f} m")
            k4.metric("Cond #", f"{q.condition_number:.2e}")

        if cal_frame_bgr is not None:
            img_h, img_w = cal_frame_bgr.shape[:2]
            if "cal_points_df" not in st.session_state:
                st.session_state["cal_points_df"] = _blank_control_points_df()

            pts_df = st.session_state["cal_points_df"].copy()
            cp_b1, cp_b2 = st.columns(2)
            if cp_b1.button("+ Add Point", use_container_width=True, key="cal_add_pt"):
                new_idx = len(pts_df) + 1
                pts_df = pd.concat(
                    [
                        pts_df,
                        pd.DataFrame([{"label": f"P{new_idx}", "x_px": None, "y_px": None, "x_m": None, "y_m": None}]),
                    ],
                    ignore_index=True,
                )
                st.session_state["cal_points_df"] = pts_df
                st.rerun()
            if cp_b2.button("− Remove Last", use_container_width=True, disabled=(len(pts_df) <= 4), key="cal_del_pt"):
                pts_df = pts_df.iloc[:-1].reset_index(drop=True)
                st.session_state["cal_points_df"] = pts_df
                st.rerun()

            updated_rows = []
            h_cols = st.columns([0.7, 1.0, 1.0, 1.0, 1.0])
            h_cols[0].caption("Label")
            h_cols[1].caption("X (px)")
            h_cols[2].caption("Y (px)")
            h_cols[3].caption("X (m)")
            h_cols[4].caption("Y (m)")
            for idx, row in pts_df.iterrows():
                r_cols = st.columns([0.7, 1.0, 1.0, 1.0, 1.0])
                lbl = r_cols[0].text_input(f"lbl_{idx}", value=str(row["label"]), label_visibility="collapsed", key=f"cp_lbl_{idx}")
                x_px = r_cols[1].number_input(f"xpx_{idx}", value=None if pd.isna(row["x_px"]) else float(row["x_px"]), min_value=0.0, max_value=float(max(1, img_w - 1)), step=1.0, label_visibility="collapsed", key=f"cp_xpx_{idx}")
                y_px = r_cols[2].number_input(f"ypx_{idx}", value=None if pd.isna(row["y_px"]) else float(row["y_px"]), min_value=0.0, max_value=float(max(1, img_h - 1)), step=1.0, label_visibility="collapsed", key=f"cp_ypx_{idx}")
                x_m = r_cols[3].number_input(f"xm_{idx}", value=None if pd.isna(row["x_m"]) else float(row["x_m"]), step=0.5, label_visibility="collapsed", key=f"cp_xm_{idx}")
                y_m = r_cols[4].number_input(f"ym_{idx}", value=None if pd.isna(row["y_m"]) else float(row["y_m"]), step=0.5, label_visibility="collapsed", key=f"cp_ym_{idx}")
                updated_rows.append({"label": lbl, "x_px": x_px, "y_px": y_px, "x_m": x_m, "y_m": y_m})
            edited_df = pd.DataFrame(updated_rows)
            st.session_state["cal_points_df"] = edited_df

            m_col1, m_col2 = st.columns(2)
            cam_id = m_col1.text_input("Camera ID", value="cam_rural_01")
            prov_choice = m_col2.selectbox(
                "Distance Provenance",
                [DistanceProvenance.APPROXIMATE.value, DistanceProvenance.MEASURED.value],
                index=0,
                help="Select MEASURED only for physically surveyed road measurements.",
            )
            m_col3, m_col4 = st.columns(2)
            site_name = m_col3.text_input("Site / Crossing", value="Unsignalised Highway Crossing")
            max_rmse = m_col4.number_input("Max Allowed RMSE (m)", min_value=0.01, max_value=2.0, value=0.25, step=0.05)

            add_default_zones = st.checkbox(
                "Include illustrative ground-plane zones (crossing_zone, pedestrian_waiting_zone)",
                value=False,
                help="These example zones are not site measurements. Enable only for interface exploration; do not use for observed conflict decisions.",
            )

            if st.button("Solve & Validate Homography (M2)", type="primary", use_container_width=True):
                try:
                    clean_df = edited_df.dropna(subset=["x_px", "y_px", "x_m", "y_m"])
                    img_pts = [(float(r["x_px"]), float(r["y_px"])) for _, r in clean_df.iterrows()]
                    gnd_pts = [(float(r["x_m"]), float(r["y_m"])) for _, r in clean_df.iterrows()]
                    zones = ()
                    if add_default_zones:
                        zones = (
                            Polygon("crossing_zone", ((-3.0, 12.0), (3.0, 12.0), (3.0, 17.0), (-3.0, 17.0)), CoordinateSpace.GROUND_METERS),
                            Polygon("pedestrian_waiting_zone", ((-3.5, 12.0), (-3.0, 12.0), (-3.0, 17.0), (-3.5, 17.0)), CoordinateSpace.GROUND_METERS),
                        )
                    meta = CalibrationMetadata(
                        camera_id=cam_id.strip() or "cam_01",
                        created_at_utc=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                        distance_provenance=DistanceProvenance(prov_choice),
                        site=site_name,
                        source_video=cal_frame_source,
                    )
                    solved = calibrate_camera(
                        image_points_px=img_pts,
                        ground_points_m=gnd_pts,
                        image_width=img_w,
                        image_height=img_h,
                        metadata=meta,
                        zones=zones,
                        max_reprojection_rmse_m=float(max_rmse),
                    )
                    st.session_state["active_calibration"] = solved
                    st.session_state["cal_points_df"] = clean_df.reset_index(drop=True)
                    st.session_state.pop("active_calibration_error", None)
                    st.rerun()
                except Exception as exc:
                    st.session_state["active_calibration_error"] = str(exc)
                    st.session_state.pop("active_calibration", None)
                    st.rerun()
        elif calibration is not None:
            cp_rows = [
                {
                    "Point": cp.label or f"P{i+1}",
                    "Image (px)": f"({cp.image_xy[0]:.1f}, {cp.image_xy[1]:.1f})",
                    "Ground (m)": f"({cp.ground_xy_m[0]:.2f}, {cp.ground_xy_m[1]:.2f})",
                }
                for i, cp in enumerate(calibration.control_points)
            ]
            render_ops_table(cp_rows)
        else:
            st.info("Control-point editor and quality diagnostics appear once an image or JSON calibration is loaded.")

    # --- Below: Ground-Plane Warp, Coordinate Tester, Valid Region & Export ---
    if calibration is not None:
        render_html('<div class="cg-sec-hdr" style="margin-top:8px;"><span>3 · Ground-Plane Transformation & Coordinate Tester</span></div>')
        b_left, b_right = st.columns([1.2, 1.0], gap="medium")

        with b_left:
            if cal_frame_bgr is not None and (calibration.image_width, calibration.image_height) == (cal_frame_bgr.shape[1], cal_frame_bgr.shape[0]):
                try:
                    warp_rgb = render_ground_warp_rgb(
                        cal_frame_bgr,
                        calibration,
                        ground_bounds_m=(-6.0, 0.0, 6.0, 35.0),
                        pixels_per_meter=18.0,
                    )
                    st.image(
                        warp_rgb,
                        caption="Bird's-Eye Perspective Warp [-6..6m lateral, 0..35m longitudinal]",
                        width="stretch",
                    )
                except Exception as exc:
                    st.warning(f"Bird's-eye warp unavailable: {exc}")
            else:
                st.info("Load a matching camera frame to inspect the bird's-eye perspective warp.")

        with b_right:
            tc1, tc2, tc3 = st.columns([1.0, 1.0, 1.0])
            test_x = tc1.number_input("Test Pixel X", min_value=0.0, max_value=float(calibration.image_width - 1), value=round(calibration.image_width * 0.5, 1))
            test_y = tc2.number_input("Test Pixel Y", min_value=0.0, max_value=float(calibration.image_height - 1), value=round(calibration.image_height * 0.6, 1))
            enforce_roi = tc3.checkbox("Enforce Valid Region", value=True)
            try:
                mapped = transform_image_to_ground([(test_x, test_y)], calibration, require_valid_region=enforce_roi)[0]
                st.success(f"Mapped Ground Coordinates ({calibration.metadata.distance_provenance.value.upper()}): X = {mapped[0]:.3f} m, Y = {mapped[1]:.3f} m")
            except Exception as exc:
                st.warning(f"Point rejected: {exc}")

            st.download_button(
                "⬇ Export Calibration JSON",
                data=json.dumps(to_dict(calibration), indent=2, sort_keys=True).encode("utf-8"),
                file_name=f"calibration_{calibration.metadata.camera_id}.json",
                mime="application/json",
                use_container_width=True,
            )
            with st.expander("Valid Region & Zone Polygons"):
                st.json(
                    {
                        "provenance": calibration.metadata.distance_provenance.value,
                        "valid_region": calibration.valid_region.points,
                        "zones": [{"name": z.name, "space": z.space.value, "points": z.points} for z in calibration.zones],
                    }
                )
