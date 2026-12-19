"""Overview — Command Center view."""
from __future__ import annotations

import html
import streamlit as st

from crossguard.conflict_engine.engine import ConflictStage
from crossguard.demo import DemoFrame, DemoRunner
from demo_controls import render_demo_walkthrough_bar, timeline_step_count
from ui_services import get_cached_detections_df
from ui_theme import (
    render_badge,
    render_html,
    render_kpi_card,
    render_ops_table,
    status_icon,
    status_tone,
)
from ui_visuals import (
    render_demo_scene_svg,
    render_demo_timeline_svg,
    render_detection_activity_svg,
    render_vehicle_classification_svg,
)


def _render_alert_card(demo_mode: bool, frame: DemoFrame | None) -> None:
    if not demo_mode:
        render_html(
            """
            <div class="cg-alert-box cg-alert-unevaluable">
              <div class="cg-alert-title" style="color:#CBD5E1;">◌ UNEVALUABLE — Calibration & Zones Required</div>
              <div class="cg-alert-meta">
                Recorded-video mode runs M1 detection and ByteTrack only. Without site homography and zone feeds,
                speed, ETA, pedestrian state, and conflict warnings remain <strong>N/A / UNEVALUABLE</strong>.
              </div>
            </div>
            """
        )
        return

    if frame is None:
        render_html(
            """
            <div class="cg-alert-box cg-alert-standby">
              <div class="cg-alert-title" style="color:#7BAEF9;">◉ Demo Standby</div>
              <div class="cg-alert-meta">Select a scenario and step to evaluate M3–M6 components.</div>
            </div>
            """
        )
        return

    stage = frame.decision.stage
    if stage is ConflictStage.STAGE_B:
        late_pill = " · LATE (<5.0s)" if frame.decision.late_warning else ""
        render_html(
            f"""
            <div class="cg-alert-box cg-alert-stage-b">
              <div class="cg-alert-title" style="color:#F87171;">⛔ STAGE B · DANGER — POTENTIAL CONFLICT{late_pill}</div>
              <div class="cg-alert-meta">
                <strong>Driver:</strong> {html.escape(frame.alert.driver or 'SLOW DOWN')} &nbsp;|&nbsp;
                <strong>Pedestrian:</strong> {html.escape(frame.alert.pedestrian or 'DANGER — POTENTIAL CONFLICT')}<br>
                <strong>Simulated Buzzer:</strong> ACTIVE &nbsp;|&nbsp; <strong>Source:</strong> SIMULATED
              </div>
            </div>
            """
        )
    elif stage is ConflictStage.STAGE_A:
        render_html(
            f"""
            <div class="cg-alert-box cg-alert-stage-a">
              <div class="cg-alert-title" style="color:#F5B942;">⚠ STAGE A · WAIT — VEHICLE APPROACHING</div>
              <div class="cg-alert-meta">
                <strong>Pedestrian:</strong> {html.escape(frame.alert.pedestrian or 'WAIT — VEHICLE APPROACHING')}<br>
                <strong>Simulated Buzzer:</strong> OFF &nbsp;|&nbsp; <strong>Source:</strong> SIMULATED
              </div>
            </div>
            """
        )
    elif stage is ConflictStage.UNEVALUABLE:
        reason = frame.decision.reason or "prerequisites missing"
        render_html(
            f"""
            <div class="cg-alert-box cg-alert-unevaluable">
              <div class="cg-alert-title" style="color:#CBD5E1;">◌ UNEVALUABLE — Degraded Decision</div>
              <div class="cg-alert-meta">
                <strong>Reason:</strong> <span class="cg-mono">{html.escape(reason)}</span><br>
                Missing inputs never imply safety. Provenance: {html.escape(frame.decision.source.upper())}.
              </div>
            </div>
            """
        )
    else:
        render_html(
            """
            <div class="cg-alert-box cg-alert-standby">
              <div class="cg-alert-title" style="color:#7BAEF9;">◉ No Qualifying Conflict Event</div>
              <div class="cg-alert-meta">
                Evaluated prerequisites are valid; Stage A/B thresholds are not triggered.
                No warning is not evidence of safety.
              </div>
            </div>
            """
        )


def render_overview(
    *,
    demo_mode: bool,
    runner: DemoRunner | None,
    frame: DemoFrame | None,
    scenario: str,
    step: int,
    current_m1_result,
    events: list[dict],
    health_rows: list[dict],
    now_utc: str,
) -> None:
    render_html(
        """
        <div class="cg-panel" style="padding:10px 14px;border-left:3px solid #18D5E8;">
          <div style="font-size:0.91rem;font-weight:700;color:#F1F5F9;">Decision support for unsignalised rural highway crossings</div>
          <div style="font-size:0.80rem;color:#CBD5E1;margin-top:3px;line-height:1.45;">
            CROSSGUARD combines road-user detection and tracking with calibrated movement estimates,
            pedestrian state, and time-based conflict rules to present two-sided warnings.
            Start the deterministic walkthrough below to see the implemented flow.
          </div>
          <div style="font-size:0.73rem;color:#F5B942;margin-top:4px;">
            Implemented: M1–M8 prototype components · Demonstrable: simulated end-to-end flow ·
            Evaluated: automated tests only · Pending: authorized video ground truth, site calibration, and field validation.
          </div>
        </div>
        """
    )
    if demo_mode:
        render_demo_walkthrough_bar(runner=runner, scenario=scenario, step=step, frame=frame)

    observed_events = sum(1 for row in events if row.get("source") == "observed")
    simulated_events = sum(1 for row in events if row.get("source") == "simulated")

    if demo_mode and frame is not None:
        health_flags = set(frame.health)
        down = bool({"CAMERA FAILURE", "MODEL FAILURE"} & health_flags)
        veh_count = "0" if (down or "TRACKING DEGRADED" in health_flags) else "1"
        ped_count = "0" if (down or frame.scenario == "no_pedestrian") else "1"
        tracked_count = str((0 if veh_count == "0" else 1) + (0 if ped_count == "0" else 1))
        if frame.decision.stage in {ConflictStage.STAGE_A, ConflictStage.STAGE_B}:
            warn_count = "1"
            warn_accent = "red" if frame.decision.stage is ConflictStage.STAGE_B else "amber"
            warn_sub = f"{frame.decision.stage.value} active (simulated)"
        elif frame.decision.stage is ConflictStage.UNEVALUABLE:
            warn_count = "N/A"
            warn_accent = "slate"
            warn_sub = "Decision unevaluable"
        else:
            warn_count = "0"
            warn_accent = "green"
            warn_sub = "No Stage A/B triggered"
        kpi_badge, kpi_tone = "SIM", "amber"
        veh_sub = f"Track 202 · {frame.vehicle_state}"
        ped_sub = f"Track 101 · {frame.pedestrian_state}"
        trk_sub = "Synthetic IDs in demo scene"
    elif not demo_mode and current_m1_result is not None:
        by_class = current_m1_result.detections_by_class or {}
        veh_total = sum(int(by_class.get(c, 0)) for c in ("car", "motorcycle", "bus", "truck"))
        ped_total = int(by_class.get("person", 0))
        veh_count = f"{veh_total:,}"
        ped_count = f"{ped_total:,}"
        tracked_count = f"{current_m1_result.unique_tracking_ids:,}"
        warn_count = "N/A"
        warn_accent = "slate"
        warn_sub = "Uncalibrated M1 clip"
        kpi_badge, kpi_tone = "OBS", "green"
        veh_sub = "Raw vehicle detections"
        ped_sub = "Raw person detections"
        trk_sub = f"{current_m1_result.tracked_observations:,} observations"
    else:
        veh_count = ped_count = tracked_count = warn_count = "N/A"
        warn_accent = "slate"
        warn_sub = "No active video or demo"
        kpi_badge, kpi_tone = "N/A", "slate"
        veh_sub = ped_sub = trk_sub = "Awaiting input"

    # --- Section A: Compact KPI Strip ---
    k1, k2, k3, k4, k5 = st.columns(5, gap="small")
    with k1:
        render_html(render_kpi_card("Vehicles Detected", veh_count, veh_sub, accent="blue", icon="▣", badge_label=kpi_badge, badge_tone=kpi_tone))
    with k2:
        render_html(render_kpi_card("Pedestrians Detected", ped_count, ped_sub, accent="cyan", icon="◉", badge_label=kpi_badge, badge_tone=kpi_tone))
    with k3:
        render_html(render_kpi_card("Tracked Objects", tracked_count, trk_sub, accent="cyan", icon="◈", badge_label=kpi_badge, badge_tone=kpi_tone))
    with k4:
        stage_lbl = frame.decision.stage.value if (demo_mode and frame) else "N/A"
        render_html(render_kpi_card("Warnings", warn_count, warn_sub, accent=warn_accent, icon="⚠", badge_label=stage_lbl, badge_tone=status_tone(stage_lbl)))
    with k5:
        render_html(render_kpi_card("Recorded Events", f"{len(events):,}", f"Obs {observed_events} · Sim {simulated_events}", accent="green" if observed_events else "amber", icon="▤", badge_label="SQLITE", badge_tone="slate"))

    render_html("<div style='height:8px;'></div>")

    # --- Section B: Main Monitoring Workspace (67% Left / 33% Right) ---
    left, right = st.columns([2.0, 1.0], gap="medium")

    with left:
        if demo_mode:
            proc_txt = frame.decision.stage.value if frame else "STANDBY"
            obj_txt = tracked_count
            ts_txt = f"Step {step + 1}/{timeline_step_count(scenario, runner) if runner else 1} · {now_utc} UTC"
            mode_txt = "SIMULATED SCENE"
        elif current_m1_result is not None:
            proc_txt = "M1 COMPLETE"
            obj_txt = f"{current_m1_result.unique_tracking_ids} IDs"
            ts_txt = f"{current_m1_result.total_frames} frames @ {current_m1_result.video_fps:.1f} FPS"
            mode_txt = "RECORDED VIDEO"
        else:
            proc_txt = "IDLE"
            obj_txt = "0"
            ts_txt = f"{now_utc} UTC"
            mode_txt = "RECORDED VIDEO"

        render_html(
            f"""
            <div class="cg-viewport-bar">
              <span><strong>Tactical Monitoring Viewport</strong> · <span class="cg-mono">{html.escape(mode_txt)}</span></span>
              <span class="cg-mono">Status: {html.escape(proc_txt)} &nbsp;|&nbsp; Objects: {html.escape(obj_txt)} &nbsp;|&nbsp; {html.escape(ts_txt)}</span>
            </div>
            """
        )
        if demo_mode:
            if frame is not None:
                render_html(f'<div class="cg-viewport-body">{render_demo_scene_svg(frame)}</div>')
            else:
                st.info("Demo runner unavailable. Check SQLite configuration.")
        else:
            if current_m1_result is not None:
                st.video(current_m1_result.output_video)
                st.caption(
                    f"Processed {current_m1_result.total_frames} frames at {current_m1_result.processing_fps:.2f} FPS · "
                    f"{current_m1_result.frame_width}×{current_m1_result.frame_height}px · Raw M1 detections & ByteTrack IDs."
                )
            else:
                render_html(
                    """
                    <div class="cg-viewport-body" style="min-height:255px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:24px;">
                      <div style="font-size:0.96rem;font-weight:600;color:#E2E8F0;margin-bottom:6px;">No Recorded Video Loaded</div>
                      <div style="font-size:0.82rem;color:#94A3B8;max-width:440px;line-height:1.45;">
                        Select <strong>Live Monitoring</strong> in the sidebar to upload a <code>.mp4</code> or <code>.avi</code> file and run YOLOv8 + ByteTrack,
                        or enable <strong>Demo Simulation</strong> for the deterministic M3–M6 crossing walkthrough.
                      </div>
                    </div>
                    """
                )

    with right:
        render_html('<div class="cg-sec-hdr"><span>Alert & Conflict Telemetry</span></div>')
        _render_alert_card(demo_mode, frame)

        if demo_mode and frame is not None:
            speed_val = f"{frame.speed_kmh:.1f} km/h" if frame.speed_kmh is not None else "UNKNOWN"
            speed_sub = (
                f"{frame.speed_estimate.speed_mps:.2f} m/s · {frame.speed_estimate.provenance.value}"
                if frame.speed_kmh is not None
                else (frame.speed_estimate.reason.value if frame.speed_estimate.reason else "unavailable")
            )
            eta_val = f"{frame.eta_seconds:.2f} s" if frame.eta_seconds is not None else "N/A"
            eta_sub = (
                f"{frame.arrival_estimate.provenance.value}"
                if frame.eta_seconds is not None
                else (frame.arrival_estimate.reason.value if frame.arrival_estimate.reason else "unavailable")
            )
            clr_val = f"{frame.clearance_seconds:.2f} s" if frame.clearance_seconds is not None else "N/A"
            clr_sub = (
                f"{frame.clearance_estimate.quality}"
                if frame.clearance_seconds is not None
                else (
                    frame.clearance_estimate.reason.value
                    if frame.clearance_estimate and frame.clearance_estimate.reason
                    else "not in crossing"
                )
            )
            ped_val = frame.pedestrian_state
            veh_val = f"V202 · {frame.vehicle_state.upper()}"
            stage_val = frame.decision.stage.value
            sev_val = (
                "CRITICAL (LATE)"
                if (frame.decision.stage is ConflictStage.STAGE_B and frame.decision.late_warning)
                else ("HIGH" if frame.decision.stage is ConflictStage.STAGE_B else ("MEDIUM" if frame.decision.stage is ConflictStage.STAGE_A else "INFO / DEGRADED"))
            )
        else:
            ped_val, veh_val, speed_val, eta_val, clr_val, stage_val = "UNKNOWN", "N/A", "N/A", "N/A", "N/A", "UNEVALUABLE"
            speed_sub, eta_sub, clr_sub, sev_val = "No calibrated trajectory", "No calibrated path distance", "No zone geometry", "N/A"

        render_html(
            f"""
            <div class="cg-kv-grid">
              <div class="cg-kv"><div class="cg-kv-label">Pedestrian State</div><div class="cg-kv-val">{html.escape(ped_val)}</div><div class="cg-kv-sub">Track P101 · Zone FSM</div></div>
              <div class="cg-kv"><div class="cg-kv-label">Approaching Vehicle</div><div class="cg-kv-val">{html.escape(veh_val)}</div><div class="cg-kv-sub">Category: car</div></div>
              <div class="cg-kv"><div class="cg-kv-label">Vehicle Speed</div><div class="cg-kv-val">{html.escape(speed_val)}</div><div class="cg-kv-sub">{html.escape(speed_sub)}</div></div>
              <div class="cg-kv"><div class="cg-kv-label">Arrival (ETA)</div><div class="cg-kv-val">{html.escape(eta_val)}</div><div class="cg-kv-sub">{html.escape(eta_sub)}</div></div>
              <div class="cg-kv"><div class="cg-kv-label">Pedestrian Clearance</div><div class="cg-kv-val">{html.escape(clr_val)}</div><div class="cg-kv-sub">{html.escape(clr_sub)}</div></div>
              <div class="cg-kv"><div class="cg-kv-label">Conflict Decision</div><div class="cg-kv-val">{html.escape(stage_val)}</div><div class="cg-kv-sub">Severity: {html.escape(sev_val)}</div></div>
            </div>
            """
        )

    render_html("<div style='height:8px;'></div>")

    # --- Section C: Activity Charts (Left) & Recent Events (Right) ---
    c_left, c_right = st.columns([1.05, 1.0], gap="medium")
    with c_left:
        render_html('<div class="cg-sec-hdr"><span>Activity & Class Distribution</span></div>')
        if demo_mode and runner is not None:
            step_total = runner.step_count(scenario)
            # Charts preview every frame; only the selected walkthrough step may
            # persist an event, so visualization cannot pre-log future warnings.
            timeline_frames = [runner.step(scenario, i, persist_event=False) for i in range(step_total)]
            svg_chart = render_demo_timeline_svg(timeline_frames)
            if svg_chart:
                render_html(svg_chart)
            else:
                st.info("No numeric ETA/clearance telemetry for this boundary scenario.")
        elif not demo_mode and current_m1_result is not None:
            df_det = get_cached_detections_df(current_m1_result.detections_csv)
            if df_det is not None and not df_det.empty:
                render_html(render_detection_activity_svg(df_det))
            else:
                st.info("Detections CSV contains 0 detection rows.")
        else:
            st.info("Activity chart populates when recorded video runs or a multi-step demo is active.")

        if not demo_mode and current_m1_result is not None and current_m1_result.detections_by_class:
            render_html(render_vehicle_classification_svg(current_m1_result.detections_by_class))
        elif events:
            cat_counts: dict[str, int] = {}
            for ev in events:
                cat = ev.get("vehicle_category") or "unspecified"
                cat_counts[cat] = cat_counts.get(cat, 0) + 1
            render_html(render_vehicle_classification_svg(cat_counts))

    with c_right:
        render_html('<div class="cg-sec-hdr"><span>Recent Event Timeline (SQLite)</span></div>')
        if events:
            cols = ["id", "timestamp_utc", "event_type", "conflict_stage", "eta_seconds", "late_warning", "source"]
            render_ops_table(events[:7], columns=cols, max_rows=7)
        else:
            st.info("No events persisted to SQLite yet. Step through the Demo Walkthrough to log Stage A / Stage B events.")

    # --- Section D: Compact System Health Strip ---
    render_html('<div class="cg-sec-hdr" style="margin-top:8px;"><span>Subsystem Health</span><span class="cg-mono" style="font-size:0.71rem;color:#94A3B8;">Live Backend Status</span></div>')
    chips = []
    for row in health_rows:
        tone = status_tone(row["status"])
        icon = status_icon(row["status"])
        chips.append(
            f'<div class="cg-health-chip">'
            f'<div class="cg-health-name" title="{html.escape(row["module"])}">{html.escape(row["module"].replace(" Module", "").replace(" Estimation", "").replace(" Status", ""))}</div>'
            f'{render_badge(row["status"], tone=tone, icon=icon)}'
            f'<div class="cg-health-detail" title="{html.escape(row["detail"])}">{html.escape(row["detail"])}</div>'
            f'</div>'
        )
    render_html(f'<div class="cg-health-row">{"".join(chips)}</div>')
