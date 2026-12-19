"""Conflict Detection — Stage A/B evaluation, pair workspace, and historical warnings."""
from __future__ import annotations

import html
import pandas as pd
import streamlit as st

from crossguard.conflict_engine.engine import ConflictStage
from crossguard.demo import DemoFrame, DemoRunner
from demo_controls import render_demo_walkthrough_bar
from ui_theme import render_badge, render_html, render_ops_table, status_icon
from ui_visuals import render_conflict_pair_svg, render_demo_scene_svg


def render_conflicts(
    *,
    demo_mode: bool,
    runner: DemoRunner | None,
    scenario: str,
    step: int,
    frame: DemoFrame | None,
    events: list[dict],
) -> None:
    if demo_mode:
        render_demo_walkthrough_bar(runner=runner, scenario=scenario, step=step, frame=frame)

    render_html(
        """
        <div class="cg-panel" style="padding:9px 14px;border-left:3px solid #4285F4;">
          <div style="font-size:0.81rem;color:#CBD5E1;">
            <strong>Conservative Two-Stage Predicate Engine (M5):</strong>
            No composite risk score is computed. Missing prerequisites yield <code>UNEVALUABLE</code>.
            CROSSGUARD never emits <em>"SAFE TO CROSS"</em> or implies safety assurance.
          </div>
        </div>
        """
    )

    # --- Top & Middle: Active Conflict Evaluation ---
    if not demo_mode:
        render_html(
            f"""
            <div class="cg-alert-box cg-alert-unevaluable">
              <div class="cg-alert-title" style="color:#CBD5E1;">◌ UNEVALUABLE CONDITION — Recorded Video Mode</div>
              <div class="cg-alert-meta">
                {render_badge("UNEVALUABLE CONDITION", tone="slate", icon="◌")}<br><br>
                Recorded-video inference (M1) produces pixel bounding boxes and ByteTrack IDs only.
                Without calibrated ground-plane trajectories, crossing zones, ETA, and pedestrian clearance,
                active conflict detection remains <strong>UNEVALUABLE</strong>.
              </div>
            </div>
            """
        )
    elif frame is None:
        st.warning("No active demo frame available.")
    else:
        stage = frame.decision.stage
        prov_badge = render_badge(
            "SIMULATED WARNING" if stage in {ConflictStage.STAGE_A, ConflictStage.STAGE_B} else "SIMULATED EVALUATION",
            tone="amber",
            icon="⚠",
        )
        if stage in {ConflictStage.STAGE_A, ConflictStage.STAGE_B}:
            state_badge = render_badge("ACTIVE WARNING", tone="red" if stage is ConflictStage.STAGE_B else "amber", icon=status_icon(stage.value))
        elif stage is ConflictStage.UNEVALUABLE:
            state_badge = render_badge("UNEVALUABLE CONDITION", tone="slate", icon="◌")
        else:
            state_badge = render_badge("NO ACTIVE CONFLICT", tone="blue", icon="◉")

        buzzer_badge = render_badge(
            "SIMULATED BUZZER: ACTIVE" if frame.alert.buzzer_active else "SIMULATED BUZZER: OFF",
            tone="red" if frame.alert.buzzer_active else "slate",
        )
        render_html(
            f'<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;">'
            f'{state_badge}{prov_badge}'
            f'{render_badge(f"PAIR: P{frame.decision.pedestrian_id} ↔ V{frame.decision.vehicle_id}", tone="cyan")}'
            f'{buzzer_badge}</div>'
        )

        # Top: Stage A / Stage B Indicators
        col_a, col_b = st.columns(2, gap="medium")
        with col_a:
            stage_a_active = stage is ConflictStage.STAGE_A
            box_cls = "cg-alert-stage-a" if stage_a_active else "cg-panel"
            title_col = "#F5B942" if stage_a_active else "#94A3B8"
            headline = "⚠ STAGE A · WAIT — VEHICLE APPROACHING" if stage_a_active else "Stage A · Preventive Warning (Inactive)"
            eta_str = f"{frame.eta_seconds:.2f} s" if frame.eta_seconds is not None else "N/A"
            spd_str = f"{frame.speed_kmh:.1f} km/h ({frame.speed_estimate.speed_mps:.2f} m/s)" if frame.speed_kmh is not None else "UNKNOWN"
            render_html(
                f"""
                <div class="cg-alert-box {box_cls}">
                  <div class="cg-alert-title" style="color:{title_col};">{headline}</div>
                  <div class="cg-alert-meta">
                    <strong>Predicate:</strong> Pedestrian <code>WAITING</code> + Vehicle <code>APPROACHING</code> + <code>0 ≤ ETA ≤ 12.0s</code><br>
                    <strong>Pedestrian State:</strong> <span class="cg-mono">{html.escape(frame.pedestrian_state)}</span> &nbsp;|&nbsp;
                    <strong>Vehicle Speed:</strong> <span class="cg-mono">{html.escape(spd_str)}</span><br>
                    <strong>Vehicle ETA:</strong> <span class="cg-mono">{html.escape(eta_str)}</span> &nbsp;|&nbsp;
                    <strong>Source:</strong> {html.escape(frame.source)}
                  </div>
                </div>
                """
            )

        with col_b:
            stage_b_active = stage is ConflictStage.STAGE_B
            box_cls_b = "cg-alert-stage-b" if stage_b_active else "cg-panel"
            title_col_b = "#F87171" if stage_b_active else "#94A3B8"
            headline_b = "⛔ STAGE B · DANGER — POTENTIAL CONFLICT" if stage_b_active else "Stage B · Potential Conflict (Inactive)"
            driver_msg = frame.alert.driver or "N/A (Stage B inactive)"
            clr_str = f"{frame.clearance_seconds:.2f} s" if frame.clearance_seconds is not None else "N/A"
            late_str = "YES (ETA < 5.0s)" if frame.decision.late_warning else ("NO" if stage_b_active else "N/A")
            ev_ts = frame.log_result.event_id if (frame.log_result and frame.log_result.saved) else "Logged on transition"
            render_html(
                f"""
                <div class="cg-alert-box {box_cls_b}">
                  <div class="cg-alert-title" style="color:{title_col_b};">{headline_b}</div>
                  <div class="cg-alert-meta">
                    <strong>Driver Display:</strong> <span class="cg-mono" style="font-weight:700;">{html.escape(driver_msg)}</span> &nbsp;|&nbsp;
                    <strong>Late (&lt;5s):</strong> <span class="cg-mono">{html.escape(late_str)}</span><br>
                    <strong>Predicate:</strong> <code>CROSSING</code> AND <code>APPROACHING</code> AND <code>ETA ≤ Clearance ({clr_str}) + 1.0s</code><br>
                    <strong>SQLite Event Ref:</strong> <span class="cg-mono">{html.escape(str(ev_ts))}</span> &nbsp;|&nbsp; <strong>Provenance:</strong> SIMULATED
                  </div>
                </div>
                """
            )

        if stage is ConflictStage.UNEVALUABLE:
            st.warning(
                f"Unevaluable condition reason: `{frame.decision.reason}`. "
                "Dependent conflict predicates are suppressed until all upstream prerequisites recover."
            )

        # Middle: Tactical Scene + Temporal Margin Visualizer
        render_html('<div class="cg-sec-hdr" style="margin-top:4px;"><span>Conflict Pair Spatial & Temporal View</span></div>')
        v1, v2 = st.columns([1.35, 1.0], gap="medium")
        with v1:
            render_html(f'<div class="cg-viewport-body" style="border-radius:8px;">{render_demo_scene_svg(frame)}</div>')
        with v2:
            render_html(render_conflict_pair_svg(frame))
            render_html(
                f"""
                <div class="cg-panel">
                  <div class="cg-sec-hdr"><span>Decision Audit Payload</span></div>
                  <div style="font-size:0.79rem;color:#CBD5E1;line-height:1.5;">
                    <strong>Pedestrian ID:</strong> <span class="cg-mono">{frame.decision.pedestrian_id}</span> &nbsp;|&nbsp;
                    <strong>Vehicle ID:</strong> <span class="cg-mono">{frame.decision.vehicle_id}</span><br>
                    <strong>Available:</strong> <span class="cg-mono">{frame.decision.available}</span> &nbsp;|&nbsp;
                    <strong>Stage:</strong> <span class="cg-mono">{frame.decision.stage.value}</span><br>
                    <strong>Calibration:</strong> <span class="cg-mono">{html.escape(frame.calibration_status)}</span> &nbsp;|&nbsp;
                    <strong>Reason:</strong> <span class="cg-mono">{html.escape(frame.decision.reason or 'None')}</span>
                  </div>
                </div>
                """
            )

    # --- Bottom: Historical Conflict Warnings (SQLite) ---
    render_html(
        f'<div class="cg-sec-hdr" style="margin-top:8px;"><span>Warning History (SQLite)</span>'
        f'{render_badge("HISTORICAL WARNINGS", tone="blue", icon="◉")}</div>'
    )
    conflict_rows = [
        r for r in events if r.get("event_type") in {"preventive_warning", "potential_conflict"}
    ]
    if not conflict_rows:
        st.info("No historical conflict or preventive warnings recorded in SQLite yet.")
    else:
        df_hist = pd.DataFrame(conflict_rows)
        prov_filter = st.radio(
            "Filter Historical Provenance",
            ["All", "Observed only", "Simulated only"],
            horizontal=True,
            key="conf_hist_prov",
        )
        if prov_filter == "Observed only":
            df_hist = df_hist[df_hist["source"] == "observed"]
        elif prov_filter == "Simulated only":
            df_hist = df_hist[df_hist["source"] == "simulated"]

        if df_hist.empty:
            st.info("No historical warnings match the selected provenance filter.")
        else:
            cols = [
                "id",
                "timestamp_utc",
                "event_type",
                "conflict_stage",
                "pedestrian_track_id",
                "vehicle_track_id",
                "speed_mps",
                "eta_seconds",
                "late_warning",
                "source",
                "video_reference",
            ]
            render_ops_table(df_hist, columns=[c for c in cols if c in df_hist.columns])
            st.caption("Simulated rows carry source='simulated' and remain strictly separated from observed events.")
