"""CROSSGUARD AI operations dashboard; domain decisions remain in crossguard modules."""
from __future__ import annotations

from datetime import datetime, timezone
import html
import os
from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if not SRC_DIR.is_dir():
    raise RuntimeError(f"Project source directory not found: {SRC_DIR}")

_DASHBOARD_DIR = Path(__file__).resolve().parent
for _import_path in (str(_DASHBOARD_DIR), str(SRC_DIR)):
    if _import_path not in sys.path:
        sys.path.insert(0, _import_path)

from crossguard.demo import DemoRunner, SCENARIOS  # noqa: E402
from demo_controls import (  # noqa: E402
    COMPLETED_KEY,
    RUN_REQUEST_KEY,
    SCENARIO_KEY,
    TIMELINE_INDEX_KEY,
    backend_step_for_timeline,
    presentation_backend_steps,
    presentation_milestone,
    timeline_step_count,
)
from ui_services import (  # noqa: E402
    compute_system_health,
    load_event_history,
    overall_system_status,
)
from ui_theme import (  # noqa: E402
    CROSSGUARD_LOGO_SVG,
    inject_theme_css,
    render_badge,
    render_command_header,
    render_html,
    render_safety_footer,
    status_icon,
    status_tone,
)
from views.analytics import render_analytics  # noqa: E402
from views.calibration import render_calibration  # noqa: E402
from views.conflicts import render_conflicts  # noqa: E402
from views.events import render_events  # noqa: E402
from views.monitoring import render_monitoring  # noqa: E402
from views.overview import render_overview  # noqa: E402
from views.tracking import render_tracking  # noqa: E402

PAGES = [
    ("⬡ Overview", "Overview", "Operational command center, tactical viewport, live alerts, and subsystem health"),
    ("◉ Live Monitoring", "Live Monitoring", "Recorded video YOLOv8 + ByteTrack processing viewport and frame-level overlays"),
    ("⚠ Conflict Detection", "Conflict Detection", "Two-stage deterministic conflict rules (Stage A preventive & Stage B active danger)"),
    ("◈ Object Tracking", "Object Tracking", "Track ID continuity, direction projections, and image-space trajectory inspection"),
    ("▤ Event History", "Event History", "SQLite event timeline, provenance filtering, individual audit inspection, and CSV export"),
    ("◫ Analytics", "Analytics", "Provenance-separated detection recall, tracking continuity, warning & distance-bin metrics"),
    ("⌖ Camera Calibration", "Camera Calibration", "Ground-plane homography solver, reprojection diagnostics, zones, and perspective warp"),
]


def _init_runner(database_path: str) -> tuple[DemoRunner | None, str | None]:
    runner_key = f"demo_runner:{database_path}"
    try:
        Path(database_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        if runner_key not in st.session_state:
            st.session_state[runner_key] = DemoRunner(str(Path(database_path).expanduser()))
        return st.session_state[runner_key], None
    except Exception as exc:
        return None, str(exc)


def main() -> None:
    st.set_page_config(
        page_title="CROSSGUARD AI | Road Safety Intelligence",
        page_icon="🚦",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme_css()

    database_path = os.environ.get("CROSSGUARD_DB_PATH", "outputs/crossguard_events.sqlite3")
    runner, runner_error = _init_runner(database_path)
    st.session_state.setdefault(SCENARIO_KEY, "approach_and_conflict")
    st.session_state.setdefault(TIMELINE_INDEX_KEY, 0)
    st.session_state.setdefault(COMPLETED_KEY, False)

    # --- Compact Sidebar Shell (240px target) ---
    with st.sidebar:
        render_html(
            f"""
            <div class="cg-sidebar-brand">
              {CROSSGUARD_LOGO_SVG}
              <div>
                <div class="cg-sidebar-title">CROSSGUARD AI</div>
                <div class="cg-sidebar-sub">ROAD SAFETY INTELLIGENCE</div>
              </div>
            </div>
            """
        )

        render_html('<div class="cg-sidebar-section">Navigation</div>')
        nav_labels = [p[0] for p in PAGES]
        selected_nav = st.radio(
            "Navigation",
            nav_labels,
            index=0,
            key="nav_page",
            label_visibility="collapsed",
        )
        selected_entry = next(p for p in PAGES if p[0] == selected_nav)
        page_title, page_subtitle = selected_entry[1], selected_entry[2]

        render_html('<div class="cg-sidebar-section">Operating Mode</div>')
        demo_mode = st.toggle("Demo Simulation", value=True, key="demo_mode")
        if demo_mode:
            st.caption("Deterministic M3–M6 walkthrough")
        else:
            st.caption("M1 recorded-video CPU pipeline")

        scenario = st.session_state.get(SCENARIO_KEY, "approach_and_conflict")
        if scenario not in SCENARIOS:
            scenario = "approach_and_conflict"
            st.session_state[SCENARIO_KEY] = scenario
        if "demo_scenario_inline" not in st.session_state:
            st.session_state["demo_scenario_inline"] = scenario
        step_count = timeline_step_count(scenario, runner) if runner else 1
        step = int(st.session_state.get(TIMELINE_INDEX_KEY, 0))
        if step_count <= 0 or step < 0 or step >= step_count:
            step = 0
            st.session_state[TIMELINE_INDEX_KEY] = 0

    # Run the complete deterministic sequence in this single Streamlit request.
    # There is no timer, sleep, or rerun loop; each underlying backend step is
    # evaluated once, while presentation beats reuse its computed frame.
    run_full = bool(st.session_state.pop(RUN_REQUEST_KEY, False))
    if run_full and demo_mode and runner is not None:
        backend_steps = presentation_backend_steps(scenario, runner)
        if not backend_steps:
            st.error("The selected scenario has no valid demonstration steps. Select another scenario.")
        else:
            computed_frames = {}
            run_status = st.status("Running full demonstration…", expanded=True)
            run_progress = st.progress(0, text=f"STEP 1 / {len(backend_steps)}")
            run_snapshot = st.empty()
            for timeline_index, backend_index in enumerate(backend_steps):
                if backend_index not in computed_frames:
                    computed_frames[backend_index] = runner.step(scenario, backend_index)
                live_frame = computed_frames[backend_index]
                st.session_state[TIMELINE_INDEX_KEY] = timeline_index
                milestone = presentation_milestone(scenario, timeline_index, live_frame)
                run_progress.progress(
                    (timeline_index + 1) / len(backend_steps),
                    text=f"STEP {timeline_index + 1} / {len(backend_steps)} · {milestone}",
                )
                event_status = "not applicable"
                if live_frame.decision.event_type:
                    event_status = (
                        f"saved (source={live_frame.decision.source})"
                        if live_frame.log_result and live_frame.log_result.saved
                        else "already persisted or persistence failed; see Event History"
                    )
                run_snapshot.info(
                    f"{milestone}\n\n"
                    f"Pedestrian: {live_frame.pedestrian_state} · Vehicle: {live_frame.vehicle_state}\n\n"
                    f"Decision: {live_frame.decision.stage.value} · "
                    f"Pedestrian alert: {live_frame.alert.pedestrian or 'inactive'} · "
                    f"Driver alert: {live_frame.alert.driver or 'inactive'} · "
                    f"Simulated buzzer: {'ACTIVE' if live_frame.alert.buzzer_active else 'OFF'} · "
                    f"Event: {event_status}"
                )
            st.session_state[COMPLETED_KEY] = True
            run_status.update(label="DEMONSTRATION COMPLETED", state="complete", expanded=True)

    # --- Evaluate active DemoFrame if demo_mode is ON ---
    frame = None
    step = int(st.session_state.get(TIMELINE_INDEX_KEY, 0))
    if demo_mode and runner is not None:
        try:
            backend_index = backend_step_for_timeline(scenario, step, runner)
            frame = runner.step(scenario, backend_index)
        except Exception as exc:
            st.error(f"Demo step evaluation error: {exc}")

    # --- Load SQLite Events ---
    events, events_error = load_event_history(database_path, limit=500)
    db_available = runner is not None and events_error is None
    db_err_msg = runner_error or events_error

    current_m1_result = st.session_state.get("recorded_m1_result")
    current_m1_key = st.session_state.get("recorded_m1_key")
    active_calibration = st.session_state.get("active_calibration")
    calibration_error = st.session_state.get("active_calibration_error")

    health_rows = compute_system_health(
        demo_mode=demo_mode,
        frame=frame,
        db_available=db_available,
        db_error=db_err_msg,
        current_m1_result=current_m1_result,
        current_inference_key=current_m1_key,
        session_state=st.session_state,
        calibration=active_calibration,
        calibration_error=calibration_error,
        processing_active=bool(st.session_state.get("m1_processing_active", False)),
    )
    overall_status = overall_system_status(health_rows)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    # Compact system connection indicator at bottom of sidebar
    with st.sidebar:
        db_txt = "CONNECTED" if db_available else "FAILURE"
        db_col = "#22C58B" if db_available else "#F04452"
        src_txt = "SIMULATION" if demo_mode else ("M1 CLIP" if current_m1_result else "IDLE")
        src_col = "#F5B942" if demo_mode else ("#18D5E8" if current_m1_result else "#94A3B8")
        render_html(
            f"""
            <div class="cg-conn-box">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
                <span style="font-size:0.68rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:#94A3B8;">System Link</span>
                {render_badge(overall_status, tone=status_tone(overall_status), icon=status_icon(overall_status))}
              </div>
              <div class="cg-conn-row"><span>SQLite Store</span><span class="cg-mono" style="color:{db_col};font-weight:600;">{db_txt}</span></div>
              <div class="cg-conn-row"><span>Input Stream</span><span class="cg-mono" style="color:{src_col};font-weight:600;">{src_txt}</span></div>
            </div>
            """
        )
        if st.button("↻ Refresh Telemetry", use_container_width=True):
            st.rerun()

    # --- Compact Top Header ---
    render_command_header(
        page_title,
        page_subtitle,
        demo_mode=demo_mode,
        overall_status=overall_status,
        last_updated_utc=now_utc,
    )

    if demo_mode:
        render_html(
            """
            <div class="cg-sim-strip">
              <span>⚠ DEMO MODE — SIMULATED DATA · NOT A REAL CAMERA OR SAFETY SYSTEM</span>
              <span class="cg-mono">SIMULATION MODE — NOT LIVE ROAD DATA</span>
            </div>
            """
        )

    inference_enabled = os.environ.get("CROSSGUARD_ENABLE_RECORDED_INFERENCE", "0").strip().lower() in {"1", "true", "yes"}
    if not demo_mode:
        st.caption(
            "GPU acceleration is not configured here; recorded-video M1 inference is CPU-only. The hosted demo does not require GPU, model weights, or a camera. "
            + ("M1 inference is enabled for this installation." if inference_enabled else "M1 inference is disabled in this demo-first installation and remains a local-only capability.")
        )

    if db_err_msg:
        st.error(f"SQLite event logger unavailable: {db_err_msg}. Events cannot be reported as saved.")

    # --- Page Routing ---
    if page_title == "Overview":
        render_overview(
            demo_mode=demo_mode,
            runner=runner,
            frame=frame,
            scenario=scenario,
            step=step,
            current_m1_result=current_m1_result,
            events=events,
            health_rows=health_rows,
            now_utc=now_utc,
        )
    elif page_title == "Live Monitoring":
        render_monitoring(demo_mode=demo_mode, inference_enabled=inference_enabled)
    elif page_title == "Conflict Detection":
        render_conflicts(
            demo_mode=demo_mode,
            runner=runner,
            scenario=scenario,
            step=step,
            frame=frame,
            events=events,
        )
    elif page_title == "Object Tracking":
        render_tracking(
            demo_mode=demo_mode,
            runner=runner,
            scenario=scenario,
            step=step,
            frame=frame,
            current_m1_result=current_m1_result,
        )
    elif page_title == "Event History":
        render_events(events=events, db_error=db_err_msg)
    elif page_title == "Analytics":
        render_analytics()
    elif page_title == "Camera Calibration":
        render_calibration()

    render_safety_footer()

if __name__ == "__main__":
    main()
