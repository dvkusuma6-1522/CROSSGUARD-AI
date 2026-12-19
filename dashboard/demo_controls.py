"""Deterministic Streamlit controls for the shared simulation timeline."""
from __future__ import annotations

import html
import streamlit as st

from crossguard.demo import DemoFrame, DemoRunner, SCENARIOS
from ui_theme import render_html

TIMELINE_INDEX_KEY = "demo_timeline_index"
SCENARIO_KEY = "demo_scenario"
COMPLETED_KEY = "demo_completed"
RUN_REQUEST_KEY = "demo_run_full_requested"

# The existing backend remains four steps. These seven presentation beats reuse
# those exact computed frames to narrate the existing warning/event transitions.
_APPROACH_BACKEND_STEPS = (0, 1, 1, 1, 2, 3, 3)
_APPROACH_MILESTONES = (
    "Initial observation · pedestrian state settling",
    "Pedestrian state resolves to WAITING",
    "Vehicle approach and ETA established",
    "Stage A preventive evaluation",
    "Pedestrian enters CROSSING · Stage B evaluated",
    "Stage B danger evaluation",
    "Driver alert and SQLite event",
)


def presentation_backend_steps(scenario: str, runner: DemoRunner) -> tuple[int, ...]:
    if scenario not in SCENARIOS:
        return ()
    try:
        count = runner.step_count(scenario)
    except (KeyError, TypeError, ValueError):
        return ()
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        return ()
    steps = _APPROACH_BACKEND_STEPS if scenario == "approach_and_conflict" else tuple(range(count))
    if any(index < 0 or index >= count for index in steps):
        return ()
    return steps


def timeline_step_count(scenario: str, runner: DemoRunner) -> int:
    return len(presentation_backend_steps(scenario, runner))


def presentation_milestone(scenario: str, index: int, frame: DemoFrame) -> str:
    if scenario == "approach_and_conflict" and 0 <= index < len(_APPROACH_MILESTONES):
        return _APPROACH_MILESTONES[index]
    return frame.title


def backend_step_for_timeline(scenario: str, index: int, runner: DemoRunner) -> int:
    steps = presentation_backend_steps(scenario, runner)
    if index < 0 or index >= len(steps):
        raise ValueError("timeline index is outside the selected scenario")
    return steps[index]


def _select_scenario() -> None:
    chosen = st.session_state.get("demo_scenario_inline", "approach_and_conflict")
    if chosen not in SCENARIOS:
        chosen = "approach_and_conflict"
        st.session_state["demo_scenario_inline"] = chosen
    if chosen != st.session_state.get(SCENARIO_KEY):
        st.session_state[SCENARIO_KEY] = chosen
        st.session_state[TIMELINE_INDEX_KEY] = 0
        st.session_state[COMPLETED_KEY] = False
        st.session_state["demo_timeline_slider"] = 0


def _set_timeline_from_slider() -> None:
    st.session_state[TIMELINE_INDEX_KEY] = int(st.session_state["demo_timeline_slider"])
    st.session_state[COMPLETED_KEY] = False


def _move_timeline(delta: int, step_count: int) -> None:
    if step_count <= 0 or st.session_state.get(COMPLETED_KEY, False):
        return
    current = int(st.session_state.get(TIMELINE_INDEX_KEY, 0))
    st.session_state[TIMELINE_INDEX_KEY] = max(0, min(step_count - 1, current + delta))


def _request_full_demonstration() -> None:
    st.session_state[TIMELINE_INDEX_KEY] = 0
    st.session_state["demo_timeline_slider"] = 0
    st.session_state[COMPLETED_KEY] = False
    st.session_state[RUN_REQUEST_KEY] = True


def _reset_demonstration() -> None:
    st.session_state[TIMELINE_INDEX_KEY] = 0
    st.session_state["demo_timeline_slider"] = 0
    st.session_state[COMPLETED_KEY] = False
    st.session_state[RUN_REQUEST_KEY] = False


def render_demo_walkthrough_bar(
    *, runner: DemoRunner | None, scenario: str, step: int, frame: DemoFrame | None,
) -> None:
    if runner is None:
        return

    step_count = timeline_step_count(scenario, runner)
    if step_count <= 0:
        st.warning("This demo scenario has no valid presentation steps. Select another scenario or reset the demonstration.")
        return
    step = max(0, min(step_count - 1, int(step)))
    if st.session_state.get(TIMELINE_INDEX_KEY) != step:
        st.session_state[TIMELINE_INDEX_KEY] = step
    completed = bool(st.session_state.get(COMPLETED_KEY, False))
    milestone = presentation_milestone(scenario, step, frame) if frame else SCENARIOS[scenario]
    with st.expander(
        f"Demo Walkthrough — {SCENARIOS[scenario]} · STEP {step + 1} / {step_count}",
        expanded=True,
    ):
        c_scen, c_prog = st.columns([1.2, 2.0], gap="small")
        with c_scen:
            st.selectbox(
                "Scenario", list(SCENARIOS), index=list(SCENARIOS).index(scenario),
                format_func=lambda key: SCENARIOS[key], key="demo_scenario_inline",
                on_change=_select_scenario, label_visibility="collapsed",
            )
        with c_prog:
            if step_count == 1:
                # Streamlit rejects sliders whose min and max values are equal.
                st.progress(1.0, text="STEP 1 / 1")
            else:
                # The widget key mirrors the one authoritative timeline index.
                if st.session_state.get("demo_timeline_slider") != step:
                    st.session_state["demo_timeline_slider"] = step
                st.slider(
                    "Timeline Step", 0, step_count - 1,
                    key="demo_timeline_slider", on_change=_set_timeline_from_slider,
                    disabled=completed, label_visibility="collapsed",
                )

        b_prev, b_next = st.columns(2, gap="small")
        b_prev.button(
            "◀ Previous", key="demo_prev_btn", use_container_width=True,
            disabled=step <= 0 or completed,
            on_click=_move_timeline, args=(-1, step_count),
        )
        b_next.button(
            "Next ▶", key="demo_next_btn", use_container_width=True,
            disabled=step >= step_count - 1 or completed,
            on_click=_move_timeline, args=(1, step_count),
        )
        st.caption(f"STEP {step + 1} / {step_count} · {milestone}")

        run_col, reset_col = st.columns([2, 1], gap="small")
        run_col.button(
            "▶ RUN FULL DEMONSTRATION", key="demo_run_full_btn",
            type="primary", use_container_width=True, disabled=completed,
            on_click=_request_full_demonstration,
        )
        reset_col.button(
            "RESET DEMONSTRATION", key="demo_reset_btn", use_container_width=True,
            on_click=_reset_demonstration,
        )
        if completed:
            st.success("DEMONSTRATION COMPLETED")

        if frame is not None and frame.decision.event_type:
            if frame.log_result and frame.log_result.saved:
                saved_txt = f" · SQLite event #{frame.log_result.event_id} saved · source=simulated"
            elif frame.log_result and not frame.log_result.saved:
                saved_txt = f" · SQLite save failed: {frame.log_result.error}"
            else:
                saved_txt = " · event retained under the existing deduplication policy"
            render_html(
                f'<div style="margin-top:4px;font-size:0.75rem;color:#CBD5E1;">'
                f'<strong>Computed frame:</strong> {html.escape(frame.title)}{html.escape(saved_txt)}</div>'
            )
