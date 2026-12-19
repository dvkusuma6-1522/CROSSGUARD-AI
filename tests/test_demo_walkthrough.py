from __future__ import annotations

from pathlib import Path
import sys

from pathlib import Path

from crossguard.conflict_engine import ConflictStage
from crossguard.demo import DemoRunner
from crossguard.event_logger import EventLogger
from crossguard.provenance import EvidenceProvenance

DASHBOARD_DIR = Path(__file__).resolve().parents[1] / "dashboard"
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from dashboard import demo_controls


def _app_test(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("CROSSGUARD_DB_PATH", str(tmp_path / "walkthrough.sqlite3"))
    return AppTest.from_file(str(DASHBOARD_DIR / "app.py"), default_timeout=30)


def test_existing_demo_steps_drive_stage_a_stage_b_alerts_and_simulated_events(tmp_path):
    runner = DemoRunner(tmp_path / "backend.sqlite3")
    stage_a = runner.step("approach_and_conflict", 1)
    crossing = runner.step("approach_and_conflict", 2)
    stage_b = runner.step("approach_and_conflict", 3)
    assert stage_a.decision.stage is ConflictStage.STAGE_A
    assert crossing.decision.stage is ConflictStage.NONE
    assert stage_b.decision.stage is ConflictStage.STAGE_B
    assert stage_b.alert.driver == "SLOW DOWN"
    assert stage_b.alert.pedestrian == "DANGER — POTENTIAL CONFLICT"
    assert stage_b.alert.buzzer_active
    assert all(frame.decision.provenance is EvidenceProvenance.SIMULATED
               for frame in (stage_a, crossing, stage_b))
    rows = runner.logger.history(source="simulated")
    assert [row["event_type"] for row in rows] == ["potential_conflict", "preventive_warning"]


def test_full_run_overview_is_idempotent_reset_replays_by_existing_policy_and_history_shares_state(monkeypatch, tmp_path):
    at = _app_test(monkeypatch, tmp_path).run()
    db_path = tmp_path / "walkthrough.sqlite3"
    assert not at.exception
    # Timeline chart previews must not persist future events.
    assert EventLogger(db_path).history(source="simulated") == []

    at.button(key="demo_run_full_btn").click().run()
    assert not at.exception
    assert at.session_state["demo_timeline_index"] == 6
    assert at.session_state["demo_completed"] is True
    assert any("DEMONSTRATION COMPLETED" in item.value for item in at.success)
    assert any("SLOW DOWN" in (item.value or "") for item in at.markdown)
    rows = EventLogger(db_path).history(source="simulated")
    assert {row["event_type"] for row in rows} == {"preventive_warning", "potential_conflict"}
    assert all(row["source"] == "simulated" for row in rows)

    at.run()  # Ordinary Streamlit rerun must not append duplicate event rows.
    assert len(EventLogger(db_path).history(source="simulated")) == 2
    at.button(key="demo_reset_btn").click().run()
    assert at.session_state["demo_timeline_index"] == 0
    assert at.session_state["demo_completed"] is False
    at.radio(key="nav_page").set_value("▤ Event History").run()
    assert not at.exception
    assert any("Matching: 2" in (item.value or "") for item in at.markdown)
    at.radio(key="nav_page").set_value("⬡ Overview").run()
    at.button(key="demo_run_full_btn").click().run()
    assert at.session_state["demo_timeline_index"] == 6
    assert len(EventLogger(db_path).history(source="simulated")) == 2


def test_conflict_detection_page_runs_same_final_scenario(monkeypatch, tmp_path):
    at = _app_test(monkeypatch, tmp_path).run()
    at.radio(key="nav_page").set_value("⚠ Conflict Detection").run()
    at.button(key="demo_run_full_btn").click().run()
    assert not at.exception
    assert at.session_state["demo_timeline_index"] == 6
    assert at.session_state["demo_completed"] is True
    assert any("STAGE B · DANGER — POTENTIAL CONFLICT" in (item.value or "")
               for item in at.markdown)
    assert any("SLOW DOWN" in (item.value or "") for item in at.markdown)


def test_timeline_controls_are_authoritative_and_scenario_switch_resets(monkeypatch, tmp_path):
    at = _app_test(monkeypatch, tmp_path).run()
    at.button(key="demo_next_btn").click().run()
    assert at.session_state["demo_timeline_index"] == 1
    at.run()
    assert at.session_state["demo_timeline_index"] == 1
    at.selectbox(key="demo_scenario_inline").set_value("vehicle_moving_away").run()
    assert at.session_state["demo_scenario"] == "vehicle_moving_away"
    assert at.session_state["demo_timeline_index"] == 0
    assert at.session_state["demo_completed"] is False


def test_one_step_scenario_uses_static_indicator_and_can_run_full_demo(monkeypatch, tmp_path):
    at = _app_test(monkeypatch, tmp_path).run()
    at.selectbox(key="demo_scenario_inline").set_value("pedestrian_cleared").run()
    assert not at.exception
    assert at.session_state["demo_scenario"] == "pedestrian_cleared"
    assert at.session_state["demo_timeline_index"] == 0
    assert any("STEP 1 / 1" in (item.value or "") for item in at.caption)
    assert not any(widget.key == "demo_timeline_slider" for widget in at.slider)

    at.button(key="demo_run_full_btn").click().run()
    assert not at.exception
    assert at.session_state["demo_timeline_index"] == 0
    assert at.session_state["demo_completed"] is True
    assert any("DEMONSTRATION COMPLETED" in (item.value or "") for item in at.success)


def test_switching_single_step_and_multi_step_scenarios_resets_slider_state(monkeypatch, tmp_path):
    at = _app_test(monkeypatch, tmp_path).run()
    at.selectbox(key="demo_scenario_inline").set_value("pedestrian_cleared").run()
    assert not at.exception
    assert at.session_state["demo_timeline_index"] == 0
    assert "demo_timeline_slider" not in at

    at.selectbox(key="demo_scenario_inline").set_value("approach_and_conflict").run()
    assert not at.exception
    assert at.session_state["demo_timeline_index"] == 0
    assert any(widget.key == "demo_timeline_slider" for widget in at.slider)


def test_empty_and_invalid_scenario_sequences_are_safe(monkeypatch):
    class EmptyRunner:
        def step_count(self, _scenario):
            return 0

    monkeypatch.setitem(demo_controls.SCENARIOS, "empty_test_scenario", "Empty test scenario")
    assert demo_controls.presentation_backend_steps("empty_test_scenario", EmptyRunner()) == ()
    assert demo_controls.timeline_step_count("unknown_scenario", EmptyRunner()) == 0
