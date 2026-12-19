"""Verification tests for the CROSSGUARD AI dashboard pages, HTML rendering, and health model."""
from __future__ import annotations

from pathlib import Path
import sys

from crossguard.demo import DemoRunner

DASHBOARD_DIR = Path(__file__).resolve().parents[1] / "dashboard"
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from ui_services import compute_system_health, overall_system_status  # noqa: E402
from views.calibration import _blank_control_points_df  # noqa: E402

ALLOWED_HEALTH_STATES = {
    "READY",
    "RUNNING",
    "WARNING",
    "FAILURE",
    "NOT CONFIGURED",
    "UNKNOWN",
}

NAV_PAGES = (
    "⬡ Overview",
    "◉ Live Monitoring",
    "⚠ Conflict Detection",
    "◈ Object Tracking",
    "▤ Event History",
    "◫ Analytics",
    "⌖ Camera Calibration",
)


def test_system_health_strict_vocabulary_and_honest_defaults(tmp_path):
    runner = DemoRunner(tmp_path / "health.sqlite3")
    frame_ok = runner.step("approach_and_conflict", 1)
    rows_demo = compute_system_health(
        demo_mode=True,
        frame=frame_ok,
        db_available=True,
        db_error=None,
        current_m1_result=None,
        current_inference_key=None,
        session_state={},
        calibration=None,
    )
    assert len(rows_demo) == 8
    assert all(r["status"] in ALLOWED_HEALTH_STATES for r in rows_demo)
    by_mod = {r["module"]: r["status"] for r in rows_demo}
    assert by_mod["Detection Module"] == "WARNING"
    assert by_mod["Calibration Module"] == "WARNING"
    assert by_mod["Event Database"] == "READY"
    assert overall_system_status(rows_demo) == "WARNING"

    frame_fault = runner.step("camera_model_failure", 0)
    rows_fault = compute_system_health(
        demo_mode=True,
        frame=frame_fault,
        db_available=True,
        db_error=None,
        current_m1_result=None,
        current_inference_key=None,
        session_state={},
        calibration=None,
    )
    by_mod_fault = {r["module"]: r["status"] for r in rows_fault}
    assert by_mod_fault["Detection Module"] == "FAILURE"
    assert by_mod_fault["Calibration Module"] == "NOT CONFIGURED"
    assert overall_system_status(rows_fault) == "FAILURE"

    rows_idle_recorded = compute_system_health(
        demo_mode=False,
        frame=None,
        db_available=True,
        db_error=None,
        current_m1_result=None,
        current_inference_key=None,
        session_state={},
        calibration=None,
    )
    by_mod_rec = {r["module"]: r["status"] for r in rows_idle_recorded}
    assert by_mod_rec["Detection Module"] == "NOT CONFIGURED"
    assert by_mod_rec["Calibration Module"] == "NOT CONFIGURED"
    assert by_mod_rec["Conflict Engine"] == "NOT CONFIGURED"


def test_calibration_control_point_rows_start_blank_not_as_invented_measurements():
    points = _blank_control_points_df()
    assert len(points) == 4
    assert points["label"].tolist() == ["P1", "P2", "P3", "P4"]
    assert points[["x_px", "y_px", "x_m", "y_m"]].isna().all().all()


def test_calibration_page_accepts_frame_without_populating_fake_points(monkeypatch, tmp_path):
    from io import BytesIO
    from PIL import Image
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("CROSSGUARD_DB_PATH", str(tmp_path / "calibration-test.sqlite3"))
    buffer = BytesIO()
    Image.new("RGB", (64, 48), color="gray").save(buffer, format="PNG")
    at = AppTest.from_file(str(DASHBOARD_DIR / "app.py"), default_timeout=20).run()
    at.radio(key="nav_page").set_value("⌖ Camera Calibration").run()
    at.file_uploader(key="cal_img_upload").set_value(("reference.png", buffer.getvalue(), "image/png")).run()
    assert not at.exception, at.exception
    for key in ("cp_xpx_0", "cp_ypx_0", "cp_xm_0", "cp_ym_0"):
        assert at.number_input(key=key).value is None
    assert any("NO CALIBRATION CONFIGURED" in (item.value or "") for item in at.markdown)


def test_dashboard_pages_render_without_exceptions_or_raw_html(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("CROSSGUARD_DB_PATH", str(tmp_path / "app_test.sqlite3"))
    at = AppTest.from_file(str(DASHBOARD_DIR / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception

    for page in NAV_PAGES:
        at.radio(key="nav_page").set_value(page).run()
        assert not at.exception, f"Exception on page {page}: {at.exception}"
        if page == "⌖ Camera Calibration":
            assert any("NO CALIBRATION CONFIGURED" in (item.value or "") for item in at.markdown)
        for md in at.markdown:
            body = md.value or ""
            # Ensure no multi-line HTML block passed to st.markdown has >=4 leading spaces
            if "<div" in body or "<svg" in body:
                for line in body.splitlines():
                    assert not line.startswith("    "), f"Raw indented HTML detected on {page}: {line!r}"

    at.toggle(key="demo_mode").set_value(False).run()
    assert not at.exception
    assert any("M1 inference is disabled" in (item.value or "") for item in at.caption)
    for page in NAV_PAGES:
        at.radio(key="nav_page").set_value(page).run()
        assert not at.exception, f"Exception (Demo OFF) on page {page}: {at.exception}"
