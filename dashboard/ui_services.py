"""Backend service bridges for M1-M8 state, caching, data loading, and system health."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import uuid

import pandas as pd
import streamlit as st

from crossguard.calibration.models import CameraCalibration, DistanceProvenance
from crossguard.dashboard_state import has_inference_failure
from crossguard.demo import DemoFrame
from crossguard.event_logger.sqlite import EventLogger


def run_m1_video_pipeline(
    file_bytes: bytes,
    filename: str,
    output_root: Path,
    model_name: str,
    image_size: int,
):
    """Execute the unchanged M1 YOLOv8 -> ByteTrack -> VideoPipeline on recorded bytes."""
    from crossguard.detection.detector import DetectorConfig, YoloV8Detector
    from crossguard.pipeline.video import VideoPipeline, VideoPipelineConfig
    from crossguard.tracking.byte_tracker import ByteTrackAdapter

    suffix = Path(filename).suffix.lower()
    if suffix not in {".mp4", ".avi"}:
        raise ValueError("M1 processing supports .mp4 and .avi files")
    output_dir = output_root / f"recorded_m1_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    output_dir.mkdir(parents=True, exist_ok=False)
    with tempfile.NamedTemporaryFile(suffix=suffix) as source:
        source.write(file_bytes)
        source.flush()
        detector = _cached_yolo_detector(model_name, int(image_size))
        tracker = ByteTrackAdapter()
        result = VideoPipeline(
            detector,
            tracker,
            VideoPipelineConfig(input_path=source.name, output_dir=str(output_dir)),
        ).run()
    return result


@st.cache_resource(show_spinner=False, max_entries=1)
def _cached_yolo_detector(model_name: str, image_size: int):
    """Load each selected checkpoint once, only after inference is requested."""
    from crossguard.detection.detector import DetectorConfig, YoloV8Detector

    return YoloV8Detector(
        DetectorConfig(model_path=model_name, image_size=image_size, device="cpu")
    )


@st.cache_data(show_spinner=False)
def load_detections_dataframe(csv_path: str, file_mtime: float) -> pd.DataFrame | None:
    """Load M1 detections.csv into a DataFrame; cached by path and modification time."""
    del file_mtime  # Used as cache key invalidator.
    path = Path(csv_path)
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if df.empty:
        return df
    return df


def get_cached_detections_df(csv_path: str | None) -> pd.DataFrame | None:
    if not csv_path:
        return None
    path = Path(csv_path)
    if not path.is_file():
        return None
    try:
        return load_detections_dataframe(str(path.resolve()), path.stat().st_mtime)
    except Exception:
        return None


def list_workspace_files(directory: str, extensions: tuple[str, ...]) -> list[Path]:
    root = Path(directory)
    if not root.is_dir():
        return []
    return sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in extensions
    )


def load_event_history(database_path: str, limit: int = 500) -> tuple[list[dict], str | None]:
    try:
        rows = EventLogger(database_path).history(limit=limit)
        return rows, None
    except Exception as exc:
        return [], str(exc)


def load_json_records(raw_bytes: bytes) -> list[dict]:
    data = json.loads(raw_bytes.decode("utf-8"))
    if isinstance(data, dict) and "records" in data and isinstance(data["records"], list):
        return data["records"]
    if isinstance(data, list):
        return data
    raise ValueError("JSON file must contain a list of record objects or {'records': [...]}")


def compute_system_health(
    *,
    demo_mode: bool,
    frame: DemoFrame | None,
    db_available: bool,
    db_error: str | None,
    current_m1_result,
    current_inference_key,
    session_state,
    calibration: CameraCalibration | None,
    calibration_error: str | None = None,
    processing_active: bool = False,
) -> list[dict]:
    """Compute honest status for all 8 subsystems using strict allowed states."""
    if demo_mode:
        health_flags = set(frame.health) if frame else set()
        if "CAMERA FAILURE" in health_flags or "MODEL FAILURE" in health_flags:
            det_status = "FAILURE"
            det_detail = "Simulated camera/model fault injected"
        elif frame is not None:
            det_status = "WARNING"
            det_detail = "Simulated object inputs (not live YOLO)"
        else:
            det_status = "UNKNOWN"
            det_detail = "No active demo frame"

        if "TRACKING DEGRADED" in health_flags or "CAMERA FAILURE" in health_flags or "MODEL FAILURE" in health_flags:
            trk_status = "FAILURE" if "CAMERA FAILURE" in health_flags or "MODEL FAILURE" in health_flags else "WARNING"
            trk_detail = "Simulated track lost / degraded"
        elif frame is not None:
            trk_status = "WARNING"
            trk_detail = "Synthetic tracks 101 & 202 (simulated)"
        else:
            trk_status = "UNKNOWN"
            trk_detail = "No active demo frame"

        if "CALIBRATION REQUIRED" in health_flags or (frame and frame.calibration_status == "MISSING"):
            cal_status = "NOT CONFIGURED"
            cal_detail = "Missing calibration scenario active"
        elif frame is not None:
            cal_status = "WARNING"
            cal_detail = "Simulated calibration geometry (not site calibrated)"
        else:
            cal_status = "NOT CONFIGURED"
            cal_detail = "Demo calibration not active"

        if frame is None:
            spd_status, spd_detail = "UNKNOWN", "No demo step evaluated"
            ped_status, ped_detail = "UNKNOWN", "No demo step evaluated"
            cnf_status, cnf_detail = "UNKNOWN", "No demo step evaluated"
        else:
            if frame.speed_estimate.available:
                spd_status = "RUNNING"
                spd_detail = f"M3 active (simulated: {frame.speed_kmh:.1f} km/h)"
            else:
                reason = frame.speed_estimate.reason.value if frame.speed_estimate.reason else "unavailable"
                spd_status = "WARNING"
                spd_detail = f"Unavailable ({reason})"

            if frame.state_update and not frame.state_update.degraded:
                ped_status = "RUNNING"
                ped_detail = f"M4 state: {frame.pedestrian_state} (simulated)"
            else:
                reason = frame.state_update.reason if frame.state_update and frame.state_update.reason else "degraded"
                ped_status = "WARNING"
                ped_detail = f"Degraded ({reason})"

            if frame.decision.available:
                cnf_status = "RUNNING"
                cnf_detail = f"M5 decision: {frame.decision.stage.value} (simulated)"
            else:
                cnf_status = "WARNING"
                cnf_detail = f"Unevaluable ({frame.decision.reason})"

        scope = "SIMULATED"
    else:
        failed = has_inference_failure(session_state, current_inference_key, demo_mode=False)
        if processing_active:
            det_status, det_detail = "RUNNING", "YOLOv8 CPU inference executing"
            trk_status, trk_detail = "RUNNING", "ByteTrack association executing"
        elif failed:
            det_status, det_detail = "FAILURE", "Pipeline failed for selected video/model"
            trk_status, trk_detail = "FAILURE", "Tracking halted due to pipeline failure"
        elif current_m1_result is not None:
            det_status = "READY"
            det_detail = f"{current_m1_result.total_detections} raw detections processed"
            trk_status = "READY"
            trk_detail = f"{current_m1_result.unique_tracking_ids} unique track IDs"
        else:
            det_status, det_detail = "NOT CONFIGURED", "No recorded video processed yet"
            trk_status, trk_detail = "NOT CONFIGURED", "Awaiting recorded video run"

        if calibration_error:
            cal_status = "FAILURE"
            cal_detail = calibration_error
        elif calibration is not None:
            if calibration.metadata.distance_provenance is DistanceProvenance.APPROXIMATE:
                cal_status = "WARNING"
                cal_detail = f"Approximate calibration ({calibration.quality.reprojection_rmse_m:.3f} m RMSE)"
            else:
                cal_status = "READY"
                cal_detail = f"Measured calibration ({calibration.quality.reprojection_rmse_m:.3f} m RMSE)"
        else:
            cal_status = "NOT CONFIGURED"
            cal_detail = "No homography calibration loaded"

        spd_status = "NOT CONFIGURED"
        spd_detail = "Recorded M1 pipeline is not wired to calibrated M3 trajectories"
        ped_status = "NOT CONFIGURED"
        ped_detail = "Recorded M1 pipeline has no live ground-zone state feed"
        cnf_status = "NOT CONFIGURED"
        cnf_detail = "Prerequisites (M3 speed/ETA + M4 state) not connected"
        scope = "OBSERVED"

    db_status = "READY" if db_available else "FAILURE"
    db_detail = "SQLite schema v1 operational" if db_available else f"SQLite error: {db_error}"

    dash_status = "RUNNING" if db_available else "WARNING"
    dash_detail = "UI operational; state isolated from inference" if db_available else "Running with degraded persistence"

    return [
        {"module": "Detection Module", "status": det_status, "detail": det_detail, "scope": scope},
        {"module": "Tracking Module", "status": trk_status, "detail": trk_detail, "scope": scope},
        {"module": "Calibration Module", "status": cal_status, "detail": cal_detail, "scope": scope},
        {"module": "Speed Estimation", "status": spd_status, "detail": spd_detail, "scope": scope},
        {"module": "Pedestrian State", "status": ped_status, "detail": ped_detail, "scope": scope},
        {"module": "Conflict Engine", "status": cnf_status, "detail": cnf_detail, "scope": scope},
        {"module": "Event Database", "status": db_status, "detail": db_detail, "scope": "LOCAL"},
        {"module": "Dashboard Status", "status": dash_status, "detail": dash_detail, "scope": "LOCAL"},
    ]


def overall_system_status(health_rows: list[dict]) -> str:
    statuses = {row["status"] for row in health_rows}
    if "FAILURE" in statuses:
        return "FAILURE"
    if "WARNING" in statuses:
        return "WARNING"
    if "RUNNING" in statuses:
        return "RUNNING"
    if "READY" in statuses:
        return "READY"
    return "UNKNOWN"
