from datetime import datetime
import sqlite3
from crossguard.event_logger import EventLogger,EventRecord
from crossguard.alerts import map_decision,system_health_message
from crossguard.conflict_engine import ConflictEngine,ConflictInput
from crossguard.pedestrian import PedestrianState

def test_sqlite_round_trip_nullable_utc_and_source(tmp_path):
    logger=EventLogger(tmp_path/"events.sqlite3")
    observed=logger.log(EventRecord("potential_conflict",pedestrian_track_id=3,vehicle_track_id=4,
        eta_seconds=2.5,late_warning=True,source="observed",quality={"q":"good"}))
    simulated=logger.log(EventRecord("potential_conflict",source="simulated"))
    uppercase=logger.log(EventRecord("potential_conflict",source="SIMULATED"))
    assert observed.saved and simulated.saved and uppercase.saved
    rows=logger.history(source="simulated")
    assert len(rows)==2 and rows[0]["source"]=="simulated" and rows[0]["eta_seconds"] is None
    row=logger.history(source="observed")[0]
    assert row["pedestrian_track_id"]==3 and row["quality"]=={"q":"good"}
    assert datetime.fromisoformat(row["timestamp_utc"].replace("Z","+00:00")).utcoffset().total_seconds()==0

def test_sqlite_failure_is_visible_and_not_reported_as_saved(tmp_path,monkeypatch):
    logger=EventLogger(tmp_path/"events.sqlite3")
    from contextlib import contextmanager
    @contextmanager
    def fail(): raise OSError("disk unavailable")
    monkeypatch.setattr(logger,"_connection",fail)
    result=logger.log(EventRecord("test"))
    assert not result.saved and result.event_id is None and "disk unavailable" in result.error

def test_alert_mapping_and_health_use_approved_copy():
    decision=ConflictEngine().evaluate(ConflictInput(1,2,PedestrianState.CROSSING,False,True,3,
        clearance_seconds=4,clearance_quality="demo_only",calibration_valid=True,crossing_geometry_valid=True,
        track_fresh=True,eta_provenance="SIMULATED",pedestrian_provenance="SIMULATED",
        calibration_provenance="SIMULATED",clearance_provenance="SIMULATED"),now_s=0)
    alert=map_decision(decision)
    assert alert.driver=="SLOW DOWN" and alert.pedestrian=="DANGER — POTENTIAL CONFLICT"
    assert alert.buzzer_active and alert.source_label=="SIMULATED"
    assert system_health_message(camera_ok=False,model_ok=False)==("CAMERA FAILURE","MODEL FAILURE")

def test_memory_database_persists_across_operations():
    logger=EventLogger(":memory:")
    result=logger.log(EventRecord("probe",source="OBSERVED"))
    assert result.saved and len(logger.history(source="observed"))==1

def test_schema_v0_migrates_rows_and_unknown_schema_is_not_relabelled(tmp_path):
    path=tmp_path/"legacy.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE schema_version(version INTEGER NOT NULL)")
        db.execute("INSERT INTO schema_version VALUES(0)")
        db.execute("CREATE TABLE events(id INTEGER PRIMARY KEY,timestamp TEXT,event_type TEXT,speed_mps REAL)")
        db.execute("INSERT INTO events VALUES(7,'2026-01-01T00:00:00Z','legacy',4.5)")
    logger=EventLogger(path)
    row=logger.history()[0]
    assert row["id"]==7 and row["event_type"]=="legacy" and row["speed_mps"]==4.5 and row["source"]=="observed"
    with sqlite3.connect(path) as db: assert db.execute("SELECT version FROM schema_version").fetchone()==(1,)

    unversioned=tmp_path/"unversioned.sqlite3"
    with sqlite3.connect(unversioned) as db: db.execute("CREATE TABLE events(id INTEGER)")
    import pytest
    with pytest.raises(RuntimeError,match="unversioned"):
        EventLogger(unversioned)
