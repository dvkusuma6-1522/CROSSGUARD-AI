import pytest
from crossguard.conflict_engine import ConflictEngine,ConflictInput,ConflictStage
from crossguard.pedestrian import PedestrianState
from crossguard.provenance import EvidenceProvenance as P

def ci(**kw):
    values=dict(pedestrian_id=1,vehicle_id=2,pedestrian_state=PedestrianState.WAITING,
        pedestrian_near_waiting_zone=True,vehicle_approaching=True,eta_seconds=10.0,
        clearance_seconds=4.0,safety_margin_seconds=1.0,preventive_window_seconds=12.0,
        calibration_valid=True,crossing_geometry_valid=True,track_fresh=True,
        eta_provenance=P.OBSERVED,pedestrian_provenance=P.OBSERVED,
        calibration_provenance=P.OBSERVED,clearance_provenance=P.OBSERVED,clearance_quality="observed_trajectory")
    values.update(kw);return ConflictInput(**values)

def test_stage_a_inside_and_outside_window():
    e=ConflictEngine()
    assert e.evaluate(ci(),now_s=0).pedestrian_message=="WAIT — VEHICLE APPROACHING"
    assert e.evaluate(ci(eta_seconds=12),now_s=0).stage is ConflictStage.STAGE_A
    assert e.evaluate(ci(eta_seconds=12.01),now_s=0).stage is ConflictStage.NONE

def test_stage_b_exact_predicate_and_equal_clearance_plus_margin():
    d=ConflictEngine().evaluate(ci(pedestrian_state=PedestrianState.CROSSING,eta_seconds=5),now_s=0)
    assert d.stage is ConflictStage.STAGE_B and d.driver_message=="SLOW DOWN"
    assert d.pedestrian_message=="DANGER — POTENTIAL CONFLICT" and d.buzzer_active
    assert ConflictEngine().evaluate(ci(pedestrian_state=PedestrianState.CROSSING,eta_seconds=5.01),now_s=0).stage is ConflictStage.NONE

def test_late_threshold_is_strict_and_five_is_not_late():
    e=ConflictEngine()
    d=e.evaluate(ci(pedestrian_state=PedestrianState.CROSSING,eta_seconds=4.999),now_s=0)
    assert d.late_warning
    assert not e.evaluate(ci(pedestrian_state=PedestrianState.CROSSING,eta_seconds=5),now_s=0).late_warning

def test_prerequisites_clearance_missing_and_no_safe_copy():
    e=ConflictEngine()
    for data in [ci(eta_seconds=None),ci(calibration_valid=False),ci(crossing_geometry_valid=False),ci(vehicle_approaching=None),ci(track_fresh=False)]:
        assert not e.evaluate(data,now_s=0).available
    missing=e.evaluate(ci(pedestrian_state=PedestrianState.CROSSING,clearance_seconds=None),now_s=0)
    assert not missing.available and missing.reason=="pedestrian_clearance_unavailable"
    assert "safe" not in str(missing).lower()
    assert e.evaluate(ci(pedestrian_near_waiting_zone=None),now_s=1).reason=="waiting_zone_proximity_unavailable"
    assert e.evaluate(ci(preventive_window_seconds=float("nan")),now_s=1).reason=="invalid_configuration_threshold"
    assert e.evaluate(ci(calibration_valid=None),now_s=1).stage is ConflictStage.UNEVALUABLE
    assert e.evaluate(ci(crossing_geometry_valid=None),now_s=1).stage is ConflictStage.UNEVALUABLE
    assert e.evaluate(ci(track_fresh=None),now_s=1).stage is ConflictStage.UNEVALUABLE
    assert e.evaluate(ci(pedestrian_state=PedestrianState.UNKNOWN),now_s=1).reason=="pedestrian_state_unknown"

def test_distinct_pair_cooldown_and_repeated_pair_suppression():
    e=ConflictEngine(cooldown_seconds=5)
    assert e.evaluate(ci(),now_s=1).event_type
    repeated=e.evaluate(ci(),now_s=2)
    assert repeated.reason=="duplicate_event_suppressed" and repeated.pedestrian_message=="WAIT — VEHICLE APPROACHING"
    assert repeated.event_type is None
    assert e.evaluate(ci(vehicle_id=3),now_s=2).event_type
    assert e.evaluate(ci(),now_s=7).event_type

def test_repeated_stage_b_keeps_warning_and_buzzer_but_deduplicates_events():
    e=ConflictEngine(cooldown_seconds=10)
    data=ci(pedestrian_state=PedestrianState.CROSSING,eta_seconds=2)
    first=e.evaluate(data,now_s=1)
    repeat=e.evaluate(data,now_s=2)
    assert first.event_type=="potential_conflict" and first.buzzer_active
    assert repeat.event_type is None and repeat.buzzer_active
    assert repeat.driver_message=="SLOW DOWN" and repeat.pedestrian_message=="DANGER — POTENTIAL CONFLICT"
    ended=e.evaluate(ci(pedestrian_state=PedestrianState.CLEARED),now_s=3)
    assert ended.stage is ConflictStage.NONE and not ended.buzzer_active

def test_clearance_provenance_normalization_and_conflicts():
    e=ConflictEngine()
    for label in ("SIMULATED","simulated"):
        d=e.evaluate(ci(pedestrian_state=PedestrianState.CROSSING,eta_seconds=2,clearance_provenance=label),now_s=0)
        assert d.stage is ConflictStage.STAGE_B and d.provenance is P.SIMULATED
    assert e.evaluate(ci(pedestrian_state=PedestrianState.CROSSING,eta_seconds=2,clearance_provenance="OBSERVED"),now_s=0).provenance is P.OBSERVED
    assert e.evaluate(ci(pedestrian_state=PedestrianState.CROSSING,eta_seconds=2,clearance_provenance=None),now_s=0).stage is ConflictStage.UNEVALUABLE
    mixed=e.evaluate(ci(pedestrian_state=PedestrianState.CROSSING,eta_seconds=2,eta_provenance=P.SIMULATED),now_s=0)
    assert mixed.stage is ConflictStage.STAGE_B and mixed.provenance is P.SIMULATED
    contradictory=e.evaluate(ci(pedestrian_state=PedestrianState.CROSSING,eta_seconds=2,clearance_provenance=P.SIMULATED,declared_provenance=P.OBSERVED),now_s=0)
    assert contradictory.stage is ConflictStage.UNEVALUABLE
