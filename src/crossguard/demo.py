"""Deterministic CPU-only simulation scenarios for the dashboard demonstration."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from crossguard.pedestrian.state import PedestrianState, PedestrianStateMachine, PedestrianObservation
from crossguard.pedestrian.clearance import ClearanceEstimator, CrossingPath, GroundTrajectoryPoint
from crossguard.conflict_engine.engine import ConflictEngine, ConflictInput, ConflictDecision
from crossguard.event_logger.sqlite import EventLogger, EventRecord, LogResult
from crossguard.speed_estimation import SpeedEstimator, TrajectoryPoint
from crossguard.arrival_estimation import ArrivalEstimator
from crossguard.alerts import AlertOutput, map_decision
from crossguard.calibration.models import CoordinateSpace, Polygon
from crossguard.provenance import EvidenceProvenance

SCENARIOS={
 "approach_and_conflict":"Vehicle approaching → preventive warning → crossing → potential conflict",
 "vehicle_moving_away":"Vehicle moving away",
 "no_pedestrian":"No pedestrian present",
 "pedestrian_cleared":"Pedestrian already cleared",
 "missing_calibration":"Missing calibration",
 "lost_vehicle_track":"Lost vehicle track",
 "missing_clearance":"Missing pedestrian clearance estimate",
 "camera_model_failure":"Camera/model failure",
}

@dataclass(frozen=True)
class DemoFrame:
    scenario: str
    step: int
    title: str
    pedestrian_state: str
    vehicle_state: str
    speed_kmh: float | None
    eta_seconds: float | None
    clearance_seconds: float | None
    calibration_status: str
    health: tuple[str,...]
    decision: ConflictDecision
    speed_estimate: object
    arrival_estimate: object
    state_update: object
    clearance_estimate: object
    alert: AlertOutput
    source: str="SIMULATED"
    log_result: LogResult | None=None

class DemoRunner:
    def __init__(self, database_path: str | Path="outputs/crossguard_events.sqlite3"):
        self.logger=EventLogger(database_path)
        self._engines: dict[str,ConflictEngine]={}
        self._logged: set[tuple[str,int]]=set()

    def step_count(self, scenario: str) -> int:
        if scenario not in SCENARIOS: raise ValueError(f"unknown demo scenario: {scenario}")
        return 4 if scenario=="approach_and_conflict" else 1

    def step(self, scenario: str, step: int, *, persist_event: bool = True) -> DemoFrame:
        if scenario not in SCENARIOS: raise ValueError(f"unknown demo scenario: {scenario}")
        if step<0 or step>=self.step_count(scenario): raise ValueError("step outside scenario timeline")
        state=PedestrianState.UNKNOWN; near=True; calibrated=scenario not in {"missing_calibration","camera_model_failure"}; fresh=scenario not in {"lost_vehicle_track","camera_model_failure"}; health=()
        titles={"approach_and_conflict":("Vehicle detected approaching; pedestrian waiting","Stage A preventive warning","Pedestrian entered crossing","Stage B potential conflict; simulated buzzer"),
          "vehicle_moving_away":"Vehicle moving away; no approach warning","no_pedestrian":"No pedestrian track present",
          "pedestrian_cleared":"Pedestrian cleared; no active pair","missing_calibration":"Calibration missing; estimates unavailable",
          "lost_vehicle_track":"Vehicle track lost; decision degraded","missing_clearance":"Clearance history unavailable; Stage B blocked",
          "camera_model_failure":"Camera/model failure; no current detections"}
        title=titles[scenario][step] if scenario=="approach_and_conflict" else titles[scenario]
        if scenario=="no_pedestrian": near=False
        if scenario=="missing_calibration": health=("CALIBRATION REQUIRED",)
        if scenario=="lost_vehicle_track": health=("TRACKING DEGRADED",)
        if scenario=="camera_model_failure": health=("CAMERA FAILURE","MODEL FAILURE")

        # Every demo estimate is produced by the same M3/M4 components used by the application.
        now_s=(0.5*step if scenario=="approach_and_conflict" and step<2 else 1.5+max(0,step-2))
        p=EvidenceProvenance.SIMULATED
        moving_away=scenario=="vehicle_moving_away"
        longitudinal=(30.0,27.5,25.0) if not moving_away else (25.0,27.5,30.0)
        vehicle_samples=[TrajectoryPoint(now_s-0.5+i*0.25,longitudinal[i],0.0,p) for i in range(3)]
        if not fresh: vehicle_samples=[]
        speed_estimate=SpeedEstimator(window_s=1,minimum_samples=3,max_inter_observation_gap_s=0.3).estimate(
            vehicle_samples,now_s=now_s,calibration_valid=calibrated,
            calibration_provenance=p,calibration_rmse_m=0.01)
        distances={0:180.0,1:100.0,2:60.0,3:15.0}
        distance=distances.get(step,60.0) if scenario=="approach_and_conflict" else 60.0
        timestamps=[x.timestamp_s for x in vehicle_samples]
        approaching=speed_estimate.available and speed_estimate.velocity_x_mps<0
        arrival_estimate=ArrivalEstimator().estimate(distance_to_crossing_m=distance,
            speed_toward_crossing_mps=speed_estimate.speed_mps if approaching else None,
            approaching=approaching if speed_estimate.available else None,track_timestamps_s=timestamps,
            now_s=now_s,calibration_valid=calibrated,crossing_geometry_valid=calibrated,
            track_continuity_valid=fresh,provenance=p,calibration_provenance=p)

        waiting=Polygon("waiting",((0,0),(2,0),(2,2),(0,2)),CoordinateSpace.GROUND_METERS)
        crossing=Polygon("crossing",((2,0),(6,0),(6,4),(2,4)),CoordinateSpace.GROUND_METERS)
        road=Polygon("road",((-2,-2),(8,-2),(8,6),(-2,6)),CoordinateSpace.GROUND_METERS)
        state_machine=PedestrianStateMachine(waiting,crossing,road,persistence_frames=2,lost_frames=3,track_id=101)
        pedestrian_points=[] if scenario=="no_pedestrian" else [(0.0,(1.0,1.0))]
        if step>=1 or scenario!="approach_and_conflict": pedestrian_points += [(0.5,(1.0,1.0))]
        if scenario=="approach_and_conflict" and step>=2:
            pedestrian_points += [(1.0,(2.5,1.0)),(1.5,(3.0,1.0))]
            if step>=3: pedestrian_points += [(2.0,(3.5,1.0)),(2.5,(4.0,1.0))]
        elif scenario=="pedestrian_cleared":
            pedestrian_points += [(1.0,(2.5,1.0)),(1.5,(3.0,1.0)),(2.0,(7.0,1.0)),(2.5,(7.0,1.0))]
            now_s=2.5
        elif scenario in {"missing_calibration","lost_vehicle_track","camera_model_failure","missing_clearance"}:
            pedestrian_points += [(1.0,(2.5,1.0)),(1.5,(3.0,1.0))]
        state_update=None
        for timestamp,point in pedestrian_points:
            state_update=state_machine.update(PedestrianObservation(timestamp,point,101,p))
        if scenario=="no_pedestrian":
            state_update=state_machine.update(None)
        state=state_update.state if state_update else PedestrianState.UNKNOWN
        clearance_estimate=None
        if state is PedestrianState.CROSSING and scenario!="missing_clearance":
            path=CrossingPath((2.0,1.0),(6.0,1.0))
            samples=[GroundTrajectoryPoint(0.5,2.5,1.0,p),GroundTrajectoryPoint(1.0,3.0,1.0,p),GroundTrajectoryPoint(1.5,3.5,1.0,p)]
            if step>=3 and scenario=="approach_and_conflict":
                samples=[GroundTrajectoryPoint(1.5,3.5,1.0,p),GroundTrajectoryPoint(2.0,4.0,1.0,p),GroundTrajectoryPoint(2.5,4.5,1.0,p)]
            clearance_estimate=ClearanceEstimator().estimate(samples,path=path,now_s=now_s,
                calibration_valid=calibrated,calibration_provenance=p,calibration_rmse_m=0.01)
        eta=arrival_estimate.eta_seconds if arrival_estimate.available else None
        clearance=clearance_estimate.seconds if clearance_estimate and clearance_estimate.available else None
        input_data=ConflictInput(pedestrian_id=101,vehicle_id=202,pedestrian_state=state,
             pedestrian_near_waiting_zone=near,vehicle_approaching=approaching if speed_estimate.available else None,
             eta_seconds=eta,clearance_seconds=clearance,safety_margin_seconds=1.0,preventive_window_seconds=12.0,
             calibration_valid=calibrated,crossing_geometry_valid=calibrated,track_fresh=fresh,
             eta_provenance=arrival_estimate.provenance,pedestrian_provenance=state_update.provenance if state_update else None,
             clearance_provenance=clearance_estimate.provenance if clearance_estimate else None,
             clearance_quality=clearance_estimate.quality if clearance_estimate else None,
             calibration_provenance=p)
        engine=self._engines.setdefault(scenario,ConflictEngine(cooldown_seconds=0))
        decision=engine.evaluate(input_data,now_s=float(step))
        log_result=None
        event_key=(scenario,step)
        if persist_event and decision.event_type and event_key not in self._logged:
            log_result=self.logger.log(EventRecord(event_type=decision.event_type,
                pedestrian_track_id=101,vehicle_track_id=202,vehicle_category="car",
                speed_mps=speed_estimate.speed_mps,eta_seconds=eta,conflict_stage=decision.stage.value,
                late_warning=decision.late_warning,quality={"input":"deterministic_demo"},
                calibration_provenance="SIMULATED",configuration_version="demo-v1",
                video_reference=scenario,source=decision.provenance or p))
            if log_result.saved: self._logged.add(event_key)
        alert=map_decision(decision)
        return DemoFrame(scenario,step,title,state.value,"moving away" if moving_away else "approaching",
            speed_estimate.speed_kmh if speed_estimate.available else None,eta,clearance,
            "SIMULATED CALIBRATION" if calibrated else "MISSING",health,decision,speed_estimate,
            arrival_estimate,state_update,clearance_estimate,alert,"SIMULATED",log_result)
