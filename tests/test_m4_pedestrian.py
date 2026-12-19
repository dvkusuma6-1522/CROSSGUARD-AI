import pytest
from crossguard.calibration.models import Polygon,CoordinateSpace
from crossguard.pedestrian import (PedestrianState,PedestrianStateMachine,PedestrianObservation,
                                   ClearanceEstimator,ClearanceUnavailableReason)
from crossguard.pedestrian.clearance import GroundTrajectoryPoint,CrossingPath
from crossguard.provenance import EvidenceProvenance as P

def poly(name,points): return Polygon(name,tuple(points),CoordinateSpace.GROUND_METERS)

@pytest.fixture
def machine():
    return PedestrianStateMachine(poly("wait",[(0,0),(2,0),(2,2),(0,2)]),
        poly("cross",[(2,0),(4,0),(4,4),(2,4)]),poly("road",[(-2,-2),(6,-2),(6,6),(-2,6)]),
        persistence_frames=2,lost_frames=3)

def obs(t,x,y=1,track_id=5,source=P.OBSERVED): return PedestrianObservation(t,(x,y),track_id,source)

def test_waiting_crossing_cleared_transitions(machine):
    assert machine.update(obs(0,1)).state is PedestrianState.UNKNOWN
    assert machine.update(obs(1,1)).state is PedestrianState.WAITING
    machine.update(obs(2,3)); assert machine.update(obs(3,3)).state is PedestrianState.CROSSING
    machine.update(obs(4,7)); assert machine.update(obs(5,7)).state is PedestrianState.CLEARED

def test_debounce_boundary_flicker_and_lost_track(machine):
    machine.update(obs(0,1)); assert machine.update(obs(1,1)).state is PedestrianState.WAITING
    u=machine.update(obs(2,4.2)); assert u.state is PedestrianState.WAITING and u.degraded
    assert machine.update(None).state is PedestrianState.WAITING
    assert machine.update(None).state is PedestrianState.WAITING
    assert machine.update(None).state is PedestrianState.UNKNOWN

def test_unknown_outside_zones_and_observation_provenance(machine):
    u=machine.update(obs(0,10)); assert u.state is PedestrianState.UNKNOWN and u.degraded
    simulated=machine.update(PedestrianObservation(1,(1,1),5,P.SIMULATED))
    assert simulated.source=="simulated"

def test_invalid_timestamp_and_nonfinite_position_are_degraded(machine):
    first=machine.update(obs(2,1))
    assert first.degraded
    invalid=machine.update(obs(1,1))
    assert invalid.degraded and invalid.reason=="invalid_or_non_monotonic_timestamp"
    bad=machine.update(PedestrianObservation(3,(float("nan"),0),5))
    assert bad.degraded and bad.reason=="non_finite_position"

def test_state_machine_rejects_track_mix_and_cleared_is_terminal_until_reset(machine):
    machine.update(obs(0,1)); machine.update(obs(.5,1))
    assert machine.update(obs(1,3,track_id=9)).reason=="track_id_mismatch"
    machine.update(obs(1,3)); machine.update(obs(1.5,3))
    machine.update(obs(2,7)); cleared=machine.update(obs(2.5,7))
    assert cleared.state is PedestrianState.CLEARED
    assert machine.update(None).state is PedestrianState.CLEARED
    assert machine.update(None).state is PedestrianState.CLEARED
    machine.reset(track_id=9)
    assert machine.state is PedestrianState.UNKNOWN
    assert machine.update(obs(3,1,track_id=9)).state is PedestrianState.UNKNOWN

def clearance(points,**kw):
    args=dict(path=CrossingPath((0,0),(4,0)),now_s=.5,calibration_valid=True,
              calibration_provenance=P.OBSERVED,calibration_rmse_m=.01)
    args.update(kw)
    return ClearanceEstimator().estimate(points,**args)

def pts(coords, times=(0,.25,.5), source=P.OBSERVED):
    return [GroundTrajectoryPoint(t,x,y,source) for t,(x,y) in zip(times,coords)]

def test_clearance_uses_forward_ground_plane_progress_and_calibration():
    result=clearance(pts([(1,0),(1.5,0),(2,0)]))
    assert result.available and result.seconds==pytest.approx(1.0)
    assert result.provenance is P.OBSERVED and result.calibration_rmse_m==pytest.approx(.01)
    assert result.calibration_provenance=="observed"
    assert clearance(pts([(1,0),(1.5,0),(2,0)]),calibration_rmse_m=2).reason is ClearanceUnavailableReason.POOR_CALIBRATION
    assert clearance(pts([(1,0),(1.5,0),(2,0)]),calibration_valid=False).reason is ClearanceUnavailableReason.INVALID_CALIBRATION

def test_clearance_rejects_reverse_lateral_stationary_stale_and_fragmented():
    assert clearance(pts([(2,0),(1.5,0),(1,0)])).reason is ClearanceUnavailableReason.MOVING_AWAY
    assert clearance(pts([(1,0),(1,.5),(1,1)])).reason is ClearanceUnavailableReason.NO_PROGRESS
    assert clearance(pts([(1,0),(1,0),(1,0)])).reason is ClearanceUnavailableReason.NO_PROGRESS
    assert clearance(pts([(1,0),(1.5,0),(2,0)]),now_s=2).reason is ClearanceUnavailableReason.STALE_OBSERVATION
    assert clearance(pts([(1,0),(1.5,0),(2,0)],times=(0,.25,2))).reason is ClearanceUnavailableReason.FRAGMENTED_TRACK
    assert clearance(pts([(1,0),(1.5,0),(2,0)],times=(0,.5,.25))).reason is ClearanceUnavailableReason.INVALID_TRAJECTORY

def test_clearance_provenance_mixed_and_demo_clearance_are_explicit():
    sim=clearance(pts([(1,0),(1.5,0),(2,0)],source=P.SIMULATED),calibration_provenance=P.SIMULATED)
    assert sim.available and sim.provenance is P.SIMULATED
    mixed=clearance(pts([(1,0),(1.5,0),(2,0)]),calibration_provenance=P.SIMULATED)
    assert mixed.available and mixed.provenance is P.SIMULATED
    e=ClearanceEstimator().simulated(5,enabled=True)
    assert e.available and e.provenance is P.SIMULATED and e.source=="demo_configured"
    assert not ClearanceEstimator().simulated(5).available
    assert clearance(pts([(1,0),(1.5,0)] )).reason is ClearanceUnavailableReason.INSUFFICIENT_HISTORY
    assert clearance(pts([(1,0),(1.5,0),(2,0)]),path=None).reason is ClearanceUnavailableReason.INCOMPLETE_GEOMETRY
    with pytest.raises(ValueError): ClearanceEstimator(minimum_samples=float("nan"))
