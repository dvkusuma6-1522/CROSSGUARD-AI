import pytest
from crossguard.speed_estimation import SpeedEstimator, TrajectoryPoint, SpeedUnavailableReason
from crossguard.arrival_estimation import ArrivalEstimator, ArrivalUnavailableReason
from crossguard.provenance import EvidenceProvenance as P

def traj(xs,ts=(0,.25,.5),source=P.OBSERVED):
    return [TrajectoryPoint(t,x,0,source) for t,x in zip(ts,xs)]

def estimate(estimator,points,**kw):
    args=dict(now_s=points[-1].timestamp_s,calibration_valid=True,calibration_provenance=P.OBSERVED,calibration_rmse_m=.01)
    args.update(kw)
    return estimator.estimate(points,**args)

def test_known_calibrated_trajectory_and_unit_conversion():
    result=estimate(SpeedEstimator(window_s=3,minimum_samples=3),traj((0,.5,1)))
    assert result.available and result.speed_mps==pytest.approx(2)
    assert result.speed_kmh==pytest.approx(7.2)

@pytest.mark.parametrize("points,reason",[
    (traj((0,1,2),(0,.5,.25)),SpeedUnavailableReason.INVALID_TIMESTAMP),
    ([TrajectoryPoint(0,0,0),TrajectoryPoint(.25,float('nan'),0),TrajectoryPoint(.5,2,0)],SpeedUnavailableReason.NON_FINITE_POSITION),
])
def test_invalid_trajectory_rejected(points,reason):
    assert SpeedEstimator().estimate(points,now_s=.5,calibration_valid=True,calibration_provenance=P.OBSERVED,calibration_rmse_m=.01).reason is reason

def test_stale_insufficient_calibration_and_moving_camera():
    estimator=SpeedEstimator()
    points=traj((0,1,2))
    args=dict(calibration_valid=True,calibration_provenance=P.OBSERVED,calibration_rmse_m=.01)
    assert estimator.estimate(points,now_s=5,**args).reason is SpeedUnavailableReason.STALE_OBSERVATION
    assert estimator.estimate(points[:2],now_s=.5,**args).reason is SpeedUnavailableReason.INSUFFICIENT_HISTORY
    assert estimator.estimate(points,now_s=.5,calibration_valid=False,calibration_provenance=P.OBSERVED,calibration_rmse_m=.01).reason is SpeedUnavailableReason.INVALID_CALIBRATION
    assert estimator.estimate(points,now_s=.5,camera_moving=True,**args).reason is SpeedUnavailableReason.MOVING_CAMERA
    assert estimator.estimate(points,now_s=.5,calibration_valid=True,calibration_provenance=P.OBSERVED,calibration_rmse_m=.01).available

def test_speed_rejects_extreme_speed_nan_configuration_and_fragmentation():
    with pytest.raises(ValueError): SpeedEstimator(stale_after_s=float('nan'))
    with pytest.raises(ValueError): SpeedEstimator(max_plausible_speed_mps=float('nan'))
    with pytest.raises(ValueError): SpeedEstimator(minimum_samples=float('nan'))
    extreme=estimate(SpeedEstimator(max_plausible_speed_mps=40),traj((0,20,40)))
    assert extreme.reason is SpeedUnavailableReason.IMPLAUSIBLE_SPEED and extreme.speed_mps is None
    fragmented=traj((0,1,2),(0,.25,2.0))
    assert estimate(SpeedEstimator(max_inter_observation_gap_s=.5),fragmented).reason is SpeedUnavailableReason.FRAGMENTED_TRACK

def test_speed_rejects_poor_calibration_and_propagates_simulation():
    points=traj((0,1,2))
    poor=SpeedEstimator().estimate(points,now_s=.5,calibration_valid=True,calibration_provenance=P.OBSERVED,calibration_rmse_m=2)
    assert poor.reason is SpeedUnavailableReason.POOR_CALIBRATION
    sim=estimate(SpeedEstimator(),traj((0,1,2),source=P.SIMULATED),calibration_provenance=P.SIMULATED)
    assert sim.available and sim.provenance is P.SIMULATED

def test_eta_rejects_moving_away_zero_speed_and_missing_calibration():
    e=ArrivalEstimator()
    common=dict(distance_to_crossing_m=20,speed_toward_crossing_mps=2,track_timestamps_s=(0,.25,.5),now_s=.5,
        calibration_valid=True,crossing_geometry_valid=True,track_continuity_valid=True,
        provenance=P.OBSERVED,calibration_provenance=P.OBSERVED)
    assert e.estimate(**common,approaching=False).reason is ArrivalUnavailableReason.NOT_APPROACHING
    assert e.estimate(**{**common,"speed_toward_crossing_mps":0},approaching=True).reason is ArrivalUnavailableReason.INVALID_SPEED
    assert e.estimate(**{**common,"calibration_valid":False},approaching=True).reason is ArrivalUnavailableReason.INVALID_CALIBRATION
    assert e.estimate(**common,approaching=None).reason is ArrivalUnavailableReason.AMBIGUOUS_DIRECTION
    assert e.estimate(**{**common,"now_s":2},approaching=True).reason is ArrivalUnavailableReason.STALE_TRACK
    assert e.estimate(**{**common,"max_track_age_s":float('nan')},approaching=True).reason is ArrivalUnavailableReason.STALE_TRACK
    assert e.estimate(**{**common,"track_continuity_valid":False},approaching=True).reason is ArrivalUnavailableReason.FRAGMENTED_TRACK
    assert e.estimate(**{**common,"track_timestamps_s":(.5,)},approaching=True).reason is ArrivalUnavailableReason.INSUFFICIENT_HISTORY

def test_eta_formula_zero_boundary_and_missing_crossing_geometry():
    e=ArrivalEstimator()
    args=dict(distance_to_crossing_m=10,speed_toward_crossing_mps=2,approaching=True,track_timestamps_s=(0,.25,.5),now_s=.5,
              calibration_valid=True,crossing_geometry_valid=True,track_continuity_valid=True,
              provenance=P.OBSERVED,calibration_provenance=P.OBSERVED)
    assert e.estimate(**args).eta_seconds==pytest.approx(5)
    assert e.estimate(**{**args,"distance_to_crossing_m":0}).eta_seconds==0
    assert e.estimate(**{**args,"crossing_geometry_valid":False}).reason is ArrivalUnavailableReason.MISSING_CROSSING_GEOMETRY
