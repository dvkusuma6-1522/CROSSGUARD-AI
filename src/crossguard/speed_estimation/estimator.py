"""Finite-window speed estimation from calibrated ground-plane positions only."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Sequence
from crossguard.provenance import EvidenceProvenance, normalize_provenance


class SpeedUnavailableReason(str, Enum):
    INSUFFICIENT_HISTORY="insufficient_history"; INVALID_TIMESTAMP="invalid_timestamp"
    NON_FINITE_POSITION="non_finite_position"; STALE_OBSERVATION="stale_observation"
    INVALID_CALIBRATION="invalid_calibration"; MOVING_CAMERA="moving_camera_unsupported"
    LOW_BASELINE="insufficient_displacement"; MISSING_CURRENT_TIME="current_time_unavailable"
    FRAGMENTED_TRACK="fragmented_track"; IMPLAUSIBLE_SPEED="implausible_speed"
    MISSING_PROVENANCE="missing_or_invalid_provenance"; POOR_CALIBRATION="poor_calibration_quality"

@dataclass(frozen=True)
class TrajectoryPoint:
    """Ground-plane point in metres with sample provenance."""
    timestamp_s: float
    x_m: float
    y_m: float
    provenance: EvidenceProvenance | str = EvidenceProvenance.OBSERVED

@dataclass(frozen=True)
class SpeedEstimate:
    available: bool
    speed_mps: float | None
    speed_kmh: float | None
    velocity_x_mps: float | None
    velocity_y_mps: float | None
    quality: str
    reason: SpeedUnavailableReason | None = None
    sample_count: int = 0
    time_span_s: float | None = None
    provenance: EvidenceProvenance | None = None
    calibration_provenance: EvidenceProvenance | None = None

class SpeedEstimator:
    """Finite-window speed. The 40 m/s default is a conservative prototype gate, not a validated limit."""
    def __init__(self, window_s: float=2.0, minimum_samples: int=3,
                 minimum_displacement_m: float=0.1, stale_after_s: float=1.0,
                 max_inter_observation_gap_s: float=0.5, max_plausible_speed_mps: float=40.0,
                 max_calibration_rmse_m: float=0.25) -> None:
        values=(window_s,minimum_displacement_m,stale_after_s,max_inter_observation_gap_s,
                max_plausible_speed_mps,max_calibration_rmse_m)
        if not all(math.isfinite(v) for v in values): raise ValueError("speed configuration values must be finite")
        if (window_s<=0 or isinstance(minimum_samples,bool) or not isinstance(minimum_samples,int) or minimum_samples<3
                or minimum_displacement_m<0 or stale_after_s<=0 or max_inter_observation_gap_s<=0
                or max_plausible_speed_mps<=0 or max_calibration_rmse_m<=0):
            raise ValueError("speed thresholds must be positive; minimum displacement may be zero")
        self.window_s=window_s; self.minimum_samples=minimum_samples
        self.minimum_displacement_m=minimum_displacement_m; self.stale_after_s=stale_after_s
        self.max_inter_observation_gap_s=max_inter_observation_gap_s
        self.max_plausible_speed_mps=max_plausible_speed_mps; self.max_calibration_rmse_m=max_calibration_rmse_m

    @staticmethod
    def _unavailable(reason,count=0,provenance=None,calibration_provenance=None):
        return SpeedEstimate(False,None,None,None,None,"unavailable",reason,count,None,provenance,calibration_provenance)

    def estimate(self,trajectory: Sequence[TrajectoryPoint],*,now_s: float|None,
                 calibration_valid: bool|None,calibration_provenance: EvidenceProvenance|str|None,
                 calibration_rmse_m: float|None,camera_moving: bool=False) -> SpeedEstimate:
        provenance_values=[normalize_provenance(p.provenance) for p in trajectory]
        if not provenance_values or any(p is None for p in provenance_values):
            return self._unavailable(SpeedUnavailableReason.MISSING_PROVENANCE,len(trajectory))
        provenance=EvidenceProvenance.SIMULATED if EvidenceProvenance.SIMULATED in provenance_values else EvidenceProvenance.OBSERVED
        cal_source=normalize_provenance(calibration_provenance)
        if cal_source is None: return self._unavailable(SpeedUnavailableReason.MISSING_PROVENANCE,len(trajectory),provenance)
        provenance=EvidenceProvenance.SIMULATED if cal_source is EvidenceProvenance.SIMULATED else provenance
        if calibration_valid is not True: return self._unavailable(SpeedUnavailableReason.INVALID_CALIBRATION,len(trajectory),provenance,cal_source)
        if calibration_rmse_m is None or not math.isfinite(calibration_rmse_m):
            return self._unavailable(SpeedUnavailableReason.POOR_CALIBRATION,len(trajectory),provenance,cal_source)
        if calibration_rmse_m>self.max_calibration_rmse_m:
            return self._unavailable(SpeedUnavailableReason.POOR_CALIBRATION,len(trajectory),provenance,cal_source)
        if camera_moving: return self._unavailable(SpeedUnavailableReason.MOVING_CAMERA,len(trajectory),provenance,cal_source)
        if len(trajectory)<self.minimum_samples: return self._unavailable(SpeedUnavailableReason.INSUFFICIENT_HISTORY,len(trajectory),provenance,cal_source)
        values=[(p.timestamp_s,p.x_m,p.y_m) for p in trajectory]
        if not all(math.isfinite(v) for sample in values for v in sample):
            return self._unavailable(SpeedUnavailableReason.NON_FINITE_POSITION,len(trajectory),provenance,cal_source)
        if any(b[0]<=a[0] for a,b in zip(values,values[1:])):
            return self._unavailable(SpeedUnavailableReason.INVALID_TIMESTAMP,len(trajectory),provenance,cal_source)
        if any(b[0]-a[0]>self.max_inter_observation_gap_s for a,b in zip(values,values[1:])):
            return self._unavailable(SpeedUnavailableReason.FRAGMENTED_TRACK,len(trajectory),provenance,cal_source)
        if now_s is None: return self._unavailable(SpeedUnavailableReason.MISSING_CURRENT_TIME,len(trajectory),provenance,cal_source)
        if not math.isfinite(now_s) or now_s<values[-1][0] or now_s-values[-1][0]>self.stale_after_s:
            return self._unavailable(SpeedUnavailableReason.STALE_OBSERVATION,len(trajectory),provenance,cal_source)
        selected=[p for p in values if values[-1][0]-p[0]<=self.window_s]
        if len(selected)<self.minimum_samples: return self._unavailable(SpeedUnavailableReason.INSUFFICIENT_HISTORY,len(selected),provenance,cal_source)
        ts=[p[0]-selected[0][0] for p in selected]; mean_t=sum(ts)/len(ts)
        denom=sum((t-mean_t)**2 for t in ts)
        if denom<=0: return self._unavailable(SpeedUnavailableReason.INVALID_TIMESTAMP,len(selected),provenance,cal_source)
        def slope(index):
            vals=[p[index] for p in selected]; mean=sum(vals)/len(vals)
            return sum((t-mean_t)*(v-mean) for t,v in zip(ts,vals))/denom
        vx,vy=slope(1),slope(2); speed=math.hypot(vx,vy)
        if speed<self.minimum_displacement_m/max(ts[-1],1e-9): return self._unavailable(SpeedUnavailableReason.LOW_BASELINE,len(selected),provenance,cal_source)
        if speed>self.max_plausible_speed_mps: return self._unavailable(SpeedUnavailableReason.IMPLAUSIBLE_SPEED,len(selected),provenance,cal_source)
        return SpeedEstimate(True,speed,speed*3.6,vx,vy,"ground_plane_least_squares",None,len(selected),ts[-1],provenance,cal_source)
