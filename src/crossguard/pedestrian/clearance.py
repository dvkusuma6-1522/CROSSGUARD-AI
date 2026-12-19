from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import math
from collections.abc import Sequence
from crossguard.provenance import EvidenceProvenance, normalize_provenance

class ClearanceUnavailableReason(str, Enum):
    INSUFFICIENT_HISTORY="insufficient_history"; INCOMPLETE_GEOMETRY="incomplete_crossing_geometry"
    INVALID_TRAJECTORY="invalid_trajectory"; NO_PROGRESS="insufficient_directional_progress"
    MOVING_AWAY="moving_away_from_exit"; STALE_OBSERVATION="stale_observation"
    INVALID_CALIBRATION="invalid_calibration"; POOR_CALIBRATION="poor_calibration_quality"
    FRAGMENTED_TRACK="fragmented_track"; EXIT_REACHED="exit_already_reached"
    MISSING_PROVENANCE="missing_or_contradictory_provenance"

@dataclass(frozen=True)
class GroundTrajectoryPoint:
    """A ground-plane position in metres, never image pixels."""
    timestamp_s: float
    x_m: float
    y_m: float
    provenance: EvidenceProvenance | str

@dataclass(frozen=True)
class CrossingPath:
    entry_xy_m: tuple[float,float]
    exit_xy_m: tuple[float,float]

    def __post_init__(self):
        if not all(math.isfinite(v) for p in (self.entry_xy_m,self.exit_xy_m) for v in p):
            raise ValueError("crossing entry/exit coordinates must be finite metres")
        if math.dist(self.entry_xy_m,self.exit_xy_m)<=1e-6:
            raise ValueError("crossing entry and exit must differ")

@dataclass(frozen=True)
class ClearanceEstimate:
    available: bool
    seconds: float | None
    source: str
    quality: str
    reason: ClearanceUnavailableReason | None = None
    provenance: EvidenceProvenance | None = None
    calibration_rmse_m: float | None = None
    calibration_provenance: str | None = None

class ClearanceEstimator:
    def __init__(self,minimum_samples:int=3,max_inter_observation_gap_s:float=0.5,
                 stale_after_s:float=0.75,minimum_directional_progress_m:float=0.1,
                 max_calibration_rmse_m:float=0.25) -> None:
        values=(max_inter_observation_gap_s,stale_after_s,minimum_directional_progress_m,max_calibration_rmse_m)
        if (not all(math.isfinite(v) for v in values) or isinstance(minimum_samples,bool)
                or not isinstance(minimum_samples,int) or minimum_samples<3 or min(values)<=0):
            raise ValueError("clearance estimator thresholds must be finite and positive")
        self.minimum_samples=minimum_samples; self.max_gap=max_inter_observation_gap_s
        self.stale_after=stale_after_s; self.minimum_progress=minimum_directional_progress_m
        self.max_rmse=max_calibration_rmse_m

    def estimate(self,trajectory:Sequence[GroundTrajectoryPoint],*,path:CrossingPath|None,now_s:float,
                 calibration_valid:bool|None,calibration_provenance:EvidenceProvenance|str|None,
                 calibration_rmse_m:float|None)->ClearanceEstimate:
        sample_sources=[normalize_provenance(p.provenance) for p in trajectory]
        if not sample_sources or any(s is None for s in sample_sources):
            return self._unavailable(ClearanceUnavailableReason.MISSING_PROVENANCE)
        source=EvidenceProvenance.SIMULATED if EvidenceProvenance.SIMULATED in sample_sources else EvidenceProvenance.OBSERVED
        cal_source=normalize_provenance(calibration_provenance)
        if cal_source is None:
            return self._unavailable(ClearanceUnavailableReason.MISSING_PROVENANCE,source)
        cal_label=(calibration_provenance.value if isinstance(calibration_provenance,EvidenceProvenance)
                   else str(calibration_provenance).strip().lower())
        source=EvidenceProvenance.SIMULATED if EvidenceProvenance.SIMULATED in (source,cal_source) else source
        if path is None: return self._unavailable(ClearanceUnavailableReason.INCOMPLETE_GEOMETRY,source,calibration_provenance=cal_label)
        if calibration_valid is not True: return self._unavailable(ClearanceUnavailableReason.INVALID_CALIBRATION,source,calibration_provenance=cal_label)
        if calibration_rmse_m is None or not math.isfinite(calibration_rmse_m) or calibration_rmse_m>self.max_rmse:
            return self._unavailable(ClearanceUnavailableReason.POOR_CALIBRATION,source,calibration_provenance=cal_label)
        if len(trajectory)<self.minimum_samples: return self._unavailable(ClearanceUnavailableReason.INSUFFICIENT_HISTORY,source,calibration_provenance=cal_label)
        vals=[(p.timestamp_s,p.x_m,p.y_m) for p in trajectory]
        if not math.isfinite(now_s) or not all(math.isfinite(v) for row in vals for v in row):
            return self._unavailable(ClearanceUnavailableReason.INVALID_TRAJECTORY,source,calibration_provenance=cal_label)
        if any(b[0]<=a[0] for a,b in zip(vals,vals[1:])):
            return self._unavailable(ClearanceUnavailableReason.INVALID_TRAJECTORY,source,calibration_provenance=cal_label)
        if any(b[0]-a[0]>self.max_gap for a,b in zip(vals,vals[1:])):
            return self._unavailable(ClearanceUnavailableReason.FRAGMENTED_TRACK,source,calibration_provenance=cal_label)
        if now_s<vals[-1][0] or now_s-vals[-1][0]>self.stale_after:
            return self._unavailable(ClearanceUnavailableReason.STALE_OBSERVATION,source,calibration_provenance=cal_label)
        ex,ey=path.entry_xy_m; dx=path.exit_xy_m[0]-ex; dy=path.exit_xy_m[1]-ey
        length=math.hypot(dx,dy); ux,uy=dx/length,dy/length
        progress=[(x-ex)*ux+(y-ey)*uy for _,x,y in vals]
        net=progress[-1]-progress[0]
        if net < -self.minimum_progress: return self._unavailable(ClearanceUnavailableReason.MOVING_AWAY,source,calibration_provenance=cal_label)
        if net < self.minimum_progress: return self._unavailable(ClearanceUnavailableReason.NO_PROGRESS,source,calibration_provenance=cal_label)
        remaining=length-progress[-1]
        if remaining<=0: return self._unavailable(ClearanceUnavailableReason.EXIT_REACHED,source,calibration_provenance=cal_label)
        ts=[t-vals[0][0] for t,_,_ in vals]; mean_t=sum(ts)/len(ts)
        denom=sum((t-mean_t)**2 for t in ts)
        if denom<=0: return self._unavailable(ClearanceUnavailableReason.INVALID_TRAJECTORY,source,calibration_provenance=cal_label)
        mean_p=sum(progress)/len(progress)
        velocity=sum((t-mean_t)*(p-mean_p) for t,p in zip(ts,progress))/denom
        if velocity<=0: return self._unavailable(ClearanceUnavailableReason.MOVING_AWAY,source,calibration_provenance=cal_label)
        return ClearanceEstimate(True,remaining/velocity,"ground_plane_directional_trajectory",
                                 "low_sampled_constant_velocity",None,source,calibration_rmse_m,cal_label)

    @staticmethod
    def _unavailable(reason,provenance=None,calibration_provenance=None):
        return ClearanceEstimate(False,None,"unavailable","unavailable",reason,provenance,None,calibration_provenance)

    @staticmethod
    def simulated(seconds:float,*,enabled:bool=False)->ClearanceEstimate:
        if not enabled: return ClearanceEstimator._unavailable(ClearanceUnavailableReason.MISSING_PROVENANCE)
        if not math.isfinite(seconds) or seconds<=0: raise ValueError("simulated clearance must be positive and finite")
        return ClearanceEstimate(True,seconds,"demo_configured","demo_only",None,EvidenceProvenance.SIMULATED)
