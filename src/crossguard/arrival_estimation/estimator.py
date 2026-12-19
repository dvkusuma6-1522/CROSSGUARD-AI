from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import math
from collections.abc import Sequence
from crossguard.provenance import EvidenceProvenance, normalize_provenance

class ArrivalUnavailableReason(str, Enum):
    NOT_APPROACHING="not_approaching"; INVALID_SPEED="invalid_speed"; STALE_TRACK="stale_track"
    INVALID_CALIBRATION="invalid_calibration"; AMBIGUOUS_DIRECTION="ambiguous_direction"
    MISSING_CROSSING_GEOMETRY="missing_crossing_geometry"; INVALID_DISTANCE="invalid_distance"
    INSUFFICIENT_HISTORY="insufficient_history"; FRAGMENTED_TRACK="fragmented_track"
    MISSING_PROVENANCE="missing_or_invalid_provenance"

@dataclass(frozen=True)
class ArrivalEstimate:
    available: bool
    eta_seconds: float | None
    distance_to_crossing_m: float | None
    quality: str
    reason: ArrivalUnavailableReason | None = None
    provenance: EvidenceProvenance | None = None

class ArrivalEstimator:
    def estimate(self, *, distance_to_crossing_m: float | None, speed_toward_crossing_mps: float | None,
                 approaching: bool | None, track_timestamps_s: Sequence[float], now_s: float,
                 calibration_valid: bool | None, crossing_geometry_valid: bool | None,
                 track_continuity_valid: bool | None, provenance: EvidenceProvenance | str | None,
                 calibration_provenance: EvidenceProvenance | str | None,
                 minimum_history: int=3, max_track_age_s: float=1.0,
                 max_inter_observation_gap_s: float=0.5) -> ArrivalEstimate:
        source=normalize_provenance(provenance); cal_source=normalize_provenance(calibration_provenance)
        def unavailable(reason): return ArrivalEstimate(False,None,None,"unavailable",reason,source)
        numeric=(now_s,max_track_age_s,max_inter_observation_gap_s)
        if (not all(math.isfinite(v) for v in numeric) or max_track_age_s<=0 or max_inter_observation_gap_s<=0
                or isinstance(minimum_history,bool) or not isinstance(minimum_history,int) or minimum_history<2):
            return unavailable(ArrivalUnavailableReason.STALE_TRACK)
        if source is None or cal_source is None: return unavailable(ArrivalUnavailableReason.MISSING_PROVENANCE)
        output_source=EvidenceProvenance.SIMULATED if EvidenceProvenance.SIMULATED in (source,cal_source) else EvidenceProvenance.OBSERVED
        if crossing_geometry_valid is not True: return unavailable(ArrivalUnavailableReason.MISSING_CROSSING_GEOMETRY)
        if calibration_valid is not True: return unavailable(ArrivalUnavailableReason.INVALID_CALIBRATION)
        if track_continuity_valid is not True: return unavailable(ArrivalUnavailableReason.FRAGMENTED_TRACK)
        if approaching is None: return unavailable(ArrivalUnavailableReason.AMBIGUOUS_DIRECTION)
        if not approaching: return unavailable(ArrivalUnavailableReason.NOT_APPROACHING)
        if len(track_timestamps_s)<minimum_history: return unavailable(ArrivalUnavailableReason.INSUFFICIENT_HISTORY)
        if not all(math.isfinite(t) for t in track_timestamps_s) or any(b<=a for a,b in zip(track_timestamps_s,track_timestamps_s[1:])):
            return unavailable(ArrivalUnavailableReason.FRAGMENTED_TRACK)
        if any(b-a>max_inter_observation_gap_s for a,b in zip(track_timestamps_s,track_timestamps_s[1:])):
            return unavailable(ArrivalUnavailableReason.FRAGMENTED_TRACK)
        age=now_s-track_timestamps_s[-1]
        if age<0 or age>max_track_age_s: return unavailable(ArrivalUnavailableReason.STALE_TRACK)
        if distance_to_crossing_m is None or not math.isfinite(distance_to_crossing_m) or distance_to_crossing_m<0:
            return unavailable(ArrivalUnavailableReason.INVALID_DISTANCE)
        if speed_toward_crossing_mps is None or not math.isfinite(speed_toward_crossing_mps) or speed_toward_crossing_mps<=0:
            return unavailable(ArrivalUnavailableReason.INVALID_SPEED)
        eta=distance_to_crossing_m/speed_toward_crossing_mps
        if not math.isfinite(eta): return unavailable(ArrivalUnavailableReason.INVALID_DISTANCE)
        return ArrivalEstimate(True,eta,distance_to_crossing_m,
                               "calibrated_path_constant_speed",None,output_source)
