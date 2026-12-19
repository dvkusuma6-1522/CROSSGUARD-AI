from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import math
from crossguard.pedestrian.state import PedestrianState
from crossguard.provenance import EvidenceProvenance, normalize_provenance

class ConflictStage(str, Enum): NONE="NONE"; STAGE_A="STAGE_A"; STAGE_B="STAGE_B"; UNEVALUABLE="UNEVALUABLE"

@dataclass(frozen=True)
class ConflictInput:
    pedestrian_id: int
    vehicle_id: int
    pedestrian_state: PedestrianState | None
    pedestrian_near_waiting_zone: bool | None
    vehicle_approaching: bool | None
    eta_seconds: float | None
    clearance_seconds: float | None = None
    safety_margin_seconds: float = 1.0
    preventive_window_seconds: float = 12.0
    calibration_valid: bool | None = None
    crossing_geometry_valid: bool | None = None
    track_fresh: bool | None = None
    eta_provenance: EvidenceProvenance | str | None = None
    pedestrian_provenance: EvidenceProvenance | str | None = None
    clearance_provenance: EvidenceProvenance | str | None = None
    clearance_quality: str | None = None
    calibration_provenance: EvidenceProvenance | str | None = None
    declared_provenance: EvidenceProvenance | str | None = None

@dataclass(frozen=True)
class ConflictDecision:
    stage: ConflictStage
    event_type: str | None
    driver_message: str | None
    pedestrian_message: str | None
    buzzer_active: bool
    late_warning: bool
    available: bool
    reason: str | None
    pedestrian_id: int
    vehicle_id: int
    source: str
    provenance: EvidenceProvenance | None = None

class ConflictEngine:
    def __init__(self, cooldown_seconds: float = 3.0, late_threshold_seconds: float = 5.0) -> None:
        if (not math.isfinite(cooldown_seconds) or not math.isfinite(late_threshold_seconds)
                or cooldown_seconds<0 or late_threshold_seconds<=0):
            raise ValueError("invalid cooldown/late threshold")
        self.cooldown_seconds=cooldown_seconds; self.late_threshold_seconds=late_threshold_seconds
        self._last_emit: dict[tuple[int,int,str],float]={}
        self._active: set[tuple[int,int,str]]=set()

    def _emit(self, data: ConflictInput, stage: ConflictStage, now_s: float,
              provenance: EvidenceProvenance) -> ConflictDecision:
        kind="potential_conflict" if stage is ConflictStage.STAGE_B else "preventive_warning"
        key=(data.pedestrian_id,data.vehicle_id,stage.value)
        self._active.add(key)
        previous=self._last_emit.get(key)
        suppressed=previous is not None and now_s-previous < self.cooldown_seconds
        if not suppressed: self._last_emit[key]=now_s
        return ConflictDecision(stage,None if suppressed else kind,
            "SLOW DOWN" if stage is ConflictStage.STAGE_B else None,
            "DANGER — POTENTIAL CONFLICT" if stage is ConflictStage.STAGE_B else
            "WAIT — VEHICLE APPROACHING" if stage is ConflictStage.STAGE_A else None,
            stage is ConflictStage.STAGE_B,
            bool(data.eta_seconds is not None and data.eta_seconds < self.late_threshold_seconds),
            True,"duplicate_event_suppressed" if suppressed else None,data.pedestrian_id,data.vehicle_id,
            provenance.value,provenance)

    def evaluate(self, data: ConflictInput, *, now_s: float) -> ConflictDecision:
        pair_prefix=(data.pedestrian_id,data.vehicle_id)
        self._active={k for k in self._active if k[:2]!=pair_prefix}
        if not math.isfinite(now_s): raise ValueError("now_s must be finite")
        if (not math.isfinite(data.preventive_window_seconds) or data.preventive_window_seconds < 0 or
                not math.isfinite(data.safety_margin_seconds) or data.safety_margin_seconds < 0):
            return self._unavailable(data,"invalid_configuration_threshold")
        provenance_values=[normalize_provenance(data.eta_provenance),normalize_provenance(data.pedestrian_provenance),
                           normalize_provenance(data.calibration_provenance)]
        if data.declared_provenance is not None:
            declared=normalize_provenance(data.declared_provenance)
            if declared is None: return self._unavailable(data,"invalid_provenance")
            if declared is EvidenceProvenance.OBSERVED and EvidenceProvenance.SIMULATED in provenance_values:
                return self._unavailable(data,"contradictory_provenance")
        else: declared=None
        if any(value is None for value in provenance_values):
            return self._unavailable(data,"missing_or_invalid_provenance")
        provenance=EvidenceProvenance.SIMULATED if EvidenceProvenance.SIMULATED in provenance_values else EvidenceProvenance.OBSERVED
        if declared is EvidenceProvenance.SIMULATED: provenance=EvidenceProvenance.SIMULATED
        required=(data.calibration_valid is True,data.crossing_geometry_valid is True,data.track_fresh is True,
                  data.vehicle_approaching is not None,data.eta_seconds is not None and math.isfinite(data.eta_seconds) and data.eta_seconds>=0,
                  data.pedestrian_state is not None and data.pedestrian_state is not PedestrianState.UNKNOWN)
        if not all(required):
            reasons=[]
            if data.calibration_valid is not True: reasons.append("calibration_invalid_or_missing")
            if data.crossing_geometry_valid is not True: reasons.append("crossing_geometry_missing_or_invalid")
            if data.track_fresh is not True: reasons.append("track_freshness_missing_or_stale")
            if data.vehicle_approaching is None: reasons.append("direction_ambiguous")
            if data.eta_seconds is None or not math.isfinite(data.eta_seconds) or data.eta_seconds<0: reasons.append("eta_unavailable")
            if data.pedestrian_state is None or data.pedestrian_state is PedestrianState.UNKNOWN: reasons.append("pedestrian_state_unknown")
            return self._unavailable(data,",".join(reasons),provenance)
        eta=data.eta_seconds
        if data.pedestrian_state is PedestrianState.WAITING and data.pedestrian_near_waiting_zone is None:
            return self._unavailable(data,"waiting_zone_proximity_unavailable",provenance)
        if data.pedestrian_state is PedestrianState.WAITING and data.pedestrian_near_waiting_zone and data.vehicle_approaching:
            if eta<=data.preventive_window_seconds:
                return self._emit(data,ConflictStage.STAGE_A,now_s,provenance)
        # Stage B is unevaluable if a crossing lacks valid measured/configured clearance.
        if data.pedestrian_state is PedestrianState.CROSSING and data.vehicle_approaching:
            if data.clearance_seconds is None or not math.isfinite(data.clearance_seconds) or data.clearance_seconds<=0:
                return self._unavailable(data,"pedestrian_clearance_unavailable",provenance)
            clearance_provenance=normalize_provenance(data.clearance_provenance)
            if clearance_provenance is None: return self._unavailable(data,"missing_clearance_provenance",provenance)
            if data.clearance_quality is None or not data.clearance_quality.strip():
                return self._unavailable(data,"missing_clearance_quality",provenance)
            if clearance_provenance is EvidenceProvenance.SIMULATED: provenance=EvidenceProvenance.SIMULATED
            if data.declared_provenance is not None and normalize_provenance(data.declared_provenance) is EvidenceProvenance.OBSERVED and clearance_provenance is EvidenceProvenance.SIMULATED:
                return self._unavailable(data,"contradictory_provenance",provenance)
            if eta<=data.clearance_seconds+data.safety_margin_seconds:
                return self._emit(data,ConflictStage.STAGE_B,now_s,provenance)
        return ConflictDecision(ConflictStage.NONE,None,None,None,False,False,True,None,
                                data.pedestrian_id,data.vehicle_id,provenance.value,provenance)

    @staticmethod
    def _unavailable(data,reason,provenance=None):
        return ConflictDecision(ConflictStage.UNEVALUABLE,None,None,None,False,False,False,reason,
            data.pedestrian_id,data.vehicle_id,provenance.value if provenance else "unavailable",provenance)
