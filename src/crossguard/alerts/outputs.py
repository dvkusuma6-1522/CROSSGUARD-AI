from dataclasses import dataclass
from crossguard.conflict_engine.engine import ConflictDecision

@dataclass(frozen=True)
class AlertOutput:
    driver: str | None
    pedestrian: str | None
    buzzer_active: bool
    source_label: str
    system_health: str

def map_decision(decision: ConflictDecision) -> AlertOutput:
    return AlertOutput(decision.driver_message,decision.pedestrian_message,decision.buzzer_active,
                       "SIMULATED" if decision.source=="simulated" else "OBSERVED INPUT",
                       "DEGRADED — " + (decision.reason or "inputs unavailable") if not decision.available else "INPUTS AVAILABLE")

def system_health_message(*, camera_ok: bool=True, model_ok: bool=True, tracking_ok: bool=True,
                          calibration_ok: bool=True) -> tuple[str,...]:
    messages=[]
    if not camera_ok: messages.append("CAMERA FAILURE")
    if not model_ok: messages.append("MODEL FAILURE")
    if not tracking_ok: messages.append("TRACKING DEGRADED")
    if not calibration_ok: messages.append("CALIBRATION REQUIRED")
    return tuple(messages)
