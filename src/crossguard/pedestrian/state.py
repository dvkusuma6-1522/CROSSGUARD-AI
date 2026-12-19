from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import math
from crossguard.calibration.models import Polygon
from crossguard.calibration.geometry import point_in_polygon
from crossguard.calibration.geometry import validate_polygon
from crossguard.calibration.models import CoordinateSpace
from crossguard.provenance import EvidenceProvenance, normalize_provenance

class PedestrianState(str, Enum):
    UNKNOWN="UNKNOWN"; WAITING="WAITING"; CROSSING="CROSSING"; CLEARED="CLEARED"

@dataclass(frozen=True)
class PedestrianObservation:
    timestamp_s: float
    point: tuple[float,float] | None
    track_id: int
    provenance: EvidenceProvenance | str = EvidenceProvenance.OBSERVED

@dataclass(frozen=True)
class StateUpdate:
    state: PedestrianState
    degraded: bool
    reason: str | None
    provenance: EvidenceProvenance | None

    @property
    def source(self) -> str | None:
        return self.provenance.value if self.provenance else None

class PedestrianStateMachine:
    """Debounced zone state transitions: UNKNOWN→WAITING→CROSSING→CLEARED.

    UNKNOWN enters WAITING after persistence in waiting zone; WAITING enters CROSSING
    after persistence in crossing zone; CROSSING enters CLEARED after persistence
    outside configured road geometry. Missing observations briefly retain state, then
    degrade to UNKNOWN. CLEARED is terminal until reset/new track.
    """
    def __init__(self, waiting_zone: Polygon, crossing_zone: Polygon, road_zone: Polygon,
                 persistence_frames: int = 2, lost_frames: int = 3, track_id: int | None = None) -> None:
        if persistence_frames < 1 or lost_frames < 1: raise ValueError("persistence_frames and lost_frames must be positive")
        spaces={waiting_zone.space,crossing_zone.space,road_zone.space}
        if len(spaces)!=1: raise ValueError("waiting, crossing, and road zones must use the same coordinate space")
        for zone in (waiting_zone,crossing_zone,road_zone):
            validate_polygon(zone,require_inside_image=False)
        self.waiting_zone, self.crossing_zone, self.road_zone = waiting_zone, crossing_zone, road_zone
        self.persistence_frames, self.lost_frames = persistence_frames, lost_frames
        self.state = PedestrianState.UNKNOWN
        self._candidate: PedestrianState | None = None
        self._candidate_count = 0
        self._misses = 0
        self._last_timestamp: float | None = None
        self._outside_count = 0
        self.track_id=track_id

    def reset(self, track_id: int | None = None) -> None:
        self.state=PedestrianState.UNKNOWN; self._candidate=None; self._candidate_count=0; self._misses=0; self._last_timestamp=None; self._outside_count=0
        self.track_id=track_id

    def update(self, observation: PedestrianObservation | None) -> StateUpdate:
        if observation is None or observation.point is None:
            self._misses += 1
            if self._misses >= self.lost_frames:
                if self.state is not PedestrianState.CLEARED: self.state=PedestrianState.UNKNOWN
                return StateUpdate(self.state, True, "pedestrian_track_lost", None)
            return StateUpdate(self.state, True, "temporarily_missing_observation", None)
        if self.track_id is None: self.track_id=observation.track_id
        if observation.track_id != self.track_id:
            return StateUpdate(self.state,True,"track_id_mismatch",normalize_provenance(observation.provenance))
        provenance=normalize_provenance(observation.provenance)
        if provenance is None: return StateUpdate(self.state,True,"missing_or_invalid_provenance",None)
        if (not math.isfinite(observation.timestamp_s) or
                (self._last_timestamp is not None and observation.timestamp_s <= self._last_timestamp)):
            return StateUpdate(self.state, True, "invalid_or_non_monotonic_timestamp", provenance)
        self._last_timestamp=observation.timestamp_s
        if not all(math.isfinite(value) for value in observation.point):
            return StateUpdate(self.state, True, "non_finite_position", provenance)
        self._misses=0
        p=observation.point
        if self.state is PedestrianState.CLEARED:
            return StateUpdate(self.state, False, None, provenance)
        if point_in_polygon(p, self.crossing_zone): candidate=PedestrianState.CROSSING
        elif self.state is PedestrianState.CROSSING and not point_in_polygon(p, self.road_zone): candidate=PedestrianState.CLEARED
        elif point_in_polygon(p, self.waiting_zone): candidate=PedestrianState.WAITING
        else: candidate=None
        if candidate is None:
            self._candidate=None; self._candidate_count=0
            self._outside_count += 1
            if self.state is PedestrianState.WAITING and self._outside_count >= self.persistence_frames:
                self.state=PedestrianState.UNKNOWN
                return StateUpdate(self.state,True,"left_waiting_zone_without_crossing_evidence",provenance)
            if self.state is PedestrianState.UNKNOWN:
                return StateUpdate(self.state, True, "outside_configured_zones", provenance)
            return StateUpdate(self.state, True, "zone_transition_not_confirmed", provenance)
        self._outside_count=0
        # State progression is monotonic for a track; never regress crossing to waiting.
        if self.state is PedestrianState.CROSSING and candidate is PedestrianState.WAITING:
            return StateUpdate(self.state, True, "boundary_flicker_suppressed", provenance)
        if candidate == self.state:
            self._candidate=None; self._candidate_count=0
        else:
            if candidate == self._candidate: self._candidate_count += 1
            else: self._candidate, self._candidate_count = candidate, 1
            if self._candidate_count >= self.persistence_frames:
                self.state=candidate; self._candidate=None; self._candidate_count=0
        if self.state is PedestrianState.UNKNOWN and candidate != self.state:
            return StateUpdate(self.state, True, "state_transition_debounce", provenance)
        return StateUpdate(self.state, False, None, provenance)
