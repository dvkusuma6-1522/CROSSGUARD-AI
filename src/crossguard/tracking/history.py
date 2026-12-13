"""Bounded track history and geometry-based movement direction."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque

from crossguard.tracking.byte_tracker import TrackedObject


class Direction(str, Enum):
    APPROACHING = "APPROACHING"
    MOVING_AWAY = "MOVING_AWAY"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class CrossingReference:
    """Reference point and unit vector from crossing line toward the approach side.

    Projected position decreases as an object travels toward the crossing line.
    Coordinates are image pixels; this is direction only, never speed or distance.
    """

    origin_x: float
    origin_y: float
    approach_x: float
    approach_y: float

    def __post_init__(self) -> None:
        import math

        if not all(map(math.isfinite, (self.origin_x, self.origin_y, self.approach_x, self.approach_y))):
            raise ValueError("crossing reference values must be finite")
        if math.hypot(self.approach_x, self.approach_y) == 0:
            raise ValueError("approach direction vector must be non-zero")


@dataclass(frozen=True)
class TrackSample:
    frame_number: int
    center_x: float
    center_y: float


class TrackHistoryManager:
    def __init__(
        self,
        reference: CrossingReference | None = None,
        history_size: int = 30,
        min_samples: int = 3,
        min_projection_change: float = 5.0,
    ) -> None:
        if history_size < 2 or min_samples < 2 or min_samples > history_size:
            raise ValueError("history_size/min_samples must allow at least two stored observations")
        if min_projection_change < 0:
            raise ValueError("min_projection_change must be non-negative")
        self.reference = reference
        self.min_samples = min_samples
        self.min_projection_change = min_projection_change
        self.histories: dict[int, Deque[TrackSample]] = defaultdict(
            lambda: deque(maxlen=history_size)
        )
        self.last_seen: dict[int, int] = {}
        self.observation_counts: dict[int, int] = defaultdict(int)
        self.missed_frame_counts: dict[int, int] = defaultdict(int)

    def observe(self, frame_number: int, tracked_objects: list[TrackedObject]) -> None:
        active_ids = set()
        for obj in tracked_objects:
            active_ids.add(obj.track_id)
            center_x, center_y = obj.detection.center
            self.histories[obj.track_id].append(TrackSample(frame_number, center_x, center_y))
            self.last_seen[obj.track_id] = frame_number
            self.observation_counts[obj.track_id] += 1
        for track_id, last in list(self.last_seen.items()):
            if track_id not in active_ids and frame_number > last:
                self.missed_frame_counts[track_id] = frame_number - last

    def direction(self, track_id: int) -> Direction:
        samples = self.histories.get(track_id)
        if self.reference is None or samples is None or len(samples) < self.min_samples:
            return Direction.UNKNOWN
        dx, dy = self.reference.approach_x, self.reference.approach_y
        norm = (dx * dx + dy * dy) ** 0.5
        projections = [
            ((s.center_x - self.reference.origin_x) * dx + (s.center_y - self.reference.origin_y) * dy)
            / norm
            for s in samples
        ]
        change = projections[-1] - projections[0]
        if change <= -self.min_projection_change:
            return Direction.APPROACHING
        if change >= self.min_projection_change:
            return Direction.MOVING_AWAY
        return Direction.UNKNOWN

    def summary(self) -> dict:
        return {
            str(track_id): {
                "observations": self.observation_counts[track_id],
                "last_seen_frame": self.last_seen[track_id],
                "missed_frames": self.missed_frame_counts[track_id],
                "direction": self.direction(track_id).value,
            }
            for track_id in sorted(self.last_seen)
        }
