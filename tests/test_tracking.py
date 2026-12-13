import numpy as np
import pytest

from crossguard.detection.detector import Detection
from crossguard.tracking.byte_tracker import ByteTrackAdapter
from crossguard.tracking.history import (
    CrossingReference,
    Direction,
    TrackHistoryManager,
)


def object_at(track_id, x, y=10):
    from crossguard.tracking.byte_tracker import TrackedObject

    return TrackedObject(track_id, Detection(2, "car", 0.9, (x - 2, y - 2, x + 2, y + 2)))


def test_history_and_direction_need_multiple_samples():
    history = TrackHistoryManager(
        CrossingReference(0, 0, 1, 0), min_samples=3, min_projection_change=5
    )
    history.observe(0, [object_at(4, 30)])
    assert history.direction(4) is Direction.UNKNOWN
    history.observe(1, [object_at(4, 20)])
    assert history.direction(4) is Direction.UNKNOWN
    history.observe(2, [object_at(4, 10)])
    assert history.direction(4) is Direction.APPROACHING
    assert history.observation_counts[4] == 3


def test_direction_moving_away_and_without_geometry():
    reference = CrossingReference(0, 0, 0, 1)
    history = TrackHistoryManager(reference, min_samples=3, min_projection_change=5)
    for frame, y in enumerate((10, 20, 30)):
        history.observe(frame, [object_at(8, 10, y)])
    assert history.direction(8) is Direction.MOVING_AWAY
    no_geometry = TrackHistoryManager(min_samples=2)
    no_geometry.observe(0, [object_at(1, 0)])
    no_geometry.observe(1, [object_at(1, 20)])
    assert no_geometry.direction(1) is Direction.UNKNOWN


def test_temporary_loss_is_recorded_and_history_resumes():
    history = TrackHistoryManager(CrossingReference(0, 0, 1, 0), min_samples=3)
    history.observe(0, [object_at(2, 30)])
    history.observe(1, [])
    history.observe(2, [])
    history.observe(3, [object_at(2, 10)])
    history.observe(4, [object_at(2, 5)])
    assert history.last_seen[2] == 4
    assert history.missed_frame_counts[2] == 2
    assert history.observation_counts[2] == 3
    assert history.direction(2) is Direction.APPROACHING


def test_tracker_validates_configuration_and_maps_native_output():
    class FakeTracker:
        def update(self, results, frame):
            return np.asarray([[1, 2, 11, 12, 41, 0.88, 2, 0]], dtype=float)

    tracker = ByteTrackAdapter(tracker=FakeTracker())
    detected = Detection(2, "car", 0.9, (1, 2, 11, 12))
    tracked = tracker.update([detected], np.zeros((20, 20, 3), dtype=np.uint8))
    assert tracked[0].track_id == 41
    assert tracked[0].detection.class_id == 2
    with pytest.raises(ValueError):
        tracker.update([], np.array([]))
    with pytest.raises(ValueError):
        ByteTrackAdapter(track_buffer=0, tracker=FakeTracker())


def test_native_bytetrack_retains_id_across_brief_miss():
    tracker = ByteTrackAdapter(track_buffer=8)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    detection = Detection(2, "car", 0.95, (20, 20, 50, 50))
    first = tracker.update([detection], frame)
    tracker.update([], frame)
    returned = tracker.update([detection], frame)
    assert first and returned
    assert first[0].track_id == returned[0].track_id
