"""Ultralytics ByteTrack adapter accepting already-filtered detections."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from crossguard.detection.detector import Detection


@dataclass(frozen=True)
class TrackedObject:
    track_id: int
    detection: Detection


class ByteTrackAdapter:
    """Wrap native Ultralytics BYTETracker without coupling it to image drawing."""

    def __init__(self, track_buffer: int = 30, tracker=None) -> None:
        if track_buffer < 1:
            raise ValueError("track_buffer must be at least 1 frame")
        self.track_buffer = track_buffer
        self._tracker = tracker if tracker is not None else self._create_tracker(track_buffer)

    @staticmethod
    def _create_tracker(track_buffer: int):
        try:
            from ultralytics.cfg import IterableSimpleNamespace
            from ultralytics.utils import YAML
            from ultralytics.utils.checks import check_yaml
            from ultralytics.trackers.byte_tracker import BYTETracker

            config = YAML.load(check_yaml("bytetrack.yaml"))
            config["track_buffer"] = track_buffer
            return BYTETracker(args=IterableSimpleNamespace(**config))
        except Exception as exc:
            raise RuntimeError(
                "Unable to initialize Ultralytics ByteTrack; install requirements.txt "
                f"including the 'lap' dependency: {exc}"
            ) from exc

    def update(self, detections: list[Detection], frame: np.ndarray) -> list[TrackedObject]:
        if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim != 3:
            raise ValueError("frame must be a non-empty HxWxC NumPy image")
        try:
            from ultralytics.engine.results import Boxes

            # An empty Boxes object still advances ByteTrack's frame clock and
            # allows short-term lost tracks to remain eligible for reassociation.
            rows = np.asarray(
                [(*det.bbox, det.confidence, det.class_id) for det in detections],
                dtype=np.float32,
            ).reshape((-1, 6))
            raw_tracks = self._tracker.update(Boxes(rows, frame.shape[:2]).cpu().numpy(), frame)
        except Exception as exc:
            raise RuntimeError(f"ByteTrack update failed: {exc}") from exc
        if raw_tracks is None or len(raw_tracks) == 0:
            return []

        tracked: list[TrackedObject] = []
        for row in raw_tracks:
            # Native ByteTrack format: xyxy, track_id, confidence, class_id, input index.
            if len(row) < 8:
                continue
            index = int(row[7])
            if not 0 <= index < len(detections):
                continue
            original = detections[index]
            bbox = tuple(float(value) for value in row[:4])
            tracked.append(
                TrackedObject(
                    int(row[4]),
                    Detection(original.class_id, original.class_name, float(row[5]), bbox),
                )
            )
        return tracked
