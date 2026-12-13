"""OpenCV rendering kept separate from model inference and tracking."""

from __future__ import annotations

import time

import cv2
import numpy as np

from crossguard.tracking.byte_tracker import TrackedObject
from crossguard.tracking.history import Direction

CLASS_COLORS = {
    "person": (0, 215, 255),
    "car": (255, 150, 30),
    "motorcycle": (220, 70, 220),
    "bus": (30, 180, 70),
    "truck": (40, 100, 240),
}


def draw_tracks(
    frame: np.ndarray,
    tracked_objects: list[TrackedObject],
    directions: dict[int, Direction],
    fps: float,
) -> np.ndarray:
    output = frame.copy()
    for obj in tracked_objects:
        x1, y1, x2, y2 = (int(round(v)) for v in obj.detection.bbox)
        color = CLASS_COLORS.get(obj.detection.class_name, (220, 220, 220))
        direction = directions.get(obj.track_id, Direction.UNKNOWN).value
        label = (
            f"{obj.detection.class_name} ID {obj.track_id} "
            f"{obj.detection.confidence:.2f} {direction}"
        )
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        (label_width, label_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
        )
        top = max(0, y1 - label_height - baseline - 6)
        cv2.rectangle(output, (x1, top), (x1 + label_width + 8, y1), color, -1)
        cv2.putText(
            output,
            label,
            (x1 + 4, max(label_height, y1 - baseline - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        output,
        f"FPS {fps:.1f}",
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    return output


class FpsMeter:
    def __init__(self, smoothing: float = 0.2) -> None:
        self.smoothing = smoothing
        self._last = time.perf_counter()
        self.value = 0.0

    def tick(self) -> float:
        now = time.perf_counter()
        elapsed = now - self._last
        self._last = now
        if elapsed > 0:
            instant = 1.0 / elapsed
            self.value = instant if self.value == 0 else (
                self.smoothing * instant + (1.0 - self.smoothing) * self.value
            )
        return self.value
