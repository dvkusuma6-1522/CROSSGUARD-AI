"""Machine-readable M1 outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

from crossguard.tracking.byte_tracker import TrackedObject
from crossguard.tracking.history import Direction, TrackHistoryManager

CSV_FIELDS = [
    "frame_number",
    "timestamp",
    "track_id",
    "class_id",
    "class_name",
    "confidence",
    "bounding_box",
    "center_x",
    "center_y",
    "direction",
]


def write_detections_csv(path: str | Path, rows: Iterable[dict]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def detection_row(frame_number: int, timestamp: float, obj: TrackedObject, direction: Direction) -> dict:
    center_x, center_y = obj.detection.center
    return {
        "frame_number": frame_number,
        "timestamp": round(timestamp, 6),
        "track_id": obj.track_id,
        "class_id": obj.detection.class_id,
        "class_name": obj.detection.class_name,
        "confidence": round(obj.detection.confidence, 6),
        "bounding_box": json.dumps([round(value, 3) for value in obj.detection.bbox]),
        "center_x": round(center_x, 3),
        "center_y": round(center_y, 3),
        "direction": direction.value,
    }


def write_summary(path: str | Path, summary: dict) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
