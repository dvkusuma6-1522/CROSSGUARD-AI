"""Validation for human-reviewed M1 frame annotations."""
from __future__ import annotations

import math
from collections.abc import Mapping

ROAD_USER_CLASS_IDS = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
VISIBILITY = {"visible", "partially_occluded", "fully_occluded"}
REVIEW_STATUS = {"reviewed", "uncertain", "needs_review"}


class AnnotationError(ValueError):
    """Raised when an annotation cannot be safely used as labelled evidence."""


def validate_annotation(row: Mapping) -> dict:
    """Validate a single annotation row and return a normalized copy.

    Coordinates are pixel-space ``[x1, y1, x2, y2]``. Track IDs are optional
    because identity must be assigned only when a reviewer can support it.
    """
    required = {
        "video_id", "frame_id", "source_frame_index", "timestamp_seconds",
        "bbox_xyxy", "class_id", "class_name", "track_id", "visibility",
        "review_status", "annotation_confidence",
    }
    missing = required - set(row)
    if missing:
        raise AnnotationError(f"missing annotation fields: {', '.join(sorted(missing))}")
    out = dict(row)
    if not isinstance(out["video_id"], str) or not out["video_id"].strip():
        raise AnnotationError("video_id must be a non-empty string")
    if not isinstance(out["frame_id"], str) or not out["frame_id"].strip():
        raise AnnotationError("frame_id must be a non-empty string")
    if isinstance(out["source_frame_index"], bool) or not isinstance(out["source_frame_index"], int) or out["source_frame_index"] < 0:
        raise AnnotationError("source_frame_index must be a non-negative integer")
    ts = out["timestamp_seconds"]
    if isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(ts) or ts < 0:
        raise AnnotationError("timestamp_seconds must be finite and non-negative")
    class_id = out["class_id"]
    if isinstance(class_id, bool) or not isinstance(class_id, int) or class_id not in ROAD_USER_CLASS_IDS:
        raise AnnotationError(f"unknown road-user class_id: {class_id!r}")
    if out["class_name"] != ROAD_USER_CLASS_IDS[class_id]:
        raise AnnotationError("class_name does not match the COCO class_id")
    bbox = out["bbox_xyxy"]
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise AnnotationError("bbox_xyxy must contain four pixel coordinates")
    try:
        x1, y1, x2, y2 = (float(value) for value in bbox)
    except (TypeError, ValueError) as exc:
        raise AnnotationError("bbox_xyxy coordinates must be numeric") from exc
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        raise AnnotationError("bbox_xyxy must be finite with positive width and height")
    out["bbox_xyxy"] = [x1, y1, x2, y2]
    if out["track_id"] is not None and (not isinstance(out["track_id"], str) or not out["track_id"].strip()):
        raise AnnotationError("track_id must be a non-empty string or null")
    if out["visibility"] not in VISIBILITY:
        raise AnnotationError(f"visibility must be one of {sorted(VISIBILITY)}")
    if out["review_status"] not in REVIEW_STATUS:
        raise AnnotationError(f"review_status must be one of {sorted(REVIEW_STATUS)}")
    confidence = out["annotation_confidence"]
    if confidence is not None and (
        isinstance(confidence, bool) or not isinstance(confidence, (int, float))
        or not math.isfinite(confidence) or not 0 <= confidence <= 1
    ):
        raise AnnotationError("annotation_confidence must be null or finite in [0, 1]")
    return out
