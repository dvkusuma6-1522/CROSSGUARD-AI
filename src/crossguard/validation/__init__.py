"""Reproducible frame extraction and annotation-backed M1 validation."""

from .annotations import AnnotationError, ROAD_USER_CLASS_IDS, validate_annotation
from .frames import extract_video_frames, sampled_frame_indices
from .evaluation import evaluate_m1_annotations

__all__ = [
    "AnnotationError",
    "ROAD_USER_CLASS_IDS",
    "evaluate_m1_annotations",
    "extract_video_frames",
    "sampled_frame_indices",
    "validate_annotation",
]
