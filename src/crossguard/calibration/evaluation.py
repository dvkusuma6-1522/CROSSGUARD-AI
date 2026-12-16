"""Annotation-aware detection and tracking measures for camera feasibility work."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from typing import Iterable


class AnnotationDistanceSource(str, Enum):
    MEASURED = "measured"
    APPROXIMATE = "approximate"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class DistanceBin:
    center_m: float
    half_width_m: float = 5.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.center_m) or not math.isfinite(self.half_width_m):
            raise ValueError("distance bin bounds must be finite")
        if self.center_m < 0 or self.half_width_m <= 0 or self.center_m < self.half_width_m:
            raise ValueError("distance bin center and half-width must define positive distances")

    @property
    def lower_m(self) -> float:
        return self.center_m - self.half_width_m

    @property
    def upper_m(self) -> float:
        return self.center_m + self.half_width_m

    def contains(self, distance_m: float) -> bool:
        return self.lower_m <= distance_m < self.upper_m


@dataclass(frozen=True)
class DetectionRecord:
    frame_number: int
    class_name: str
    bbox: tuple[float, float, float, float]
    confidence: float
    track_id: int | None = None

    def __post_init__(self) -> None:
        if self.frame_number < 0:
            raise ValueError("frame_number must be non-negative")
        if len(self.bbox) != 4 or not all(math.isfinite(float(v)) for v in self.bbox):
            raise ValueError("bbox must have four finite xyxy coordinates")
        if self.bbox[2] <= self.bbox[0] or self.bbox[3] <= self.bbox[1]:
            raise ValueError("bbox must have positive width and height")
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be finite and between zero and one")


@dataclass(frozen=True)
class GroundTruthRecord:
    frame_number: int
    class_name: str
    bbox: tuple[float, float, float, float]
    distance_m: float | None = None
    distance_source: AnnotationDistanceSource = AnnotationDistanceSource.UNKNOWN
    track_id: str | None = None

    def __post_init__(self) -> None:
        if self.frame_number < 0:
            raise ValueError("frame_number must be non-negative")
        if len(self.bbox) != 4 or not all(math.isfinite(float(v)) for v in self.bbox):
            raise ValueError("ground-truth bbox must have four finite xyxy coordinates")
        if self.bbox[2] <= self.bbox[0] or self.bbox[3] <= self.bbox[1]:
            raise ValueError("ground-truth bbox must have positive width and height")
        if self.distance_m is not None and (not math.isfinite(self.distance_m) or self.distance_m < 0):
            raise ValueError("distance_m must be finite and non-negative when supplied")
        if self.distance_source is AnnotationDistanceSource.UNKNOWN and self.distance_m is not None:
            raise ValueError("unknown distance provenance cannot carry a numeric distance")
        if self.distance_source is not AnnotationDistanceSource.UNKNOWN and self.distance_m is None:
            raise ValueError("measured/approximate distance labels require distance_m")


DEFAULT_DISTANCE_BINS = tuple(DistanceBin(center) for center in (30, 50, 80, 100, 112, 130, 150))
ROAD_USER_CLASSES = ("person", "motorcycle", "car", "bus", "truck")


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _match_frame(
    ground_truth: list[GroundTruthRecord], predictions: list[DetectionRecord], iou_threshold: float
) -> list[tuple[int, int]]:
    candidates = []
    for gt_index, gt in enumerate(ground_truth):
        for pred_index, pred in enumerate(predictions):
            if gt.class_name != pred.class_name:
                continue
            overlap = bbox_iou(gt.bbox, pred.bbox)
            if overlap >= iou_threshold:
                candidates.append((overlap, gt_index, pred_index))
    candidates.sort(reverse=True)
    matched_gt: set[int] = set()
    matched_predictions: set[int] = set()
    pairs = []
    for _, gt_index, pred_index in candidates:
        if gt_index not in matched_gt and pred_index not in matched_predictions:
            matched_gt.add(gt_index)
            matched_predictions.add(pred_index)
            pairs.append((gt_index, pred_index))
    return pairs


def evaluate_detection_recall(
    ground_truth: Iterable[GroundTruthRecord],
    predictions: Iterable[DetectionRecord],
    iou_threshold: float = 0.5,
    distance_bins: Iterable[DistanceBin] = DEFAULT_DISTANCE_BINS,
    classes: Iterable[str] = ROAD_USER_CLASSES,
) -> dict:
    """Return class recall, provenance-separated distance recall, and confidence summaries.

    Recall is `None` when the denominator is zero. Each result declares the
    matching rule and annotation scope; raw prediction counts are not accuracy.
    """
    if not math.isfinite(iou_threshold) or not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be finite and between zero and one")
    gt = list(ground_truth)
    pred = list(predictions)
    bins = tuple(distance_bins)
    classes = sorted(set(classes) | {item.class_name for item in gt} | {item.class_name for item in pred})
    grouped_gt: dict[int, list[GroundTruthRecord]] = defaultdict(list)
    grouped_pred: dict[int, list[DetectionRecord]] = defaultdict(list)
    for item in gt:
        grouped_gt[item.frame_number].append(item)
    for item in pred:
        grouped_pred[item.frame_number].append(item)
    matches: dict[int, list[tuple[GroundTruthRecord, DetectionRecord]]] = defaultdict(list)
    tp_by_class = defaultdict(int)
    matched_prediction_ids: set[tuple[int, int]] = set()
    for frame_number, frame_gt in grouped_gt.items():
        frame_pred = grouped_pred.get(frame_number, [])
        for gt_index, pred_index in _match_frame(frame_gt, frame_pred, iou_threshold):
            gt_item, pred_item = frame_gt[gt_index], frame_pred[pred_index]
            matches[frame_number].append((gt_item, pred_item))
            tp_by_class[gt_item.class_name] += 1
            matched_prediction_ids.add((frame_number, id(pred_item)))

    class_rows = {}
    confidence_rows = {}
    for class_name in classes:
        class_gt = [item for item in gt if item.class_name == class_name]
        class_pred = [item for item in pred if item.class_name == class_name]
        denominator = len(class_gt)
        numerator = tp_by_class[class_name]

        def confidence_summary(items: list[DetectionRecord], scope: str) -> dict:
            values = [item.confidence for item in items]
            return {
                "count": len(values),
                "denominator_sampled_detections": len(values),
                "mean": statistics.mean(values) if values else None,
                "median": statistics.median(values) if values else None,
                "minimum": min(values) if values else None,
                "maximum": max(values) if values else None,
                "scope": scope,
            }

        matched_confidence = [item for item in class_pred if (item.frame_number, id(item)) in matched_prediction_ids]
        unmatched_confidence = [
            item for item in class_pred
            if item.frame_number in grouped_gt and (item.frame_number, id(item)) not in matched_prediction_ids
        ]
        class_rows[class_name] = {
            "numerator_true_positives": numerator,
            "denominator_annotated_visible_instances": denominator,
            "recall": numerator / denominator if denominator else None,
            "status": "available" if denominator else "no_ground_truth_annotations",
            "evaluation_scope": "provided annotated frames; class-matched greedy IoU assignment",
        }
        confidence_rows[class_name] = {
            "all_sampled_detections": confidence_summary(
                class_pred, "all model detections in provided sampled frames"
            ),
            "matched_detections": confidence_summary(
                matched_confidence, "detections assigned to annotated visible objects by the stated IoU matching rule"
            ),
            "unmatched_detections": confidence_summary(
                unmatched_confidence, "detections in annotated sampled frames with no matched annotation; not necessarily confirmed false positives"
            ),
            "missed_ground_truth_instances": denominator - numerator,
            "missed_instances_have_no_detection_confidence": True,
        }

    distance_rows = []
    for class_name in classes:
        for source in (AnnotationDistanceSource.MEASURED, AnnotationDistanceSource.APPROXIMATE):
            labeled = [item for item in gt if item.class_name == class_name and item.distance_source is source]
            matched = {(gt_item.frame_number, id(gt_item)) for rows in matches.values()
                       for gt_item, _ in rows}
            for distance_bin in bins:
                bin_gt = [item for item in labeled if distance_bin.contains(item.distance_m)]
                numerator = sum((item.frame_number, id(item)) in matched for item in bin_gt)
                denominator = len(bin_gt)
                distance_rows.append({
                    "class_name": class_name,
                    "distance_source": source.value,
                    "bin_center_m": distance_bin.center_m,
                    "bin_lower_inclusive_m": distance_bin.lower_m,
                    "bin_upper_exclusive_m": distance_bin.upper_m,
                    "numerator_true_positives": numerator,
                    "denominator_annotated_visible_instances": denominator,
                    "recall": numerator / denominator if denominator else None,
                    "status": "available" if denominator else "empty_bin",
                    "scope": "only annotations carrying this explicit distance provenance",
                })
    return {
        "iou_threshold": iou_threshold,
        "matching_rule": "class-wise greedy one-to-one bounding-box IoU",
        "per_class": class_rows,
        "per_class_confidence": confidence_rows,
        "distance_recall": distance_rows,
        "unannotated_predictions_are_not_false_positives": True,
    }


def evaluate_tracking_continuity(
    ground_truth: Iterable[GroundTruthRecord],
    tracked_predictions: Iterable[DetectionRecord],
    iou_threshold: float = 0.5,
    max_frame_gap: int = 1,
) -> dict:
    """Estimate ID continuity/switches/fragments only with GT track identities.

    Adjacent labelled observations no farther apart than `max_frame_gap` form
    an eligible pair. Occlusion intervals outside that scope are not inferred.
    """
    if max_frame_gap < 1:
        raise ValueError("max_frame_gap must be at least one frame")
    if not math.isfinite(iou_threshold) or not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be finite and between zero and one")
    gt = [item for item in ground_truth if item.track_id is not None]
    pred = list(tracked_predictions)
    grouped_gt: dict[int, list[GroundTruthRecord]] = defaultdict(list)
    grouped_pred: dict[int, list[DetectionRecord]] = defaultdict(list)
    for item in gt:
        grouped_gt[item.frame_number].append(item)
    for item in pred:
        grouped_pred[item.frame_number].append(item)
    matched_by_gt: dict[tuple[str, str], list[tuple[int, int | None]]] = defaultdict(list)
    for frame, frame_gt in grouped_gt.items():
        frame_pred = grouped_pred.get(frame, [])
        for gt_index, pred_index in _match_frame(frame_gt, frame_pred, iou_threshold):
            gt_item, pred_item = frame_gt[gt_index], frame_pred[pred_index]
            matched_by_gt[(gt_item.class_name, str(gt_item.track_id))].append((frame, pred_item.track_id))
        matched_indices = {gt_index for gt_index, _ in _match_frame(frame_gt, frame_pred, iou_threshold)}
        for gt_index, gt_item in enumerate(frame_gt):
            if gt_index not in matched_indices:
                matched_by_gt[(gt_item.class_name, str(gt_item.track_id))].append((frame, None))

    eligible_pairs = 0
    stable_pairs = 0
    id_switches = 0
    pairs_by_class: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    fragments_by_class: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for (class_name, _gt_id), observations in matched_by_gt.items():
        observations.sort(key=lambda item: item[0])
        track_ids = {tracker_id for _, tracker_id in observations if tracker_id is not None}
        fragments_by_class[class_name].append((max(0, len(track_ids) - 1), 1))
        for first, second in zip(observations, observations[1:]):
            frame_a, id_a = first
            frame_b, id_b = second
            if frame_b - frame_a > max_frame_gap:
                continue
            eligible_pairs += 1
            pairs_by_class[class_name].append((0, 1, 0))
            if id_a is not None and id_b is not None:
                if id_a == id_b:
                    stable_pairs += 1
                    pairs_by_class[class_name][-1] = (1, 1, 0)
                else:
                    id_switches += 1
                    pairs_by_class[class_name][-1] = (0, 1, 1)

    classes = sorted(set(ROAD_USER_CLASSES) | {item.class_name for item in gt} | {item.class_name for item in pred})
    per_class = {}
    for class_name in classes:
        rows = pairs_by_class[class_name]
        continuity_num = sum(row[0] for row in rows)
        continuity_den = sum(row[1] for row in rows)
        switch_num = sum(row[2] for row in rows)
        track_fragments = [num for num, _ in fragments_by_class[class_name]]
        track_den = len(track_fragments)
        per_class[class_name] = {
            "continuity": {
                "numerator_same_tracker_id_pairs": continuity_num,
                "denominator_eligible_annotated_observation_pairs": continuity_den,
                "rate": continuity_num / continuity_den if continuity_den else None,
            },
            "id_switches": {
                "numerator_id_changes": switch_num,
                "denominator_eligible_annotated_observation_pairs": continuity_den,
                "rate": switch_num / continuity_den if continuity_den else None,
            },
            "fragmentation": {
                "numerator_extra_tracker_id_segments": sum(track_fragments),
                "denominator_annotated_ground_truth_tracks": track_den,
                "mean_extra_segments_per_track": sum(track_fragments) / track_den if track_den else None,
            },
            "status": "available" if track_den else "no_ground_truth_track_annotations",
            "scope": f"IoU >= {iou_threshold}; adjacent labelled observations within {max_frame_gap} frame(s)",
        }
    return {
        "iou_threshold": iou_threshold,
        "max_frame_gap": max_frame_gap,
        "per_class": per_class,
        "overall": {
            "continuity_numerator": stable_pairs,
            "continuity_denominator": eligible_pairs,
            "id_switch_count": id_switches,
            "annotated_ground_truth_tracks": len(matched_by_gt),
        },
        "status": "available" if gt else "no_ground_truth_track_annotations",
    }
