"""Adapter from reviewed JSONL annotations and M1 CSV rows to M2 evaluators."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping

from crossguard.calibration.evaluation import (
    DetectionRecord,
    GroundTruthRecord,
    ROAD_USER_CLASSES,
    evaluate_detection_recall,
    evaluate_tracking_continuity,
)
from .annotations import ROAD_USER_CLASS_IDS, validate_annotation


def evaluate_m1_annotations(
    annotations: Iterable[Mapping],
    predictions: Iterable[Mapping],
    *,
    video_id: str,
    exhaustively_reviewed_frame_indices: Iterable[int],
    iou_threshold: float = 0.5,
    max_frame_gap: int = 1,
) -> dict:
    """Compute class precision/recall and tracking only on reviewed frames.

    Precision denominators include predictions only on exhaustively reviewed
    frames. Frames containing unresolved annotations are excluded wholesale.
    Recall denominators include reviewed, non-fully-occluded GT rows. Tracking
    metrics use only GT rows with manually assigned track IDs.
    """
    reviewed_frames = set(exhaustively_reviewed_frame_indices)
    if not reviewed_frames:
        return {"status": "unavailable", "reason": "no_exhaustively_reviewed_frames"}
    if any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in reviewed_frames):
        raise ValueError("reviewed frame indices must be non-negative integers")
    normalized = [validate_annotation(row) for row in annotations]
    selected = [row for row in normalized if row["video_id"] == video_id and row["source_frame_index"] in reviewed_frames]
    uncertain_frames = {row["source_frame_index"] for row in selected if row["review_status"] != "reviewed"}
    metric_frames = reviewed_frames - uncertain_frames
    accepted = [row for row in selected if row["source_frame_index"] in metric_frames and row["review_status"] == "reviewed" and row["visibility"] != "fully_occluded"]
    uncertain_count = sum(row["review_status"] != "reviewed" for row in selected)
    gt = [GroundTruthRecord(
        frame_number=row["source_frame_index"], class_name=row["class_name"],
        bbox=tuple(row["bbox_xyxy"]), track_id=row["track_id"],
    ) for row in accepted]
    parsed_predictions = []
    excluded_simulated_predictions = 0
    for row in predictions:
        if row.get("video_id", video_id) != video_id:
            continue
        provenance = str(row.get("provenance", "")).strip().lower()
        is_simulated = row.get("is_simulated", False)
        if provenance in {"simulated", "simulation", "demo"} or str(is_simulated).strip().lower() in {"true", "1", "yes"}:
            excluded_simulated_predictions += 1
            continue
        try:
            frame_number = int(row["frame_number"])
            class_id = int(row["class_id"])
            class_name = ROAD_USER_CLASS_IDS[class_id]
            bbox = row.get("bbox_xyxy", row.get("bounding_box"))
            if isinstance(bbox, str):
                import json
                bbox = json.loads(bbox)
            track_id = row.get("track_id")
            confidence = float(row.get("confidence", 1.0))
            if frame_number not in metric_frames:
                continue
            parsed_predictions.append(DetectionRecord(
                frame_number=frame_number, class_name=class_name,
                bbox=tuple(float(value) for value in bbox), confidence=confidence,
                track_id=None if track_id in (None, "", "None") else int(track_id),
            ))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid M1 prediction row: {row!r}") from exc
    if not metric_frames:
        return {
            "status": "unavailable",
            "reason": "no_exhaustively_reviewed_frames_after_uncertain_frame_exclusion",
            "reviewed_frame_count": len(reviewed_frames),
            "uncertain_annotation_count": uncertain_count,
            "excluded_uncertain_frame_count": len(uncertain_frames),
            "excluded_simulated_prediction_count": excluded_simulated_predictions,
        }
    if not accepted and not parsed_predictions:
        return {
            "status": "unavailable",
            "reason": "no_visible_ground_truth_or_predictions_on_reviewed_frames",
            "reviewed_frame_count": len(metric_frames),
            "uncertain_annotation_count": uncertain_count,
            "excluded_uncertain_frame_count": len(uncertain_frames),
            "excluded_simulated_prediction_count": excluded_simulated_predictions,
        }
    detection = evaluate_detection_recall(gt, parsed_predictions, iou_threshold=iou_threshold)
    class_metrics = {}
    pred_counts = Counter(item.class_name for item in parsed_predictions)
    for class_name, row in detection["per_class"].items():
        tp = row["numerator_true_positives"]
        pred_denominator = pred_counts[class_name]
        class_metrics[class_name] = {
            **row,
            "precision_numerator_true_positives": tp,
            "precision_denominator_predictions_on_exhaustively_reviewed_frames": pred_denominator,
            "precision": tp / pred_denominator if pred_denominator else None,
        }
    tracked_gt = [item for item in gt if item.track_id is not None]
    tracking = evaluate_tracking_continuity(
        tracked_gt, parsed_predictions, iou_threshold=iou_threshold, max_frame_gap=max_frame_gap,
    ) if tracked_gt else {"status": "unavailable", "reason": "manual_ground_truth_track_ids_absent"}
    return {
        "status": "available",
        "video_id": video_id,
        "iou_threshold": iou_threshold,
        "matching_rule": detection["matching_rule"],
        "reviewed_frame_count": len(metric_frames),
        "excluded_uncertain_frame_count": len(uncertain_frames),
        "ground_truth_instance_count": len(gt),
        "prediction_count_on_reviewed_frames": len(parsed_predictions),
        "uncertain_annotation_count": uncertain_count,
        "excluded_simulated_prediction_count": excluded_simulated_predictions,
        "class_metrics": class_metrics,
        "tracking": tracking,
        "tracking_scope_gt_track_instances": len(tracked_gt),
        "track_identity_coverage": len(tracked_gt) / len(gt) if gt else None,
        "scope": "only exhaustively reviewed source frames without unresolved labels; predictions on all other frames excluded",
        "simulated_data_included": False,
        "approximate_distance_metrics": "not calculated by this adapter",
    }
