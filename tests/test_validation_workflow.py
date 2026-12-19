import json
import sys
from types import SimpleNamespace

import pytest

from crossguard.validation.annotations import AnnotationError, validate_annotation
from crossguard.validation.evaluation import evaluate_m1_annotations
from crossguard.validation.frames import extract_video_frames, sampled_frame_indices


def annotation(**overrides):
    row = {
        "video_id": "clip-a",
        "frame_id": "clip-a:f000000000",
        "source_frame_index": 0,
        "timestamp_seconds": 0.0,
        "bbox_xyxy": [10, 20, 30, 60],
        "class_id": 0,
        "class_name": "person",
        "track_id": "person-1",
        "visibility": "visible",
        "review_status": "reviewed",
        "annotation_confidence": 1.0,
    }
    row.update(overrides)
    return row


def test_sample_indices_are_unique_and_deterministic():
    assert sampled_frame_indices(10, 30.0, 0.01) == list(range(10))
    assert sampled_frame_indices(10, 2.0, 1.0) == [0, 2, 4, 6, 8]


def test_extraction_preserves_frame_provenance_and_prevents_duplicates(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"authorized test fixture bytes")
    frames_written = []

    class Capture:
        def __init__(self, _path):
            self.index = 0
            self.frames = [object() for _ in range(5)]

        def isOpened(self):
            return True

        def get(self, prop):
            return {
                1: 2.0, 2: 5.0, 3: 640.0, 4: 360.0, 5: max(0, self.index - 1) * 500.0,
            }[prop]

        def read(self):
            if self.index >= len(self.frames):
                return False, None
            frame = self.frames[self.index]
            self.index += 1
            return True, frame

        def release(self):
            pass

    fake_cv2 = SimpleNamespace(
        VideoCapture=Capture,
        CAP_PROP_FPS=1,
        CAP_PROP_FRAME_COUNT=2,
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_POS_MSEC=5,
        imwrite=lambda path, frame: (frames_written.append(path) or True),
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    output = tmp_path / "dataset"
    manifest = extract_video_frames(source, "clip-a", output, interval_seconds=1.0)
    assert [row["source_frame_index"] for row in manifest["frames"]] == [0, 2, 4]
    assert [row["timestamp_seconds"] for row in manifest["frames"]] == [0.0, 1.0, 2.0]
    assert len(set(row["frame_id"] for row in manifest["frames"])) == 3
    assert manifest["source_video_sha256"]
    assert manifest["frames"][1]["video_id"] == "clip-a"
    saved = json.loads((output / "metadata/clip-a_frames.json").read_text())
    assert saved["source_video_sha256"] == manifest["source_video_sha256"]
    assert len(frames_written) == 3
    with pytest.raises(FileExistsError):
        extract_video_frames(source, "clip-a", output, interval_seconds=1.0)


def test_annotation_schema_accepts_manual_optional_track_id():
    assert validate_annotation(annotation(track_id=None))["track_id"] is None


@pytest.mark.parametrize("changes", [
    {"bbox_xyxy": [1, 1, 1, 3]},
    {"bbox_xyxy": [0, 0, float("nan"), 1]},
    {"class_id": 1, "class_name": "bicycle"},
    {"class_id": 2, "class_name": "person"},
])
def test_annotation_schema_rejects_invalid_boxes_and_unknown_classes(changes):
    with pytest.raises(AnnotationError):
        validate_annotation(annotation(**changes))


def test_evaluation_adapter_uses_m2_iou_and_manual_track_ids():
    rows = [annotation()]
    predictions = [{
        "frame_number": 0,
        "class_id": 0,
        "class_name": "person",
        "confidence": "0.9",
        "bounding_box": "[10, 20, 30, 60]",
        "track_id": "7",
    }]
    result = evaluate_m1_annotations(
        rows, predictions, video_id="clip-a", exhaustively_reviewed_frame_indices=[0],
    )
    person = result["class_metrics"]["person"]
    assert result["status"] == "available"
    assert person["numerator_true_positives"] == 1
    assert person["denominator_annotated_visible_instances"] == 1
    assert person["precision_denominator_predictions_on_exhaustively_reviewed_frames"] == 1
    assert person["recall"] == person["precision"] == 1.0
    assert result["tracking"]["status"] == "available"
    assert result["simulated_data_included"] is False


def test_evaluation_excludes_simulated_predictions_and_requires_reviewed_gt():
    result = evaluate_m1_annotations(
        [annotation()],
        [{"frame_number": 0, "class_id": 0, "bounding_box": "[10,20,30,60]", "provenance": "SIMULATED"}],
        video_id="clip-a",
        exhaustively_reviewed_frame_indices=[0],
    )
    assert result["class_metrics"]["person"]["precision"] is None
    assert result["excluded_simulated_prediction_count"] == 1
    unavailable = evaluate_m1_annotations(
        [], [], video_id="clip-a", exhaustively_reviewed_frame_indices=[0],
    )
    assert unavailable["status"] == "unavailable"


def test_adapter_reports_tracking_switch_and_fragmentation_from_manual_identity():
    annotations = [
        annotation(frame_id="clip-a:f000000000", source_frame_index=0, timestamp_seconds=0.0),
        annotation(frame_id="clip-a:f000000001", source_frame_index=1, timestamp_seconds=1 / 30),
    ]
    predictions = [
        {"frame_number": index, "class_id": 0, "confidence": 0.9,
         "bounding_box": "[10,20,30,60]", "track_id": str(track_id)}
        for index, track_id in enumerate((7, 8))
    ]
    result = evaluate_m1_annotations(
        annotations, predictions, video_id="clip-a",
        exhaustively_reviewed_frame_indices=[0, 1],
    )
    person = result["tracking"]["per_class"]["person"]
    assert person["id_switches"]["numerator_id_changes"] == 1
    assert person["id_switches"]["denominator_eligible_annotated_observation_pairs"] == 1
    assert person["fragmentation"]["numerator_extra_tracker_id_segments"] == 1


def test_tracking_is_unavailable_without_manually_identifiable_ground_truth_tracks():
    result = evaluate_m1_annotations(
        [annotation(track_id=None)], [], video_id="clip-a",
        exhaustively_reviewed_frame_indices=[0],
    )
    assert result["tracking"]["status"] == "unavailable"
    assert result["tracking"]["reason"] == "manual_ground_truth_track_ids_absent"


def test_exhaustively_reviewed_empty_frames_can_measure_false_positive_precision():
    result = evaluate_m1_annotations(
        [], [{"frame_number": 4, "class_id": 2, "bounding_box": "[1,2,8,9]"}],
        video_id="clip-a", exhaustively_reviewed_frame_indices=[4],
    )
    car = result["class_metrics"]["car"]
    assert car["precision"] == 0.0
    assert car["recall"] is None
    assert car["precision_denominator_predictions_on_exhaustively_reviewed_frames"] == 1


def test_frames_with_unresolved_annotations_are_excluded_wholesale():
    unresolved = annotation(review_status="needs_review")
    result = evaluate_m1_annotations(
        [unresolved],
        [{"frame_number": 0, "class_id": 0, "bounding_box": "[10,20,30,60]"}],
        video_id="clip-a", exhaustively_reviewed_frame_indices=[0],
    )
    assert result["status"] == "unavailable"
    assert result["excluded_uncertain_frame_count"] == 1
