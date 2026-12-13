import csv
import json

from crossguard.detection.detector import Detection
from crossguard.pipeline.export import CSV_FIELDS, detection_row, write_detections_csv, write_summary
from crossguard.tracking.byte_tracker import TrackedObject
from crossguard.tracking.history import Direction


def test_csv_export_fields_and_record(tmp_path):
    obj = TrackedObject(12, Detection(3, "motorcycle", 0.91, (1, 2, 11, 22)))
    row = detection_row(6, 0.2, obj, Direction.UNKNOWN)
    path = tmp_path / "nested" / "detections.csv"
    write_detections_csv(path, [row])
    with path.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    assert list(records[0]) == CSV_FIELDS
    assert records[0]["track_id"] == "12"
    assert json.loads(records[0]["bounding_box"]) == [1.0, 2.0, 11.0, 22.0]
    assert records[0]["direction"] == "UNKNOWN"


def test_summary_json_export(tmp_path):
    path = tmp_path / "tracking_summary.json"
    write_summary(path, {"total_frames": 1, "tracks": {}})
    assert json.loads(path.read_text()) == {"total_frames": 1, "tracks": {}}
