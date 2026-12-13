import numpy as np
import pytest

from crossguard.detection.detector import (
    COCO_CLASSES,
    Detection,
    DetectorConfig,
    YoloV8Detector,
    parse_yolo_rows,
)


def test_coco_filter_includes_only_required_classes():
    rows = [[0, 0, 10, 10, 0.9, c] for c in range(8)]
    result = parse_yolo_rows(rows)
    assert [d.class_id for d in result] == [0, 2, 3, 5, 7]
    assert {d.class_id: d.class_name for d in result} == COCO_CLASSES


def test_parser_skips_invalid_boxes_and_nonfinite_values():
    result = parse_yolo_rows(
        [
            [0, 0, 0, 2, 0.8, 2],
            [0, 0, 2, 2, float("nan"), 2],
            [0, 0, 2, 2, 0.8, 2.5],
            [1, 2, 4, 5, 0.75, 2],
        ]
    )
    assert len(result) == 1
    assert result[0] == Detection(2, "car", 0.75, (1.0, 2.0, 4.0, 5.0))


@pytest.mark.parametrize(
    "kwargs", [{"confidence_threshold": -0.1}, {"iou_threshold": 1.2}, {"image_size": 0}, {"model_path": ""}]
)
def test_invalid_detector_configuration(kwargs):
    with pytest.raises(ValueError):
        DetectorConfig(**kwargs)


def test_invalid_detector_frame_rejected():
    detector = YoloV8Detector(DetectorConfig(), model=object())
    with pytest.raises(ValueError):
        detector.detect(np.array([], dtype=np.uint8))


def test_detector_passes_config_and_parses_result():
    class TensorLike:
        def __init__(self, values):
            self.values = np.asarray(values)

        def cpu(self):
            return self

        def numpy(self):
            return self.values

    class Boxes:
        xyxy = TensorLike([[1, 2, 11, 12], [0, 0, 5, 5]])
        conf = TensorLike([0.9, 0.8])
        cls = TensorLike([2, 9])

        def __len__(self):
            return 2

    class Model:
        def predict(self, **kwargs):
            self.kwargs = kwargs
            return [type("Result", (), {"boxes": Boxes()})()]

    model = Model()
    detector = YoloV8Detector(DetectorConfig(image_size=960, device="cpu"), model=model)
    detections = detector.detect(np.zeros((20, 20, 3), dtype=np.uint8))
    assert len(detections) == 1
    assert detections[0].class_name == "car"
    assert model.kwargs["imgsz"] == 960
    assert model.kwargs["classes"] == [0, 2, 3, 5, 7]


def test_parse_rejects_malformed_shape():
    with pytest.raises(ValueError):
        parse_yolo_rows([[1, 2, 3]])
