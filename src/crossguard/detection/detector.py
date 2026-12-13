"""YOLOv8 detection adapter, independent of tracking and visualization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

COCO_CLASSES: dict[int, str] = {
    0: "person",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


class DetectorError(RuntimeError):
    """Raised when detector initialization or inference fails."""


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


@dataclass(frozen=True)
class DetectorConfig:
    model_path: str = "yolov8n.pt"
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    image_size: int = 640
    device: str = "cpu"

    def __post_init__(self) -> None:
        if not self.model_path:
            raise ValueError("model_path must not be empty")
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1")
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")


class Detector(Protocol):
    """Minimal inference contract consumed by the video pipeline."""

    config: DetectorConfig

    def detect(self, frame: np.ndarray) -> list[Detection]: ...


def parse_yolo_rows(rows: Sequence[Sequence[float]] | np.ndarray) -> list[Detection]:
    """Parse ``[x1,y1,x2,y2,confidence,class_id]`` rows and filter COCO classes."""
    array = np.asarray(rows, dtype=float)
    if array.size == 0:
        return []
    if array.ndim != 2 or array.shape[1] < 6:
        raise ValueError("YOLO rows must have shape (N, >=6)")
    detections: list[Detection] = []
    for row in array:
        class_value = row[5]
        if not np.isfinite(row[:6]).all() or not float(class_value).is_integer():
            continue
        class_id = int(class_value)
        if class_id not in COCO_CLASSES:
            continue
        x1, y1, x2, y2, confidence = map(float, row[:5])
        if x2 <= x1 or y2 <= y1 or not 0.0 <= confidence <= 1.0:
            continue
        detections.append(
            Detection(class_id, COCO_CLASSES[class_id], confidence, (x1, y1, x2, y2))
        )
    return detections


class YoloV8Detector:
    """Pretrained Ultralytics YOLO detector for the required COCO road users."""

    def __init__(self, config: DetectorConfig = DetectorConfig(), model=None) -> None:
        self.config = config
        try:
            if model is None:
                from ultralytics import YOLO

                model = YOLO(config.model_path)
            self.model = model
        except Exception as exc:
            raise DetectorError(f"Unable to load YOLO model '{config.model_path}': {exc}") from exc

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim != 3:
            raise ValueError("frame must be a non-empty HxWxC NumPy image")
        if frame.shape[2] not in (3, 4):
            raise ValueError("frame must have 3 (BGR) or 4 channels")
        try:
            results = self.model.predict(
                source=frame,
                conf=self.config.confidence_threshold,
                iou=self.config.iou_threshold,
                imgsz=self.config.image_size,
                device=self.config.device,
                classes=sorted(COCO_CLASSES),
                verbose=False,
            )
            if not results:
                return []
            boxes = results[0].boxes
            if boxes is None or len(boxes) == 0:
                return []
            xyxy = boxes.xyxy.cpu().numpy()
            confidence = boxes.conf.cpu().numpy().reshape(-1, 1)
            class_ids = boxes.cls.cpu().numpy().reshape(-1, 1)
            return parse_yolo_rows(np.concatenate((xyxy, confidence, class_ids), axis=1))
        except Exception as exc:
            raise DetectorError(f"YOLO inference failed: {exc}") from exc
