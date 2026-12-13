"""Recorded-video M1 detection, ByteTrack, visualization and export pipeline."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from crossguard.detection.detector import COCO_CLASSES, Detector
from crossguard.pipeline.export import detection_row, write_detections_csv, write_summary
from crossguard.pipeline.visualization import FpsMeter, draw_tracks
from crossguard.tracking.byte_tracker import ByteTrackAdapter
from crossguard.tracking.history import CrossingReference, Direction, TrackHistoryManager


class VideoProcessingError(RuntimeError):
    """Raised for unsupported, unreadable or unexportable input video."""


@dataclass(frozen=True)
class VideoPipelineConfig:
    input_path: str
    output_dir: str = "outputs"
    output_video_name: str = "annotated_video.mp4"
    video_fps_fallback: float = 30.0
    track_buffer: int = 30
    history_size: int = 30
    min_direction_samples: int = 3
    min_direction_change_px: float = 5.0
    crossing_reference: CrossingReference | None = None

    def __post_init__(self) -> None:
        if not self.input_path:
            raise ValueError("input_path must not be empty")
        if self.video_fps_fallback <= 0:
            raise ValueError("video_fps_fallback must be positive")
        if not self.output_video_name.lower().endswith(".mp4"):
            raise ValueError("output_video_name must end in .mp4")


@dataclass(frozen=True)
class VideoSummary:
    input_path: str
    output_video: str
    detections_csv: str
    tracking_summary: str
    total_frames: int
    total_detections: int
    tracked_observations: int
    unique_tracking_ids: int
    processing_fps: float
    video_fps: float
    frame_width: int
    frame_height: int
    detections_by_class: dict[str, int]
    tracks: dict


class VideoPipeline:
    def __init__(
        self,
        detector: Detector,
        tracker: ByteTrackAdapter | None = None,
        config: VideoPipelineConfig | None = None,
    ) -> None:
        if config is None:
            raise ValueError("config is required")
        self.detector = detector
        self.config = config
        self.tracker = tracker or ByteTrackAdapter(track_buffer=config.track_buffer)
        self.history = TrackHistoryManager(
            reference=config.crossing_reference,
            history_size=config.history_size,
            min_samples=config.min_direction_samples,
            min_projection_change=config.min_direction_change_px,
        )

    def run(self) -> VideoSummary:
        source = Path(self.config.input_path).expanduser()
        if source.suffix.lower() not in {".mp4", ".avi"}:
            raise VideoProcessingError("Input must be a local .mp4 or .avi video")
        if not source.is_file():
            raise VideoProcessingError(f"Video does not exist: {source}")

        capture = cv2.VideoCapture(str(source))
        writer = None
        if not capture.isOpened():
            capture.release()
            raise VideoProcessingError(f"OpenCV could not open video (file/codec issue): {source}")
        frame_number = 0
        try:
            output_dir = Path(self.config.output_dir).expanduser()
            output_dir.mkdir(parents=True, exist_ok=True)
            output_video = output_dir / self.config.output_video_name
            csv_path = output_dir / "detections.csv"
            summary_path = output_dir / "tracking_summary.json"
            fps_source = float(capture.get(cv2.CAP_PROP_FPS))
            video_fps = (
                fps_source
                if np.isfinite(fps_source) and fps_source > 0
                else self.config.video_fps_fallback
            )
            frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if frame_width <= 0 or frame_height <= 0:
                raise VideoProcessingError("Video reports invalid frame dimensions")
            codec = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_video), codec, video_fps, (frame_width, frame_height))
            if not writer.isOpened():
                raise VideoProcessingError(f"OpenCV could not create output video: {output_video}")

            rows: list[dict] = []
            detection_counts: Counter[str] = Counter()
            valid_frame_count = 0
            detection_total = 0
            tracked_observations = 0
            fps_meter = FpsMeter()
            start = time.perf_counter()
            while True:
                ok, frame = capture.read()
                if not ok:
                    break  # Normal EOF; OpenCV also reports false on decode failures.
                if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
                    # Skip isolated corrupt/empty decoded frames and continue if possible.
                    frame_number += 1
                    continue
                if frame.shape[:2] != (frame_height, frame_width):
                    raise VideoProcessingError(
                        f"Frame {frame_number} dimensions changed unexpectedly: {frame.shape[1]}x{frame.shape[0]}"
                    )

                detections = self.detector.detect(frame)
                # Enforce the configured COCO allowlist even for a custom Detector implementation.
                detections = [d for d in detections if d.class_id in COCO_CLASSES]
                detection_total += len(detections)
                detection_counts.update(d.class_name for d in detections)
                tracked = self.tracker.update(detections, frame)
                self.history.observe(frame_number, tracked)
                directions = {obj.track_id: self.history.direction(obj.track_id) for obj in tracked}
                rendered_fps = fps_meter.tick()
                annotated = draw_tracks(frame, tracked, directions, rendered_fps)
                writer.write(annotated)
                timestamp = frame_number / video_fps
                rows.extend(
                    detection_row(frame_number, timestamp, obj, directions[obj.track_id])
                    for obj in tracked
                )
                tracked_observations += len(tracked)
                valid_frame_count += 1
                frame_number += 1
            elapsed = time.perf_counter() - start
        except Exception as exc:
            if isinstance(exc, VideoProcessingError):
                raise
            raise VideoProcessingError(f"Video processing failed at frame {frame_number}: {exc}") from exc
        finally:
            capture.release()
            if writer is not None:
                writer.release()

        if valid_frame_count == 0:
            raise VideoProcessingError("Video contained no decodable non-empty frames")
        write_detections_csv(csv_path, rows)
        summary = VideoSummary(
            input_path=str(source.resolve()),
            output_video=str(output_video.resolve()),
            detections_csv=str(csv_path.resolve()),
            tracking_summary=str(summary_path.resolve()),
            total_frames=valid_frame_count,
            total_detections=detection_total,
            tracked_observations=tracked_observations,
            unique_tracking_ids=len(self.history.last_seen),
            processing_fps=valid_frame_count / elapsed if elapsed > 0 else 0.0,
            video_fps=video_fps,
            frame_width=frame_width,
            frame_height=frame_height,
            detections_by_class={name: detection_counts.get(name, 0) for name in COCO_CLASSES.values()},
            tracks=self.history.summary(),
        )
        write_summary(summary_path, asdict(summary))
        return summary
