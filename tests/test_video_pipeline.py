import csv

import numpy as np
import pytest

from crossguard.detection.detector import Detection, DetectorConfig
from crossguard.pipeline.video import VideoPipeline, VideoPipelineConfig, VideoProcessingError
from crossguard.tracking.byte_tracker import TrackedObject


class FakeDetector:
    config = DetectorConfig()

    def detect(self, frame):
        return [Detection(2, "car", 0.9, (2, 2, 12, 12))]


class FakeTracker:
    def update(self, detections, frame):
        return [TrackedObject(1, detections[0])] if detections else []


def test_missing_invalid_and_unsupported_video_paths(tmp_path):
    pipeline = VideoPipeline(FakeDetector(), FakeTracker(), VideoPipelineConfig(str(tmp_path / "absent.mp4")))
    with pytest.raises(VideoProcessingError, match="does not exist"):
        pipeline.run()
    unsupported = VideoPipeline(FakeDetector(), FakeTracker(), VideoPipelineConfig(str(tmp_path / "road.mkv")))
    with pytest.raises(VideoProcessingError, match=".mp4 or .avi"):
        unsupported.run()
    invalid = tmp_path / "bad.mp4"
    invalid.write_bytes(b"not a video")
    pipeline = VideoPipeline(FakeDetector(), FakeTracker(), VideoPipelineConfig(str(invalid)))
    with pytest.raises(VideoProcessingError, match="could not open video"):
        pipeline.run()


def test_config_rejects_invalid_output_and_fps():
    with pytest.raises(ValueError):
        VideoPipelineConfig("v.mp4", output_video_name="result.avi")
    with pytest.raises(ValueError):
        VideoPipelineConfig("v.mp4", video_fps_fallback=0)


def test_pipeline_processes_frames_and_writes_outputs(tmp_path, monkeypatch):
    class Capture:
        def __init__(self, path):
            self.frames = [np.zeros((24, 32, 3), dtype=np.uint8) for _ in range(3)]
            self.released = False

        def isOpened(self):
            return True

        def get(self, prop):
            import cv2

            return {cv2.CAP_PROP_FPS: 25.0, cv2.CAP_PROP_FRAME_WIDTH: 32, cv2.CAP_PROP_FRAME_HEIGHT: 24}.get(prop, 0)

        def read(self):
            return (True, self.frames.pop(0)) if self.frames else (False, None)

        def release(self):
            self.released = True

    class Writer:
        def __init__(self, *args):
            self.opened = True
            self.frames = []

        def isOpened(self):
            return self.opened

        def write(self, frame):
            self.frames.append(frame)

        def release(self):
            self.opened = False

    captures = []
    writers = []
    monkeypatch.setattr("cv2.VideoCapture", lambda path: captures.append(Capture(path)) or captures[-1])
    monkeypatch.setattr("cv2.VideoWriter", lambda *args: writers.append(Writer()) or writers[-1])
    monkeypatch.setattr("cv2.VideoWriter_fourcc", lambda *args: 0)
    source = tmp_path / "source.mp4"
    source.touch()
    pipeline = VideoPipeline(
        FakeDetector(), FakeTracker(), VideoPipelineConfig(str(source), str(tmp_path / "out"))
    )
    summary = pipeline.run()
    assert summary.total_frames == 3
    assert summary.total_detections == 3
    assert summary.unique_tracking_ids == 1
    assert summary.detections_by_class["car"] == 3
    assert len(writers[0].frames) == 3
    assert captures[0].released
    with open(summary.detections_csv, newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 3


def test_pipeline_skips_empty_decoded_frame_and_releases(tmp_path, monkeypatch):
    class Capture:
        def __init__(self, path):
            self.frames = [None, np.zeros((24, 32, 3), dtype=np.uint8)]
            self.released = False

        def isOpened(self): return True
        def get(self, prop):
            import cv2
            return {cv2.CAP_PROP_FPS: 25.0, cv2.CAP_PROP_FRAME_WIDTH: 32, cv2.CAP_PROP_FRAME_HEIGHT: 24}.get(prop, 0)
        def read(self): return (True, self.frames.pop(0)) if self.frames else (False, None)
        def release(self): self.released = True

    class Writer:
        def __init__(self, *args): self.frames = []
        def isOpened(self): return True
        def write(self, frame): self.frames.append(frame)
        def release(self): pass

    cap = Capture("input")
    writer = Writer()
    monkeypatch.setattr("cv2.VideoCapture", lambda path: cap)
    monkeypatch.setattr("cv2.VideoWriter", lambda *args: writer)
    monkeypatch.setattr("cv2.VideoWriter_fourcc", lambda *args: 0)
    source = tmp_path / "source.mp4"
    source.touch()
    summary = VideoPipeline(
        FakeDetector(), FakeTracker(), VideoPipelineConfig(str(source), str(tmp_path / "out"))
    ).run()
    assert summary.total_frames == 1
    assert len(writer.frames) == 1
    assert cap.released


def test_pipeline_releases_on_processing_error(tmp_path, monkeypatch):
    class Capture:
        released = False
        def isOpened(self): return True
        def get(self, prop):
            import cv2
            return {cv2.CAP_PROP_FPS: 25.0, cv2.CAP_PROP_FRAME_WIDTH: 32, cv2.CAP_PROP_FRAME_HEIGHT: 24}.get(prop, 0)
        def read(self): return True, np.zeros((24, 32, 3), dtype=np.uint8)
        def release(self): self.released = True

    class Writer:
        def isOpened(self): return True
        def write(self, frame): pass
        def release(self): pass

    cap = Capture()
    monkeypatch.setattr("cv2.VideoCapture", lambda path: cap)
    monkeypatch.setattr("cv2.VideoWriter", lambda *args: Writer())
    monkeypatch.setattr("cv2.VideoWriter_fourcc", lambda *args: 0)

    class BrokenDetector(FakeDetector):
        def detect(self, frame): raise RuntimeError("synthetic failure")

    source = tmp_path / "source.mp4"
    source.touch()
    pipeline = VideoPipeline(
        BrokenDetector(), FakeTracker(), VideoPipelineConfig(str(source), str(tmp_path / "out"))
    )
    with pytest.raises(VideoProcessingError, match="frame 0"):
        pipeline.run()
    assert cap.released


def test_real_opencv_video_round_trip_with_mocked_detection(tmp_path):
    import cv2

    source = tmp_path / "generated_input.mp4"
    writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48)
    )
    if not writer.isOpened():
        pytest.skip("OpenCV build does not provide an MP4 encoder")
    for index in range(4):
        frame = np.full((48, 64, 3), 30 + index * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    summary = VideoPipeline(
        FakeDetector(),
        FakeTracker(),
        VideoPipelineConfig(str(source), str(tmp_path / "real_output")),
    ).run()
    assert summary.total_frames == 4
    assert summary.tracked_observations == 4
    decoded = cv2.VideoCapture(summary.output_video)
    ok, first_output_frame = decoded.read()
    decoded.release()
    assert ok and first_output_frame.shape == (48, 64, 3)
