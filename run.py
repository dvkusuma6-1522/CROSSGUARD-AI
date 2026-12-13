"""CROSSGUARD AI local recorded-video detection and tracking runner."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect and track road users in a recorded video.")
    parser.add_argument("--input", required=True, help="Local .mp4 or .avi path")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics YOLOv8 checkpoint path/name")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="cpu", help="cpu, cuda:0, etc.")
    parser.add_argument("--track-buffer", type=int, default=30, help="ByteTrack retention in frames")
    parser.add_argument("--crossing-point", nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument(
        "--approach-vector",
        nargs=2,
        type=float,
        metavar=("DX", "DY"),
        help="Image vector from crossing line toward the vehicle approach side",
    )
    args = parser.parse_args()
    if bool(args.crossing_point) != bool(args.approach_vector):
        parser.error("--crossing-point and --approach-vector must be provided together")

    try:
        from crossguard.detection.detector import DetectorConfig, YoloV8Detector
        from crossguard.pipeline.video import VideoPipeline, VideoPipelineConfig
        from crossguard.tracking.history import CrossingReference

        reference = None
        if args.crossing_point:
            reference = CrossingReference(*args.crossing_point, *args.approach_vector)
        detector = YoloV8Detector(
            DetectorConfig(
                model_path=args.model,
                confidence_threshold=args.confidence,
                iou_threshold=args.iou,
                image_size=args.image_size,
                device=args.device,
            )
        )
        pipeline = VideoPipeline(
            detector,
            config=VideoPipelineConfig(
                input_path=args.input,
                output_dir=args.output_dir,
                track_buffer=args.track_buffer,
                crossing_reference=reference,
            ),
        )
        summary = pipeline.run()
        print(f"Processed {summary.total_frames} frames at {summary.processing_fps:.2f} FPS")
        print(f"Detections: {summary.total_detections}; unique tracks: {summary.unique_tracking_ids}")
        print(f"Annotated video: {summary.output_video}")
        print(f"CSV: {summary.detections_csv}")
        print(f"Summary: {summary.tracking_summary}")
        return 0
    except Exception as exc:
        print(f"CROSSGUARD M1 failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
