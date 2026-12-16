# CROSSGUARD AI Design (M0)

**Status:** M1 detection/tracking components implemented. Experiment 1 has reported run metrics but its artifacts are unavailable locally and it has not had manual quality review. Experiment 2 is prepared in Colab but not run. M1 validation remains incomplete; downstream components remain proposed.

## Architecture and boundaries
Python package `src/crossguard` holds pure logic and adapters. `dashboard/app.py` is the Streamlit presentation/composition root. A frame source supplies frames and timestamps; detection wraps Ultralytics YOLOv8; tracking uses ByteTrack through the supported Ultralytics tracking API. Domain records carry detections, tracks, calibration quality, estimates, pedestrian states, warnings and health. Adapters isolate camera/video, SQLite and simulated buzzer output. No API server or separate frontend.

## Data flow
Video/camera frame + timestamp → frame health → detector (selected COCO classes) → ByteTrack → per-ID history/direction → zone membership and calibrated ground-plane position → speed and vehicle ETA → pedestrian state and clearance estimate → two-stage conflict rules → simulated display/audio + append-only event record → dashboard/evaluation summaries. Invalid upstream data propagates as explicit unavailable/degraded values; never reuse stale values silently.

## Component responsibilities
- `detection`: model configuration, class filter, normalized detections, confidence and model health.
- `tracking`: ByteTrack integration, per-frame IDs, short loss handling, trajectory samples, continuity metrics.
- `calibration`: polygon/config validation, image-to-ground mapping and reference distance management; calibration provenance and quality.
- `speed_estimation`: robust finite-window ground-plane displacement/time, units and validity reason.
- `arrival_estimation`: distance-to-crossing and positive approach speed to ETA; reject moving-away/invalid inputs.
- `pedestrian`: zone/trajectory state machine with debounce; clearance-time input and uncertainty.
- `conflict_engine`: deterministic Stage A/B predicates, late label and suppression on missing prerequisites; no weighted score.
- `alerts`: map decisions/health to exact approved messages and simulated buzzer state.
- `event_logger`: SQLite schema/migrations and event persistence; explicit logging errors.
- `dashboard`: operator configuration and presentation only; does not duplicate decision logic.

## Detection and tracking
COCO mapping: person 0, car 2, motorcycle 3, bus 5, truck 7. Other classes ignored for current requirements; auto-rickshaws, tractors and cattle are not claimed as dedicated classes. Person detections may include riders; evaluation must annotate this ambiguity. Benchmark default inference size and a larger size in camera feasibility work. ByteTrack association uses detections/confidence and video order; IDs can change after occlusion and continuity is measured rather than assumed.

## Calibration and speed
Preferred method: fixed-camera ground-plane homography from at least four surveyed, non-collinear road-plane correspondences, validated against independent reference distances throughout the operating region. Simpler reference-distance scaling is acceptable only in a constrained plane/region and with its limitations documented. Use a consistent ground contact proxy (typically box bottom-center, subject to annotation review). Convert transformed positions to metres, derive velocity from robust displacement over elapsed timestamp, smooth over a configurable window, and reject low baseline, excessive residual/noise, non-monotonic time, poor calibration or implausible values. Report estimate and quality/uncertainty; no pixel-to-speed conversion without calibration.

ETA uses distance along the vehicle path to the configured conflict line divided by positive speed toward that line. This constant-speed assumption is approximate and fails under acceleration/braking, curved paths or occlusion; ETA is suppressed when direction/geometry is unclear. It is not a guarantee.

## Conflict architecture
Waiting/crossing/cleared determined from configured zones and trajectories with persistence. Stage A compares valid ETA against operator-configured preventive window. Stage B compares ETA against clearance time plus safety margin exactly as in `conflict-detection.md`. Clearance time should use observed pedestrian movement and crossing distance where available; configured fallback must be explicit and separately evaluated. Missing prerequisites yield unevaluable/degraded, not no-risk. Late warning is ETA < 5 seconds by initial prototype convention only.

## Database design
SQLite local database. `events`: integer primary key; UTC ISO timestamp; event type; stage; pedestrian and vehicle tracking IDs (nullable); vehicle category (nullable); speed_mps and ETA seconds (nullable); late boolean; confidence JSON/text; quality/status metadata; optional video reference; warning text. `configurations`: ID, name, serialized polygons/reference markers, calibration parameters/provenance, frame rate/timebase, thresholds, created/updated timestamps. `evaluation_runs` (later): ID, dataset/video identifier, conditions (day/night), model/checkpoint and image size, configuration, annotation version, metrics JSON, run timestamps. Never store fabricated result rows. Parameterized SQL, schema versioning and explicit UTC handling.

## Architecture decisions and open risks
Use a monolithic Python package with Streamlit to meet scope and avoid unnecessary infrastructure. Keep time/geometry/conflict math independent from UI and model. Start with pretrained model; evidence gates custom training. Choose higher inference resolution only after recall/latency comparison. Homography quality and representative calibrated distances remain open until camera/footage are known. Frame rate, camera height/angle, lens, traffic speed distribution, warning windows and clearance assumptions require empirical inputs. No warning threshold is safety certified.

## M1 implementation record
- `detection/detector.py`: `Detector` protocol, immutable `Detection` and `DetectorConfig`, explicit COCO mapping/filter, `YoloV8Detector.detect()` and actionable `DetectorError`. Confidence, IoU, `imgsz`, device and checkpoint are configurable. Unsupported classes are filtered both in Ultralytics inference and at pipeline boundary.
- `tracking/byte_tracker.py`: `ByteTrackAdapter` converts filtered detections to Ultralytics `Boxes`, runs native `BYTETracker`, maps native track rows back to typed detections and exposes configurable `track_buffer`. It uses the bundled Ultralytics `bytetrack.yaml` defaults for other matching thresholds.
- `tracking/history.py`: bounded per-track frame/center history, observation/gap counters, and direction from an optional point/vector crossing reference. The vector points from the reference toward the incoming approach. Movement toward the reference is `APPROACHING`; movement away is `MOVING_AWAY`; missing geometry, insufficient samples or sub-threshold displacement is `UNKNOWN`. This projection is for direction only, not metric distance or speed.
- `pipeline/video.py`: validates local MP4/AVI input, opens/release OpenCV capture and writer, timestamps by frame/FPS, runs detector → tracker → history, and emits summary metrics. OpenCV false reads are treated as normal EOF; its API does not reliably distinguish decode failure at tail from end-of-file. Empty decoded frames are skipped.
- `pipeline/visualization.py`: draws class-colored tracked boxes, class/ID/confidence/direction labels and processing FPS. `pipeline/export.py` writes the prescribed CSV and JSON summary. Rendering/export remain separate from detector inference.
- `run.py`: CLI entry point. Output directory defaults to `outputs`; files are `annotated_video.mp4`, `detections.csv`, `tracking_summary.json`.

### M1 configuration and dependencies
`DetectorConfig`: `model_path`, `confidence_threshold`, `iou_threshold`, `image_size`, `device`. `VideoPipelineConfig`: input/output paths, fallback source FPS, ByteTrack `track_buffer`, history length and direction thresholds, optional crossing point/vector. `lap>=0.5.12` was added explicitly because native Ultralytics ByteTrack requires the linear assignment package. No speed, calibration, pedestrian-state, conflict or warning module was implemented. The development test used Python 3.12.3 with installed base CV packages and a project-local venv containing `lap`; Python 3.11 has not been validated.

### M1 verification and limitations
Model initialization succeeded with pretrained `yolov8n.pt`; one CPU forward pass on a blank synthetic image completed with zero detections (expected). Native ByteTrack ID retention was checked on a synthetic one-frame miss. Twenty-two unit/integration tests passed, including a generated-video OpenCV encode/pipeline/decode round trip with mocked detections. The project owner reports that experiment 1 processed 56,523 frames on an NVIDIA T4 at 33.032 internal FPS / 32.991 full-pipeline FPS, with 327,085 detections, 287,709 tracking observations and 7,488 IDs. Reported classes: person 109,584; car 200,999; motorcycle 2,965; bus 4,174; truck 9,363. These are raw counts, not accuracy measurements. The annotated video, CSV, tracking JSON and metadata were not found in the local workspace, so the metrics are not independently reconciled. Processing duration was not reported. No manual quality review is recorded. The two-video Colab notebook `notebooks/CROSSGUARD_M1_GPU_Validation_v2.ipynb` is locally validated for JSON, Python syntax, source imports/API compatibility, and the 22-test regression suite; it has not been executed in Colab. M1 is not fully validated until both independent runs have retained artifacts and completed manual review. Track IDs can fragment/reassign after occlusion and are only local to a video run. Direction needs correctly chosen image geometry and enough visible history. No camera range or accuracy claim is supported.
