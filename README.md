# CROSSGUARD AI

**Predictive Rural Highway Crossing Warning System**  
PanIIT Road Safety Hackathon 2027 · Protecting Two-Wheeler Riders and Pedestrians

## Purpose and safety boundary
CROSSGUARD AI is a software-first prototype exploring road-user detection, tracking, calibrated motion estimates and conservative crossing warnings for unsignalised rural highways. It is not a certified road-safety device, does not prevent all accidents and must never tell a pedestrian that a crossing is safe. A missing warning or detection is not evidence of safety. Initial warnings are simulated in software; this project does not control traffic signals or hardware.

## Project status

| Milestone | Status |
|---|---|
| M0 — Specifications and architecture | Complete |
| M1 — YOLOv8 detection and ByteTrack | Implemented; validation in progress, not complete |
| M2 — Calibration and camera feasibility | Calibration foundation implemented; camera experiment pending |
| M3 — Speed and arrival estimates | Not started |
| M4 — Pedestrian state | Not started |
| M5 — Two-stage conflict logic | Not started |
| M6 — Simulated alerts and SQLite events | Not started |
| M7 — Streamlit dashboard | Not started |
| M8 — Evaluation and documentation | Not started |

M0 specifies the architecture and behavior. M1 provides detection and tracking. No speed, ETA, crossing-state, conflict or warning behavior has been implemented. Experiment 1 counts are recorded below as reported run outputs, not accuracy measurements.

## Specification set

- [`specs/requirements.md`](specs/requirements.md) — users, functional/non-functional requirements, constraints, acceptance and failure behavior.
- [`specs/design.md`](specs/design.md) — architecture, data flow, calibration/speed/ETA, conflict handling and SQLite design.
- [`specs/tasks.md`](specs/tasks.md) — incremental tasks, dependencies, outputs, acceptance and verification.
- [`specs/camera-feasibility.md`](specs/camera-feasibility.md) — distance-binned, class-wise camera/detector experiment.
- [`specs/conflict-detection.md`](specs/conflict-detection.md) — exact Stage A/B rules, late classification, degraded behavior and copy constraints.
- [`specs/evaluation-plan.md`](specs/evaluation-plan.md) — dataset, ground truth, metrics and reproducibility protocol.

## Architecture
One Python package under `src/crossguard` contains independently testable detection, tracking, calibration, speed/arrival, pedestrian state, conflict, alerts and logging components. Streamlit in `dashboard/` composes and presents those components. Video is processed frame-by-frame through YOLOv8 and ByteTrack; only calibrated ground-plane positions and valid time can support speed, ETA or conflict decisions. SQLite stores event/configuration records. Colab is for GPU experiments; local CPU is the development baseline. See the design specification for assumptions and interfaces.

## Repository layout

```text
specs/                 requirements, design, tasks, feasibility, conflict, evaluation
src/crossguard/         independently testable application package (future milestones)
  detection/ tracking/ calibration/ speed_estimation/ arrival_estimation/
  pedestrian/ conflict_engine/ alerts/ event_logger/ pipeline/
dashboard/              Streamlit entry point (future milestone)
tests/                  unit and integration tests (future milestones)
data/videos/            local video inputs (ignored by Git)
data/annotations/       versioned annotation manifests/labels
outputs/                local generated outputs (ignored by Git)
docs/                   operator and experiment documentation
notebooks/              Colab/GPU experiment notebooks
requirements.txt        requested Python stack
run.py                  local recorded-video M1 runner
```

## Setup
Target runtime is Python 3.11. From the repository root, create and activate a virtual environment, then install dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` includes `lap>=0.5.12,<0.6`, which Ultralytics' native ByteTrack implementation uses for linear assignment. The lower bound is required by Ultralytics; keeping the upper bound below the next major release avoids silently adopting an unvalidated API. Install the project requirements before running the tests so ByteTrack's regression test can construct the native tracker. If testing alone, the minimal additional tracker dependency can be installed with `python -m pip install 'lap>=0.5.12,<0.6'`; this does not replace installing the rest of `requirements.txt` for the application.

Run the regression suite from the activated environment with:

```bash
python -m pytest -q
```

The current development environment was Python 3.12.3; Python 3.11 compatibility has not yet been verified. Model weights are not committed; Ultralytics downloads `yolov8n.pt` on first use unless `--model` names a local checkpoint. Record checkpoint/version in experiment records.

## M1: recorded-video detection and tracking

Run a local MP4 or AVI:

```bash
python run.py --input data/videos/traffic.mp4
```

Available options:

```text
--output-dir outputs
--model yolov8n.pt
--confidence 0.25
--iou 0.45
--image-size 640
--device cpu                 # or cuda:0 when CUDA is available
--track-buffer 30            # ByteTrack missed-frame retention
--crossing-point X Y         # optional image-coordinate point on crossing reference
--approach-vector DX DY      # image vector from reference toward incoming traffic
```

The reference point and approach vector must be supplied together. Direction is derived from a multi-frame position history projected onto this vector. Without geometry or sufficient displacement/history, direction remains `UNKNOWN`. These pixel coordinates are used for direction only and do not provide calibrated speed or distance.

Successful processing writes:

- `outputs/annotated_video.mp4`
- `outputs/detections.csv` with the specified frame, timestamp, track, class, confidence, box, center and direction columns.
- `outputs/tracking_summary.json` with frame/detection/track counts, per-class counts, measured processing FPS, input dimensions and per-track observation/gap summaries.

The pipeline accepts only `.mp4` and `.avi` extensions and reports actionable errors for missing/unsupported/unopenable video, invalid dimensions, failed output writer, model/tracker errors and frame processing failures. Corrupt or empty decoded frames are skipped; decode failure signaled by OpenCV is treated as end-of-stream. OpenCV cannot always distinguish a damaged tail from normal EOF.

## M1 verification status
The default pretrained YOLOv8n checkpoint loaded and ran one CPU inference on a blank synthetic frame (0 detections, as expected). Native ByteTrack retained an ID across a one-frame missed detection in a synthetic unit case. A generated four-frame video passed an OpenCV encode → pipeline → decode round trip with mocked detections. The baseline regression suite has 22 tests. The project owner reports experiment 1 results from an NVIDIA T4 run: 56,523 frames; internal processing 33.032 FPS; full-pipeline throughput 32.991 FPS; 327,085 raw detections; 287,709 tracked observations; 7,488 IDs. Raw class counts: person 109,584; motorcycle 2,965; car 200,999; bus 4,174; truck 9,363. These counts do not measure precision or recall. Its processing duration was not reported. The four expected artifacts were not found locally, and no manual review is available, so this run is not independently auditable here. Experiment 2 is prepared but not yet run. M1 remains partially verified until both video runs' artifacts are retained and both have manual quality reviews. No accuracy or camera-range claim is made.

## Colab M1 GPU validation
Use the new two-video notebook: [`notebooks/CROSSGUARD_M1_GPU_Validation_v2.ipynb`](notebooks/CROSSGUARD_M1_GPU_Validation_v2.ipynb). It runs each input independently through the existing YOLOv8 detector, COCO filter, ByteTrack, history/direction logic, `VideoPipeline`, and exporters. It requires an NVIDIA T4, hashes both inputs before and after processing, times a detector-only sample separately from the full pipeline, and writes each video's outputs plus a per-video comparison CSV and blank manual-review template directly to Google Drive. It installs only absent M1 dependencies and leaves Colab's managed PyTorch/CUDA stack intact. The original single-video notebook remains at its original path; its remote Colab-saved outputs are preserved.

### Exact Colab execution steps

1. Ensure both videos are in `MyDrive/CROSSGUARD-DATA/raw/` with these exact filenames: `Highway sounds cars trucks passing by for sleeping relaxing.mp4` and `Crossing the Street Shouldn't Be Deadly (but it is).mp4`.
2. Make the current M1 source available to Colab. Push it to the notebook's configured `main` branch before clone mode, or upload a repository-root ZIP as `/content/CROSSGUARD-AI.zip`. The notebook checks the required M1 source/API and stops if they are missing.
3. Open `CROSSGUARD_M1_GPU_Validation_v2.ipynb` in Colab. Select **Runtime → Change runtime type → T4 GPU**.
4. Choose **Runtime → Run all**. Confirm the CUDA/GPU cell reports an NVIDIA T4. Approve the Google Drive mount prompt.
5. Wait for both independent experiments to finish. The notebook creates a unique, non-overwriting folder at `MyDrive/CROSSGUARD-DATA/outputs/m1_gpu_validation_v2_<UTC>_<suffix>/`.
6. Inspect each annotated video and fill the corresponding rows in `manual_review_template.csv`. Save the review separately from computed metrics. The notebook file itself contains no claimed Colab execution or results.

Each experiment folder contains `annotated_video.mp4`, `detections.csv`, `tracking_summary.json`, and `experiment_metadata.json`. The run root contains `experiment_comparison.csv` and `manual_review_template.csv`. Detection/class counts are raw outputs, not accuracy measures; a successful notebook run does not substitute for manual review or annotated ground truth. No historical run folder is deleted automatically.

## M2: camera calibration and feasibility

M2 provides a site-specific image-to-road-plane foundation in `src/crossguard/calibration/`. It does not calculate speed or ETA. Calibration requires at least four paired, non-collinear image points and ground-plane points. Prefer more distributed reference points and independent check points. Ground coordinates are metres with X lateral and Y longitudinal along a locally planar road surface. Keep the camera fixed and calibrate each camera/video geometry separately.

Create `CalibrationMetadata` with a camera ID, UTC creation time, source video, and explicit `DistanceProvenance.MEASURED` or `APPROXIMATE`. Do not derive metres from pixel spacing. Approximate labels remain explicitly approximate. `calibrate_camera()` checks duplicate/collinear controls, dimensions, bounds, matrix stability/invertibility, valid ROI geometry, and reprojection error (default maximum RMSE 0.25 m). It returns a valid-region polygon and quality record or raises an actionable `CalibrationError`; transformations reject points outside the valid region by default. Calibration JSON is re-fitted and checked against its controls when loaded.

`Polygon` zones declare either `CoordinateSpace.IMAGE_PIXELS` or `CoordinateSpace.GROUND_METERS`. The package validates simple non-degenerate polygons, image bounds, unique zone names, point-in-polygon queries, JSON serialization, OpenCV overlays, projected ground grids, and perspective-corrected views. A homography represents one plane; road grade, lens distortion, camera movement, inaccurate measurements, or extrapolation beyond the valid region can invalidate mapped positions. It is not a universal distance/range guarantee.

Run the M2 experiment in Colab using [`notebooks/CROSSGUARD_M2_Camera_Feasibility.ipynb`](notebooks/CROSSGUARD_M2_Camera_Feasibility.ipynb):

1. Put both M1 videos in `MyDrive/CROSSGUARD-DATA/raw/` using their specified filenames.
2. Make current repository source available in the configured `main` branch or upload a repository-root ZIP to `/content/CROSSGUARD-AI.zip`.
3. Select **Runtime → Change runtime type → T4 GPU**. Run the first cells through Drive input verification and representative-frame extraction; mount Drive when prompted.
4. Inspect the displayed frames, then fill the following `CALIBRATION_CONFIGS` cell with corresponding reference pixels, measured or clearly approximate ground coordinates, provenance, and zones. Do not mix measured and approximate control points in one fit.
5. If available, place per-video manual labels at `MyDrive/CROSSGUARD-DATA/annotations/m2_camera_feasibility/video_1.csv` and `video_2.csv`. The notebook writes a schema template; labels include frame, class, box, distance and source, and optional ground-truth track ID.
6. Run the remaining cells through completion. Results go to a unique `MyDrive/CROSSGUARD-DATA/outputs/m2_camera_feasibility_<UTC>_<suffix>/` folder, with separate video/resolution results and comparison outputs. Prior runs are retained.

The notebook compares YOLOv8 at 640 and 960 pixels and runs the existing M1 video pipeline independently at both resolutions for both videos. Recall, ID continuity, ID switches, and fragmentation require manual ground truth. Missing labels produce unavailable/null metrics with explicit denominators, not fabricated zeros. Distance bins are centered on 30, 50, 80, 100, 112, 130 and 150 m with a preregistered ±5 m half-width, and measured/approximate sources remain separate. Empty bins have denominator zero and null recall. No Colab experiment has been run as part of this implementation, so no camera feasibility result is claimed.

Run calibration and regression tests locally with `python -m pytest -q`. M2 has no speed, ETA, pedestrian-state, conflict, or warning behavior.

## Detection classes
Initial pretrained YOLOv8 COCO IDs: `person=0`, `car=2`, `motorcycle=3`, `bus=5`, `truck=7`. COCO does not give this project dedicated auto-rickshaw, tractor or cattle classes. A motorcycle rider can be detected as a person and must not automatically be interpreted as a pedestrian; this ambiguity is an explicit evaluation target.

## Warning vocabulary

- Preventive pedestrian: `WAIT — VEHICLE APPROACHING`
- Active driver: `SLOW DOWN`
- Active pedestrian: `DANGER — POTENTIAL CONFLICT`
- Health: `CAMERA FAILURE`, `MODEL FAILURE`, `TRACKING DEGRADED`, `CALIBRATION REQUIRED`

The prototype's `<5 s` late-warning classification is an evaluation convention, not a stopping-time or safety guarantee. Conflict decisions require valid approach direction, calibration, ETA and pedestrian clearance-time inputs. Unknown input is degraded/unevaluable, never safe.

## Data and experimental integrity
Keep source video local unless sharing is authorized. Record clip identifiers/checksums, camera conditions, distance provenance, model/checkpoint, resolution, calibration/configuration and annotation version. Separate measured distances from approximate visual annotations. Never stage real traffic conflicts. Generate metrics and tables only from actual annotated runs; do not enter fabricated events as observations.

## M0 review and unresolved inputs
Cross-document review establishes a consistent COCO class map, zone-derived states, calibrated-only speed/ETA, no weighted risk score, exact two-stage predicates and conservative degraded semantics. Open engineering inputs include the actual camera and placement, calibration survey, available video, frame timestamps, operating speed distribution, warning-window/safety-margin values, clearance-time policy and deployment hardware. These need measurement/configuration before later milestones can claim feasibility. This project structure is a prototype and has no safety certification.

## Remaining M1 work
The YOLOv8 detector, ByteTrack adapter, track history, direction estimate, video pipeline and exports are implemented. Retain/reconcile experiment 1 artifacts, run experiment 2, and complete separate manual reviews for both videos (pedestrian, motorcycle and vehicle detections, boxes, ID continuity/switches/loss, direction, false detections and misses). See the independent comparison and review template in `specs/evaluation-plan.md`. M1 does not emit calibrated speed, ETA or conflict warnings. M2 calibration and feasibility tooling is implemented; run and review the camera experiment before claiming feasibility or starting M3.
