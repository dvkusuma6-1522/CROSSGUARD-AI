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
| M3 — Speed and arrival estimates | Implemented with synthetic unit coverage; real calibration/trajectory validation pending |
| M4 — Pedestrian state and clearance | Implemented with synthetic zone/trajectory coverage; field validation pending |
| M5 — Two-stage conflict logic | Implemented and boundary-tested; safety performance unvalidated |
| M6 — Simulated alerts and SQLite events | Implemented; simulated event round-trip tested |
| M7 — Streamlit dashboard and CPU demo | Implemented; local interactive/manual review pending |
| M8 — Evaluation framework | Annotation-aware reporting implemented; real annotated evaluation pending |

M0 specifies the architecture and behavior. M1 provides detection and tracking; M2 provides calibration and geometry foundations. M3–M8 application code and an explicitly simulated end-to-end laptop demonstration are implemented. They have synthetic/unit test evidence only: there is no camera feasibility, detection accuracy, speed/ETA accuracy, or real-world warning reliability claim. Experiment 1 counts are reported raw outputs, not accuracy measurements.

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
src/crossguard/         independently testable application package
  detection/ tracking/ calibration/ speed_estimation/ arrival_estimation/
  pedestrian/ conflict_engine/ alerts/ event_logger/ evaluation/ pipeline/
dashboard/              Streamlit control room and simulation demo
tests/                  unit and integration tests
data/videos/            local video inputs (ignored by Git)
data/annotations/       versioned annotation manifests/labels
outputs/                local generated outputs (ignored by Git)
docs/                   operator and experiment documentation
notebooks/              Colab/GPU experiment notebooks
requirements.txt        requested Python stack
run.py                  local recorded-video M1 runner
```

## Setup
Use Python 3.12 for the pinned demo runtime and for Streamlit Community Cloud. From the repository root, create and activate a virtual environment, then install the lightweight runtime:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` is the pinned, CPU-friendly demo deployment set. It uses headless OpenCV and does not install YOLO, PyTorch, or ByteTrack. For local recorded-video inference, install `requirements-inference.txt`; this adds Ultralytics, OpenCV, and `lap` (ByteTrack's linear-assignment dependency). Those packages are intentionally excluded from the public demo install so a cloud app can start without model weights or a large inference stack. Run automated tests in the optional inference environment because ByteTrack tests require `lap`.

Run the regression suite from the activated environment with:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python -m pytest -q
```

Model weights are not committed; local Ultralytics inference downloads `yolov8n.pt` on first use unless a local checkpoint is selected. Record checkpoint/version in experiment records. The hosted app disables recorded-video inference by default; set `CROSSGUARD_ENABLE_RECORDED_INFERENCE=1` only in a suitably provisioned local environment.

## M1: recorded-video detection and tracking

Install the optional inference requirements, then run a local MP4 or AVI:

```bash
python -m pip install -r requirements-inference.txt
```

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

## M3–M8 implementation and laptop demo

The domain components are under `src/crossguard/`: `speed_estimation` uses finite-window least-squares velocity from timestamped ground-plane metre points, rejecting speeds above its configurable 40 m/s prototype gate and fragmented observations (the gate is not safety-validated); `arrival_estimation` computes path distance divided by positive toward-crossing speed; `pedestrian` implements the debounced `UNKNOWN → WAITING → CROSSING → CLEARED` zone state flow and a directional, calibrated ground-plane clearance estimate; `conflict_engine` applies the exact independent pairwise Stage A/B rules, while cooldown suppresses duplicate persistence only and leaves active warnings/buzzer output active; `alerts` maps decisions and health to display text; `event_logger` persists versioned UTC SQLite rows; and `evaluation` matches predictions to annotations using one-to-one class/frame IoU matching (default 0.5), with numerator, denominator, scope, provenance, and unavailable reasons. Streamlit only composes these components.

Install the declared dependencies and launch the deterministic CPU demonstration from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
PYTHONPATH=src streamlit run dashboard/app.py
```

Demo mode is selected by default and always displays `DEMO MODE — SIMULATED DATA`. Choose **approach and conflict** and advance the timeline: (0) approaching vehicle and waiting pedestrian with ETA outside the preventive window; (1) Stage A `WAIT — VEHICLE APPROACHING`; (2) pedestrian crossing with no temporal overlap; (3) Stage B `SLOW DOWN` / `DANGER — POTENTIAL CONFLICT`, simulated buzzer, and SQLite event. Additional selectors demonstrate a moving-away vehicle, no pedestrian, cleared pedestrian, missing calibration, lost vehicle track, missing clearance, and camera/model failure. Inputs use synthetic IDs and values, carry simulated provenance, and never initialize YOLO or open a camera. Event history is at `outputs/crossguard_events.sqlite3` by default; set `CROSSGUARD_DB_PATH` to choose another local path. SQLite failures are displayed and are not reported as successful saves.

Turn **Demo mode** off to upload a recorded MP4/AVI. Press **Run existing M1 detection and tracking** to invoke the unchanged YOLOv8 → ByteTrack → `VideoPipeline` on CPU; the dashboard displays its annotated video, raw counts, tracking observations and export paths. This operation may take time and requires model weights. Without explicitly configured valid calibration and zones, speed, ETA, pedestrian state, conflicts and warnings remain unavailable. No live camera, physical buzzer, or warning control is connected.

The evaluation table reports unavailable values when annotated ground truth is absent and excludes records marked simulated. Synthetic demo outputs are not M1/M2 experiment data or M8 accuracy evidence. M1 manual video reviews and M2 Colab camera/calibration experiments remain outstanding. M3/M4 observed estimates require a fixed camera and valid site calibration; M5 warning behavior requires annotated scenarios and threshold review. No code or unit test establishes real-world performance, safety, or crossing feasibility.

## Data and experimental integrity
Keep source video local unless sharing is authorized. Record clip identifiers/checksums, camera conditions, distance provenance, model/checkpoint, resolution, calibration/configuration and annotation version. Separate measured distances from approximate visual annotations. Never stage real traffic conflicts. Generate metrics and tables only from actual annotated runs; do not enter fabricated events as observations.

## Public demo deployment

The recommended first public host is Streamlit Community Cloud, using `dashboard/app.py` on Python 3.12 and the root `requirements.txt`. Demo Simulation is enabled by default and does not load YOLO or open a camera. The hosted deployment keeps recorded inference local-only; it is not a live camera or RTSP service. Local M1 inference remains available with the optional `requirements-inference.txt` and `CROSSGUARD_ENABLE_RECORDED_INFERENCE=1`.

The default SQLite database is `outputs/crossguard_events.sqlite3`; set `CROSSGUARD_DB_PATH` to select a different writable path. The database is created on startup. Community Cloud's local filesystem must be treated as temporary: event history is not promised to survive app restarts or redeployments. Use a separate persistent service before making any durability claim.

See [`docs/SUBMISSION_DEMO_GUIDE.md`](docs/SUBMISSION_DEMO_GUIDE.md), [`docs/SUBMISSION_CHECKLIST.md`](docs/SUBMISSION_CHECKLIST.md), and [`docs/COMMUNITY_CLOUD_DEPLOYMENT.md`](docs/COMMUNITY_CLOUD_DEPLOYMENT.md) for the timed presentation, honest submission checklist, and manual deployment procedure.

## M0 review and unresolved inputs
Cross-document review establishes a consistent COCO class map, zone-derived states, calibrated-only speed/ETA, no weighted risk score, exact two-stage predicates and conservative degraded semantics. Open engineering inputs include the actual camera and placement, calibration survey, available video, frame timestamps, operating speed distribution, warning-window/safety-margin values, clearance-time policy and deployment hardware. These need measurement/configuration before later milestones can claim feasibility. This project structure is a prototype and has no safety certification.

## Remaining M1 work
The YOLOv8 detector, ByteTrack adapter, track history, direction estimate, video pipeline and exports are implemented. Retain/reconcile experiment 1 artifacts, run experiment 2, and complete separate manual reviews for both videos (pedestrian, motorcycle and vehicle detections, boxes, ID continuity/switches/loss, direction, false detections and misses). See the independent comparison and review template in `specs/evaluation-plan.md`. M1 does not emit calibrated speed, ETA or conflict warnings. M2 calibration and feasibility tooling is implemented; run and review the camera experiment before claiming feasibility or starting M3.
