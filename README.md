# CROSSGUARD AI

**Predictive Rural Highway Crossing Warning System**  
PanIIT Road Safety Hackathon 2027 · Protecting Two-Wheeler Riders and Pedestrians

## Purpose and safety boundary
CROSSGUARD AI is a software-first prototype exploring road-user detection, tracking, calibrated motion estimates and conservative crossing warnings for unsignalised rural highways. It is not a certified road-safety device, does not prevent all accidents and must never tell a pedestrian that a crossing is safe. A missing warning or detection is not evidence of safety. Initial warnings are simulated in software; this project does not control traffic signals or hardware.

## Project status

| Milestone | Status |
|---|---|
| M0 — Specifications and architecture | Complete |
| M1 — YOLOv8 detection and ByteTrack | Implemented; road-video/GPU validation pending |
| M2 — Calibration and camera feasibility | Not started |
| M3 — Speed and arrival estimates | Not started |
| M4 — Pedestrian state | Not started |
| M5 — Two-stage conflict logic | Not started |
| M6 — Simulated alerts and SQLite events | Not started |
| M7 — Streamlit dashboard | Not started |
| M8 — Evaluation and documentation | Not started |

No application, detection, tracking or warning behavior has been implemented in M0. No footage has been evaluated and no performance results or detection range are claimed.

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
The default pretrained YOLOv8n checkpoint loaded and ran one CPU inference on a blank synthetic frame (0 detections, as expected); CUDA was unavailable. Native ByteTrack retained an ID across a one-frame missed detection in a synthetic unit case. A generated four-frame video passed a real OpenCV encode → pipeline → decode round trip with mocked detections. The focused suite passes 22 tests. There was no road video in `data/videos/`, so actual road-user detection, real-video tracking, traffic-derived CPU/GPU throughput and camera feasibility remain unverified. Synthetic and mocked tests are not camera feasibility results.

## Colab M1 GPU validation
Open [`notebooks/CROSSGUARD_M1_GPU_Validation.ipynb`](notebooks/CROSSGUARD_M1_GPU_Validation.ipynb) in Google Colab and select a GPU runtime. The notebook checks Python/CUDA/GPU information, verifies M1 imports, loads the existing detector, benchmarks detector-only latency separately from end-to-end `VideoPipeline` throughput, and saves annotated MP4, detections CSV, tracking summary JSON and `experiment_metadata.json`. It supports Drive, browser upload, direct public video URL and local-path inputs. It installs only missing M1 dependencies and does not upgrade Colab's managed PyTorch/CUDA stack.

The current working tree's M0/M1 implementation may not yet be present on the GitHub remote. Before using clone mode, push the current source to the configured branch; otherwise upload a ZIP containing the repository root as `/content/CROSSGUARD-AI.zip` before running repository setup. The notebook validates required source files and stops if it cloned an older revision. No real-road video or Colab GPU run has been completed yet. GPU runtime results must be saved with input checksum and configuration; visual review is not an accuracy score without ground-truth annotations.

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
The YOLOv8 detector, ByteTrack adapter, track history, direction estimate, video pipeline and exports are implemented. M1 still needs validation on ordinary recorded road footage: inspect detections/IDs/directions and retain the notebook output artifacts. The Colab notebook is a reproducible runner, not evidence that GPU or road-video validation has already passed. M1 does not emit calibrated speed, ETA or conflict warnings. See `specs/tasks.md` for acceptance gates. M2 has not started.
