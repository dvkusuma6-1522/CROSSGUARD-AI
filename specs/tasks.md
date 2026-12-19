# Milestone Tasks (M0–M8)

Completion means acceptance criteria have been checked and evidence recorded. A task is not complete merely because files were written. Verification can be documentation review, tests, or a reproducible experiment as specified.

## M0 — Specification and architecture
### M0-01 Repository inspection and baseline
- **Dependencies:** none
- **Output:** confirmed repository state and baseline branch/status.
- **Acceptance:** existing files and git state recorded; no unrelated files overwritten.
- **Verification:** inspect directory/file list and `git status`; record result in handoff.
- **Status:** Complete; repository had only `LICENSE`, clean `main` tracking `origin/main`.
### M0-02 Specifications
- **Dependencies:** M0-01
- **Output:** six documents under `specs/`.
- **Acceptance:** requirements, architecture/data flow, feasibility protocol, conflict predicates, evaluation metrics and milestone tasks agree; limitations/failures explicit.
- **Verification:** cross-document consistency review and presence check.
- **Status:** Complete after review (see M0 review in README).
### M0-03 Project scaffold and project guidance
- **Dependencies:** M0-02
- **Output:** directories, `requirements.txt`, `.gitignore`, detailed `README.md`.
- **Acceptance:** required tree present; dependencies limited to requested stack and directly needed utilities; no application implementation claimed.
- **Verification:** filesystem/tree and dependency review.
- **Status:** Complete after filesystem review.

## M1 — Detection and tracking
### M1-01 Detection adapter
- **Dependencies:** M0 approval
- **Output:** YOLOv8 adapter with explicit COCO class filtering, model configuration, health/error handling and typed detections.
- **Acceptance:** selected IDs/classes preserved; unsupported classes excluded; rider ambiguity documented; missing weights/inference failure produces model-degraded status.
- **Verification:** unit tests for class filtering/input handling and a recorded-video smoke run with checkpoint provenance.
- **Status:** Implemented. The default YOLOv8n checkpoint loads and completes CPU inference; class/config parsing tests pass. Positive road-user detection on a traffic clip remains unverified pending footage.
### M1-02 ByteTrack integration
- **Dependencies:** M1-01
- **Output:** tracked frame records with IDs, histories, direction and continuity indicators.
- **Acceptance:** IDs/history update in sequence; temporary loss handled within configured bound; fragmented track is flagged and no identity permanence implied.
- **Verification:** deterministic tracker fixture tests plus manual inspection of an ordinary short clip; record clip, model, settings and observations.
- **Status:** Implemented. Native ByteTrack assigned IDs and retained identity through a synthetic one-frame miss; history/direction/gap unit tests pass. Dependency validation: installed `lap 0.5.14` from `lap>=0.5.12,<0.6` in a fresh Python 3.12 virtual environment, installed `requirements.txt`, and ran the full suite: 22 passed. Manual traffic clip inspection remains pending footage.
### M1-03 M1 handoff
- **Dependencies:** M1-01, M1-02
- **Output:** runnable local CPU detection/tracking demo and updated usage docs.
- **Acceptance:** runs on local recorded video or reports actionable failure; no speed, ETA, warning or feasibility range claims.
- **Verification:** execute documented command and archive non-fabricated run metadata/output.
- **Status:** CLI/pipeline and README implemented. Twenty-two tests pass; actual OpenCV encoding/decoding was exercised on generated frames with mocked detections. No ordinary recorded video is available, so real-video output/provenance and measured CPU/GPU FPS remain outstanding. M1 is not fully verified until suitable footage is supplied and processed.

### M1-04 Colab GPU validation notebook
- **Dependencies:** M1-01, M1-02; current M1 source available to the Colab runtime; suitable MP4/AVI for an actual run.
- **Output:** `notebooks/CROSSGUARD_M1_GPU_Validation_v2.ipynb`; independent outputs for both configured Drive videos, one comparison CSV, and a blank manual-review CSV in a unique Drive run directory.
- **Acceptance:** requires NVIDIA T4; calls the existing detector and `VideoPipeline` independently for each input; records input SHA-256, runtime/configuration, detector-only benchmark and full-pipeline duration/throughput; writes annotated MP4, detections CSV, tracking JSON and metadata per video; exports comparison and manual-review templates to Drive without inventing accuracy metrics or overwriting historical runs.
- **Verification:** JSON valid; all 6 Python cells parse; local imports and required API/configuration assertions match current source; full regression suite passes 22 tests. The notebook has not been executed in Colab, so GPU processing, Drive output creation, and manual review remain pending.
- **Status:** v2 notebook prepared and locally validated. Colab execution is outstanding; make the current source available by push or repository ZIP and follow the README execution steps. The original notebook remains unchanged.

### M1-05 Independent video validation and review
- **Dependencies:** M1-01 through M1-04; two separate ordinary traffic videos; retained outputs; manual review.
- **Output:** independent per-video experiment records and completed manual review templates; comparison in `specs/evaluation-plan.md`.
- **Acceptance:** each run records frames, duration, throughput, class counts, unique IDs and tracked observations; no aggregation into accuracy; both videos reviewed for pedestrian, motorcycle and vehicle detection, boxes, ID continuity/switches/loss, direction, false positives and misses. Results must reconcile to actual artifacts.
- **Status:** In progress. Experiment 1 metrics were supplied in the task handoff, but its output artifacts and review notes are not in this workspace. Experiment 2 is prepared in the Colab notebook; it has not been run. M1 is not fully validated.

### M1-06 ByteTrack dependency installation
- **Dependencies:** M1-02; Python environment with pip and compatible wheels.
- **Output:** Ultralytics-compatible `lap` dependency in `requirements.txt`; reproducible setup and regression-suite commands in README.
- **Acceptance:** dependency is installed before ByteTrack construction; native ByteTrack regression test and full suite pass without skipping tests or changing tracking code.
- **Verification:** `lap>=0.5.12,<0.6` installed as 0.5.14 under Python 3.12.3; `pip install -r requirements.txt` completed in a new venv created with `--system-site-packages`; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q` passed all 22 tests. Plugin autoload was disabled because the inherited system `launch_testing` plugin is incompatible with installed pytest. No tests were skipped. A fully isolated package set was not used because Python 3.11 is unavailable in this environment; the repository's documented Python 3.11 target remains to be verified.

## M2 — Camera calibration and feasibility
M2 implementation tooling is in place; camera-specific measurements, Colab runs, annotation, and manual review remain outstanding. Do not mark M2 complete until camera feasibility evidence is collected and reviewed.

### M2-01 Calibration models and provenance
- **Dependencies:** M1
- **Output:** typed control points, image/ground coordinate spaces, metadata, quality, validity region, and zones in `src/crossguard/calibration/models.py`.
- **Acceptance:** dimensions, finite coordinates, provenance, matrix structure and quality are explicit; invalid objects cannot be used as valid calibrations.
- **Verification:** synthetic model/invalid-state checks in `tests/test_calibration.py`.
- **Status:** Implemented; measured and approximate provenance remain distinct.

### M2-02 Homography and persistence
- **Dependencies:** M2-01
- **Output:** stable image-to-ground homography, forward/inverse transforms, quality assessment, JSON save/load.
- **Acceptance:** >=4 paired non-collinear controls; duplicates, non-finite data, bad dimensions, unstable/singular matrices, excess reprojection error, and out-of-region transforms fail explicitly; load re-solves and checks serialized values.
- **Verification:** synthetic known-coordinate, round-trip, known-distance, error, tampered-JSON and invalid-geometry tests.
- **Status:** Implemented; synthetic transform tests pass.

### M2-03 ROI and zone geometry
- **Dependencies:** M2-01, M2-02
- **Output:** validated image/ground polygons for road ROI, crossing, pedestrian waiting, vehicle approach, and calibration validity regions; point-in-polygon and zone queries.
- **Acceptance:** no rectangular-road assumption; reject degenerate/self-intersecting/out-of-image polygons; boundary policy is explicit; JSON preserves coordinate space.
- **Verification:** polygon, boundary and zone tests.
- **Status:** Implemented and covered by synthetic tests.

### M2-04 Calibration visualization
- **Dependencies:** M2-02, M2-03
- **Output:** OpenCV overlay, labeled controls, projected ground grid, zones, validity region, saved image, and perspective-corrected ground-plane view.
- **Acceptance:** frame/calibration dimension mismatch and invalid visualization inputs fail clearly; grid is restricted to the valid ROI.
- **Verification:** image output and perspective-warp smoke tests.
- **Status:** Implemented; synthetic image tests pass.

### M2-05 Camera feasibility notebook
- **Dependencies:** M1-04; M2-01 through M2-04; two Drive videos.
- **Output:** `notebooks/CROSSGUARD_M2_Camera_Feasibility.ipynb`; per-video/per-resolution outputs plus comparison, evaluation, and annotation/review templates in a unique Drive folder.
- **Acceptance:** T4 guard; separate SHA-256-checked runs; metadata and representative frames; configurable calibration/zones/provenance; existing M1 detection and full pipeline at 640/960; annotation-aware recall and continuity/fragmentation/ID-switch metrics; no fabricated distance/accuracy and no overwritten outputs.
- **Verification:** notebook JSON/Python syntax, local imports/API compatibility, and static content validation. Colab execution and all camera-specific measurements remain pending.
- **Status:** Notebook created and locally validated; not run in Colab.

### M2-06 Geometry and feasibility tests
- **Dependencies:** M2-01 through M2-04
- **Output:** comprehensive synthetic tests for transforms, polygons/zones, persistence/invalid handling, and annotation-aware metrics.
- **Acceptance:** known synthetic truth and explicit metric numerators/denominators; all M1 tests continue passing; no test skipped to obtain a pass.
- **Verification:** `PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q`.
- **Status:** 38 M2 calibration/evaluation tests pass; full suite passes 60 tests (38 M2 + 22 existing M1), 0 skipped. Plugin auto-loading is disabled in this host because its inherited ROS `launch_testing` plugin is incompatible with pytest 9.

### M2-07 Documentation and experimental review
- **Dependencies:** M2-01 through M2-06; actual Colab runs and reviewed annotations for feasibility conclusions.
- **Output:** README, design, task, feasibility, and evaluation updates; reconciled per-video/per-resolution report.
- **Acceptance:** methodology, coordinate assumptions, setup, provenance, bin widths, limitations and pending camera measurements documented; no unsupported operating range claim.
- **Verification:** documentation review against notebook outputs and annotations.
- **Status:** Documentation updated for implementation. M2 remains in progress pending actual T4 runs, ground-truth annotations, and manual review.

## M3 — Speed and arrival
### M3-01 Speed estimation
- **Dependencies:** M2 validated calibration
- **Output:** timestamp-based calibrated speed estimates and quality flags.
- **Acceptance:** handles invalid time/distance, moving camera and poor calibration; pixels alone never yield speed.
- **Verification:** mathematical unit tests with known synthetic trajectories and measured-distance footage comparison.
- **Implementation status:** Implemented in `src/crossguard/speed_estimation/`; synthetic m/s/km/h, invalid-time, stale, moving-camera, poor-calibration, fragmented-track, non-finite configuration and implausible-speed tests pass. Inputs are calibrated ground-plane coordinates. Default 40 m/s maximum and 0.5 s observation-gap gates are configurable prototype thresholds, not validated safety limits.
- **Validation status:** Real calibration/trajectory comparison pending; M2 camera experiment and review remain outstanding.
### M3-02 ETA
- **Dependencies:** M3-01, crossing geometry
- **Output:** approach ETA or explicit unavailable reason.
- **Acceptance:** formula uses m/s; away/stale/un-calibrated tracks yield no numeric ETA.
- **Verification:** unit tests for positive approach, moving away and invalid values.
- **Implementation status:** Implemented in `src/crossguard/arrival_estimation/`; formula, zero-distance boundary, minimum history, continuity, age, gap, direction, calibration, provenance and non-finite configuration/result checks pass.
- **Validation status:** No measured ETA accuracy evidence; annotated/calibrated video validation pending.

## M4 — Pedestrian state
### M4-01 Zone state machine
- **Dependencies:** M2-01, M1-02
- **Output:** debounced WAITING/CROSSING/CLEARED state from trajectories and polygons.
- **Acceptance:** documented transitions; no pose estimation; boundary flicker/lost detections handled as unknown/degraded where needed.
- **Verification:** unit tests on synthetic paths and manual annotated clip review.
- **Implementation status:** Implemented in `src/crossguard/pedestrian/state.py`; debounce, transitions, zone ambiguity and lost-track tests pass.
- **Validation status:** Manual annotated clip review pending; no intent or clearance accuracy claim.
### M4-02 Clearance estimate
- **Dependencies:** M4-01, calibrated crossing geometry
- **Output:** clearance duration with provenance/uncertainty or unavailable status.
- **Acceptance:** assumptions explicit; unavailable duration blocks Stage B inference.
- **Verification:** compare against independently timed ordinary crossing footage; report error/limitations.
- **Implementation status:** Directional ground-plane metre trajectory, crossing entry/exit, calibration error/provenance, freshness, monotonicity, gap and minimum-progress checks implemented; explicit demo-only `SIMULATED` clearance remains labelled. Invalid/incomplete evidence returns unavailable and blocks Stage B.
- **Validation status:** Independent timing comparison pending; simulation values are not evaluation data.

## M5 — Two-stage conflict rules
### M5-01 Preventive and active rules
- **Dependencies:** M3-02, M4-01, M4-02
- **Output:** deterministic rules and late flag.
- **Acceptance:** exact specified predicates; no weighted score; missing prerequisites do not imply safety.
- **Verification:** exhaustive boundary tests including ETA equals threshold, <5 s late boundary and unknown prerequisites.
- **Implementation status:** Exact deterministic pairwise predicates, strict `<5 s` late flag, missing-input/provenance degradation, pair-keyed event cooldown and persistent active warnings/buzzer implemented and regression-tested. Cooldown suppresses only duplicate event records.
- **Validation status:** Unit tests do not establish suitable thresholds or real-scene warning performance.

## M6 — Simulated alerts and event log
### M6-01 Alert mapping
- **Dependencies:** M5-01
- **Output:** driver/pedestrian/system text and simulated buzzer state.
- **Acceptance:** approved vocabulary only; no safe-crossing language; output source distinguishes simulation from observed detection/failure.
- **Verification:** message mapping tests and failure-state checks.
- **Implementation status:** Approved warning vocabulary, health mapping and simulated buzzer state implemented; source is labelled.
- **Validation status:** Physical alert hardware is out of scope; no real alert validation.
### M6-02 SQLite logging
- **Dependencies:** M6-01
- **Output:** versioned schema and event repository.
- **Acceptance:** required fields persisted, nullable when unknown, UTC timestamps, database failures visible; no synthetic test rows mistaken for experiment data.
- **Verification:** temporary-database round-trip and schema migration tests.
- **Implementation status:** SQLite schema version 1, explicit v0-to-v1 migration, persistent in-memory connection, UTC timestamps, nullable fields, normalized source distinction, history, visible persistence errors and retryable demo writes implemented and tested.
- **Validation status:** Local SQLite tests only; durability and storage policy are not evaluated.

## M7 — Dashboard
### M7-01 Streamlit monitoring/configuration
- **Dependencies:** M1, M2, M3, M4, M6
- **Output:** specified dashboard sections and operator configuration.
- **Acceptance:** dark readable hierarchy; actual detections, simulated warnings and failures visibly distinct; no safe claim.
- **Verification:** launch documented command and manually inspect interactions with sample video and explicit degraded cases.
- **Implementation status:** Dark Streamlit dashboard, deterministic step-by-step CPU demo, failure scenarios, event history and unavailable evaluation summary implemented. Explicit recorded-file action reuses the existing M1 detector/tracker/video pipeline on CPU.
- **Validation status:** Complete suite passes (97 passed, 0 skipped); dashboard headless startup succeeded. Interactive browser/laptop review pending; uploaded-video inference was not executed in this task.

## M8 — Evaluation and documentation
### M8-01 Evaluation runner/report
- **Dependencies:** M2, M3, M5, M7; labeled day/night clips
- **Output:** actual per-condition metrics and tables.
- **Acceptance:** includes recall, continuity, speed error, correct/false/missed warnings, late warnings and lead time; denominators, confidence/provenance and limitations included; no fabricated values.
- **Verification:** rerun from documented annotations and reconcile table against output.
- **Implementation status:** Annotation/prediction matching uses one-to-one class/frame IoU (default 0.5); track metrics require GT IDs; warning metrics require labelled episodes; strict late status uses ETA <5 s. Simulated inputs are excluded case-insensitively; empty ground truth and insufficient labels return unavailable with reasons.
- **Validation status:** No annotations supplied, so real accuracy/error metrics remain unavailable. This is reporting infrastructure, not an evaluation result.
### M8-02 Final reproducibility/safety review
- **Dependencies:** M8-01
- **Output:** reproducible setup, known limitations and future roadmap.
- **Acceptance:** no claim of accident prevention, universal detection range, safety guarantee or production readiness.
- **Verification:** README/spec review and clean documented run.
- **Implementation status:** README and design/task/conflict/evaluation specifications updated with setup, flow and limitations.
- **Validation status:** Full software suite passes; no Colab experiment, real-camera validation or manual dashboard review was run for M3–M8.
