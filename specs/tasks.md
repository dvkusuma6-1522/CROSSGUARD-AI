# Milestone Tasks (M0)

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
- **Status:** Implemented. Native ByteTrack assigned IDs and retained identity through a synthetic one-frame miss; history/direction/gap unit tests pass. Manual traffic clip inspection remains pending footage.
### M1-03 M1 handoff
- **Dependencies:** M1-01, M1-02
- **Output:** runnable local CPU detection/tracking demo and updated usage docs.
- **Acceptance:** runs on local recorded video or reports actionable failure; no speed, ETA, warning or feasibility range claims.
- **Verification:** execute documented command and archive non-fabricated run metadata/output.
- **Status:** CLI/pipeline and README implemented. Twenty-two tests pass; actual OpenCV encoding/decoding was exercised on generated frames with mocked detections. No ordinary recorded video is available, so real-video output/provenance and measured CPU/GPU FPS remain outstanding. M1 is not fully verified until suitable footage is supplied and processed.

### M1-04 Colab GPU validation notebook
- **Dependencies:** M1-01, M1-02; current M1 source available to the Colab runtime; suitable MP4/AVI for an actual run.
- **Output:** `notebooks/CROSSGUARD_M1_GPU_Validation.ipynb`; metadata and output artifacts under a per-run `outputs/colab_m1_<UTC>/` directory.
- **Acceptance:** calls the existing detector and `VideoPipeline`; supports Drive/upload/direct public URL/local path; verifies CUDA when available; separates detector-only latency from full-pipeline throughput; writes annotated MP4, CSV, tracking JSON and experiment metadata; provides visual/manual review prompts without inventing accuracy metrics; documents CPU fallback and known limitations.
- **Verification:** notebook JSON and all Python code cells validate locally. Colab runtime execution and recorded-road-video verification are pending; do not mark experiment validation complete until a successful run is reviewed and its artifacts are retained.
- **Status:** Notebook implemented; static validation passed. Colab GPU execution remains pending. The current working-tree M1 files must be pushed or supplied as a ZIP because clone mode uses the remote branch.

## M2 — Camera calibration and feasibility
### M2-01 Calibration representation
- **Dependencies:** M1
- **Output:** validated zones/reference points and calibration record.
- **Acceptance:** invalid geometry rejected; calibrated mapping records provenance and validity area.
- **Verification:** geometry tests and independent point/distance check.
### M2-02 Feasibility dataset/protocol
- **Dependencies:** M1; suitable video and distance annotation
- **Output:** annotated clips/frames and reproducible comparison at 30, 50, 80, 100, 112, 130 and (if available) 150 m.
- **Acceptance:** measured versus approximate distance is labeled; motorcycle/car/bus/truck/person reported separately; default versus larger inference resolution; recall, confidence and tracking continuity reported with denominators.
- **Verification:** rerun evaluation and reconcile annotations; no unsupported range claim.

## M3 — Speed and arrival
### M3-01 Speed estimation
- **Dependencies:** M2 validated calibration
- **Output:** timestamp-based calibrated speed estimates and quality flags.
- **Acceptance:** handles invalid time/distance, moving camera and poor calibration; pixels alone never yield speed.
- **Verification:** mathematical unit tests with known synthetic trajectories and measured-distance footage comparison.
### M3-02 ETA
- **Dependencies:** M3-01, crossing geometry
- **Output:** approach ETA or explicit unavailable reason.
- **Acceptance:** formula uses m/s; away/stale/un-calibrated tracks yield no numeric ETA.
- **Verification:** unit tests for positive approach, moving away and invalid values.

## M4 — Pedestrian state
### M4-01 Zone state machine
- **Dependencies:** M2-01, M1-02
- **Output:** debounced WAITING/CROSSING/CLEARED state from trajectories and polygons.
- **Acceptance:** documented transitions; no pose estimation; boundary flicker/lost detections handled as unknown/degraded where needed.
- **Verification:** unit tests on synthetic paths and manual annotated clip review.
### M4-02 Clearance estimate
- **Dependencies:** M4-01, calibrated crossing geometry
- **Output:** clearance duration with provenance/uncertainty or unavailable status.
- **Acceptance:** assumptions explicit; unavailable duration blocks Stage B inference.
- **Verification:** compare against independently timed ordinary crossing footage; report error/limitations.

## M5 — Two-stage conflict rules
### M5-01 Preventive and active rules
- **Dependencies:** M3-02, M4-01, M4-02
- **Output:** deterministic rules and late flag.
- **Acceptance:** exact specified predicates; no weighted score; missing prerequisites do not imply safety.
- **Verification:** exhaustive boundary tests including ETA equals threshold, <5 s late boundary and unknown prerequisites.

## M6 — Simulated alerts and event log
### M6-01 Alert mapping
- **Dependencies:** M5-01
- **Output:** driver/pedestrian/system text and simulated buzzer state.
- **Acceptance:** approved vocabulary only; no safe-crossing language; output source distinguishes simulation from observed detection/failure.
- **Verification:** message mapping tests and failure-state checks.
### M6-02 SQLite logging
- **Dependencies:** M6-01
- **Output:** versioned schema and event repository.
- **Acceptance:** required fields persisted, nullable when unknown, UTC timestamps, database failures visible; no synthetic test rows mistaken for experiment data.
- **Verification:** temporary-database round-trip and schema migration tests.

## M7 — Dashboard
### M7-01 Streamlit monitoring/configuration
- **Dependencies:** M1, M2, M3, M4, M6
- **Output:** specified dashboard sections and operator configuration.
- **Acceptance:** dark readable hierarchy; actual detections, simulated warnings and failures visibly distinct; no safe claim.
- **Verification:** launch documented command and manually inspect interactions with sample video and explicit degraded cases.

## M8 — Evaluation and documentation
### M8-01 Evaluation runner/report
- **Dependencies:** M2, M3, M5, M7; labeled day/night clips
- **Output:** actual per-condition metrics and tables.
- **Acceptance:** includes recall, continuity, speed error, correct/false/missed warnings, late warnings and lead time; denominators, confidence/provenance and limitations included; no fabricated values.
- **Verification:** rerun from documented annotations and reconcile table against output.
### M8-02 Final reproducibility/safety review
- **Dependencies:** M8-01
- **Output:** reproducible setup, known limitations and future roadmap.
- **Acceptance:** no claim of accident prevention, universal detection range, safety guarantee or production readiness.
- **Verification:** README/spec review and clean documented run.
