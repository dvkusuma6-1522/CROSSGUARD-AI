# CROSSGUARD AI Requirements (M0)

**Status:** Baseline specification. No application behavior is implemented in M0.

## Problem and users
Rural highway pedestrians can misjudge the speed and arrival of approaching traffic; drivers may not notice a pedestrian preparing to cross. CROSSGUARD AI is a software-first prototype to detect road users, estimate motion and issue conservative warnings. It is intended for hackathon demonstration and controlled evaluation, not unsupervised road deployment.

Primary users are the crossing-side pedestrian, a driver-facing demonstration display, and an operator configuring and reviewing recorded/live camera input. The operator is responsible for camera placement, calibration, zones and system health.

## Functional requirements
- **FR-01 Detection:** Initially use pretrained Ultralytics YOLOv8 and COCO classes `person` (0), `motorcycle` (3), `car` (2), `bus` (5), `truck` (7). Restrict downstream detections to these classes. COCO does not provide dedicated auto-rickshaw, tractor or cattle classes; do not imply otherwise. Record confidence and evaluate riders classified as person separately. No custom training absent evaluation evidence.
- **FR-02 Tracking:** Use Ultralytics' ByteTrack integration; provide stable per-track IDs while observed, retain short-term tracks through configurable missed frames, estimate direction from time-ordered positions and expose continuity statistics. An ID is not a permanent identity.
- **FR-03 Configuration:** Operator defines road, waiting, crossing and vehicle approach polygons plus reference-distance markers. Validate geometry and persist reusable configuration; an invalid or absent configuration prevents metric estimates and displays `CALIBRATION REQUIRED` where applicable.
- **FR-04 Speed:** Convert tracked image positions to ground-plane distance using a site-specific camera calibration/reference markers and timestamps or configured frame rate. Pixel displacement alone is never speed. Reject stale, non-finite, implausible or poorly supported estimates; surface uncertainty/quality flags.
- **FR-05 Arrival:** For an approaching vehicle with valid calibrated distance and positive valid speed, calculate `T_vehicle = distance_to_crossing / speed_mps`. Do not emit a numeric arrival estimate when calibration, direction, track continuity, distance or speed is invalid.
- **FR-06 Pedestrian state:** Use track trajectory and configured zones only; states are `WAITING`, `CROSSING`, `CLEARED`. No pose estimation. State transitions require configurable persistence/debounce to reduce boundary flicker.
- **FR-07 Conflict:** No weighted risk score. Stage A: a waiting pedestrian near the crossing and an approaching vehicle with ETA inside the configured warning window produce `WAIT — VEHICLE APPROACHING`. Stage B: `potential_conflict = crossing AND approaching AND ETA <= pedestrian_clearance_time + safety_margin`; produce driver `SLOW DOWN`, pedestrian `DANGER — POTENTIAL CONFLICT`, simulated buzzer and event. Clearance time must be configured or estimated from observed trajectory and crossing geometry with quality flags; unavailable clearance means Stage B cannot be evaluated and system health is degraded. Initially classify ETA below approximately 5 s as late; this is not a stopping-distance guarantee.
- **FR-08 Warnings/health:** Simulated outputs only. Permitted messages include `SLOW DOWN`, `WAIT — VEHICLE APPROACHING`, `DANGER — POTENTIAL CONFLICT`, `CAMERA FAILURE`, `MODEL FAILURE`, `TRACKING DEGRADED`, `CALIBRATION REQUIRED`. Never show or infer that crossing is safe or accident-free. No-conflict output is not safety assurance.
- **FR-09 Logging:** SQLite events include timestamp, event type, pedestrian/vehicle IDs, category, speed, ETA, stage, late flag, confidence/quality metadata and optional video reference. Distinguish observed detections, simulated warnings and failures. Never represent fabricated events as experimental results.
- **FR-10 Dashboard:** Streamlit sections for video monitoring, detections, zone configuration, speed/ETA, warnings, event history, measured evaluation results and health. Dark control-room style; distinguish detections, simulated alerts and system failures.
- **FR-11 Evaluation:** Report recall, tracking continuity, speed error, correct warnings, false alarms, missed annotated potential conflicts, late warnings and warning lead time. Separate daylight/night results; use ordinary traffic video and manual potential-conflict annotations, never stage real conflicts.

## Non-functional requirements
Python 3.11; modular and independently testable components; deterministic mathematical/decision logic; invalid-input handling; reproducible configuration, model/checkpoint and video metadata; CPU-capable lightweight development and Colab GPU experimentation. Do not store or report results without provenance. Keep warnings conservative and explain degraded states. Hackathon PoC only; no safety certification or production reliability claim.

## Constraints and assumptions
Single fixed camera per prototype scene, non-overlapping zones, known or manually annotated distances, adequate camera stability and a usable frame rate. Camera intrinsics, tilt, perspective, road grade and moving camera invalidate simple pixel-to-ground mappings. Each site needs calibration. Frame-rate metadata may be wrong for variable-frame-rate video; prefer timestamps. Person boxes cannot reliably distinguish a pedestrian from a motorcycle rider. A single monocular view may not provide reliable long-range distance or pedestrian clearance time. Detection range must be measured, not asserted. Audio is simulated in software.

## Acceptance criteria (M0 baseline for later verification)
1. Requirements and design agree on classes, states, formulas, failure handling and message vocabulary.
2. All six spec documents exist, link to one another and define measurable later work without claiming results.
3. Each milestone task has ID, dependencies, outputs, acceptance criteria and a verification method.
4. M1 scope is detector + ByteTrack integration, focused tests/manual video check and no speed/conflict claims.
5. Repository includes documented dependencies, setup, data policy, safety limitations and milestone status.
6. No implementation or fabricated evaluation result is claimed in M0.

## Failure scenarios and required response
Camera missing/black/frozen: `CAMERA FAILURE`; suppress new estimates. Model load/inference error: `MODEL FAILURE`; suppress outputs based on stale detections. Track fragmentation/low continuity: `TRACKING DEGRADED`; withhold dependent estimates. Missing/invalid calibration: `CALIBRATION REQUIRED`; no speed/ETA. Vehicle moving away, stale track, invalid speed or no reliable approach direction: no ETA and no conflict inference from that vehicle. Invalid zones: reject config and identify offending polygon. Insufficient pedestrian clearance estimate: mark Stage B unevaluable/degraded. SQLite unavailable: visibly report logging failure, never imply event persisted. Any missing observation is unknown, not safe.
