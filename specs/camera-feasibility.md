# Camera and Detection Feasibility Protocol

**Status:** Experiment specification only. No footage/results supplied or measured in M0.

## Question
Can the intended camera position and pretrained detector observe relevant road users far enough from the crossing for the warning windows to be meaningful? Do not infer a detection range from model specifications or a few illustrative frames.

## Test design
Use ordinary recorded traffic from the intended fixed camera position, with documented camera height/angle, lens/zoom, resolution, frame rate/timebase, weather/light, compression, model checkpoint/version, confidence threshold and hardware. Split by clip/session to avoid near-duplicate frame leakage. Include daylight and night clips when available. Never stage a conflict.

Annotate object class, visible/occluded status, frame/time, track correspondence where feasible and distance to crossing. Distances should come from surveyed markers/calibration or independent measurement. If only visual estimation is possible, label each distance `approximate`, describe uncertainty and keep it separate from measured-distance results. Use bins centered on 30, 50, 80, 100, 112, 130 m, plus 150 m only if footage includes it; define bin widths before scoring.

Compare identical clips and settings at YOLOv8 default inference resolution and one preregistered larger resolution. Keep checkpoint, confidence and class filters fixed; log runtime/latency and frame sampling. A resolution comparison is not a camera feasibility result unless evaluated against annotations.

## Stratification and metrics
Report motorcycles, cars, buses, trucks and pedestrians separately for every supported distance bin and day/night condition. COCO person detections can include motorcycle riders; annotation should label rider/person association when visible and analyze potential pedestrian false positives. Report:
- Detection recall = matched annotated visible instances / annotated visible instances, with matching rule/IoU threshold and denominators.
- Confidence distribution for matched and missed instances (misses have no detection confidence; do not substitute zero without saying so).
- Tracking continuity: annotated object observations retaining a consistent tracker ID over eligible consecutive visible frames, plus fragmentation and ID switches.
- Per-bin sample counts and uncertainty intervals where sample size supports them.
- Runtime and dropped-frame observations for feasibility at target hardware.

Do not aggregate away classes or conditions that fail. Report no estimate for empty bins. Set pass criteria only after the camera, operating speed and acceptable lead time are known. A nominal range is unsupported until repeated, representative clips meet preregistered class-specific recall/continuity criteria.

## Decision rules
If distant performance is inadequate, first compare larger inference resolution and runtime; then assess optical zoom footage and camera position/height/angle. Recalibrate each setup. Restrict stated operating envelope when results do not support it. Do not infer safe stopping distance from the prototype's 5-second late label.

## Required record
Store a versioned annotation manifest, distance source (`measured`/`approximate`), clip identifiers/checksums, settings, outputs, metric script version and review notes. Evaluation tables must be generated from recorded data. M0 has no footage, annotation, measured distances or findings.
