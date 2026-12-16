# Camera and Detection Feasibility Protocol

**Status:** Protocol and local tooling implemented. The M2 Colab notebook has not been executed; no new calibration, annotation, or feasibility result is available.

## Question
Can the intended camera position and pretrained detector observe relevant road users far enough from the crossing for the warning windows to be meaningful? Do not infer a detection range from model specifications or a few illustrative frames.

## Test design
Use ordinary recorded traffic from the intended fixed camera position, with documented camera height/angle, lens/zoom, resolution, frame rate/timebase, weather/light, compression, model checkpoint/version, confidence threshold and hardware. Split by clip/session to avoid near-duplicate frame leakage. Include daylight and night clips when available. Never stage a conflict.

Annotate object class, visible/occluded status, frame/time, track correspondence where feasible and distance to crossing. Distances should come from surveyed markers/calibration or independent measurement. If only visual estimation is possible, label each distance `approximate`, describe uncertainty and keep it separate from measured-distance results. Use bins centered on 30, 50, 80, 100, 112, 130 m, plus 150 m if footage includes it. The current notebook preregisters ±5 m half-width intervals `[center-5, center+5)`; change this before any scored run and document it. Empty bins have denominator zero and recall null; they are not filled with estimated observations.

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


## M2 implementation and Colab procedure

Calibration code is in `src/crossguard/calibration/`. Image coordinates use pixels with origin at the top left, X to the right and Y down. Ground-plane coordinates use X lateral metres and Y longitudinal metres on the locally planar road. Fit a projective homography from at least four paired, non-collinear controls. Spread additional controls across the intended ROI when available and reserve independent reference points for validation. Do not combine measured and approximate point labels into one calibration without declaring their shared lower-confidence provenance. A valid mapping remains limited to its configured image polygon.

The notebook `notebooks/CROSSGUARD_M2_Camera_Feasibility.ipynb` requires Colab's NVIDIA T4 runtime and expects:

- `MyDrive/CROSSGUARD-DATA/raw/Highway sounds cars trucks passing by for sleeping relaxing.mp4`
- `MyDrive/CROSSGUARD-DATA/raw/Crossing the Street Shouldn't Be Deadly (but it is).mp4`

It records a SHA-256 before processing and verifies it is unchanged afterward; records dimensions/FPS/frame count; extracts representative frames; and leaves each video's calibration controls and zone polygons blank for operator entry. A calibration manifest is explicitly `NOT_CONFIGURED` or `INVALID` until valid correspondence points and provenance are provided. It then runs the existing M1 detector and full `VideoPipeline` independently at 640 and 960, exports per-resolution outputs and metadata, and writes one-row-per-class/per-distance-bin/per-resolution comparison data to a unique Drive output folder. This is not a second detector or tracker implementation.

Optional annotation files are expected at `MyDrive/CROSSGUARD-DATA/annotations/m2_camera_feasibility/video_1.csv` and `video_2.csv`, with columns `frame_number,class_name,x1,y1,x2,y2,distance_m,distance_source,ground_truth_track_id`. Allowed distance sources are `measured`, `approximate`, and `unknown`; numeric distance is forbidden for `unknown`. Detection recall is scored only on annotated sampled frames using class-matched one-to-one IoU matching. Tracker continuity, fragmentation and ID switches require ground-truth track IDs. If annotations are absent, metrics remain null/unavailable with explicit scope and denominators. Confidence summaries cover sampled detections. Full-pipeline counts/timing are reported independently of sample-based recall.

Outputs include per-video extracted frames, calibration JSON/manifest and overlay, optional rectified image, raw sample detection CSV, per-resolution annotated video/tracked CSV/JSON and evaluation JSON, plus experiment metadata. The comparison folder includes `camera_feasibility_comparison.csv`, `evaluation_summary.json`, ground-truth annotation template, and manual review template. Outputs live under `MyDrive/CROSSGUARD-DATA/outputs/m2_camera_feasibility_<UTC>_<suffix>/`; reruns create new directories. Do not commit large source videos or generated results.

## Limitations and current status

Local synthetic tests establish mathematical implementation behavior only. They do not establish that either video has surveyed correspondences, a planar road surface, or enough ground truth to measure recall or tracking identity. No Colab GPU execution has occurred in this implementation. No camera feasibility range is claimed. Camera height/angle, lens distortion, road grade, camera motion, compression, occlusion, and imperfect ground-contact boxes can invalidate the mapping or interpretation. M2 remains open until per-video calibration provenance and annotation quality are reviewed against actual outputs.
