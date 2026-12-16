# Experimental Evaluation Plan

**Status:** M1 experiment 1 metrics are recorded below from the user-provided run report. Its raw artifacts are unavailable in this workspace and manual review is outstanding. Experiment 2 is prepared but not run. No accuracy metrics are claimed.

## M1 independent run comparison

Each video is a separate experiment. Keep its raw counts and throughput in its own row; never sum detection counts or treat them as precision/recall. `Not reported` means the available report did not supply a value; `Pending` means the run has not occurred.

| Metric | Highway traffic video (experiment 1) | Crossing the Street Shouldn't Be Deadly (but it is).mp4 (experiment 2) |
|---|---:|---:|
| Total frames | 56,523 | Pending |
| Processing duration | Not reported | Pending |
| Internal processing FPS | 33.032 | Pending |
| Full-pipeline throughput FPS | 32.991 | Pending |
| Person detections | 109,584 | Pending |
| Motorcycle detections | 2,965 | Pending |
| Car detections | 200,999 | Pending |
| Bus detections | 4,174 | Pending |
| Truck detections | 9,363 | Pending |
| Unique tracking IDs | 7,488 | Pending |
| Tracking observations | 287,709 | Pending |
| Annotated video / CSV / tracking JSON / metadata available locally | No | Not run |
| Manual quality review | Outstanding | Outstanding |

Experiment 1 counts and rates above are raw observations reported by the project owner, not independently re-derived from retained artifacts. The expected files (`annotated_video.mp4`, `detections.csv`, `tracking_summary.json`, `experiment_metadata.json`) were not found in the repository workspace. Preserve the original run outputs before treating these measurements as reproducible evidence. Experiment 2 must use the same existing M1 detector and `VideoPipeline`, in a separate run directory; its results remain blank until it is processed and reviewed.

### Two-video Colab run prepared (v2)

`notebooks/CROSSGUARD_M1_GPU_Validation_v2.ipynb` is configured for independent runs of `Highway sounds cars trucks passing by for sleeping relaxing.mp4` and `Crossing the Street Shouldn't Be Deadly (but it is).mp4` from `MyDrive/CROSSGUARD-DATA/raw/`. It requires an NVIDIA T4 and invokes the existing YOLOv8/COCO/ByteTrack/history/direction/`VideoPipeline` implementation for each video. Every run records a SHA-256 before and after processing, runtime and configuration metadata, detector-only sampled latency, full-pipeline duration and throughput, and the existing pipeline outputs. Each run has its own unique output folder; the comparison CSV contains separate rows. A blank manual-review CSV is exported alongside it. The notebook has passed local JSON, Python syntax, import, API-compatibility, and regression-suite checks, but has **not** been run in Colab. No v2 measurements are available yet.

### Manual review record (one copy per video)

Keep observations separate from calculated run metrics. Record reviewer, UTC review date, sampled frame/time references, and notes for each category. Use qualitative notes or explicitly counted examples with reviewed-frame denominators; an empty field means unreviewed.

| Review category | Manual observation |
|---|---|
| Pedestrian detection quality | |
| Motorcycle detection quality | |
| Vehicle detection quality | |
| Bounding-box quality | |
| Tracking ID consistency | |
| ID switches | |
| Temporary tracking loss | |
| Direction estimation quality | |
| False detections | |
| Missed detections | |
| Reviewer / review date / frame references | |

## Dataset and protocol
Use ordinary recorded traffic, fixed-camera segments and manually annotated potential-conflict scenarios. Never stage real traffic conflicts. Capture daylight and night conditions when available; document camera/site, clip provenance, weather, illumination, resolution, timestamp/frame-rate behavior and exclusions. Split by recording session, not random adjacent frames. Do not publish private/identifying footage without appropriate authorization; prefer local references/checksums over copying video into reports.

Annotations include frame/time, object class and visible state, bounding box, track identity, pedestrian zone/state, vehicle direction, distance-to-crossing with measured/approximate provenance, relevant potential-conflict intervals and independently timed reference events. Annotators should resolve disagreements or report them. Label motorcycle riders separately when identifiable; do not equate all COCO persons with pedestrians.

## Metrics and definitions
1. **Detection recall:** matched visible ground-truth objects / visible annotated objects, class-wise and distance/lighting-wise; state IoU/matching rule, confidence cutoff, denominator and interval.
2. **Tracking continuity:** eligible consecutive visible object observations with consistent ID, plus fragmentation and ID switches per annotated track/time; document occlusion exclusions.
3. **Speed error:** MAE and signed bias (m/s and km/h) against independent timing/distance reference, class-wise when sample permits; report valid-estimate coverage and calibration uncertainty.
4. **Correct warnings:** warning episodes aligned with annotated qualifying scenarios / all warning episodes, with matching/tolerance rule.
5. **False alarms:** warning episodes without a matching annotated scenario / all warning episodes, and false alarms per monitored hour.
6. **Missed conflicts:** annotated potential-conflict scenarios with no qualifying warning / all annotated scenarios. This is an annotation-defined prototype metric, not real-world crash sensitivity.
7. **Late warnings:** issued warnings with ETA <5 s / issued warnings; separately list missed warnings. Threshold is prototype convention.
8. **Warning lead time:** elapsed time from first qualifying warning to independently annotated conflict point/event; report distribution, including negative/no warning separately.

Report stage A/B independently, class, distance bins (30, 50, 80, 100, 112, 130, optional 150 m), daylight/night and resolution. Give numerator/denominator and sample counts; show uncertainty when defensible. Do not calculate unsupported values for empty strata.

## Experimental controls and reproducibility
Record model family/checkpoint hash, library versions, inference resolution, confidence and tracking settings, frame sampling, calibration/configuration version, annotation version, hardware, timebase and metric code revision. For speed, use measured reference distances and independent timing (e.g. surveyed segment + timestamped passage), with uncertainty. Compare default and larger inference size under otherwise fixed conditions for feasibility. Preserve raw annotations and machine-readable outputs. Dashboard tables must be computed from actual run output.

## Interpretation and stop conditions
Results describe the evaluated clips/camera only; no universal range or safety guarantee. Night performance, occlusion, rain, glare, riders/person confusion, camera motion, calibration drift and vehicle acceleration are explicit limitations. Do not claim accident prevention. If calibration or independent ground truth is inadequate, label speed/conflict metrics unavailable rather than inventing them. Do not advance to stronger operating claims when sample size or coverage is inadequate.

## M0 state
No ground-truth annotations, reference timings, or measured distances are available here. Detection accuracy, recall, tracking accuracy, and camera range remain unevaluated. The M1 run comparison above contains only supplied first-run counts and throughput plus explicit pending fields; it is not a ground-truth evaluation.

## M2 camera calibration and feasibility evaluation

**Implementation status:** calibration/geometry APIs, synthetic tests, visualization utilities, and `notebooks/CROSSGUARD_M2_Camera_Feasibility.ipynb` are implemented. The notebook has not run in Colab. It has not established camera feasibility, and no new measured/approximate detection-range results are available.

### Calibration provenance and region

Use a fixed camera and at least four paired image-pixel/ground-plane controls. Ground axes are X lateral metres and Y longitudinal metres on the local road plane. Record camera/site, frame dimensions, timestamp, source video/checksum, calibration date, control measurements and provenance. Prefer surveyed distances. A visual estimate must be tagged `approximate`; no scale can be inferred from pixels alone. Do not mix provenance classes without explicitly defining how the lower-quality source affects the fit. Record the valid image polygon and zones; never use the mapping outside that region. Check reprojection errors and independent reference points. A low in-sample residual from exactly four controls is not independent validation.

### Resolution and per-video protocol

The M2 Colab notebook requires NVIDIA T4 and processes each video as a separate experiment. It extracts seven representative frames for configuration, evaluates detector-only latency on up to 50 evenly spaced frames, and runs the existing M1 `VideoPipeline` across the full video at 640 and 960. Each result records input SHA-256 before/after, reported frame metadata, model/configuration/library versions, calibration status, class counts, pipeline duration and throughput, and detector sample timing. Outputs use a unique Drive run directory; no previous run is deleted.

### Metrics and denominators

- **Raw per-class count:** number of detections emitted by the detector over all successfully processed frames for `person`, `motorcycle`, `car`, `bus`, and `truck`; report processed-frame denominator/scope. This is not precision or recall.
- **Detection recall:** one-to-one class-wise greedy matching at IoU >= 0.5 on the explicitly sampled frames; numerator = matched visible annotated boxes, denominator = annotated visible boxes. Report each class, sample scope and annotation file/hash. With no ground truth, denominator is zero and recall is null/unavailable.
- **Distance-bin recall:** same matched/annotated numerator and denominator, stratified by class, bin, and separate `measured` versus `approximate` provenance. Notebook centers: 30, 50, 80, 100, 112, 130, 150 m; half-width 5 m; interval `[center-5, center+5)`. Unknown distance is excluded. Empty bin denominator is zero and recall is null, never a fabricated zero-error or range result.
- **Confidence distribution:** count, mean, median, min, max for detector outputs on sampled frames, per class. Scope includes unmatched detections; this describes model scores and does not imply correctness.
- **Tracking continuity:** numerator = adjacent labelled GT observation pairs, within configured frame gap, matched at IoU >= 0.5 and retaining one tracker ID; denominator = eligible adjacent GT pairs. Report per class.
- **ID switches:** numerator = eligible adjacent GT pairs that are both matched but change tracker ID; denominator = eligible adjacent labelled GT pairs. State frame-gap/occlusion policy.
- **Fragmentation:** numerator = extra distinct tracker-ID segments beyond one per annotated GT track; denominator = annotated GT tracks. Report missed/unmatched GT separately through recall/coverage; lack of a tracker ID must not be interpreted as zero identity errors.
- **Detector latency:** report sampled detector calls, total timed inference duration, mean/median seconds and scope; excludes tracker/render/encode.
- **Full-pipeline throughput:** report successfully processed frames / measured wall duration and internal pipeline FPS separately, for each video/resolution/device.

Tracking identity metrics require `ground_truth_track_id`. The notebook accepts optional CSV annotations under `MyDrive/CROSSGUARD-DATA/annotations/m2_camera_feasibility/`, and writes a blank template if none exists. Its metrics remain unavailable until those annotations are supplied. No results from the M2 notebook are claimed before the actual T4 run, artifact review, and annotation audit.
