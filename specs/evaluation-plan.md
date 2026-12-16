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
