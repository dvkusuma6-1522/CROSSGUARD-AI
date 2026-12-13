# Experimental Evaluation Plan

**Status:** Plan only; no experiments or metrics have been run.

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
No source footage, annotations, reference timings, measured distances or evaluation results are present. Tables and accuracy percentages must remain absent until generated from actual runs.
