# Recorded Video and Camera Feasibility Audit

**Audit date:** 2026-12-18
**Scope:** Workspace inventory and saved M1/M2 notebook evidence. No video was copied, modified, or newly processed for this audit.

## Workspace inventory

| Asset | Local status | Recorded metadata/results | Current classification |
|---|---|---|---|
| `Crossing the Street Shouldn't Be Deadly (but it is).mp4` | Not present under `data/videos/`; only referenced by Colab notebooks | M1 notebook output records 1280×720, nominal 30 FPS, 56,523 frames; v2 records 56,523 frames, 327,085 raw detections, 287,709 tracked observations, 7,488 IDs, and 34.764 full-pipeline FPS. | **Partially suitable** as an M1 pipeline evaluation candidate based on recorded execution; not calibration-ready from available evidence. |
| `Highway sounds cars trucks passing by for sleeping relaxing.mp4` | Not present under `data/videos/`; referenced by M1 v2 notebook | v2 records 107,945 frames, 430,862 raw detections, 352,500 tracked observations, 9,217 IDs, and 37.446 full-pipeline FPS. Reported detections: person 105, car 288,290, motorcycle 1, bus 9,399, truck 133,067. | **Partially suitable** for M1 vehicle pipeline stress evaluation; pedestrian coverage appears sparse in reported counts. Not calibration-ready from available evidence. |

`data/videos/` and `data/annotations/` contain only `.gitkeep`. No local annotated video, detection CSV, tracking summary, manual review, or ground-truth annotation was found. `outputs/` contains only the SQLite demo event database and `.gitkeep`; notebook output paths point to Google Drive/Colab and are not available in this workspace.

## Viewpoint and image-quality assessment

For both videos, current workspace evidence is insufficient to inspect the actual camera view or sampled frames. Therefore viewpoint (fixed/moving), road-plane visibility, pedestrian and vehicle occlusion, lighting, vibration, reference points, and calibration region are **unverified**. Notebook filenames, raw class counts, and prior processing do not establish these properties.

The crossing video is a stronger candidate for manual M1 person/vehicle review because its recorded run contains substantial person and vehicle detections. The highway video is a candidate for vehicle tracking throughput and class review, but its reported 105 person detections across 107,945 frames suggest limited pedestrian evaluation coverage. These are candidate classifications only; no per-frame manual quality review was available.

## M1 recorded results and limits

The M1 v2 notebook contains saved Colab execution outputs for two independent videos. These are recorded raw detector/tracker outputs, not accuracy metrics. No labelled boxes or tracks were available to compute precision, recall, ID switches, or fragmentation. The v2 output reports class counts, track counts, internal FPS, and pipeline wall throughput; it does not provide a reviewed detection latency table in the saved execution output inspected here. The earlier M1 notebook contains an execution for the crossing video and sampled-frame display outputs, but its manual-review template is explicitly blank/unreviewed.

The v2 output records independent input hashes:

- Highway: `faa2426cc96af87e4104b81eed585fba3ebee03d0882fc6f0c908b3fd339130d`
- Crossing: `c82ddb0f0b469787d675aae1f7fe9e84758bcd4352ea9e50cbd1f9574188173c`

No detection range or safety performance claim follows from these counts or throughput values.

## M2 calibration feasibility

`notebooks/CROSSGUARD_M2_Camera_Feasibility.ipynb` is present, but its cells have no saved execution outputs. No paired image/ground control points, measured distances, calibration manifest, valid-region polygon, or reprojection results were found. Neither video can currently be approved for homography fitting. A fixed viewpoint and four or more paired non-collinear points with measured ground coordinates must be established for a specific camera/site before calibration feasibility can be assessed. Approximate measurements, if later used, must be labelled approximate and cannot support measured speed/distance claims.

## M3 feasibility and blockers

No valid site calibration, surveyed crossing distance, labelled timestamped ground-plane trajectory, or independent timing reference is available locally. Real observed speed and ETA therefore remain unavailable. Do not enable observed M3–M5 conflict decisions from the existing notebook counts or a homography alone.

## Required next evidence

1. Obtain authorized local copies of the two source videos or their reviewed sample frames, preserving the recorded hashes.
2. Complete manual frame/time reviews and produce class-wise box and track annotations for representative sampling; record visibility, occlusion, lighting, camera motion, missed detections, and ID changes.
3. Select a camera/site only after confirming a static view and visible road-plane references. Survey at least four non-collinear image/ground point pairs and document uncertainty.
4. Fit and independently evaluate M2 calibration on a valid region; record reprojection residuals and provenance.
5. Only then compare timestamped calibrated tracks against independent speed/ETA references and report valid-estimate coverage, continuity, gaps, and errors.

**Conclusion:** M1 has recorded Colab throughput/count outputs for two named videos, but quantitative detection/tracking quality remains unevaluated. M2 feasibility and real M3 feasibility are blocked by missing local footage, labels, measured control points, and independent reference measurements.
