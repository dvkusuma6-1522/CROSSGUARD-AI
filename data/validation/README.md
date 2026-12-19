# M1 recorded-video validation dataset

This directory holds authorized source videos, deterministic frame samples, human annotations, split manifests, and provenance metadata. No video or annotation is included by default. Do not place material here unless its use and retention are authorized.

## Authorization, licensing, and consent

- Use footage you recorded or for which you have explicit permission for computer-vision processing, annotation, and the intended evaluation. Keep evidence of permission and license terms with the project records, not in public commits.
- Check the license's redistribution, derivative-work, and research/demo restrictions before copying video or extracted frames into this repository. A source license does not automatically grant permission to identify people or publish images of them.
- Obtain required participant, property, and organizational consent. Follow applicable privacy, retention, access-control, and deletion requirements. Prefer access-controlled storage and avoid committing identifiable footage or frames.
- This workflow is for engineering evaluation. It does not establish safety, legal compliance, or operational readiness.

## Supported source formats

The extractor accepts local `.mp4`, `.avi`, `.mov`, and `.mkv` files readable by the installed OpenCV build. Decode support depends on the codecs available to OpenCV. Keep the original source in `videos/` only when authorized; the extractor does not download or copy it. Do not transcode the source without preserving the original and recording the transformation as provenance.

## Directory layout

```text
data/validation/
  videos/       authorized source files (normally excluded from version control)
  frames/       sampled JPEGs under one directory per video ID
  annotations/  reviewed ground-truth JSONL, separate from predictions
  splits/       reviewed-frame manifests and train/validation/test assignments
  metadata/     source hash, video properties, extraction manifest, and review log
```

Each extraction writes `metadata/<video_id>_frames.json` and JPEGs under `frames/<video_id>/`. Existing frame files and manifests are never overwritten. Use a new video ID or move an authorized prior extraction aside under your data-retention rules before re-extracting.

## Reproducible frame extraction

From the repository root, with the project environment active:

```bash
PYTHONPATH=src .venv/bin/python tools/extract_validation_frames.py \
  --video data/validation/videos/authorized_clip.mp4 \
  --video-id site01_cam01_clip01 \
  --interval-seconds 1.0
```

Sampling begins at source frame 0, then selects the nearest frame to every interval target. The manifest records the stable video ID, source filename and SHA-256, source dimensions, reported FPS/frame count, requested interval, each original zero-based frame index, decoded timestamp, and relative image path. Timestamps use the decoder-reported position where available and fall back to `frame_index / FPS`. The selected frame indices are unique. SHA-256 identifies the exact source bytes; retain that source unchanged for reproducibility.

## Annotation schema

Store one JSON object per line in `annotations/<video_id>.jsonl`. Coordinates are absolute source-image pixels in `[x1, y1, x2, y2]` order, with positive width and height. `frame_id` and `source_frame_index` must refer to the extraction manifest. Class IDs use the COCO IDs below.

| class_id | class_name |
| ---: | --- |
| 0 | person |
| 2 | car |
| 3 | motorcycle |
| 5 | bus |
| 7 | truck |

Required fields:

```json
{"video_id":"site01_cam01_clip01","frame_id":"site01_cam01_clip01:f000000030","source_frame_index":30,"timestamp_seconds":1.0,"bbox_xyxy":[120.0,80.0,185.0,260.0],"class_id":0,"class_name":"person","track_id":"p001","visibility":"visible","review_status":"reviewed","annotation_confidence":0.95}
```

`track_id` is a manually assigned string or `null`. It must never be copied from a model tracker without human identity review. `visibility` is `visible`, `partially_occluded`, or `fully_occluded`. `review_status` is `reviewed`, `uncertain`, or `needs_review`. Confidence is reviewer confidence in `[0,1]`, or `null` when not rated; it is not model confidence. The validator rejects unknown classes, mismatched class names, malformed/non-finite boxes, and invalid status values.

## Human annotation and review procedure

1. Record video ID, source SHA-256, permissions/license reference, camera/site description, image dimensions/FPS, extraction command and interval in `metadata/`.
2. Annotate sampled frames with a human-facing box tool of your choice. Export only the schema above; tool-specific project files can be retained separately. The repository adds no annotation-tool dependency.
3. Label every visible target road user in each frame selected for evaluation. Mark uncertain objects `uncertain` or `needs_review`; resolve them before including that frame in metric calculations. Mark partial occlusion consistently and annotate the visible extent. A fully hidden object has no measurable box and is not included as a visible-instance recall denominator.
4. Assign an identity only when continuity is supported by the video. Review IDs across the sequence; leave an identity null when ambiguous. Do not infer identity across unobserved intervals without evidence.
5. Have a second reviewer check a sample and all uncertain boxes/IDs. Record reviewer IDs, date, adjudication, and any exclusions in a review log. Do not treat model predictions as ground truth.
6. Mark a frame as exhaustively reviewed only after every target class has been checked, including frames with zero objects. Store these source frame indices in the split manifest; precision is not computed from selectively annotated frames.
7. Keep model exports in a separate predictions directory/file and record model/checkpoint/configuration and run provenance. Never merge predictions into the annotation JSONL.

Suggested `splits/<video_id>.json` form:

```json
{"video_id":"site01_cam01_clip01","source_video_sha256":"<sha256>","exhaustively_reviewed_frame_indices":[0,30,60],"split":"validation","reviewed_by":["reviewer-01"],"review_date":"YYYY-MM-DD"}
```

Frame-level neighboring samples are correlated. For model comparison, keep all frames from one continuous temporal segment or camera session in the same split; do not randomly split adjacent frames across train and test.

## Evaluation and denominators

The adapter `crossguard.validation.evaluate_m1_annotations` consumes validated annotation rows, M1 CSV rows (`frame_number`, `class_id`, `class_name`, `confidence`, `bounding_box`, `track_id`), a video ID, and an explicit set of exhaustively reviewed source frame indices. It delegates class-matched one-to-one IoU assignment to the existing M2 evaluation module.

- A true positive is one same-class prediction/visible reviewed ground-truth box match at or above the IoU threshold; one-to-one assignment prevents duplicate matches.
- Recall denominator: reviewed, accepted, visible ground-truth instances of that class. Fully occluded rows and rows not marked `reviewed` are excluded. Empty denominators yield unavailable (`null`), not zero.
- Precision denominator: all same-class M1 predictions on exhaustively reviewed frames, including predictions in reviewed frames with no labels. Predictions on unreviewed frames are excluded. This makes exhaustive negative frames necessary.
- Tracking continuity and ID-switch denominators: eligible successive manually identified ground-truth observations no more than `max_frame_gap` source frames apart. Fragmentation is extra distinct predicted tracker-ID segments per manually identified ground-truth track. Tracking is unavailable without manual GT IDs.
- Uncertain labels are reported and their entire frame is excluded from precision, recall, and tracking. Simulated/demo predictions are excluded. The adapter does not compute calibration, distance-bin accuracy, detection latency, or end-to-end FPS.

Metrics are available only for the supplied video, annotated frames, annotation policy, and run. Do not describe them as general accuracy or safety validation. Existing notebook detection/track counts are operational counts, not ground-truth metrics.
