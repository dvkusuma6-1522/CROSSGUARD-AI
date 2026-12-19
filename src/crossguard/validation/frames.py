"""Deterministic OpenCV frame sampling with source provenance metadata."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sampled_frame_indices(frame_count: int, fps: float, interval_seconds: float) -> list[int]:
    """Choose unique nearest-frame samples at interval targets, including frame 0."""
    if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count < 0:
        raise ValueError("frame_count must be a non-negative integer")
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("fps and interval_seconds must be finite and positive")
    if frame_count == 0:
        return []
    # A target at least every frame cadence necessarily selects every frame;
    # avoid an enormous target loop for very small user-supplied intervals.
    if interval_seconds * fps <= 1:
        return list(range(frame_count))
    chosen = []
    seen = set()
    target = 0.0
    while target < frame_count / fps:
        index = min(frame_count - 1, max(0, int(round(target * fps))))
        if index not in seen:
            chosen.append(index)
            seen.add(index)
        target += interval_seconds
    return chosen


def _safe_video_id(video_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", video_id.strip())
    slug = slug.strip("._-")
    if not slug:
        raise ValueError("video_id must contain at least one letter or digit")
    return slug


def extract_video_frames(
    video_path: str | Path,
    video_id: str,
    output_root: str | Path,
    *,
    interval_seconds: float = 1.0,
) -> dict:
    """Save sampled JPEGs and a manifest; never overwrites existing frames."""
    import cv2

    source = Path(video_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise ValueError("supported video formats are .mp4, .avi, .mov, and .mkv")
    slug = _safe_video_id(video_id)
    digest = sha256_file(source)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"OpenCV could not open source video: {source}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    indices = sampled_frame_indices(frame_count, fps, interval_seconds)
    frame_dir = Path(output_root) / "frames" / slug
    metadata_dir = Path(output_root) / "metadata"
    frame_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    target_indices = set(indices)
    current = 0
    written = set()
    while current < frame_count and target_indices:
        ok, frame = capture.read()
        if not ok:
            break
        if current in target_indices and current not in written:
            timestamp_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            timestamp_s = timestamp_ms / 1000 if math.isfinite(timestamp_ms) and timestamp_ms > 0 else current / fps
            filename = f"{slug}_f{current:09d}_t{timestamp_s:012.3f}.jpg"
            destination = frame_dir / filename
            if destination.exists():
                raise FileExistsError(f"refusing to overwrite extracted frame: {destination}")
            if not cv2.imwrite(str(destination), frame):
                raise RuntimeError(f"failed to write sampled frame: {destination}")
            rows.append({
                "frame_id": f"{slug}:f{current:09d}",
                "video_id": slug,
                "source_video_sha256": digest,
                "source_frame_index": current,
                "timestamp_seconds": round(timestamp_s, 6),
                "image_path": str(destination.relative_to(Path(output_root))),
                "width": width,
                "height": height,
            })
            written.add(current)
            target_indices.remove(current)
        current += 1
    capture.release()
    metadata = {
        "schema_version": 1,
        "video_id": slug,
        "source_video_name": source.name,
        "source_video_sha256": digest,
        "source_video_size_bytes": source.stat().st_size,
        "reported_fps": fps,
        "reported_frame_count": frame_count,
        "width": width,
        "height": height,
        "sampling_interval_seconds": interval_seconds,
        "requested_sample_count": len(indices),
        "extracted_sample_count": len(rows),
        "frames": rows,
    }
    metadata_path = metadata_dir / f"{slug}_frames.json"
    if metadata_path.exists():
        raise FileExistsError(f"refusing to overwrite extraction metadata: {metadata_path}")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata
