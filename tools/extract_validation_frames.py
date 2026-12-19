#!/usr/bin/env python3
"""Extract a reproducible sample of frames from an authorized local video."""
from __future__ import annotations

import argparse
import json

from crossguard.validation.frames import extract_video_frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="path to an authorized local source video")
    parser.add_argument("--video-id", required=True, help="stable dataset identifier, e.g. site01_cam01_2026-01-15")
    parser.add_argument("--interval-seconds", type=float, default=1.0)
    parser.add_argument("--output-root", default="data/validation")
    args = parser.parse_args()
    manifest = extract_video_frames(
        args.video,
        args.video_id,
        args.output_root,
        interval_seconds=args.interval_seconds,
    )
    print(json.dumps({
        "video_id": manifest["video_id"],
        "source_video_sha256": manifest["source_video_sha256"],
        "extracted_sample_count": manifest["extracted_sample_count"],
        "metadata_path": f"{args.output_root}/metadata/{manifest['video_id']}_frames.json",
    }, indent=2))


if __name__ == "__main__":
    main()
