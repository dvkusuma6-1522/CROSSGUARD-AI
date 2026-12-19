"""Media encoding/decoding bridge for calibration views and recorded video previews."""
from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from crossguard.calibration.models import CameraCalibration, Polygon
from crossguard.calibration.visualization import draw_calibration_overlay, warp_to_ground_plane


def decode_image_bytes_to_bgr(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded PNG/JPG bytes into a BGR uint8 NumPy array."""
    image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    rgb = np.asarray(image, dtype=np.uint8)
    return rgb[:, :, ::-1].copy()


def bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    return bgr[:, :, ::-1].copy()


def extract_video_first_frame_bgr(video_bytes: bytes, suffix: str = ".mp4") -> np.ndarray:
    """Extract the first decodable frame from an uploaded video for calibration preview."""
    import cv2

    with tempfile.NamedTemporaryFile(suffix=suffix) as temp_video:
        temp_video.write(video_bytes)
        temp_video.flush()
        capture = cv2.VideoCapture(temp_video.name)
        try:
            if not capture.isOpened():
                raise ValueError("Unable to open video file for frame extraction")
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                raise ValueError("Video did not return a valid initial frame")
            return frame
        finally:
            capture.release()


def generate_synthetic_calibration_canvas(width: int = 960, height: int = 540) -> np.ndarray:
    """Create a synthetic perspective road reference grid canvas for UI calibration testing."""
    img = Image.new("RGB", (width, height), (14, 22, 36))
    draw = ImageDraw.Draw(img)
    # Horizon and perspective lane lines (synthetic test pattern only)
    horizon_y = int(height * 0.28)
    draw.rectangle([0, 0, width, horizon_y], fill=(10, 16, 28))
    draw.polygon(
        [(int(width * 0.36), horizon_y), (int(width * 0.64), horizon_y), (int(width * 0.92), height), (int(width * 0.08), height)],
        fill=(28, 38, 56),
        outline=(59, 130, 246),
    )
    # Crosswalk stripes
    cw_top = int(height * 0.56)
    cw_bot = int(height * 0.68)
    for i in range(6):
        x0 = int(width * (0.28 + i * 0.08))
        x1 = x0 + int(width * 0.045)
        draw.rectangle([x0, cw_top, x1, cw_bot], fill=(180, 200, 220))
    draw.text((18, 16), "SYNTHETIC CALIBRATION TEST CANVAS (NOT LIVE CAMERA)", fill=(245, 158, 11))
    rgb = np.asarray(img, dtype=np.uint8)
    return rgb[:, :, ::-1].copy()


def render_calibration_preview_rgb(
    frame_bgr: np.ndarray,
    calibration: CameraCalibration | None = None,
    zones: tuple[Polygon, ...] | list[Polygon] = (),
    grid_spacing_m: float | None = 5.0,
    reference_points_px: tuple[tuple[float, float], ...] | list[tuple[float, float]] = (),
) -> np.ndarray:
    overlay_bgr = draw_calibration_overlay(
        frame_bgr,
        calibration=calibration,
        zones=zones,
        grid_spacing_m=grid_spacing_m,
        reference_points_px=reference_points_px,
    )
    return bgr_to_rgb(overlay_bgr)


def render_ground_warp_rgb(
    frame_bgr: np.ndarray,
    calibration: CameraCalibration,
    ground_bounds_m: tuple[float, float, float, float],
    pixels_per_meter: float = 20.0,
) -> np.ndarray:
    warped_bgr = warp_to_ground_plane(
        frame_bgr,
        calibration,
        ground_bounds_m=ground_bounds_m,
        pixels_per_meter=pixels_per_meter,
    )
    return bgr_to_rgb(warped_bgr)
