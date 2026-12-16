"""OpenCV overlays and perspective correction for calibration review."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from crossguard.calibration.geometry import point_in_polygon, validate_polygon
from crossguard.calibration.homography import CalibrationError, transform_ground_to_image
from crossguard.calibration.models import CameraCalibration, CoordinateSpace, Polygon

ZONE_COLORS = {
    "road_roi": (0, 210, 255),
    "crossing_zone": (255, 100, 20),
    "pedestrian_waiting_zone": (50, 230, 70),
    "vehicle_approach_zone": (230, 70, 220),
    "valid_calibration_region": (0, 255, 255),
}


def _project_ground(points: np.ndarray, calibration: CameraCalibration) -> np.ndarray:
    matrix = np.asarray(calibration.homography_image_to_ground, dtype=np.float64)
    inverse = np.linalg.inv(matrix)
    homogeneous = np.column_stack((points, np.ones(len(points))))
    projected = (inverse @ homogeneous.T).T
    if np.any(np.abs(projected[:, 2]) < 1e-12):
        raise CalibrationError("ground zone projects to infinity under the inverse homography")
    result = projected[:, :2] / projected[:, 2, None]
    if not np.isfinite(result).all():
        raise CalibrationError("ground zone has non-finite image projection")
    return result


def _draw_polygon(image: np.ndarray, polygon: Polygon, color: tuple[int, int, int], label: str) -> None:
    points = np.rint(np.asarray(polygon.points)).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(image, [points], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
    anchor = tuple(points[0, 0])
    cv2.putText(image, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def _draw_ground_grid(image: np.ndarray, calibration: CameraCalibration, spacing_m: float) -> None:
    if not np.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError("grid spacing must be finite and positive metres")
    region = _project_ground(np.asarray(calibration.valid_region.points, dtype=np.float64), calibration)
    min_x, min_y = region.min(axis=0)
    max_x, max_y = region.max(axis=0)
    color = (150, 150, 150)
    matrix_inverse = np.linalg.inv(np.asarray(calibration.homography_image_to_ground, dtype=np.float64))

    def draw_line(ground_samples: np.ndarray) -> None:
        homogeneous = np.column_stack((ground_samples, np.ones(len(ground_samples))))
        projected = (matrix_inverse @ homogeneous.T).T
        valid = np.abs(projected[:, 2]) > 1e-12
        pixels = np.zeros((len(projected), 2), dtype=np.float64)
        pixels[valid] = projected[valid, :2] / projected[valid, 2, None]
        visible = valid & np.isfinite(pixels).all(axis=1)
        visible &= (pixels[:, 0] >= 0) & (pixels[:, 0] < calibration.image_width)
        visible &= (pixels[:, 1] >= 0) & (pixels[:, 1] < calibration.image_height)
        visible &= np.asarray([
            point_in_polygon(tuple(pixel), calibration.valid_region, include_boundary=True)
            if is_valid else False
            for pixel, is_valid in zip(pixels, visible)
        ], dtype=bool)
        # Draw contiguous visible runs. This avoids connecting disjoint sections
        # across a projective horizon or outside the camera frame.
        run: list[tuple[int, int]] = []
        for point, is_visible in zip(pixels, visible):
            if is_visible:
                run.append(tuple(np.rint(point).astype(int)))
            else:
                if len(run) > 1:
                    cv2.polylines(image, [np.asarray(run, np.int32)], False, color, 1, cv2.LINE_AA)
                run = []
        if len(run) > 1:
            cv2.polylines(image, [np.asarray(run, np.int32)], False, color, 1, cv2.LINE_AA)

    samples = 120
    y_values = np.linspace(min_y, max_y, samples)
    x_values = np.linspace(min_x, max_x, samples)
    for x in np.arange(np.ceil(min_x / spacing_m) * spacing_m, max_x + spacing_m * 0.5, spacing_m):
        draw_line(np.column_stack((np.full(samples, x), y_values)))
    for y in np.arange(np.ceil(min_y / spacing_m) * spacing_m, max_y + spacing_m * 0.5, spacing_m):
        draw_line(np.column_stack((x_values, np.full(samples, y))))


def draw_calibration_overlay(
    frame: np.ndarray,
    calibration: CameraCalibration | None = None,
    zones: tuple[Polygon, ...] | list[Polygon] = (),
    grid_spacing_m: float | None = 5.0,
    reference_points_px: tuple[tuple[float, float], ...] | list[tuple[float, float]] = (),
) -> np.ndarray:
    """Draw calibration points, projected grid, road ROI, and configured zones."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.size == 0:
        raise ValueError("frame must be a non-empty HxWxC NumPy image")
    height, width = frame.shape[:2]
    if calibration and (calibration.image_width, calibration.image_height) != (width, height):
        raise CalibrationError(
            f"frame dimensions {width}x{height} do not match calibration "
            f"{calibration.image_width}x{calibration.image_height}"
        )
    output = frame.copy()
    all_zones = list(zones)
    if reference_points_px:
        reference_points = np.asarray(reference_points_px, dtype=np.float64)
        if reference_points.ndim != 2 or reference_points.shape[1] != 2 or not np.isfinite(reference_points).all():
            raise CalibrationError("reference_points_px must contain finite 2D image coordinates")
        for index, point in enumerate(reference_points):
            if point[0] < 0 or point[0] > width - 1 or point[1] < 0 or point[1] > height - 1:
                raise CalibrationError(f"reference point {index} lies outside the image frame")
            pixel = tuple(np.rint(point).astype(int))
            cv2.circle(output, pixel, 6, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(output, f"P{index + 1}", (pixel[0] + 7, pixel[1] - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
    if calibration:
        all_zones.insert(0, calibration.valid_region)
        if grid_spacing_m is not None:
            _draw_ground_grid(output, calibration, grid_spacing_m)
        for index, control in enumerate(calibration.control_points):
            point = tuple(np.rint(control.image_xy).astype(int))
            cv2.circle(output, point, 6, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(output, control.label or f"P{index + 1}", (point[0] + 7, point[1] - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)

    for zone in all_zones:
        validate_polygon(zone, width, height, require_inside_image=(zone.space is CoordinateSpace.IMAGE_PIXELS))
        if zone.space is CoordinateSpace.GROUND_METERS:
            if calibration is None:
                raise CalibrationError(f"cannot visualize ground-space zone '{zone.name}' without calibration")
            image_points = _project_ground(np.asarray(zone.points, dtype=np.float64), calibration)
            zone_to_draw = Polygon(zone.name, tuple(map(tuple, image_points)), CoordinateSpace.IMAGE_PIXELS)
        else:
            zone_to_draw = zone
        color = ZONE_COLORS.get(zone.name, (255, 255, 255))
        _draw_polygon(output, zone_to_draw, color, zone.name)
    if calibration is None:
        cv2.putText(output, "UNCALIBRATED — image-space view only", (16, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2, cv2.LINE_AA)
    return output


def warp_to_ground_plane(
    frame: np.ndarray,
    calibration: CameraCalibration,
    ground_bounds_m: tuple[float, float, float, float],
    pixels_per_meter: float = 20.0,
) -> np.ndarray:
    """Perspective-correct a camera frame into a rectangular ground-plane raster.

    `ground_bounds_m` is `(min_x, min_y, max_x, max_y)` in the calibration's
    ground coordinate convention. The result is only meaningful in the
    calibration's valid image region; pixels outside it remain extrapolation.
    """
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.size == 0:
        raise ValueError("frame must be a non-empty HxWxC NumPy image")
    if (frame.shape[1], frame.shape[0]) != (calibration.image_width, calibration.image_height):
        raise CalibrationError("frame dimensions do not match the calibration")
    if len(ground_bounds_m) != 4 or not np.isfinite(ground_bounds_m).all():
        raise ValueError("ground_bounds_m must contain four finite values")
    min_x, min_y, max_x, max_y = map(float, ground_bounds_m)
    if max_x <= min_x or max_y <= min_y:
        raise ValueError("ground-plane bounds must have positive width and height")
    if not np.isfinite(pixels_per_meter) or pixels_per_meter <= 0:
        raise ValueError("pixels_per_meter must be finite and positive")
    output_width = int(np.ceil((max_x - min_x) * pixels_per_meter))
    output_height = int(np.ceil((max_y - min_y) * pixels_per_meter))
    ground_to_canvas = np.array([
        [pixels_per_meter, 0.0, -min_x * pixels_per_meter],
        [0.0, -pixels_per_meter, max_y * pixels_per_meter],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    image_to_ground = np.asarray(calibration.homography_image_to_ground, dtype=np.float64)
    image_to_canvas = ground_to_canvas @ image_to_ground
    return cv2.warpPerspective(frame, image_to_canvas, (output_width, output_height))


def save_calibration_visualization(
    frame: np.ndarray,
    path: str | Path,
    calibration: CameraCalibration | None = None,
    zones: tuple[Polygon, ...] | list[Polygon] = (),
    grid_spacing_m: float | None = 5.0,
    reference_points_px: tuple[tuple[float, float], ...] | list[tuple[float, float]] = (),
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    overlay = draw_calibration_overlay(frame, calibration, zones, grid_spacing_m, reference_points_px)
    if not cv2.imwrite(str(destination), overlay):
        raise OSError(f"OpenCV could not write calibration visualization: {destination}")
    return destination
