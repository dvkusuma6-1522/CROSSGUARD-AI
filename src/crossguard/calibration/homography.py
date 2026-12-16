"""Ground-plane homography creation, quality checks and coordinate mapping."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from crossguard.calibration.geometry import (
    GeometryError,
    point_in_polygon,
    validate_image_dimensions,
    validate_polygon,
    validate_zones,
)
from crossguard.calibration.models import (
    CalibrationMetadata,
    CalibrationQuality,
    CameraCalibration,
    CoordinateSpace,
    DistanceProvenance,
    GroundControlPoint,
    Polygon,
)


class CalibrationError(ValueError):
    """Raised for unusable calibration data or unstable transformations."""


def _as_point_array(points: Iterable[Iterable[float]], name: str) -> np.ndarray:
    try:
        result = np.asarray(tuple(tuple(point) for point in points), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(f"{name} must be an iterable of 2D coordinates") from exc
    if result.ndim != 2 or result.shape[1] != 2 or len(result) < 4:
        raise CalibrationError(f"{name} must contain at least four 2D points")
    if not np.isfinite(result).all():
        raise CalibrationError(f"{name} contains NaN or infinite coordinates")
    return result


def _reject_duplicate_points(points: np.ndarray, name: str, tolerance: float = 1e-9) -> None:
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            if np.linalg.norm(points[i] - points[j]) <= tolerance:
                raise CalibrationError(f"{name} contains duplicate points at indices {i} and {j}")


def _reject_collinear(points: np.ndarray, name: str) -> None:
    centered = points - points.mean(axis=0)
    scale = np.linalg.norm(centered, axis=1).max()
    if scale == 0:
        raise CalibrationError(f"{name} are degenerate: all points coincide")
    singular_values = np.linalg.svd(centered / scale, compute_uv=False)
    if len(singular_values) < 2 or singular_values[1] <= 1e-10 * singular_values[0]:
        raise CalibrationError(f"{name} are collinear or nearly collinear")


def _project(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack((points, np.ones(len(points), dtype=np.float64)))
    transformed = (matrix @ homogeneous.T).T
    denominators = transformed[:, 2]
    if np.any(~np.isfinite(denominators)) or np.any(np.abs(denominators) < 1e-12):
        raise CalibrationError("homography maps a point to infinity or an unstable location")
    result = transformed[:, :2] / denominators[:, None]
    if not np.isfinite(result).all():
        raise CalibrationError("homography produced non-finite transformed coordinates")
    return result


def _normalise_homography(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise CalibrationError("homography solver returned a malformed or non-finite 3x3 matrix")
    divisor = matrix[2, 2] if abs(matrix[2, 2]) > 1e-12 else np.linalg.norm(matrix)
    if not np.isfinite(divisor) or abs(divisor) <= 1e-15:
        raise CalibrationError("homography matrix cannot be normalized")
    return matrix / divisor


def calibrate_camera(
    image_points_px: Iterable[Iterable[float]],
    ground_points_m: Iterable[Iterable[float]],
    image_width: int,
    image_height: int,
    metadata: CalibrationMetadata,
    valid_region: Polygon | None = None,
    zones: Iterable[Polygon] = (),
    max_reprojection_rmse_m: float = 0.25,
    max_condition_number: float = 1e12,
) -> CameraCalibration:
    """Fit image-pixel → road-plane-metre mapping from >=4 paired controls.

    Ground coordinates use X lateral metres and Y longitudinal metres along
    the locally planar road surface. Four points are the mathematical minimum;
    additional distributed controls are preferred for useful residual checks.
    """
    try:
        validate_image_dimensions(image_width, image_height)
    except GeometryError as exc:
        raise CalibrationError(str(exc)) from exc
    if not isinstance(metadata, CalibrationMetadata):
        raise CalibrationError("metadata must be a CalibrationMetadata instance with provenance")
    if not math.isfinite(max_reprojection_rmse_m) or max_reprojection_rmse_m < 0:
        raise CalibrationError("max_reprojection_rmse_m must be finite and non-negative")
    if not math.isfinite(max_condition_number) or max_condition_number <= 1:
        raise CalibrationError("max_condition_number must be finite and greater than one")
    if max_condition_number > 1e12:
        raise CalibrationError("max_condition_number must not exceed the numerical stability ceiling of 1e12")

    image_points = _as_point_array(image_points_px, "image_points_px")
    ground_points = _as_point_array(ground_points_m, "ground_points_m")
    if len(image_points) != len(ground_points):
        raise CalibrationError("image and ground point arrays must have the same length")
    _reject_duplicate_points(image_points, "image reference points")
    _reject_duplicate_points(ground_points, "ground reference points")
    _reject_collinear(image_points, "image reference points")
    _reject_collinear(ground_points, "ground reference points")
    if (np.any(image_points[:, 0] < 0) or np.any(image_points[:, 0] > image_width - 1) or
            np.any(image_points[:, 1] < 0) or np.any(image_points[:, 1] > image_height - 1)):
        raise CalibrationError(f"image reference points must lie inside [0,{image_width - 1}]x[0,{image_height - 1}]")

    matrix, _ = cv2.findHomography(image_points, ground_points, method=0)
    if matrix is None:
        raise CalibrationError("OpenCV could not solve the homography; check point geometry and correspondence order")
    matrix = _normalise_homography(matrix)
    condition_number = float(np.linalg.cond(matrix))
    determinant = float(np.linalg.det(matrix))
    if not math.isfinite(condition_number) or condition_number > max_condition_number:
        raise CalibrationError(
            f"homography is numerically unstable (condition number {condition_number:.3g}; "
            f"limit {max_condition_number:.3g}); spread reference points across the road ROI"
        )
    if not math.isfinite(determinant) or abs(determinant) <= 1e-15:
        raise CalibrationError("homography matrix is singular or non-invertible")
    try:
        np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise CalibrationError("homography matrix is not invertible") from exc

    projected = _project(matrix, image_points)
    errors = np.linalg.norm(projected - ground_points, axis=1)
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    maximum_error = float(errors.max())
    if rmse > max_reprojection_rmse_m:
        raise CalibrationError(
            f"calibration reprojection RMSE {rmse:.4f} m exceeds the configured limit "
            f"{max_reprojection_rmse_m:.4f} m; recheck measurements, point pairing, and road planarity"
        )

    if valid_region is None:
        hull = cv2.convexHull(image_points.astype(np.float32)).reshape(-1, 2)
        valid_region = Polygon(
            name="valid_calibration_region",
            points=tuple((float(x), float(y)) for x, y in hull),
            space=CoordinateSpace.IMAGE_PIXELS,
        )
    try:
        validate_polygon(valid_region, image_width, image_height)
        if valid_region.space is not CoordinateSpace.IMAGE_PIXELS:
            raise GeometryError("valid calibration region must be in image pixels")
        for index, point in enumerate(image_points):
            if not point_in_polygon(tuple(point), valid_region, include_boundary=True):
                raise GeometryError(f"reference point {index} lies outside the valid calibration region")
        checked_zones = validate_zones(zones, image_width, image_height)
    except GeometryError as exc:
        raise CalibrationError(str(exc)) from exc

    references = tuple(
        GroundControlPoint(tuple(map(float, image_xy)), tuple(map(float, ground_xy)))
        for image_xy, ground_xy in zip(image_points, ground_points)
    )
    quality = CalibrationQuality(
        reprojection_rmse_m=rmse,
        reprojection_max_error_m=maximum_error,
        condition_number=condition_number,
        max_allowed_rmse_m=max_reprojection_rmse_m,
        valid=True,
    )
    return CameraCalibration(
        image_width=int(image_width),
        image_height=int(image_height),
        homography_image_to_ground=tuple(tuple(float(value) for value in row) for row in matrix),
        control_points=references,
        valid_region=valid_region,
        metadata=metadata,
        quality=quality,
        zones=checked_zones,
    )


def _transform(
    points: Iterable[Iterable[float]], matrix: np.ndarray, name: str
) -> np.ndarray:
    try:
        array = np.asarray(tuple(tuple(point) for point in points), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(f"{name} must be an iterable of 2D coordinates") from exc
    if array.ndim != 2 or array.shape[1] != 2 or len(array) == 0:
        raise CalibrationError(f"{name} must be a non-empty array of 2D coordinates")
    if not np.isfinite(array).all():
        raise CalibrationError(f"{name} contains NaN or infinite values")
    return _project(matrix, array)


def transform_image_to_ground(
    points_px: Iterable[Iterable[float]],
    calibration: CameraCalibration,
    require_valid_region: bool = True,
) -> np.ndarray:
    """Transform image pixels to ground metres; out-of-region points are rejected by default."""
    points = np.asarray(tuple(tuple(point) for point in points_px), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise CalibrationError("image points must be finite coordinates with shape (N, 2)")
    if np.any(points[:, 0] < 0) or np.any(points[:, 0] > calibration.image_width - 1) or \
       np.any(points[:, 1] < 0) or np.any(points[:, 1] > calibration.image_height - 1):
        raise CalibrationError("image point is outside the calibrated image dimensions")
    if require_valid_region:
        for index, point in enumerate(points):
            if not point_in_polygon(tuple(point), calibration.valid_region, include_boundary=True):
                raise CalibrationError(f"image point {index} lies outside the valid calibration region")
    matrix = np.asarray(calibration.homography_image_to_ground, dtype=np.float64)
    return _transform(points, matrix, "image_points_px")


def transform_ground_to_image(
    points_m: Iterable[Iterable[float]],
    calibration: CameraCalibration,
    require_valid_region: bool = True,
) -> np.ndarray:
    """Inverse transform ground metres to image pixels with region checks by default."""
    matrix = np.asarray(calibration.homography_image_to_ground, dtype=np.float64)
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise CalibrationError("calibration homography is not invertible") from exc
    points = np.asarray(tuple(tuple(point) for point in points_m), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise CalibrationError("ground points must be finite coordinates with shape (N, 2)")
    if require_valid_region:
        image_boundary = np.asarray(calibration.valid_region.points, dtype=np.float64)
        ground_boundary = _transform(image_boundary, matrix, "valid region")
        ground_polygon = Polygon(
            "valid_ground_region", tuple(map(tuple, ground_boundary)), CoordinateSpace.GROUND_METERS
        )
        try:
            validate_polygon(ground_polygon, require_inside_image=False)
        except GeometryError as exc:
            raise CalibrationError(f"transformed calibration region is not a valid polygon: {exc}") from exc
        for index, point in enumerate(points):
            if not point_in_polygon(tuple(point), ground_polygon, include_boundary=True):
                raise CalibrationError(f"ground point {index} lies outside the valid calibration region")
    transformed = _transform(points, inverse, "ground_points_m")
    if (np.any(transformed[:, 0] < -1e-6) or np.any(transformed[:, 0] > calibration.image_width - 1 + 1e-6) or
            np.any(transformed[:, 1] < -1e-6) or np.any(transformed[:, 1] > calibration.image_height - 1 + 1e-6)):
        raise CalibrationError("inverse homography produced an image point outside image bounds")
    return transformed


def point_in_zone(point: tuple[float, float], zone: Polygon, calibration: CameraCalibration | None = None) -> bool:
    """Query a point against an image-space or ground-space zone polygon."""
    if zone.space is CoordinateSpace.IMAGE_PIXELS:
        return point_in_polygon(point, zone)
    if calibration is None:
        raise CalibrationError("a valid calibration is required to query a ground-plane zone with an image point")
    ground = transform_image_to_ground([point], calibration)[0]
    return point_in_polygon(tuple(ground), zone)


def to_dict(calibration: CameraCalibration) -> dict[str, Any]:
    """Convert a validated calibration to JSON-compatible primitives."""
    return {
        "schema_version": calibration.schema_version,
        "image_width": calibration.image_width,
        "image_height": calibration.image_height,
        "homography_image_to_ground": [list(row) for row in calibration.homography_image_to_ground],
        "control_points": [asdict(point) for point in calibration.control_points],
        "valid_region": {
            "name": calibration.valid_region.name,
            "points": [list(point) for point in calibration.valid_region.points],
            "space": calibration.valid_region.space.value,
        },
        "zones": [
            {"name": zone.name, "points": [list(point) for point in zone.points], "space": zone.space.value}
            for zone in calibration.zones
        ],
        "metadata": {
            **asdict(calibration.metadata),
            "distance_provenance": calibration.metadata.distance_provenance.value,
        },
        "quality": asdict(calibration.quality),
    }


def save_calibration(calibration: CameraCalibration, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(to_dict(calibration), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return destination


def calibration_from_dict(data: dict[str, Any]) -> CameraCalibration:
    """Recompute and verify a serialized calibration instead of trusting its matrix/valid flag."""
    try:
        if data.get("schema_version") != 1:
            raise CalibrationError(f"unsupported calibration schema version: {data.get('schema_version')}")
        metadata_data = dict(data["metadata"])
        metadata_data["distance_provenance"] = DistanceProvenance(metadata_data["distance_provenance"])
        metadata = CalibrationMetadata(**metadata_data)
        control_points = data["control_points"]
        image_points = [point["image_xy"] for point in control_points]
        ground_points = [point["ground_xy_m"] for point in control_points]
        region_data = data["valid_region"]
        valid_region = Polygon(
            name=region_data["name"], points=tuple(tuple(point) for point in region_data["points"]),
            space=CoordinateSpace(region_data["space"]),
        )
        zones = tuple(Polygon(
            name=zone["name"], points=tuple(tuple(point) for point in zone["points"]),
            space=CoordinateSpace(zone["space"]),
        ) for zone in data.get("zones", []))
        quality_data = data["quality"]
        if quality_data.get("valid") is not True:
            raise CalibrationError("serialized calibration is marked invalid")
        matrix_stored = np.asarray(data["homography_image_to_ground"], dtype=np.float64)
        quality_stored_rmse = float(quality_data["reprojection_rmse_m"])
        result = calibrate_camera(
            image_points, ground_points, data["image_width"], data["image_height"], metadata,
            valid_region=valid_region, zones=zones,
            max_reprojection_rmse_m=float(quality_data["max_allowed_rmse_m"]),
        )
        matrix_computed = np.asarray(result.homography_image_to_ground, dtype=np.float64)
        if matrix_stored.shape != (3, 3) or not np.isfinite(matrix_stored).all():
            raise CalibrationError("serialized homography must be a finite 3x3 matrix")
        matrix_stored = _normalise_homography(matrix_stored)
        if not np.allclose(matrix_stored, matrix_computed, rtol=1e-6, atol=1e-8):
            raise CalibrationError("serialized homography does not match its control points")
        if not math.isclose(result.quality.reprojection_rmse_m, quality_stored_rmse, rel_tol=1e-6, abs_tol=1e-8):
            raise CalibrationError("serialized reprojection quality does not match its control points")
        return result
    except CalibrationError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError, np.linalg.LinAlgError) as exc:
        raise CalibrationError(f"invalid calibration document: {exc}") from exc


def load_calibration(path: str | Path) -> CameraCalibration:
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CalibrationError(f"cannot read calibration JSON at '{source}': {exc}") from exc
    if not isinstance(data, dict):
        raise CalibrationError("calibration JSON root must be an object")
    return calibration_from_dict(data)
