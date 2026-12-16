"""Validated data records for image and road-plane calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

import numpy as np


class CoordinateSpace(str, Enum):
    IMAGE_PIXELS = "image_pixels"
    GROUND_METERS = "ground_meters"


class DistanceProvenance(str, Enum):
    MEASURED = "measured"
    APPROXIMATE = "approximate"


@dataclass(frozen=True)
class Polygon:
    """A simple polygon whose coordinates belong to one explicit coordinate space."""

    name: str
    points: tuple[tuple[float, float], ...]
    space: CoordinateSpace

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("polygon name must not be empty")
        if not isinstance(self.space, CoordinateSpace):
            raise ValueError("polygon space must be CoordinateSpace.IMAGE_PIXELS or GROUND_METERS")
        if len(self.points) < 3:
            raise ValueError(f"polygon '{self.name}' requires at least three points")
        for index, point in enumerate(self.points):
            if len(point) != 2 or not all(math.isfinite(float(value)) for value in point):
                raise ValueError(f"polygon '{self.name}' point {index} must contain two finite coordinates")


@dataclass(frozen=True)
class GroundControlPoint:
    """Corresponding image pixel and measured/estimated road-plane position."""

    image_xy: tuple[float, float]
    ground_xy_m: tuple[float, float]
    label: str = ""

    def __post_init__(self) -> None:
        for field_name, point in (("image_xy", self.image_xy), ("ground_xy_m", self.ground_xy_m)):
            if len(point) != 2 or not all(math.isfinite(float(value)) for value in point):
                raise ValueError(f"{field_name} must contain two finite coordinates")


@dataclass(frozen=True)
class CalibrationMetadata:
    """Provenance and coordinate convention for a fixed-camera calibration."""

    camera_id: str
    created_at_utc: str
    distance_provenance: DistanceProvenance
    coordinate_convention: str = "X: lateral metres; Y: longitudinal metres along the road plane"
    site: str = ""
    notes: str = ""
    source_video: str = ""

    def __post_init__(self) -> None:
        if not self.camera_id.strip():
            raise ValueError("camera_id must identify the calibrated camera")
        if not self.created_at_utc.strip():
            raise ValueError("created_at_utc is required for calibration provenance")
        try:
            timestamp = datetime.fromisoformat(self.created_at_utc.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("created_at_utc must be an ISO-8601 UTC timestamp") from exc
        if timestamp.tzinfo is None or timestamp.utcoffset() != timezone.utc.utcoffset(timestamp):
            raise ValueError("created_at_utc must include a UTC timezone")
        if not isinstance(self.distance_provenance, DistanceProvenance):
            raise ValueError("distance_provenance must be explicitly measured or approximate")
        if not self.coordinate_convention.strip():
            raise ValueError("coordinate_convention must not be empty")


@dataclass(frozen=True)
class CalibrationQuality:
    reprojection_rmse_m: float
    reprojection_max_error_m: float
    condition_number: float
    max_allowed_rmse_m: float
    valid: bool
    reason: str = ""

    def __post_init__(self) -> None:
        values = (self.reprojection_rmse_m, self.reprojection_max_error_m,
                  self.condition_number, self.max_allowed_rmse_m)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("calibration quality values must be finite")
        if min(values) < 0:
            raise ValueError("calibration quality values must be non-negative")


@dataclass(frozen=True)
class CameraCalibration:
    """A valid image-to-ground homography and its calibration evidence."""

    image_width: int
    image_height: int
    homography_image_to_ground: tuple[tuple[float, float, float], ...]
    control_points: tuple[GroundControlPoint, ...]
    valid_region: Polygon
    metadata: CalibrationMetadata
    quality: CalibrationQuality
    zones: tuple[Polygon, ...] = field(default_factory=tuple)
    schema_version: int = 1

    def __post_init__(self) -> None:
        if (isinstance(self.image_width, bool) or isinstance(self.image_height, bool) or
                int(self.image_width) != self.image_width or int(self.image_height) != self.image_height or
                self.image_width <= 0 or self.image_height <= 0):
            raise ValueError("calibration image dimensions must be positive")
        if len(self.homography_image_to_ground) != 3 or any(len(row) != 3 for row in self.homography_image_to_ground):
            raise ValueError("homography must have shape 3x3")
        if not all(math.isfinite(float(value)) for row in self.homography_image_to_ground for value in row):
            raise ValueError("homography values must be finite")
        matrix = np.asarray(self.homography_image_to_ground, dtype=np.float64)
        condition = float(np.linalg.cond(matrix))
        if not math.isfinite(condition) or condition > 1e12 or abs(float(np.linalg.det(matrix))) <= 1e-15:
            raise ValueError("homography must be invertible and numerically stable")
        if len(self.control_points) < 4:
            raise ValueError("calibration requires at least four control-point pairs")
        if len(self.valid_region.points) < 3:
            raise ValueError("valid calibration region requires at least three vertices")
        if self.valid_region.space is not CoordinateSpace.IMAGE_PIXELS:
            raise ValueError("valid calibration region must use image pixel coordinates")
        if self.schema_version != 1:
            raise ValueError(f"unsupported calibration schema version: {self.schema_version}")
        if not self.quality.valid:
            raise ValueError("invalid calibration cannot be instantiated or used")
        if self.quality.reprojection_rmse_m > self.quality.max_allowed_rmse_m:
            raise ValueError("calibration reprojection error exceeds its quality limit")
        from crossguard.calibration.geometry import point_in_polygon, validate_polygon, validate_zones

        validate_polygon(self.valid_region, self.image_width, self.image_height)
        validate_zones(self.zones, self.image_width, self.image_height)
        image_points = np.asarray([point.image_xy for point in self.control_points], dtype=np.float64)
        ground_points = np.asarray([point.ground_xy_m for point in self.control_points], dtype=np.float64)
        if not np.isfinite(image_points).all() or not np.isfinite(ground_points).all():
            raise ValueError("calibration control points must be finite")
        for label, points in (("image", image_points), ("ground", ground_points)):
            for i in range(len(points)):
                if any(np.linalg.norm(points[i] - points[j]) <= 1e-9 for j in range(i + 1, len(points))):
                    raise ValueError(f"calibration has duplicate {label} control points")
            singular_values = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
            if len(singular_values) < 2 or singular_values[1] <= 1e-10 * singular_values[0]:
                raise ValueError(f"calibration {label} control points are collinear")
        if (np.any(image_points[:, 0] < 0) or np.any(image_points[:, 0] > self.image_width - 1) or
                np.any(image_points[:, 1] < 0) or np.any(image_points[:, 1] > self.image_height - 1)):
            raise ValueError("calibration control points must lie inside image bounds")
        for point in image_points:
            if not point_in_polygon(tuple(point), self.valid_region, include_boundary=True):
                raise ValueError("calibration control point lies outside its valid region")
        homogeneous = np.column_stack((image_points, np.ones(len(image_points))))
        projected = (matrix @ homogeneous.T).T
        if np.any(np.abs(projected[:, 2]) <= 1e-12):
            raise ValueError("homography maps a control point to infinity")
        errors = np.linalg.norm(projected[:, :2] / projected[:, 2, None] - ground_points, axis=1)
        rmse = float(np.sqrt(np.mean(np.square(errors))))
        if not math.isclose(rmse, self.quality.reprojection_rmse_m, rel_tol=1e-5, abs_tol=1e-8):
            raise ValueError("calibration quality does not match its homography/control points")
        maximum_error = float(errors.max())
        if not math.isclose(maximum_error, self.quality.reprojection_max_error_m, rel_tol=1e-5, abs_tol=1e-8):
            raise ValueError("calibration maximum reprojection error does not match its control points")
        if not math.isclose(condition, self.quality.condition_number, rel_tol=1e-5, abs_tol=1e-8):
            raise ValueError("calibration condition number does not match its homography")
