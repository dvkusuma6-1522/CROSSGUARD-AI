"""Polygon validation and boundary-aware zone queries."""

from __future__ import annotations

import math
from collections.abc import Iterable

from crossguard.calibration.models import CoordinateSpace, Polygon


class GeometryError(ValueError):
    """Raised when a camera ROI or zone is malformed."""


def _orientation(a, b, c, epsilon: float) -> int:
    value = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if abs(value) <= epsilon:
        return 0
    return 1 if value > 0 else -1


def _on_segment(a, b, p, epsilon: float) -> bool:
    return (min(a[0], b[0]) - epsilon <= p[0] <= max(a[0], b[0]) + epsilon and
            min(a[1], b[1]) - epsilon <= p[1] <= max(a[1], b[1]) + epsilon)


def _segments_intersect(a, b, c, d, epsilon: float) -> bool:
    o1, o2 = _orientation(a, b, c, epsilon), _orientation(a, b, d, epsilon)
    o3, o4 = _orientation(c, d, a, epsilon), _orientation(c, d, b, epsilon)
    if o1 != o2 and o3 != o4:
        return True
    return ((o1 == 0 and _on_segment(a, b, c, epsilon)) or
            (o2 == 0 and _on_segment(a, b, d, epsilon)) or
            (o3 == 0 and _on_segment(c, d, a, epsilon)) or
            (o4 == 0 and _on_segment(c, d, b, epsilon)))


def validate_image_dimensions(width: int, height: int) -> None:
    if isinstance(width, bool) or isinstance(height, bool) or int(width) != width or int(height) != height:
        raise GeometryError("image width and height must be positive integers")
    if width <= 0 or height <= 0:
        raise GeometryError(f"image dimensions must be positive; received {width}x{height}")


def validate_polygon(
    polygon: Polygon,
    image_width: int | None = None,
    image_height: int | None = None,
    require_inside_image: bool = True,
    min_area: float = 1e-8,
) -> Polygon:
    """Validate finite, non-degenerate, non-self-intersecting polygon geometry.

    For image-pixel polygons, pass dimensions to check boundary containment.
    Ground-plane polygons are not bounded by image dimensions.
    """
    points = tuple((float(x), float(y)) for x, y in polygon.points)
    epsilon = 1e-9
    for index, point in enumerate(points):
        if not all(math.isfinite(value) for value in point):
            raise GeometryError(f"polygon '{polygon.name}' point {index} is not finite")
    for i, point in enumerate(points):
        if any(math.dist(point, other) <= epsilon for other in points[i + 1:]):
            raise GeometryError(f"polygon '{polygon.name}' has duplicate vertices")

    area2 = sum(points[i][0] * points[(i + 1) % len(points)][1] -
                points[(i + 1) % len(points)][0] * points[i][1]
                for i in range(len(points)))
    if abs(area2) / 2.0 < min_area:
        raise GeometryError(f"polygon '{polygon.name}' is degenerate (area below {min_area})")

    count = len(points)
    for i in range(count):
        a, b = points[i], points[(i + 1) % count]
        for j in range(i + 1, count):
            # Adjacent edges share a vertex by definition and are not self-crossings.
            if j == i or j == (i + 1) % count or (j + 1) % count == i:
                continue
            c, d = points[j], points[(j + 1) % count]
            if _segments_intersect(a, b, c, d, epsilon):
                raise GeometryError(f"polygon '{polygon.name}' self-intersects at edges {i} and {j}")

    if polygon.space is CoordinateSpace.IMAGE_PIXELS and require_inside_image:
        if image_width is None or image_height is None:
            raise GeometryError("image dimensions are required to validate image-polygon bounds")
        validate_image_dimensions(image_width, image_height)
        for index, (x, y) in enumerate(points):
            if x < 0 or y < 0 or x > image_width - 1 or y > image_height - 1:
                raise GeometryError(
                    f"polygon '{polygon.name}' vertex {index} ({x:g}, {y:g}) is outside "
                    f"image bounds [0,{image_width - 1}]x[0,{image_height - 1}]"
                )
    return polygon


def point_in_polygon(
    point: tuple[float, float],
    polygon: Polygon,
    include_boundary: bool = True,
    tolerance: float = 1e-9,
) -> bool:
    """Ray-cast point-in-polygon query with an explicit boundary policy."""
    if len(point) != 2 or not all(math.isfinite(float(value)) for value in point):
        raise GeometryError("query point must contain two finite coordinates")
    validate_polygon(polygon, require_inside_image=False)
    x, y = map(float, point)
    vertices = polygon.points
    inside = False
    for index, a in enumerate(vertices):
        b = vertices[(index + 1) % len(vertices)]
        if _orientation(a, b, (x, y), tolerance) == 0 and _on_segment(a, b, (x, y), tolerance):
            return include_boundary
        if (a[1] > y) != (b[1] > y):
            crossing_x = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x < crossing_x:
                inside = not inside
    return inside


def validate_zones(
    zones: Iterable[Polygon], image_width: int, image_height: int
) -> tuple[Polygon, ...]:
    validate_image_dimensions(image_width, image_height)
    result = tuple(zones)
    names: set[str] = set()
    for zone in result:
        if zone.name in names:
            raise GeometryError(f"zone names must be unique; duplicate '{zone.name}'")
        names.add(zone.name)
        if zone.space is CoordinateSpace.IMAGE_PIXELS:
            validate_polygon(zone, image_width, image_height)
        else:
            validate_polygon(zone, require_inside_image=False)
    return result
