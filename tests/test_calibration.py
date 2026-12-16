from __future__ import annotations

import json

import numpy as np
import pytest

from crossguard.calibration import (
    CalibrationError,
    CalibrationMetadata,
    AnnotationDistanceSource,
    CoordinateSpace,
    DetectionRecord,
    DistanceBin,
    DistanceProvenance,
    GeometryError,
    GroundTruthRecord,
    Polygon,
    calibrate_camera,
    evaluate_detection_recall,
    evaluate_tracking_continuity,
    calibration_from_dict,
    load_calibration,
    point_in_polygon,
    point_in_zone,
    save_calibration,
    to_dict,
    transform_ground_to_image,
    transform_image_to_ground,
    validate_polygon,
    validate_zones,
)
from crossguard.calibration.visualization import (
    draw_calibration_overlay,
    save_calibration_visualization,
    warp_to_ground_plane,
)


WIDTH = 201
HEIGHT = 101
IMAGE_POINTS = [(0, 0), (200, 0), (200, 100), (0, 100)]
GROUND_POINTS = [(-5, 0), (15, 0), (15, 10), (-5, 10)]


def metadata(provenance=DistanceProvenance.MEASURED):
    return CalibrationMetadata(
        camera_id="test-camera",
        created_at_utc="2026-12-16T00:00:00Z",
        distance_provenance=provenance,
        site="synthetic fixture",
        notes="coordinates are synthetic test data",
    )


def make_calibration(**kwargs):
    return calibrate_camera(IMAGE_POINTS, GROUND_POINTS, WIDTH, HEIGHT, metadata(), **kwargs)


def test_valid_homography_and_reprojection_error():
    result = make_calibration()
    assert result.quality.valid
    assert result.quality.reprojection_rmse_m < 1e-8
    assert result.quality.reprojection_max_error_m < 1e-8
    assert np.asarray(result.homography_image_to_ground).shape == (3, 3)
    assert result.valid_region.space is CoordinateSpace.IMAGE_PIXELS


def test_coordinate_transform_matches_known_ground_truth_and_inverse():
    result = make_calibration()
    pixels = [(50, 25), (100, 50), (150, 75)]
    expected_ground = np.asarray([(-0.0, 2.5), (5.0, 5.0), (10.0, 7.5)])
    transformed = transform_image_to_ground(pixels, result)
    np.testing.assert_allclose(transformed, expected_ground, atol=1e-8)
    np.testing.assert_allclose(transform_ground_to_image(transformed, result), pixels, atol=1e-7)


def test_known_reference_distance_is_meters_not_pixels():
    result = make_calibration()
    mapped = transform_image_to_ground([(0, 0), (100, 0)], result)
    assert np.linalg.norm(mapped[1] - mapped[0]) == pytest.approx(10.0)


def test_more_than_four_points_produce_measured_residual():
    pixels = IMAGE_POINTS + [(100, 50), (50, 75)]
    grounds = GROUND_POINTS + [(5, 5), (0, 7.5)]
    result = calibrate_camera(pixels, grounds, WIDTH, HEIGHT, metadata())
    assert result.quality.reprojection_rmse_m < 1e-8
    with pytest.raises(CalibrationError, match="RMSE"):
        calibrate_camera(pixels, grounds[:-1] + [(1, 9)], WIDTH, HEIGHT, metadata(), max_reprojection_rmse_m=0.01)


def test_duplicate_image_reference_points_rejected():
    with pytest.raises(CalibrationError, match="duplicate"):
        calibrate_camera(IMAGE_POINTS + [IMAGE_POINTS[0]], GROUND_POINTS + [(20, 20)], WIDTH, HEIGHT, metadata())


def test_duplicate_ground_reference_points_rejected():
    with pytest.raises(CalibrationError, match="duplicate"):
        calibrate_camera(IMAGE_POINTS + [(100, 50)], GROUND_POINTS + [GROUND_POINTS[0]], WIDTH, HEIGHT, metadata())


@pytest.mark.parametrize(
    "image_points,ground_points",
    [
        ([(0, 0), (40, 0), (80, 0), (120, 0)], GROUND_POINTS),
        (IMAGE_POINTS, [(0, 0), (2, 0), (4, 0), (6, 0)]),
    ],
)
def test_collinear_controls_rejected(image_points, ground_points):
    with pytest.raises(CalibrationError, match="collinear"):
        calibrate_camera(image_points, ground_points, WIDTH, HEIGHT, metadata())


@pytest.mark.parametrize("width,height", [(0, 100), (100, 0), (-1, 100), (100, -1), (10.5, 20)])
def test_invalid_image_dimensions_rejected(width, height):
    with pytest.raises(CalibrationError, match="dimension|dimensions|positive integers"):
        calibrate_camera(IMAGE_POINTS, GROUND_POINTS, width, height, metadata())


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("space", ["image", "ground"])
def test_non_finite_control_coordinates_rejected(bad, space):
    points = list(IMAGE_POINTS)
    ground = list(GROUND_POINTS)
    if space == "image":
        points[0] = (bad, 0)
    else:
        ground[0] = (bad, 0)
    with pytest.raises(CalibrationError, match="NaN or infinite"):
        calibrate_camera(points, ground, WIDTH, HEIGHT, metadata())


def test_transform_rejects_non_finite_query_point():
    result = make_calibration()
    with pytest.raises(CalibrationError, match="finite"):
        transform_image_to_ground([(float("nan"), 20)], result)


def test_reference_outside_image_bounds_rejected():
    points = [(-1, 0), *IMAGE_POINTS[1:]]
    with pytest.raises(CalibrationError, match="inside"):
        calibrate_camera(points, GROUND_POINTS, WIDTH, HEIGHT, metadata())


def test_invalid_reprojection_limit_rejected():
    with pytest.raises(CalibrationError, match="non-negative"):
        make_calibration(max_reprojection_rmse_m=-1)
    with pytest.raises(CalibrationError, match="ceiling"):
        make_calibration(max_condition_number=1e13)


def test_polygon_validation_and_image_bounds():
    polygon = Polygon("road_roi", ((0, 0), (100, 10), (80, 90), (5, 70)), CoordinateSpace.IMAGE_PIXELS)
    assert validate_polygon(polygon, WIDTH, HEIGHT) == polygon
    outside = Polygon("outside", ((0, 0), (250, 10), (80, 90)), CoordinateSpace.IMAGE_PIXELS)
    with pytest.raises(GeometryError, match="outside image bounds"):
        validate_polygon(outside, WIDTH, HEIGHT)


@pytest.mark.parametrize(
    "points, message",
    [
        (((0, 0), (1, 1), (0, 0)), "duplicate"),
        (((0, 0), (2, 2), (0, 2), (2, 0)), "degenerate|self-intersects"),
        (((0, 0), (1, 0), (2, 0)), "degenerate"),
    ],
)
def test_degenerate_duplicate_and_self_intersecting_polygons_rejected(points, message):
    polygon = Polygon("bad", points, CoordinateSpace.GROUND_METERS)
    with pytest.raises(GeometryError, match=message):
        validate_polygon(polygon, require_inside_image=False)


def test_nonzero_area_self_intersecting_polygon_is_rejected():
    polygon = Polygon("bow_tie_star", ((0, 0), (4, 4), (0, 5), (3, 0), (5, 5)), CoordinateSpace.GROUND_METERS)
    with pytest.raises(GeometryError, match="self-intersects"):
        validate_polygon(polygon, require_inside_image=False)


def test_point_in_polygon_interior_exterior_and_boundary_policy():
    polygon = Polygon("zone", ((0, 0), (10, 0), (10, 10), (0, 10)), CoordinateSpace.IMAGE_PIXELS)
    assert point_in_polygon((5, 5), polygon)
    assert not point_in_polygon((15, 5), polygon)
    assert point_in_polygon((0, 5), polygon, include_boundary=True)
    assert not point_in_polygon((0, 5), polygon, include_boundary=False)


def test_zones_support_image_and_ground_coordinates_and_unique_names():
    image_zone = Polygon("road_roi", ((0, 0), (200, 0), (200, 100), (0, 100)), CoordinateSpace.IMAGE_PIXELS)
    ground_zone = Polygon("approach", ((-5, 0), (15, 0), (15, 4), (-5, 4)), CoordinateSpace.GROUND_METERS)
    assert len(validate_zones([image_zone, ground_zone], WIDTH, HEIGHT)) == 2
    result = make_calibration(zones=[ground_zone])
    assert point_in_zone((100, 20), ground_zone, result)
    assert not point_in_zone((100, 80), ground_zone, result)
    with pytest.raises(GeometryError, match="unique"):
        validate_zones([image_zone, image_zone], WIDTH, HEIGHT)


def test_ground_zone_query_requires_calibration():
    ground_zone = Polygon("approach", ((0, 0), (10, 0), (10, 5), (0, 5)), CoordinateSpace.GROUND_METERS)
    with pytest.raises(CalibrationError, match="required"):
        point_in_zone((10, 10), ground_zone)


def test_points_outside_valid_region_are_rejected_by_default():
    inner_pixels = [(20, 20), (180, 20), (180, 80), (20, 80)]
    result = calibrate_camera(inner_pixels, GROUND_POINTS, WIDTH, HEIGHT, metadata())
    with pytest.raises(CalibrationError, match="outside the valid calibration region"):
        transform_image_to_ground([(10, 50)], result)
    with pytest.raises(CalibrationError, match="outside the valid calibration region"):
        transform_ground_to_image([(20, 5)], result)


def test_calibration_serialization_round_trip_and_provenance(tmp_path):
    result = make_calibration(
        zones=[Polygon("crossing_zone", ((-2, 3), (2, 3), (2, 6), (-2, 6)), CoordinateSpace.GROUND_METERS)]
    )
    path = save_calibration(result, tmp_path / "calibration.json")
    loaded = load_calibration(path)
    assert loaded == result
    assert loaded.metadata.distance_provenance is DistanceProvenance.MEASURED
    assert calibration_from_dict(to_dict(result)) == result
    assert json.loads(path.read_text())["metadata"]["distance_provenance"] == "measured"


def test_calibration_loader_rejects_tampered_or_marked_invalid_data(tmp_path):
    result = make_calibration()
    bad_data = to_dict(result)
    bad_data["homography_image_to_ground"][0][2] += 1
    with pytest.raises(CalibrationError, match="does not match"):
        calibration_from_dict(bad_data)
    bad_data = to_dict(result)
    bad_data["quality"]["valid"] = False
    with pytest.raises(CalibrationError, match="marked invalid"):
        calibration_from_dict(bad_data)
    path = tmp_path / "bad.json"
    path.write_text("{invalid", encoding="utf-8")
    with pytest.raises(CalibrationError, match="cannot read"):
        load_calibration(path)
    malformed=to_dict(result)
    malformed['image_width']=float(WIDTH)+0.5
    with pytest.raises(CalibrationError, match="dimension|dimensions|positive integers"):
        calibration_from_dict(malformed)


def test_approximate_provenance_is_explicit():
    result = calibrate_camera(IMAGE_POINTS, GROUND_POINTS, WIDTH, HEIGHT, metadata(DistanceProvenance.APPROXIMATE))
    assert result.metadata.distance_provenance is DistanceProvenance.APPROXIMATE


def test_calibration_visualization_and_perspective_warp(tmp_path):
    result = make_calibration()
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    road = Polygon("road_roi", ((0, 0), (200, 0), (200, 100), (0, 100)), CoordinateSpace.IMAGE_PIXELS)
    overlay = draw_calibration_overlay(frame, result, [road], grid_spacing_m=2)
    assert overlay.shape == frame.shape
    assert np.any(overlay != frame)
    saved = save_calibration_visualization(frame, tmp_path / "overlay.png", result, [road])
    assert saved.is_file() and saved.stat().st_size > 0
    warped = warp_to_ground_plane(frame, result, (-5, 0, 15, 10), pixels_per_meter=10)
    assert warped.shape[:2] == (100, 200)


def test_detection_recall_has_numerator_denominator_and_provenance_bins():
    gt = [
        GroundTruthRecord(0, "car", (0, 0, 10, 10), 30.0, AnnotationDistanceSource.MEASURED),
        GroundTruthRecord(0, "car", (20, 0, 30, 10), 30.0, AnnotationDistanceSource.APPROXIMATE),
        GroundTruthRecord(1, "person", (0, 0, 10, 10)),
    ]
    pred = [
        DetectionRecord(0, "car", (0, 0, 10, 10), 0.9),
        DetectionRecord(0, "car", (40, 0, 50, 10), 0.3),  # false detection, retained in confidence stats
    ]
    result = evaluate_detection_recall(gt, pred, distance_bins=[DistanceBin(30, 5)])
    assert result["per_class"]["car"]["numerator_true_positives"] == 1
    assert result["per_class"]["car"]["denominator_annotated_visible_instances"] == 2
    assert result["per_class"]["car"]["recall"] == pytest.approx(0.5)
    assert result["per_class"]["person"]["numerator_true_positives"] == 0
    assert result["per_class"]["person"]["denominator_annotated_visible_instances"] == 1
    assert result["per_class"]["person"]["recall"] == 0.0
    assert result["per_class_confidence"]["car"]["all_sampled_detections"]["count"] == 2
    assert result["per_class_confidence"]["car"]["matched_detections"]["count"] == 1
    assert result["per_class_confidence"]["car"]["unmatched_detections"]["count"] == 1
    assert result["per_class_confidence"]["car"]["missed_ground_truth_instances"] == 1
    measured = next(row for row in result["distance_recall"] if row["class_name"] == "car" and row["distance_source"] == "measured")
    approximate = next(row for row in result["distance_recall"] if row["class_name"] == "car" and row["distance_source"] == "approximate")
    assert measured["denominator_annotated_visible_instances"] == 1
    assert measured["numerator_true_positives"] == 1
    assert approximate["denominator_annotated_visible_instances"] == 1
    assert approximate["numerator_true_positives"] == 0


def test_empty_distance_bins_remain_null_with_zero_denominator():
    gt = [GroundTruthRecord(0, "truck", (0, 0, 10, 10), 30.0, AnnotationDistanceSource.MEASURED)]
    result = evaluate_detection_recall(gt, [], distance_bins=[DistanceBin(50, 5)])
    row = result["distance_recall"][0]
    assert row["status"] == "empty_bin"
    assert row["denominator_annotated_visible_instances"] == 0
    assert row["recall"] is None


def test_tracking_continuity_switches_and_fragmentation_need_ground_truth_ids():
    gt = [
        GroundTruthRecord(0, "motorcycle", (0, 0, 10, 10), track_id="gt-1"),
        GroundTruthRecord(1, "motorcycle", (0, 0, 10, 10), track_id="gt-1"),
        GroundTruthRecord(2, "motorcycle", (0, 0, 10, 10), track_id="gt-1"),
    ]
    tracked = [
        DetectionRecord(0, "motorcycle", (0, 0, 10, 10), 0.9, track_id=5),
        DetectionRecord(1, "motorcycle", (0, 0, 10, 10), 0.9, track_id=5),
        DetectionRecord(2, "motorcycle", (0, 0, 10, 10), 0.9, track_id=8),
    ]
    result = evaluate_tracking_continuity(gt, tracked)
    row = result["per_class"]["motorcycle"]
    assert row["continuity"]["numerator_same_tracker_id_pairs"] == 1
    assert row["continuity"]["denominator_eligible_annotated_observation_pairs"] == 2
    assert row["id_switches"]["numerator_id_changes"] == 1
    assert row["fragmentation"]["numerator_extra_tracker_id_segments"] == 1
    unavailable = evaluate_tracking_continuity(
        [GroundTruthRecord(0, "car", (0, 0, 10, 10))], tracked
    )
    assert unavailable["status"] == "no_ground_truth_track_annotations"
