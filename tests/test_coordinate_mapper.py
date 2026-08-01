"""Tests for the stateless raw-pixel to A4-millimeter mapper."""

import cv2
import numpy as np
import pytest

from piece_vision.coordinate_mapper import CoordinateMapper
from piece_vision.coordinate_types import (
    A4PlaneMapping,
    CameraIntrinsics,
    CoordinateCalibration,
)
from piece_vision.types import PieceObservation


def make_calibration(*, dist_coeffs=None, homography=None):
    intrinsics = CameraIntrinsics(
        image_size_px=(640, 480),
        camera_matrix=np.array(
            [[500.0, 0.0, 320.0], [0.0, 505.0, 240.0], [0.0, 0.0, 1.0]]
        ),
        dist_coeffs=(
            np.zeros(5) if dist_coeffs is None else np.asarray(dist_coeffs)
        ),
        pattern_size=(7, 7),
        spacing_mm=25.0,
        rms_px=0.4,
        mean_reprojection_error_px=0.3,
        per_image_errors_px=np.array([0.3]),
        valid_image_count=1,
    )
    mapping = A4PlaneMapping(
        image_size_px=(640, 480),
        board_size_mm=(297.0, 210.0),
        homography=(
            np.diag([0.4, 0.4, 1.0])
            if homography is None
            else np.asarray(homography)
        ),
        raw_image_corners_px=np.array(
            [[0.0, 0.0], [639.0, 0.0], [639.0, 479.0], [0.0, 479.0]]
        ),
        undistorted_image_corners_px=np.array(
            [[0.0, 0.0], [639.0, 0.0], [639.0, 479.0], [0.0, 479.0]]
        ),
        board_corners_mm=np.array(
            [[0.0, 0.0], [297.0, 0.0], [297.0, 210.0], [0.0, 210.0]]
        ),
        camera_pose_name="highest_center",
        source_point_domain="undistorted_pixel",
        frame_id="a4_landscape_top_left_mm",
    )
    return CoordinateCalibration(intrinsics=intrinsics, plane_mapping=mapping)


def make_piece(
    *,
    instance_id=1,
    vertices_px=None,
    centroid_px=(999.0, 999.0),
    grip_point_px=(120.0, 120.0),
):
    vertices = np.array(
        [[100.0, 100.0], [200.0, 100.0], [100.0, 200.0]]
        if vertices_px is None
        else vertices_px,
        dtype=np.float64,
    )
    return PieceObservation(
        instance_id=instance_id,
        contour=vertices.astype(np.int32).reshape(-1, 1, 2),
        vertices_px=vertices,
        centroid_px=centroid_px,
        grip_point_px=grip_point_px,
        grip_clearance_px=10.0,
        area_px2=5000.0,
        perimeter_px=341.42,
    )


def test_map_points_applies_undistortion_before_homography():
    calibration = make_calibration(
        dist_coeffs=[0.12, -0.04, 0.001, -0.002, 0.01],
        homography=[
            [0.45, 0.01, -5.0],
            [0.02, 0.43, -8.0],
            [0.0001, -0.0002, 1.0],
        ],
    )
    raw = np.array([[100.0, 120.0], [500.0, 350.0]], dtype=np.float64)
    expected_undistorted = cv2.undistortPoints(
        raw.reshape(-1, 1, 2),
        calibration.intrinsics.camera_matrix,
        calibration.intrinsics.dist_coeffs,
        P=calibration.intrinsics.camera_matrix,
    )
    expected_mm = cv2.perspectiveTransform(
        expected_undistorted,
        calibration.plane_mapping.homography,
    ).reshape(-1, 2)

    actual = CoordinateMapper().map_points(raw, calibration=calibration)

    np.testing.assert_allclose(actual, expected_mm, rtol=0.0, atol=1e-9)
    direct_raw_transform = cv2.perspectiveTransform(
        raw.reshape(-1, 1, 2),
        calibration.plane_mapping.homography,
    ).reshape(-1, 2)
    assert not np.allclose(actual, direct_raw_transform)


def test_map_points_preserves_order_shape_and_input():
    calibration = make_calibration()
    source = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    before = source.copy()

    actual = CoordinateMapper().map_points(source, calibration=calibration)

    np.testing.assert_allclose(actual, [[4.0, 8.0], [12.0, 16.0]], atol=1e-9)
    assert actual.shape == (2, 2)
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(source, before)


def test_map_points_accepts_empty_batch():
    actual = CoordinateMapper().map_points(
        np.empty((0, 2)),
        calibration=make_calibration(),
    )

    assert actual.shape == (0, 2)
    assert actual.dtype == np.float64


def test_map_points_does_not_apply_a4_bounds_policy():
    actual = CoordinateMapper().map_points(
        np.array([[800.0, 600.0]]),
        calibration=make_calibration(),
    )

    np.testing.assert_allclose(actual, [[320.0, 240.0]], atol=1e-9)


@pytest.mark.parametrize(
    "points",
    [
        [1.0, 2.0],
        np.zeros((2, 1)),
        np.zeros((2, 2, 1)),
        [[np.nan, 1.0]],
        "not-points",
    ],
)
def test_map_points_rejects_invalid_input(points):
    with pytest.raises(ValueError, match="point_mapping_failed"):
        CoordinateMapper().map_points(points, calibration=make_calibration())


def test_map_points_normalizes_opencv_failure(monkeypatch):
    def fail_undistortion(*args, **kwargs):
        raise cv2.error("synthetic OpenCV failure")

    monkeypatch.setattr(cv2, "undistortPoints", fail_undistortion)

    with pytest.raises(ValueError, match="point_mapping_failed"):
        CoordinateMapper().map_points(
            np.array([[100.0, 100.0]]),
            calibration=make_calibration(),
        )


def test_map_pieces_uses_mapped_polygon_centroid_as_grip_point():
    piece = make_piece()
    source_vertices = piece.vertices_px.copy()

    result = CoordinateMapper().map_pieces(
        [piece],
        image_size_px=(640, 480),
        calibration=make_calibration(),
    )

    assert result.success
    assert result.failure_reason is None
    observation = result.observations[0]
    assert observation.instance_id == 1
    np.testing.assert_allclose(
        observation.vertices_mm,
        [[40.0, 40.0], [80.0, 40.0], [40.0, 80.0]],
        atol=1e-9,
    )
    assert observation.centroid_mm == pytest.approx(
        (160.0 / 3.0, 160.0 / 3.0)
    )
    assert observation.grip_point_mm == pytest.approx(
        observation.centroid_mm
    )
    assert observation.centroid_mm != piece.centroid_px
    assert observation.frame_id == "a4_landscape_top_left_mm"
    np.testing.assert_array_equal(piece.vertices_px, source_vertices)


def test_map_pieces_preserves_input_sequence_order():
    result = CoordinateMapper().map_pieces(
        [make_piece(instance_id=8), make_piece(instance_id=3)],
        image_size_px=(640, 480),
        calibration=make_calibration(),
    )

    assert [item.instance_id for item in result.observations] == [8, 3]


def test_map_pieces_returns_wrong_image_size_atomically():
    result = CoordinateMapper().map_pieces(
        [make_piece()],
        image_size_px=(1280, 960),
        calibration=make_calibration(),
    )

    assert not result.success
    assert result.observations == []
    assert result.failure_reason == "wrong_image_size"


def test_map_pieces_rejects_any_point_outside_a4():
    result = CoordinateMapper().map_pieces(
        [
            make_piece(
                vertices_px=[[600.0, 100.0], [639.0, 100.0], [600.0, 200.0]],
                grip_point_px=(610.0, 120.0),
            )
        ],
        image_size_px=(640, 480),
        calibration=make_calibration(homography=np.diag([0.5, 0.5, 1.0])),
    )

    assert not result.success
    assert result.observations == []
    assert result.failure_reason == "mapped_point_outside_a4"


def test_map_pieces_ignores_legacy_pixel_grip_outside_mapped_piece():
    result = CoordinateMapper().map_pieces(
        [make_piece(grip_point_px=(250.0, 250.0))],
        image_size_px=(640, 480),
        calibration=make_calibration(),
    )

    assert result.success
    assert result.observations[0].grip_point_mm == pytest.approx(
        result.observations[0].centroid_mm
    )


def test_map_pieces_uses_centroid_for_every_piece_regardless_of_legacy_grip():
    result = CoordinateMapper().map_pieces(
        [
            make_piece(instance_id=1),
            make_piece(instance_id=2, grip_point_px=(250.0, 250.0)),
        ],
        image_size_px=(640, 480),
        calibration=make_calibration(),
    )

    assert result.success
    assert [item.instance_id for item in result.observations] == [1, 2]
    assert all(
        item.grip_point_mm == pytest.approx(item.centroid_mm)
        for item in result.observations
    )


def test_map_pieces_uses_an_internal_fallback_when_concave_centroid_is_outside():
    piece = make_piece(
        vertices_px=[
            [100.0, 100.0],
            [250.0, 100.0],
            [250.0, 150.0],
            [150.0, 150.0],
            [150.0, 200.0],
            [250.0, 200.0],
            [250.0, 250.0],
            [100.0, 250.0],
        ],
        grip_point_px=(167.85714285714286, 175.0),
    )

    result = CoordinateMapper().map_pieces(
        [piece],
        image_size_px=(640, 480),
        calibration=make_calibration(),
    )

    assert result.success
    observation = result.observations[0]
    assert cv2.pointPolygonTest(
        observation.vertices_mm.astype(np.float32),
        observation.centroid_mm,
        False,
    ) < 0
    assert cv2.pointPolygonTest(
        observation.vertices_mm.astype(np.float32),
        observation.grip_point_mm,
        False,
    ) >= 0
    assert observation.grip_point_mm != pytest.approx(observation.centroid_mm)


def test_map_pieces_normalizes_point_conversion_failure(monkeypatch):
    mapper = CoordinateMapper()

    def fail_mapping(*args, **kwargs):
        raise ValueError("point_mapping_failed")

    monkeypatch.setattr(mapper, "map_points", fail_mapping)

    result = mapper.map_pieces(
        [make_piece()],
        image_size_px=(640, 480),
        calibration=make_calibration(),
    )

    assert not result.success
    assert result.observations == []
    assert result.failure_reason == "point_mapping_failed"
