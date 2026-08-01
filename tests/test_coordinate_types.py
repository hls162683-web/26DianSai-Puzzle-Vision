"""Contracts for calibration values crossing the pixel-to-A4 boundary."""

import numpy as np
import pytest

from piece_vision.coordinate_types import (
    A4PlaneMapping,
    CameraIntrinsics,
    CoordinateCalibration,
    CoordinateMappingResult,
)
from piece_vision.metric_types import MetricPieceObservation


def make_intrinsics(**overrides):
    values = {
        "image_size_px": (640, 480),
        "camera_matrix": np.array(
            [[500.0, 0.0, 320.0], [0.0, 505.0, 240.0], [0.0, 0.0, 1.0]]
        ),
        "dist_coeffs": np.zeros((1, 5)),
        "pattern_size": (7, 7),
        "spacing_mm": 25.0,
        "rms_px": 0.42,
        "mean_reprojection_error_px": 0.31,
        "per_image_errors_px": np.array([0.28, 0.34]),
        "valid_image_count": 2,
    }
    values.update(overrides)
    return CameraIntrinsics(**values)


def make_plane_mapping(**overrides):
    values = {
        "image_size_px": (640, 480),
        "board_size_mm": (297.0, 210.0),
        "homography": np.array(
            [[0.5, 0.0, -10.0], [0.0, 0.5, -20.0], [0.0, 0.0, 1.0]]
        ),
        "raw_image_corners_px": np.array(
            [[20.0, 40.0], [614.0, 40.0], [614.0, 460.0], [20.0, 460.0]]
        ),
        "undistorted_image_corners_px": np.array(
            [[20.0, 40.0], [614.0, 40.0], [614.0, 460.0], [20.0, 460.0]]
        ),
        "board_corners_mm": np.array(
            [[0.0, 0.0], [297.0, 0.0], [297.0, 210.0], [0.0, 210.0]]
        ),
        "camera_pose_name": "highest_center",
        "source_point_domain": "undistorted_pixel",
        "frame_id": "a4_landscape_top_left_mm",
    }
    values.update(overrides)
    return A4PlaneMapping(**values)


def make_observation(instance_id=1):
    return MetricPieceObservation(
        instance_id=instance_id,
        vertices_mm=np.array([[10.0, 10.0], [20.0, 10.0], [10.0, 20.0]]),
        centroid_mm=(40.0 / 3.0, 40.0 / 3.0),
        grip_point_mm=(12.0, 12.0),
    )


def test_camera_intrinsics_copy_arrays_as_read_only_float64():
    source_matrix = np.eye(3, dtype=np.float32)
    source_distortion = np.zeros((5, 1), dtype=np.float32)
    source_errors = np.array([0.2, 0.3], dtype=np.float32)

    intrinsics = make_intrinsics(
        camera_matrix=source_matrix,
        dist_coeffs=source_distortion,
        per_image_errors_px=source_errors,
    )
    source_matrix[0, 0] = 99.0
    source_distortion[0, 0] = 99.0
    source_errors[0] = 99.0

    assert intrinsics.camera_matrix.dtype == np.float64
    assert intrinsics.camera_matrix[0, 0] == 1.0
    assert intrinsics.dist_coeffs.shape == (5,)
    assert intrinsics.dist_coeffs[0] == 0.0
    assert intrinsics.per_image_errors_px.tolist() == pytest.approx([0.2, 0.3])
    assert not intrinsics.camera_matrix.flags.writeable
    assert not intrinsics.dist_coeffs.flags.writeable
    assert not intrinsics.per_image_errors_px.flags.writeable


def test_plane_mapping_copies_all_arrays_as_read_only_float64():
    source_h = np.eye(3, dtype=np.float32)
    source_raw = np.arange(8, dtype=np.float32).reshape(4, 2)
    source_undistorted = source_raw + 0.25
    source_board = np.array(
        [[0.0, 0.0], [297.0, 0.0], [297.0, 210.0], [0.0, 210.0]]
    )

    mapping = make_plane_mapping(
        homography=source_h,
        raw_image_corners_px=source_raw,
        undistorted_image_corners_px=source_undistorted,
        board_corners_mm=source_board,
    )
    source_h[0, 0] = 99.0
    source_raw[0] = 99.0
    source_undistorted[0] = 99.0
    source_board[0] = 99.0

    assert mapping.homography[0, 0] == 1.0
    assert mapping.raw_image_corners_px[0].tolist() == [0.0, 1.0]
    assert mapping.undistorted_image_corners_px[0].tolist() == [0.25, 1.25]
    assert mapping.board_corners_mm[0].tolist() == [0.0, 0.0]
    for points in (
        mapping.homography,
        mapping.raw_image_corners_px,
        mapping.undistorted_image_corners_px,
        mapping.board_corners_mm,
    ):
        assert points.dtype == np.float64
        assert not points.flags.writeable


@pytest.mark.parametrize(
    ("camera_matrix", "message"),
    [
        (np.eye(2), "invalid_camera_matrix"),
        (np.full((3, 3), np.nan), "invalid_camera_matrix"),
        ("not-a-matrix", "invalid_camera_matrix"),
    ],
)
def test_intrinsics_reject_invalid_camera_matrix(camera_matrix, message):
    with pytest.raises(ValueError, match=message):
        make_intrinsics(camera_matrix=camera_matrix)


@pytest.mark.parametrize(
    "dist_coeffs",
    [
        np.zeros(3),
        np.zeros((2, 2)),
        np.zeros((2, 4)),
        np.full(5, np.inf),
        "not-distortion",
    ],
)
def test_intrinsics_reject_invalid_distortion(dist_coeffs):
    with pytest.raises(ValueError, match="invalid_dist_coeffs"):
        make_intrinsics(dist_coeffs=dist_coeffs)


@pytest.mark.parametrize(
    "homography",
    [
        np.eye(2),
        np.full((3, 3), np.nan),
        np.zeros((3, 3)),
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]),
        "not-a-homography",
    ],
)
def test_plane_mapping_rejects_invalid_homography(homography):
    with pytest.raises(ValueError, match="invalid_homography"):
        make_plane_mapping(homography=homography)


@pytest.mark.parametrize("frame_id", ["", "camera", None])
def test_plane_mapping_rejects_non_a4_frame(frame_id):
    with pytest.raises(ValueError, match="invalid_frame_id"):
        make_plane_mapping(frame_id=frame_id)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("image_size_px", (320, 240), "invalid_image_size_px"),
        ("image_size_px", (640.0, 480), "invalid_image_size_px"),
        ("pattern_size", (6, 7), "invalid_pattern_size"),
        ("spacing_mm", 24.9, "invalid_spacing_mm"),
        ("rms_px", -0.1, "invalid_rms_px"),
        (
            "mean_reprojection_error_px",
            np.nan,
            "invalid_mean_reprojection_error_px",
        ),
        ("per_image_errors_px", [0.2, -0.1], "invalid_per_image_errors_px"),
        ("valid_image_count", 0, "invalid_valid_image_count"),
        ("valid_image_count", 3, "invalid_per_image_errors_px"),
    ],
)
def test_intrinsics_reject_invalid_structural_fields(field, value, message):
    with pytest.raises(ValueError, match=message):
        make_intrinsics(**{field: value})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("image_size_px", (800, 600), "invalid_image_size_px"),
        ("board_size_mm", (210.0, 297.0), "invalid_board_size_mm"),
        ("raw_image_corners_px", np.zeros((3, 2)), "invalid_raw_image_corners_px"),
        (
            "undistorted_image_corners_px",
            np.zeros((4, 3)),
            "invalid_undistorted_image_corners_px",
        ),
        (
            "board_corners_mm",
            np.full((4, 2), np.inf),
            "invalid_board_corners_mm",
        ),
        ("camera_pose_name", "lowest", "invalid_camera_pose_name"),
        ("source_point_domain", "raw_pixel", "invalid_source_point_domain"),
    ],
)
def test_plane_mapping_rejects_invalid_structural_fields(field, value, message):
    with pytest.raises(ValueError, match=message):
        make_plane_mapping(**{field: value})


def test_coordinate_calibration_accepts_matching_fixed_v1_domains():
    calibration = CoordinateCalibration(
        intrinsics=make_intrinsics(),
        plane_mapping=make_plane_mapping(),
    )

    assert calibration.intrinsics.image_size_px == (640, 480)
    assert calibration.plane_mapping.frame_id == "a4_landscape_top_left_mm"


def test_coordinate_calibration_rejects_resolution_mismatch():
    mapping = make_plane_mapping()
    object.__setattr__(mapping, "image_size_px", (320, 240))

    with pytest.raises(ValueError, match="calibration_resolution_mismatch"):
        CoordinateCalibration(
            intrinsics=make_intrinsics(),
            plane_mapping=mapping,
        )


def test_mapping_result_copies_observation_list():
    source = [make_observation()]
    result = CoordinateMappingResult(True, source, None)
    source.clear()

    assert len(result.observations) == 1


@pytest.mark.parametrize(
    "result",
    [
        lambda: CoordinateMappingResult(True, [], "wrong_image_size"),
        lambda: CoordinateMappingResult(False, [make_observation()], "wrong_image_size"),
        lambda: CoordinateMappingResult(False, [], None),
        lambda: CoordinateMappingResult(False, [], ""),
        lambda: CoordinateMappingResult(True, [object()], None),
    ],
)
def test_mapping_result_rejects_inconsistent_states(result):
    with pytest.raises(ValueError):
        result()


def test_mapping_result_accepts_success_and_atomic_failure():
    observation = make_observation()

    success = CoordinateMappingResult(True, [observation], None)
    failure = CoordinateMappingResult(False, [], "wrong_image_size")

    assert success.observations == [observation]
    assert failure.observations == []
    assert failure.failure_reason == "wrong_image_size"
