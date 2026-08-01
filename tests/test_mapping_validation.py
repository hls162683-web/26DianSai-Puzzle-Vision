"""Tests for independent A4 millimeter mapping acceptance."""

import json

import cv2
import numpy as np
import pytest

from calibration import validate_mapping
from calibration.validate_mapping import evaluate_mapping
from piece_vision import (
    A4PlaneMapping,
    CameraIntrinsics,
    CoordinateCalibration,
    CoordinateMapper,
    CoordinateMappingResult,
    load_coordinate_calibration,
)
from piece_vision.calibration_io import (
    save_a4_plane_mapping,
    save_camera_intrinsics,
)


def make_calibration():
    intrinsics = CameraIntrinsics(
        image_size_px=(640, 480),
        camera_matrix=np.array(
            [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
        ),
        dist_coeffs=np.zeros(5),
        pattern_size=(7, 7),
        spacing_mm=25.0,
        rms_px=0.4,
        mean_reprojection_error_px=0.3,
        per_image_errors_px=np.full(15, 0.3),
        valid_image_count=15,
    )
    plane_mapping = A4PlaneMapping(
        image_size_px=(640, 480),
        board_size_mm=(297.0, 210.0),
        homography=np.eye(3),
        raw_image_corners_px=np.array(
            [[0.0, 0.0], [297.0, 0.0], [297.0, 210.0], [0.0, 210.0]]
        ),
        undistorted_image_corners_px=np.array(
            [[0.0, 0.0], [297.0, 0.0], [297.0, 210.0], [0.0, 210.0]]
        ),
        board_corners_mm=np.array(
            [[0.0, 0.0], [297.0, 0.0], [297.0, 210.0], [0.0, 210.0]]
        ),
        camera_pose_name="highest_center",
        source_point_domain="undistorted_pixel",
        frame_id="a4_landscape_top_left_mm",
    )
    return CoordinateCalibration(
        intrinsics=intrinsics,
        plane_mapping=plane_mapping,
    )


def validation_points():
    return np.array(
        [
            [30.0, 30.0],
            [267.0, 30.0],
            [148.5, 105.0],
            [30.0, 180.0],
            [267.0, 180.0],
        ]
    )


def write_calibration_files(tmp_path):
    calibration = make_calibration()
    intrinsics_path = tmp_path / "camera_intrinsics.yaml"
    mapping_path = tmp_path / "a4_highest_center.yaml"
    save_camera_intrinsics(intrinsics_path, calibration.intrinsics)
    save_a4_plane_mapping(mapping_path, calibration.plane_mapping)
    return intrinsics_path, mapping_path


def write_known_points(path, points):
    path.write_text(
        json.dumps(
            {
                "frame_id": "a4_landscape_top_left_mm",
                "points_mm": np.asarray(points).tolist(),
            }
        ),
        encoding="utf-8",
    )


def test_evaluate_mapping_reports_signed_and_euclidean_errors():
    raw_points = validation_points()
    expected_points = raw_points.copy()
    expected_points[0] -= np.array([3.0, 4.0])

    report = evaluate_mapping(
        raw_points,
        expected_points,
        calibration=make_calibration(),
    )

    np.testing.assert_allclose(report.mapped_points_mm, raw_points, atol=1e-9)
    np.testing.assert_allclose(
        report.errors_xy_mm,
        [[3.0, 4.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        atol=1e-9,
    )
    np.testing.assert_allclose(
        report.distance_errors_mm,
        [5.0, 0.0, 0.0, 0.0, 0.0],
        atol=1e-9,
    )
    assert report.mean_distance_error_mm == pytest.approx(1.0)
    assert report.max_distance_error_mm == pytest.approx(5.0)
    assert not report.passed


def test_evaluate_mapping_accepts_exact_thresholds_and_copies_arrays():
    raw_points = validation_points()
    errors = np.array(
        [[2.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.0]]
    )
    expected_points = raw_points - errors

    report = evaluate_mapping(
        raw_points,
        expected_points,
        calibration=make_calibration(),
    )
    expected_points[:] = 0.0

    assert report.mean_distance_error_mm == pytest.approx(1.0)
    assert report.max_distance_error_mm == pytest.approx(2.0)
    assert report.passed
    for array in (
        report.expected_points_mm,
        report.mapped_points_mm,
        report.errors_xy_mm,
        report.distance_errors_mm,
    ):
        assert not array.flags.writeable


@pytest.mark.parametrize(
    ("raw_points", "expected_points"),
    [
        (np.zeros((4, 2)), np.zeros((4, 2))),
        (np.zeros((5, 2)), np.zeros((6, 2))),
        (np.zeros((5, 1)), np.zeros((5, 1))),
        (np.full((5, 2), np.nan), np.zeros((5, 2))),
        (np.zeros((5, 2)), np.full((5, 2), np.inf)),
    ],
)
def test_evaluate_mapping_rejects_invalid_validation_points(
    raw_points,
    expected_points,
):
    with pytest.raises(ValueError, match="invalid_validation_points"):
        evaluate_mapping(
            raw_points,
            expected_points,
            calibration=make_calibration(),
        )


def test_validator_cli_writes_passing_report(tmp_path):
    image_path = tmp_path / "a4_validation.jpg"
    known_path = tmp_path / "validation_points.yaml"
    output_path = tmp_path / "artifacts" / "mapping_validation.json"
    intrinsics_path, mapping_path = write_calibration_files(tmp_path)
    points = validation_points()
    cv2.imwrite(str(image_path), np.zeros((480, 640, 3), dtype=np.uint8))
    write_known_points(known_path, points)

    exit_code = validate_mapping.main(
        [
            "--image",
            str(image_path),
            "--intrinsics",
            str(intrinsics_path),
            "--plane-mapping",
            str(mapping_path),
            "--known-points",
            str(known_path),
            "--output",
            str(output_path),
        ],
        point_collector=lambda *args, **kwargs: points,
    )

    assert exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["frame_id"] == "a4_landscape_top_left_mm"
    assert payload["mean_distance_error_mm"] == pytest.approx(0.0)
    assert payload["max_distance_error_mm"] == pytest.approx(0.0)
    assert payload["passed"] is True


def test_validator_cli_writes_failed_report_and_returns_three(tmp_path):
    image_path = tmp_path / "a4_validation.jpg"
    known_path = tmp_path / "validation_points.yaml"
    output_path = tmp_path / "mapping_validation.json"
    intrinsics_path, mapping_path = write_calibration_files(tmp_path)
    raw_points = validation_points()
    expected_points = raw_points - np.array([3.0, 0.0])
    cv2.imwrite(str(image_path), np.zeros((480, 640, 3), dtype=np.uint8))
    write_known_points(known_path, expected_points)

    exit_code = validate_mapping.main(
        [
            "--image",
            str(image_path),
            "--intrinsics",
            str(intrinsics_path),
            "--plane-mapping",
            str(mapping_path),
            "--known-points",
            str(known_path),
            "--output",
            str(output_path),
        ],
        point_collector=lambda *args, **kwargs: raw_points,
    )

    assert exit_code == 3
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["passed"] is False
    assert payload["mean_distance_error_mm"] == pytest.approx(3.0)
    assert payload["max_distance_error_mm"] == pytest.approx(3.0)


def test_validator_cli_rejects_fewer_than_five_known_points(tmp_path):
    image_path = tmp_path / "a4_validation.jpg"
    known_path = tmp_path / "validation_points.yaml"
    output_path = tmp_path / "mapping_validation.json"
    intrinsics_path, mapping_path = write_calibration_files(tmp_path)
    cv2.imwrite(str(image_path), np.zeros((480, 640, 3), dtype=np.uint8))
    write_known_points(known_path, validation_points()[:4])

    exit_code = validate_mapping.main(
        [
            "--image",
            str(image_path),
            "--intrinsics",
            str(intrinsics_path),
            "--plane-mapping",
            str(mapping_path),
            "--known-points",
            str(known_path),
            "--output",
            str(output_path),
        ],
        point_collector=lambda *args, **kwargs: pytest.fail(
            "collector must not run"
        ),
    )

    assert exit_code == 2
    assert not output_path.exists()


def test_validator_cli_cancel_does_not_create_report(tmp_path):
    image_path = tmp_path / "a4_validation.jpg"
    known_path = tmp_path / "validation_points.yaml"
    output_path = tmp_path / "mapping_validation.json"
    intrinsics_path, mapping_path = write_calibration_files(tmp_path)
    cv2.imwrite(str(image_path), np.zeros((480, 640, 3), dtype=np.uint8))
    write_known_points(known_path, validation_points())

    exit_code = validate_mapping.main(
        [
            "--image",
            str(image_path),
            "--intrinsics",
            str(intrinsics_path),
            "--plane-mapping",
            str(mapping_path),
            "--known-points",
            str(known_path),
            "--output",
            str(output_path),
        ],
        point_collector=lambda *args, **kwargs: None,
    )

    assert exit_code == 3
    assert not output_path.exists()


def test_coordinate_mapping_public_api_is_available():
    calibration = make_calibration()

    assert isinstance(CoordinateMapper(), CoordinateMapper)
    assert isinstance(calibration, CoordinateCalibration)
    assert CameraIntrinsics is type(calibration.intrinsics)
    assert A4PlaneMapping is type(calibration.plane_mapping)
    assert CoordinateMappingResult.__name__ == "CoordinateMappingResult"
    assert callable(load_coordinate_calibration)
