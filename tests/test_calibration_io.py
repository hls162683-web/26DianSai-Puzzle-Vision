"""Behavioral tests for the two versioned calibration files."""

import json

import numpy as np
import pytest

from piece_vision.calibration_io import (
    load_a4_plane_mapping,
    load_camera_intrinsics,
    load_coordinate_calibration,
    save_a4_plane_mapping,
    save_camera_intrinsics,
)
from piece_vision.coordinate_types import (
    A4PlaneMapping,
    CameraIntrinsics,
    CoordinateCalibration,
)


def make_intrinsics():
    return CameraIntrinsics(
        image_size_px=(640, 480),
        camera_matrix=np.array(
            [[510.0, 0.0, 319.5], [0.0, 512.0, 239.5], [0.0, 0.0, 1.0]]
        ),
        dist_coeffs=np.array([0.1, -0.02, 0.001, -0.002, 0.003]),
        pattern_size=(7, 7),
        spacing_mm=25.0,
        rms_px=0.48,
        mean_reprojection_error_px=0.32,
        per_image_errors_px=np.array([0.30, 0.34]),
        valid_image_count=2,
    )


def make_plane_mapping():
    return A4PlaneMapping(
        image_size_px=(640, 480),
        board_size_mm=(297.0, 210.0),
        homography=np.array(
            [[0.48, 0.01, -8.0], [0.0, 0.47, -12.0], [0.0001, 0.0, 1.0]]
        ),
        raw_image_corners_px=np.array(
            [[20.0, 30.0], [620.0, 25.0], [615.0, 455.0], [25.0, 460.0]]
        ),
        undistorted_image_corners_px=np.array(
            [[21.0, 31.0], [619.0, 26.0], [614.0, 454.0], [26.0, 459.0]]
        ),
        board_corners_mm=np.array(
            [[0.0, 0.0], [297.0, 0.0], [297.0, 210.0], [0.0, 210.0]]
        ),
        camera_pose_name="highest_center",
        source_point_domain="undistorted_pixel",
        frame_id="a4_landscape_top_left_mm",
    )


def assert_intrinsics_equal(actual, expected):
    assert actual.image_size_px == expected.image_size_px
    assert actual.pattern_size == expected.pattern_size
    assert actual.spacing_mm == expected.spacing_mm
    assert actual.rms_px == expected.rms_px
    assert (
        actual.mean_reprojection_error_px
        == expected.mean_reprojection_error_px
    )
    assert actual.valid_image_count == expected.valid_image_count
    np.testing.assert_allclose(actual.camera_matrix, expected.camera_matrix)
    np.testing.assert_allclose(actual.dist_coeffs, expected.dist_coeffs)
    np.testing.assert_allclose(
        actual.per_image_errors_px,
        expected.per_image_errors_px,
    )


def assert_plane_mapping_equal(actual, expected):
    assert actual.image_size_px == expected.image_size_px
    assert actual.board_size_mm == expected.board_size_mm
    assert actual.camera_pose_name == expected.camera_pose_name
    assert actual.source_point_domain == expected.source_point_domain
    assert actual.frame_id == expected.frame_id
    np.testing.assert_allclose(actual.homography, expected.homography)
    np.testing.assert_allclose(
        actual.raw_image_corners_px,
        expected.raw_image_corners_px,
    )
    np.testing.assert_allclose(
        actual.undistorted_image_corners_px,
        expected.undistorted_image_corners_px,
    )
    np.testing.assert_allclose(
        actual.board_corners_mm,
        expected.board_corners_mm,
    )


def test_camera_intrinsics_round_trip_uses_versioned_json_compatible_yaml(tmp_path):
    path = tmp_path / "nested" / "camera_intrinsics.yaml"
    expected = make_intrinsics()

    save_camera_intrinsics(path, expected)
    payload = json.loads(path.read_text(encoding="utf-8"))
    actual = load_camera_intrinsics(path)

    assert payload == {
        "schema_version": 1,
        "kind": "camera_intrinsics",
        "image_size_px": [640, 480],
        "circle_grid": {
            "type": "symmetric",
            "pattern_size": [7, 7],
            "spacing_mm": 25.0,
        },
        "camera_matrix": expected.camera_matrix.tolist(),
        "dist_coeffs": expected.dist_coeffs.tolist(),
        "quality": {
            "valid_image_count": 2,
            "rms_px": 0.48,
            "mean_reprojection_error_px": 0.32,
            "per_image_errors_px": [0.3, 0.34],
        },
    }
    assert path.read_text(encoding="utf-8").endswith("\n")
    assert_intrinsics_equal(actual, expected)


def test_a4_plane_mapping_round_trip_uses_fixed_corner_order(tmp_path):
    path = tmp_path / "a4_highest_center.yaml"
    expected = make_plane_mapping()

    save_a4_plane_mapping(path, expected)
    payload = json.loads(path.read_text(encoding="utf-8"))
    actual = load_a4_plane_mapping(path)

    assert payload["schema_version"] == 1
    assert payload["kind"] == "a4_plane_mapping"
    assert payload["corner_order"] == [
        "top_left",
        "top_right",
        "bottom_right",
        "bottom_left",
    ]
    assert payload["camera_pose_name"] == "highest_center"
    assert payload["frame_id"] == "a4_landscape_top_left_mm"
    assert payload["source_point_domain"] == "undistorted_pixel"
    assert payload["image_size_px"] == [640, 480]
    assert payload["board_size_mm"] == [297.0, 210.0]
    assert_plane_mapping_equal(actual, expected)


def test_load_coordinate_calibration_combines_both_valid_files(tmp_path):
    intrinsics_path = tmp_path / "camera_intrinsics.yaml"
    mapping_path = tmp_path / "a4_highest_center.yaml"
    save_camera_intrinsics(intrinsics_path, make_intrinsics())
    save_a4_plane_mapping(mapping_path, make_plane_mapping())

    calibration = load_coordinate_calibration(intrinsics_path, mapping_path)

    assert isinstance(calibration, CoordinateCalibration)
    assert calibration.intrinsics.image_size_px == (640, 480)
    assert calibration.plane_mapping.image_size_px == (640, 480)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ("not-json", "invalid_json"),
        ([], "invalid_root"),
        ({"schema_version": 2, "kind": "camera_intrinsics"}, "schema_version"),
        ({"schema_version": 1, "kind": "wrong"}, "kind"),
        (
            {
                "schema_version": 1,
                "kind": "camera_intrinsics",
                "image_size_px": [640, 480],
            },
            "circle_grid",
        ),
    ],
)
def test_camera_loader_rejects_malformed_files(tmp_path, payload, message):
    path = tmp_path / "camera_intrinsics.yaml"
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=rf"camera_intrinsics\.yaml.*{message}"):
        load_camera_intrinsics(path)


def test_camera_loader_reports_missing_file_path(tmp_path):
    path = tmp_path / "missing.yaml"

    with pytest.raises(ValueError, match=r"missing\.yaml.*file_not_found"):
        load_camera_intrinsics(path)


def test_camera_loader_tolerates_unrelated_metadata(tmp_path):
    path = tmp_path / "camera_intrinsics.yaml"
    save_camera_intrinsics(path, make_intrinsics())
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["operator_note"] = "accepted on final Raspberry Pi"
    path.write_text(json.dumps(payload), encoding="utf-8")

    actual = load_camera_intrinsics(path)

    assert_intrinsics_equal(actual, make_intrinsics())


def test_camera_loader_reports_nested_invalid_field(tmp_path):
    path = tmp_path / "camera_intrinsics.yaml"
    save_camera_intrinsics(path, make_intrinsics())
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["camera_matrix"] = [[1.0, 0.0], [0.0, 1.0]]
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(
        ValueError,
        match=r"camera_intrinsics\.yaml.*invalid_camera_matrix",
    ):
        load_camera_intrinsics(path)


def test_plane_loader_rejects_wrong_corner_order(tmp_path):
    path = tmp_path / "a4_highest_center.yaml"
    save_a4_plane_mapping(path, make_plane_mapping())
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["corner_order"] = [
        "top_left",
        "bottom_left",
        "bottom_right",
        "top_right",
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(
        ValueError,
        match=r"a4_highest_center\.yaml.*corner_order",
    ):
        load_a4_plane_mapping(path)
