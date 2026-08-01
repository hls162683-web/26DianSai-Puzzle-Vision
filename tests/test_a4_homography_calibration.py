"""Tests for manually establishing the highest-pose A4 homography."""

import cv2
import numpy as np
import pytest

from calibration import calibrate_a4_homography
from calibration.calibrate_a4_homography import (
    A4_CORNERS_MM,
    compute_a4_plane_mapping,
    validate_clicked_corner_order,
)
from calibration.manual_points import collect_points
from piece_vision.calibration_io import (
    load_a4_plane_mapping,
    save_a4_plane_mapping,
    save_camera_intrinsics,
)
from piece_vision.coordinate_types import CameraIntrinsics


def make_intrinsics(*, dist_coeffs=None):
    return CameraIntrinsics(
        image_size_px=(640, 480),
        camera_matrix=np.array(
            [[520.0, 0.0, 320.0], [0.0, 515.0, 240.0], [0.0, 0.0, 1.0]]
        ),
        dist_coeffs=(
            np.zeros(5) if dist_coeffs is None else np.asarray(dist_coeffs)
        ),
        pattern_size=(7, 7),
        spacing_mm=25.0,
        rms_px=0.4,
        mean_reprojection_error_px=0.3,
        per_image_errors_px=np.full(15, 0.3),
        valid_image_count=15,
    )


def valid_corners():
    return np.array(
        [[50.0, 40.0], [590.0, 35.0], [600.0, 445.0], [45.0, 450.0]]
    )


def test_compute_mapping_undistorts_corners_before_fitting_homography():
    intrinsics = make_intrinsics(
        dist_coeffs=[0.1, -0.03, 0.001, -0.002, 0.005]
    )
    raw_corners = valid_corners()
    expected_undistorted = cv2.undistortPoints(
        raw_corners.reshape(-1, 1, 2),
        intrinsics.camera_matrix,
        intrinsics.dist_coeffs,
        P=intrinsics.camera_matrix,
    ).reshape(-1, 2)

    mapping = compute_a4_plane_mapping(
        raw_corners,
        intrinsics=intrinsics,
    )

    np.testing.assert_allclose(mapping.raw_image_corners_px, raw_corners)
    np.testing.assert_allclose(
        mapping.undistorted_image_corners_px,
        expected_undistorted,
        atol=1e-9,
    )
    mapped_corners = cv2.perspectiveTransform(
        expected_undistorted.reshape(-1, 1, 2),
        mapping.homography,
    ).reshape(-1, 2)
    np.testing.assert_allclose(mapped_corners, A4_CORNERS_MM, atol=1e-4)
    assert mapping.camera_pose_name == "highest_center"
    assert mapping.source_point_domain == "undistorted_pixel"
    assert mapping.frame_id == "a4_landscape_top_left_mm"
    assert mapping.image_size_px == (640, 480)
    assert mapping.board_size_mm == (297.0, 210.0)


def test_computed_mapping_round_trips_through_common_loader(tmp_path):
    path = tmp_path / "a4_highest_center.yaml"
    expected = compute_a4_plane_mapping(
        valid_corners(),
        intrinsics=make_intrinsics(),
    )

    save_a4_plane_mapping(path, expected)
    actual = load_a4_plane_mapping(path)

    np.testing.assert_allclose(actual.homography, expected.homography)
    np.testing.assert_allclose(
        actual.undistorted_image_corners_px,
        expected.undistorted_image_corners_px,
    )


@pytest.mark.parametrize(
    "corners",
    [
        np.zeros((3, 2)),
        np.zeros((5, 2)),
        np.array([[0.0, 0.0], [1.0, 0.0], [1.0, np.nan], [0.0, 1.0]]),
        np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]]),
        np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]]),
        np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 0.5], [0.0, 1.0]]),
    ],
)
def test_validate_corner_order_rejects_invalid_or_mislabeled_geometry(corners):
    with pytest.raises(ValueError, match="invalid_corner_order"):
        validate_clicked_corner_order(corners)


def test_validate_corner_order_accepts_tl_tr_br_bl():
    validate_clicked_corner_order(valid_corners())


def test_validate_corner_order_accepts_camera_rotated_180_degrees():
    physical_tl_tr_br_bl_in_rotated_image = np.array(
        [[600.0, 450.0], [40.0, 450.0], [40.0, 30.0], [600.0, 30.0]]
    )

    validate_clicked_corner_order(physical_tl_tr_br_bl_in_rotated_image)


def test_collect_points_records_four_left_clicks_and_enter(monkeypatch):
    callback_holder = {}
    call_count = 0

    def fake_set_mouse_callback(window_name, callback):
        callback_holder["callback"] = callback

    def fake_wait_key(delay):
        nonlocal call_count
        if call_count < 4:
            x = 10 + call_count * 10
            y = 20 + call_count * 5
            callback_holder["callback"](cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
            call_count += 1
            return 0
        return 13

    monkeypatch.setattr(cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "setMouseCallback", fake_set_mouse_callback)
    monkeypatch.setattr(cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(cv2, "waitKey", fake_wait_key)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *args: None)

    points = collect_points(
        np.zeros((100, 100, 3), dtype=np.uint8),
        labels=("TL", "TR", "BR", "BL"),
        window_name="test",
    )

    np.testing.assert_array_equal(
        points,
        [[10.0, 20.0], [20.0, 25.0], [30.0, 30.0], [40.0, 35.0]],
    )


def test_collect_points_reset_then_escape_returns_none(monkeypatch):
    callback_holder = {}
    keys = iter([ord("r"), 27])

    def fake_set_mouse_callback(window_name, callback):
        callback_holder["callback"] = callback
        callback(cv2.EVENT_LBUTTONDOWN, 10, 20, 0, None)

    monkeypatch.setattr(cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "setMouseCallback", fake_set_mouse_callback)
    monkeypatch.setattr(cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(cv2, "waitKey", lambda delay: next(keys))
    monkeypatch.setattr(cv2, "destroyWindow", lambda *args: None)

    assert (
        collect_points(
            np.zeros((100, 100, 3), dtype=np.uint8),
            labels=("TL", "TR", "BR", "BL"),
            window_name="test",
        )
        is None
    )


def test_main_saves_confirmed_valid_mapping(tmp_path):
    image_path = tmp_path / "a4.jpg"
    intrinsics_path = tmp_path / "camera_intrinsics.yaml"
    output_path = tmp_path / "a4_highest_center.yaml"
    cv2.imwrite(
        str(image_path),
        np.zeros((480, 640, 3), dtype=np.uint8),
    )
    save_camera_intrinsics(intrinsics_path, make_intrinsics())

    exit_code = calibrate_a4_homography.main(
        [
            "--image",
            str(image_path),
            "--intrinsics",
            str(intrinsics_path),
            "--output",
            str(output_path),
        ],
        point_collector=lambda *args, **kwargs: valid_corners(),
    )

    assert exit_code == 0
    mapping = load_a4_plane_mapping(output_path)
    assert mapping.camera_pose_name == "highest_center"


def test_main_returns_cancelled_without_writing(tmp_path):
    image_path = tmp_path / "a4.jpg"
    intrinsics_path = tmp_path / "camera_intrinsics.yaml"
    output_path = tmp_path / "a4_highest_center.yaml"
    cv2.imwrite(
        str(image_path),
        np.zeros((480, 640, 3), dtype=np.uint8),
    )
    save_camera_intrinsics(intrinsics_path, make_intrinsics())

    exit_code = calibrate_a4_homography.main(
        [
            "--image",
            str(image_path),
            "--intrinsics",
            str(intrinsics_path),
            "--output",
            str(output_path),
        ],
        point_collector=lambda *args, **kwargs: None,
    )

    assert exit_code == 3
    assert not output_path.exists()


def test_main_rejects_wrong_image_size_before_clicking(tmp_path):
    image_path = tmp_path / "a4.jpg"
    intrinsics_path = tmp_path / "camera_intrinsics.yaml"
    output_path = tmp_path / "a4_highest_center.yaml"
    cv2.imwrite(
        str(image_path),
        np.zeros((240, 320, 3), dtype=np.uint8),
    )
    save_camera_intrinsics(intrinsics_path, make_intrinsics())
    collector_called = False

    def collector(*args, **kwargs):
        nonlocal collector_called
        collector_called = True
        return valid_corners()

    exit_code = calibrate_a4_homography.main(
        [
            "--image",
            str(image_path),
            "--intrinsics",
            str(intrinsics_path),
            "--output",
            str(output_path),
        ],
        point_collector=collector,
    )

    assert exit_code == 2
    assert not collector_called
    assert not output_path.exists()
