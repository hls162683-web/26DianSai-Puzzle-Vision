"""Tests for offline 7x7 symmetric-circle camera calibration."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from calibration import calibrate_intrinsics
from calibration.calibrate_intrinsics import (
    build_circle_object_points,
    calibrate_intrinsics_from_observations,
    collect_calibration_observations,
    detect_circle_grid,
    intrinsics_meet_acceptance,
    single_point_rms_px,
)
from piece_vision.calibration_io import load_camera_intrinsics
from piece_vision.coordinate_types import CameraIntrinsics


def make_intrinsics(
    *,
    valid_image_count=15,
    rms_px=0.4,
    mean_reprojection_error_px=0.3,
):
    return CameraIntrinsics(
        image_size_px=(640, 480),
        camera_matrix=np.array(
            [[520.0, 0.0, 320.0], [0.0, 515.0, 240.0], [0.0, 0.0, 1.0]]
        ),
        dist_coeffs=np.zeros(5),
        pattern_size=(7, 7),
        spacing_mm=25.0,
        rms_px=rms_px,
        mean_reprojection_error_px=mean_reprojection_error_px,
        per_image_errors_px=np.full(
            valid_image_count,
            mean_reprojection_error_px,
        ),
        valid_image_count=valid_image_count,
    )


def synthetic_image_points():
    object_points = build_circle_object_points().astype(np.float32)
    camera_matrix = np.array(
        [[520.0, 0.0, 320.0], [0.0, 515.0, 240.0], [0.0, 0.0, 1.0]]
    )
    image_points = []
    for index in range(16):
        rotation = np.array(
            [
                0.04 * (index % 4 - 1.5),
                0.03 * (index // 4 - 1.5),
                0.02 * (index - 7.5),
            ]
        )
        translation = np.array(
            [
                -70.0 + 10.0 * (index % 4),
                -60.0 + 10.0 * (index // 4),
                500.0 + 8.0 * index,
            ]
        )
        projected, _ = cv2.projectPoints(
            object_points,
            rotation,
            translation,
            camera_matrix,
            np.zeros(5),
        )
        image_points.append(projected.astype(np.float32))

    rng = np.random.default_rng(123)
    bad = image_points[-1].reshape(-1, 2)
    bad += rng.normal(0.0, 8.0, size=bad.shape).astype(np.float32)
    return image_points


def test_build_circle_object_points_uses_opencv_column_first_order():
    points = build_circle_object_points()

    assert points.shape == (49, 3)
    assert points.dtype == np.float32
    np.testing.assert_array_equal(points[0], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(points[1], [25.0, 0.0, 0.0])
    np.testing.assert_array_equal(points[7], [0.0, 25.0, 0.0])
    np.testing.assert_array_equal(points[-1], [150.0, 150.0, 0.0])
    assert np.all(points[:, 2] == 0.0)


def test_detect_circle_grid_finds_all_points_in_tracked_board_photo():
    image = cv2.imread(str(Path("calibration") / "标定板.jpg"))
    assert image is not None

    centers = detect_circle_grid(image)

    assert centers is not None
    assert centers.shape == (49, 2)
    assert np.isfinite(centers).all()


@pytest.mark.parametrize(
    "image",
    [
        None,
        np.empty((0, 0, 3), dtype=np.uint8),
        np.zeros((480, 640), dtype=np.uint8),
        np.zeros((480, 640, 4), dtype=np.uint8),
    ],
)
def test_detect_circle_grid_returns_none_for_invalid_image(image):
    assert detect_circle_grid(image) is None


def test_detect_circle_grid_returns_none_for_incomplete_pattern():
    assert (
        detect_circle_grid(np.full((480, 640, 3), 255, dtype=np.uint8))
        is None
    )


def test_single_point_rms_uses_two_dimensional_euclidean_error():
    observed = np.array([[0.0, 0.0], [0.0, 0.0]])
    projected = np.array([[3.0, 4.0], [0.0, 0.0]])

    assert single_point_rms_px(observed, projected) == pytest.approx(
        np.sqrt(12.5)
    )


@pytest.mark.parametrize(
    ("observed", "projected"),
    [
        (np.zeros((2, 2)), np.zeros((3, 2))),
        (np.zeros((2, 1)), np.zeros((2, 1))),
        (np.array([[np.nan, 0.0]]), np.zeros((1, 2))),
    ],
)
def test_single_point_rms_rejects_invalid_points(observed, projected):
    with pytest.raises(ValueError, match="invalid_reprojection_points"):
        single_point_rms_px(observed, projected)


def test_collect_observations_rejects_wrong_size_and_unreadable_files(
    tmp_path,
    monkeypatch,
):
    valid_path = tmp_path / "valid.jpg"
    wrong_size_path = tmp_path / "wrong.png"
    unreadable_path = tmp_path / "broken.jpg"
    cv2.imwrite(str(valid_path), np.zeros((480, 640, 3), dtype=np.uint8))
    cv2.imwrite(str(wrong_size_path), np.zeros((600, 800, 3), dtype=np.uint8))
    unreadable_path.write_text("not an image", encoding="utf-8")
    fake_centers = np.arange(98, dtype=np.float32).reshape(49, 2)
    monkeypatch.setattr(
        calibrate_intrinsics,
        "detect_circle_grid",
        lambda image: fake_centers,
    )

    points, names, rejections = collect_calibration_observations(
        [wrong_size_path, unreadable_path, valid_path]
    )

    assert names == [str(valid_path)]
    assert len(points) == 1
    np.testing.assert_array_equal(points[0], fake_centers.reshape(49, 1, 2))
    assert rejections == [
        (str(wrong_size_path), "wrong_image_size"),
        (str(unreadable_path), "unreadable_image"),
    ]


def test_collect_observations_rejects_incomplete_detection(tmp_path):
    image_path = tmp_path / "blank.jpg"
    cv2.imwrite(str(image_path), np.zeros((480, 640, 3), dtype=np.uint8))

    points, names, rejections = collect_calibration_observations([image_path])

    assert points == []
    assert names == []
    assert rejections == [(str(image_path), "circle_grid_not_found")]


def test_calibration_removes_high_error_image_and_recalibrates():
    image_points = synthetic_image_points()
    names = [f"view_{index:02d}.png" for index in range(len(image_points))]

    intrinsics, rejected_names = calibrate_intrinsics_from_observations(
        image_points,
        image_size_px=(640, 480),
        image_names=names,
    )

    assert rejected_names == ("view_15.png",)
    assert intrinsics.valid_image_count == 15
    assert len(intrinsics.per_image_errors_px) == 15
    assert np.max(intrinsics.per_image_errors_px) <= 1.0
    assert intrinsics.rms_px <= 1.0
    assert intrinsics.mean_reprojection_error_px <= 0.5


def test_calibration_requires_at_least_fifteen_observations():
    points = synthetic_image_points()[:14]

    with pytest.raises(ValueError, match="insufficient_valid_images"):
        calibrate_intrinsics_from_observations(
            points,
            image_size_px=(640, 480),
            image_names=[f"view_{index}.png" for index in range(14)],
        )


@pytest.mark.parametrize(
    ("intrinsics", "accepted"),
    [
        (make_intrinsics(), True),
        (make_intrinsics(valid_image_count=14), False),
        (make_intrinsics(rms_px=1.01), False),
        (make_intrinsics(mean_reprojection_error_px=0.51), False),
    ],
)
def test_intrinsics_acceptance_uses_all_three_quality_gates(
    intrinsics,
    accepted,
):
    assert intrinsics_meet_acceptance(intrinsics) is accepted


def test_main_saves_only_accepted_intrinsics(tmp_path, monkeypatch):
    images_dir = tmp_path / "captures"
    images_dir.mkdir()
    (images_dir / "placeholder.jpg").touch()
    output = tmp_path / "configs" / "camera_intrinsics.yaml"
    accepted = make_intrinsics()
    monkeypatch.setattr(
        calibrate_intrinsics,
        "collect_calibration_observations",
        lambda paths: (
            [np.zeros((49, 1, 2), dtype=np.float32)] * 15,
            [f"view_{index}.png" for index in range(15)],
            [],
        ),
    )
    monkeypatch.setattr(
        calibrate_intrinsics,
        "calibrate_intrinsics_from_observations",
        lambda *args, **kwargs: (accepted, ()),
    )

    exit_code = calibrate_intrinsics.main(
        ["--images-dir", str(images_dir), "--output", str(output)]
    )

    assert exit_code == 0
    loaded = load_camera_intrinsics(output)
    assert loaded.rms_px == accepted.rms_px


def test_main_does_not_save_failed_quality_result(tmp_path, monkeypatch):
    images_dir = tmp_path / "captures"
    images_dir.mkdir()
    (images_dir / "placeholder.jpg").touch()
    output = tmp_path / "camera_intrinsics.yaml"
    poor = make_intrinsics(rms_px=1.01)
    monkeypatch.setattr(
        calibrate_intrinsics,
        "collect_calibration_observations",
        lambda paths: (
            [np.zeros((49, 1, 2), dtype=np.float32)] * 15,
            [f"view_{index}.png" for index in range(15)],
            [],
        ),
    )
    monkeypatch.setattr(
        calibrate_intrinsics,
        "calibrate_intrinsics_from_observations",
        lambda *args, **kwargs: (poor, ()),
    )

    exit_code = calibrate_intrinsics.main(
        ["--images-dir", str(images_dir), "--output", str(output)]
    )

    assert exit_code == 3
    assert not output.exists()


def test_main_returns_quality_failure_when_outliers_leave_too_few_views(
    tmp_path,
    monkeypatch,
):
    images_dir = tmp_path / "captures"
    images_dir.mkdir()
    (images_dir / "placeholder.jpg").touch()
    output = tmp_path / "camera_intrinsics.yaml"
    monkeypatch.setattr(
        calibrate_intrinsics,
        "collect_calibration_observations",
        lambda paths: (
            [np.zeros((49, 1, 2), dtype=np.float32)] * 15,
            [f"view_{index}.png" for index in range(15)],
            [],
        ),
    )
    monkeypatch.setattr(
        calibrate_intrinsics,
        "calibrate_intrinsics_from_observations",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            calibrate_intrinsics.CalibrationQualityError(
                "insufficient_valid_images_after_outlier_rejection"
            )
        ),
    )

    exit_code = calibrate_intrinsics.main(
        ["--images-dir", str(images_dir), "--output", str(output)]
    )

    assert exit_code == 3
    assert not output.exists()


def test_main_returns_input_failure_when_directory_has_no_images(tmp_path):
    output = tmp_path / "camera_intrinsics.yaml"

    exit_code = calibrate_intrinsics.main(
        ["--images-dir", str(tmp_path), "--output", str(output)]
    )

    assert exit_code == 2
    assert not output.exists()
