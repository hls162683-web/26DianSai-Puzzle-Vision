import cv2
import numpy as np

from piece_vision.coordinate_types import (
    A4PlaneMapping,
    CameraIntrinsics,
    CoordinateCalibration,
)
from piece_vision.runtime.action_localizer import ActionLocalizer


BOARD_CORNERS = np.array(
    [[100.0, 100.0], [540.0, 100.0], [540.0, 400.0], [100.0, 400.0]],
    dtype=np.float64,
)
A4_CORNERS = np.array(
    [[0.0, 0.0], [297.0, 0.0], [297.0, 210.0], [0.0, 210.0]],
    dtype=np.float64,
)


def make_calibration() -> CoordinateCalibration:
    intrinsics = CameraIntrinsics(
        image_size_px=(640, 480),
        camera_matrix=np.array(
            [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        ),
        dist_coeffs=np.zeros(5),
        pattern_size=(7, 7),
        spacing_mm=25.0,
        rms_px=0.1,
        mean_reprojection_error_px=0.1,
        per_image_errors_px=np.array([0.1]),
        valid_image_count=1,
    )
    homography = cv2.getPerspectiveTransform(
        BOARD_CORNERS.astype(np.float32),
        A4_CORNERS.astype(np.float32),
    )
    mapping = A4PlaneMapping(
        image_size_px=(640, 480),
        board_size_mm=(297.0, 210.0),
        homography=homography,
        raw_image_corners_px=BOARD_CORNERS,
        undistorted_image_corners_px=BOARD_CORNERS,
        board_corners_mm=A4_CORNERS,
        camera_pose_name="highest_center",
        source_point_domain="undistorted_pixel",
        frame_id="a4_landscape_top_left_mm",
    )
    return CoordinateCalibration(intrinsics, mapping)


def make_reference_frame() -> np.ndarray:
    frame = np.full((480, 640, 3), 185, dtype=np.uint8)
    cv2.rectangle(frame, (100, 100), (540, 400), (28, 28, 28), -1)
    cv2.line(frame, (320, 100), (320, 400), (0, 230, 255), 9)
    cv2.line(frame, (0, 63), (639, 63), (115, 115, 115), 3)
    cv2.line(frame, (72, 0), (72, 479), (150, 150, 150), 2)
    cv2.circle(frame, (92, 92), 5, (230, 230, 230), -1)
    cv2.circle(frame, (548, 92), 5, (100, 100, 100), -1)
    return frame


def translate(frame: np.ndarray, dx: float, dy: float) -> np.ndarray:
    matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(
        frame,
        matrix,
        (frame.shape[1], frame.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )


def test_identity_frame_keeps_initial_camera_origin():
    frame = make_reference_frame()
    localizer = ActionLocalizer()
    reference = localizer.freeze(frame, make_calibration(), 148.5)

    result = localizer.localize(reference, frame, frame_id=11)

    assert result.success
    assert np.allclose(result.translation_px, (0.0, 0.0), atol=0.35)
    assert np.allclose(result.camera_origin_yellow_mm, (0.0, 98.0), atol=0.35)
    assert result.frame_id == 11
    assert len(result.anchor_matches) == 3


def test_signed_image_translation_maps_current_principal_point_through_homography():
    frame = make_reference_frame()
    localizer = ActionLocalizer()
    calibration = make_calibration()
    reference = localizer.freeze(frame, calibration, 148.5)

    result = localizer.localize(
        reference,
        translate(frame, 10.0, -6.0),
    )

    expected_a4 = cv2.perspectiveTransform(
        np.array([[[310.0, 246.0]]], dtype=np.float32),
        calibration.plane_mapping.homography,
    )[0, 0]
    assert result.success
    assert np.allclose(result.translation_px, (10.0, -6.0), atol=0.55)
    assert np.allclose(
        result.camera_origin_yellow_mm,
        (expected_a4[0] - 148.5, expected_a4[1]),
        atol=0.4,
    )


def test_one_occluded_anchor_still_localizes_from_other_two():
    frame = make_reference_frame()
    localizer = ActionLocalizer()
    reference = localizer.freeze(frame, make_calibration(), 148.5)
    current = translate(frame, -8.0, 5.0)
    cv2.rectangle(current, (275, 70), (365, 145), (255, 255, 255), -1)

    result = localizer.localize(reference, current)

    assert result.success
    assert np.allclose(result.translation_px, (-8.0, 5.0), atol=0.75)
    assert sum(match.accepted for match in result.anchor_matches) >= 2


def test_lower_white_occlusion_does_not_change_upper_anchor_result():
    frame = make_reference_frame()
    localizer = ActionLocalizer()
    reference = localizer.freeze(frame, make_calibration(), 148.5)
    current = translate(frame, 7.0, 4.0)
    cv2.rectangle(current, (170, 220), (510, 479), (255, 255, 255), -1)

    result = localizer.localize(reference, current)

    assert result.success
    assert np.allclose(result.translation_px, (7.0, 4.0), atol=0.75)


def test_conflicting_anchor_translations_fail_instead_of_returning_wrong_origin():
    frame = make_reference_frame()
    localizer = ActionLocalizer()
    reference = localizer.freeze(frame, make_calibration(), 148.5)
    current = frame.copy()
    for center, shift in zip(
        ((100, 100), (320, 100), (540, 100)),
        ((12, 0), (-12, 0), (0, 12)),
    ):
        x, y = center
        dx, dy = shift
        patch = frame[y - 28 : y + 29, x - 28 : x + 29].copy()
        cv2.rectangle(current, (x - 35, y - 35), (x + 35, y + 35), (28, 28, 28), -1)
        current[
            y + dy - 28 : y + dy + 29,
            x + dx - 28 : x + dx + 29,
        ] = patch

    result = localizer.localize(reference, current)

    assert not result.success
    assert result.camera_origin_yellow_mm is None
    assert result.failure_reason == "anchor_translation_disagreement"
