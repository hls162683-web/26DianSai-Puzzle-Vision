import cv2
import numpy as np
import pytest

from piece_vision.coordinate_mapper import CoordinateMapper
from piece_vision.coordinate_types import CameraIntrinsics
from piece_vision.runtime.board_registration import AutomaticA4Registrar


def make_intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        image_size_px=(640, 480),
        camera_matrix=np.array(
            [[510.0, 0.0, 319.5], [0.0, 512.0, 239.5], [0.0, 0.0, 1.0]]
        ),
        dist_coeffs=np.zeros(5),
        pattern_size=(7, 7),
        spacing_mm=25.0,
        rms_px=0.1,
        mean_reprojection_error_px=0.1,
        per_image_errors_px=np.array([0.1]),
        valid_image_count=1,
    )


def make_scene(
    corners: np.ndarray,
    *,
    include_yellow: bool = True,
    yellow_top_fraction: float = 0.5,
    yellow_bottom_fraction: float = 0.5,
) -> np.ndarray:
    frame = np.full((480, 640, 3), 205, dtype=np.uint8)
    polygon = np.rint(corners).astype(np.int32)
    cv2.fillConvexPoly(frame, polygon, (24, 27, 29))
    top_mid = np.rint(
        corners[0]
        + yellow_top_fraction * (corners[1] - corners[0])
    ).astype(int)
    bottom_mid = np.rint(
        corners[3]
        + yellow_bottom_fraction * (corners[2] - corners[3])
    ).astype(int)
    if include_yellow:
        cv2.line(
            frame,
            tuple(top_mid),
            tuple(bottom_mid),
            (0, 220, 255),
            8,
            cv2.LINE_AA,
        )
    for piece in (
        np.array([[130, 90], [190, 75], [170, 135]], dtype=np.int32),
        np.array([[215, 95], [280, 125], [245, 175], [195, 135]]),
        np.array([[115, 220], [180, 185], [195, 260], [125, 285]]),
        np.array([[220, 205], [275, 185], [295, 285], [215, 300]]),
    ):
        cv2.fillConvexPoly(frame, piece, (245, 245, 245))
    cv2.rectangle(frame, (120, 410), (540, 479), (18, 20, 22), -1)
    return frame


def test_manual_corners_build_locked_registration_without_edge_detection():
    corners = np.array(
        [[148.0, 81.0], [610.0, 81.0], [610.0, 415.0], [148.0, 415.0]],
        dtype=np.float64,
    )
    frame = make_scene(corners, include_yellow=False)

    result = AutomaticA4Registrar().register_manual_corners(
        frame,
        make_intrinsics(),
        corners,
    )

    assert result.success
    assert result.calibration is not None
    assert result.left_region_mask is not None
    assert result.confidence == 1.0
    assert result.diagnostics["registration_source"] == "manual_corners"
    mapped = CoordinateMapper().map_points(
        np.array([[148.0, 81.0], [610.0, 415.0]], dtype=np.float64),
        calibration=result.calibration,
    )
    assert mapped[0] == pytest.approx([0.0, 0.0], abs=1e-4)
    assert mapped[1] == pytest.approx([297.0, 210.0], abs=1e-4)


def test_manual_corners_can_use_clicked_yellow_line_for_left_roi():
    corners = np.array(
        [[100.0, 80.0], [600.0, 80.0], [600.0, 420.0], [100.0, 420.0]],
        dtype=np.float64,
    )
    frame = make_scene(corners, include_yellow=False)
    yellow_line = [[300.0, 95.0], [280.0, 405.0]]

    result = AutomaticA4Registrar().register_manual_corners(
        frame,
        make_intrinsics(),
        corners,
        yellow_line_px=yellow_line,
    )

    assert result.success
    assert result.diagnostics["manual_yellow_line"] is True
    assert result.diagnostics["manual_yellow_source"] == "clicked_two_points"
    assert result.left_region_mask[250, 180] == 255
    assert result.left_region_mask[250, 430] == 0
    assert result.yellow_line_px is not None
    assert result.yellow_line_px[:, 0].mean() < 297.0
    assert result.diagnostics["yellow_origin_x_a4_mm_observed"] < 148.5


def hide_bottom_edge(
    frame: np.ndarray,
    corners: np.ndarray,
    *,
    fill_color: tuple[int, int, int] = (24, 27, 29),
) -> np.ndarray:
    hidden = frame.copy()
    bottom_right = np.rint(corners[2]).astype(int)
    bottom_left = np.rint(corners[3]).astype(int)
    extension = np.array(
        [
            bottom_left,
            bottom_right,
            [639, 479],
            [0, 479],
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(hidden, extension, fill_color)
    return hidden


def hide_right_edge(
    frame: np.ndarray,
    corners: np.ndarray,
) -> np.ndarray:
    hidden = frame.copy()
    top_right = np.rint(corners[1]).astype(int)
    bottom_right = np.rint(corners[2]).astype(int)
    extension = np.array(
        [
            top_right,
            [639, 0],
            [639, 479],
            bottom_right,
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(hidden, extension, (24, 27, 29))
    return hidden


def test_registers_perspective_black_a4_and_builds_dynamic_mapping():
    expected = np.array(
        [[90.0, 40.0], [550.0, 25.0], [565.0, 365.0], [80.0, 380.0]]
    )
    result = AutomaticA4Registrar().register(
        make_scene(expected),
        make_intrinsics(),
    )

    assert result.success
    assert result.failure_reason is None
    assert result.confidence > 0.0
    assert result.diagnostics["confidence"] == pytest.approx(result.confidence)
    assert result.diagnostics["yellow_area_px"] > 0
    assert result.diagnostics["inside_dark_fraction"] >= 0.0
    assert result.diagnostics["board_aspect_ratio"] == pytest.approx(
        297.0 / 210.0,
        rel=0.15,
    )
    np.testing.assert_allclose(
        result.diagnostics["raw_corners_px"],
        expected.tolist(),
        atol=6.0,
    )
    np.testing.assert_allclose(result.raw_corners_px, expected, atol=6.0)
    assert result.left_region_mask.shape == (480, 640)
    assert result.left_region_mask.dtype == np.uint8
    assert result.left_region_mask[200, 170] == 255
    assert result.left_region_mask[200, 450] == 0

    mapped = CoordinateMapper().map_points(
        result.raw_corners_px,
        calibration=result.calibration,
    )
    np.testing.assert_allclose(
        mapped,
        [[0.0, 0.0], [297.0, 0.0], [297.0, 210.0], [0.0, 210.0]],
        atol=1e-4,
    )


def test_registration_follows_a_shifted_camera_view():
    original = np.array(
        [[90.0, 40.0], [550.0, 25.0], [565.0, 365.0], [80.0, 380.0]]
    )
    shifted = original + np.array([28.0, 12.0])
    registrar = AutomaticA4Registrar()

    first = registrar.register(make_scene(original), make_intrinsics())
    second = registrar.register(make_scene(shifted), make_intrinsics())

    assert first.success and second.success
    np.testing.assert_allclose(
        second.raw_corners_px - first.raw_corners_px,
        [[28.0, 12.0]] * 4,
        atol=7.0,
    )


def test_registration_accepts_a_partly_clipped_top_edge_near_image_boundary():
    expected = np.array(
        [[105.0, 8.0], [585.0, -10.0], [585.0, 352.0], [105.0, 352.0]]
    )

    result = AutomaticA4Registrar().register(
        make_scene(expected),
        make_intrinsics(),
    )

    assert result.success
    assert result.failure_reason is None
    np.testing.assert_allclose(
        result.raw_corners_px[:2],
        expected[:2],
        atol=6.0,
    )
    assert np.mean(result.raw_corners_px[2:, 1]) == pytest.approx(
        np.mean(expected[2:, 1]),
        abs=2.0,
    )
    top_vector = result.raw_corners_px[1] - result.raw_corners_px[0]
    bottom_vector = result.raw_corners_px[2] - result.raw_corners_px[3]
    assert abs(float(np.cross(top_vector, bottom_vector))) <= 1e-6


def test_registration_uses_visible_left_edge_instead_of_image_symmetry():
    expected = np.array(
        [[90.0, 40.0], [550.0, 25.0], [565.0, 365.0], [80.0, 380.0]]
    )

    result = AutomaticA4Registrar().register(
        make_scene(
            expected,
            yellow_top_fraction=0.47,
            yellow_bottom_fraction=0.53,
        ),
        make_intrinsics(),
    )

    assert result.success
    np.testing.assert_allclose(result.raw_corners_px, expected, atol=6.0)


def test_registration_accepts_a_short_gap_across_the_right_paper_edge():
    expected = np.array(
        [[90.0, 40.0], [550.0, 25.0], [565.0, 365.0], [80.0, 380.0]]
    )
    frame = make_scene(expected)
    cv2.rectangle(frame, (545, 165), (639, 220), (205, 205, 205), -1)

    result = AutomaticA4Registrar().register(
        frame,
        make_intrinsics(),
    )

    assert result.success
    np.testing.assert_allclose(result.raw_corners_px, expected, atol=8.0)


def test_registration_predicts_bottom_when_bottom_edge_is_fully_hidden():
    expected = np.array(
        [[90.0, 40.0], [550.0, 25.0], [565.0, 365.0], [80.0, 380.0]]
    )
    frame = hide_bottom_edge(make_scene(expected), expected)

    result = AutomaticA4Registrar().register(
        frame,
        make_intrinsics(),
    )

    assert result.success
    assert result.failure_reason is None
    np.testing.assert_allclose(result.raw_corners_px[:2], expected[:2], atol=6.0)
    np.testing.assert_allclose(result.raw_corners_px[2:], expected[2:], atol=18.0)
    assert abs(
        float(np.mean(result.raw_corners_px[2:, 1]))
        - float(np.mean(expected[2:, 1]))
    ) <= 8.0


def test_registration_predicts_bottom_with_only_left_side_visible():
    expected = np.array(
        [[90.0, 40.0], [550.0, 25.0], [565.0, 365.0], [80.0, 380.0]]
    )
    frame = hide_right_edge(
        hide_bottom_edge(make_scene(expected), expected),
        expected,
    )

    result = AutomaticA4Registrar().register(
        frame,
        make_intrinsics(),
    )

    assert result.success
    np.testing.assert_allclose(result.raw_corners_px[:2], expected[:2], atol=8.0)
    np.testing.assert_allclose(result.raw_corners_px[2:], expected[2:], atol=22.0)


def test_registration_failure_includes_public_reason_in_diagnostics():
    expected = np.array(
        [[90.0, 40.0], [550.0, 25.0], [565.0, 365.0], [80.0, 380.0]]
    )

    result = AutomaticA4Registrar().register(
        make_scene(expected, include_yellow=False),
        make_intrinsics(),
    )

    assert result.success is False
    assert result.confidence == 0.0
    assert result.failure_reason == "yellow_divider_not_found"
    assert result.diagnostics["failure_reason"] == "yellow_divider_not_found"


def test_registration_ignores_a_false_bottom_far_from_yellow_prediction():
    expected = np.array(
        [[90.0, 40.0], [550.0, 25.0], [565.0, 365.0], [80.0, 380.0]]
    )
    frame = hide_bottom_edge(make_scene(expected), expected)
    cv2.line(frame, (340, 295), (570, 295), (205, 205, 205), 5, cv2.LINE_8)

    result = AutomaticA4Registrar().register(
        frame,
        make_intrinsics(),
    )

    assert result.success
    assert abs(
        float(np.mean(result.raw_corners_px[2:, 1]))
        - float(np.mean(expected[2:, 1]))
    ) <= 8.0


def test_registration_falls_back_when_bottom_location_has_dark_outside():
    expected = np.array(
        [[90.0, 40.0], [550.0, 25.0], [565.0, 365.0], [80.0, 380.0]]
    )
    scene = make_scene(expected)
    paper_pixels = np.all(
        scene == np.array([24, 27, 29], dtype=np.uint8),
        axis=2,
    )
    scene[paper_pixels] = (80, 80, 80)
    frame = hide_bottom_edge(
        scene,
        expected,
        fill_color=(5, 7, 9),
    )

    result = AutomaticA4Registrar().register(
        frame,
        make_intrinsics(),
    )

    assert result.success
    assert abs(
        float(np.mean(result.raw_corners_px[2:, 1]))
        - float(np.mean(expected[2:, 1]))
    ) <= 8.0


def test_bottom_candidate_only_translates_predicted_bottom(monkeypatch):
    registrar = AutomaticA4Registrar()
    yellow = np.array([1.0, 0.0, -320.0], dtype=np.float64)
    yellow_segment = np.array(
        [[320.0, 40.0], [320.0, 380.0]],
        dtype=np.float64,
    )
    top = np.array([0.0, -1.0, 40.0], dtype=np.float64)
    false_tilted_bottom = np.array(
        [-40.0, 480.0, -164800.0],
        dtype=np.float64,
    )
    false_tilted_bottom /= np.linalg.norm(false_tilted_bottom[:2])
    right = np.array([1.0, 0.0, -560.0], dtype=np.float64)
    left = np.array([1.0, 0.0, -80.0], dtype=np.float64)
    monkeypatch.setattr(
        registrar,
        "_find_yellow_line",
        lambda frame: (yellow, yellow_segment, {}),
    )
    monkeypatch.setattr(
        registrar,
        "_find_paper_edges",
        lambda frame, yellow_line: (
            top,
            false_tilted_bottom,
            right,
            left,
            {},
        ),
    )
    monkeypatch.setattr(
        registrar,
        "_validate_registration_edges",
        lambda *args, **kwargs: (right, left),
    )

    result = registrar.register(
        np.zeros((480, 640, 3), dtype=np.uint8),
        make_intrinsics(),
    )

    assert result.success
    bottom_vector = result.raw_corners_px[2] - result.raw_corners_px[3]
    top_vector = result.raw_corners_px[1] - result.raw_corners_px[0]
    assert abs(float(np.cross(top_vector, bottom_vector))) <= 1e-6
    assert np.mean(result.raw_corners_px[2:, 1]) == pytest.approx(
        370.0,
        abs=1e-6,
    )


def test_bottom_candidate_closest_to_prediction_wins(monkeypatch):
    detected_lines = np.array(
        [
            [[80, 40, 560, 40]],
            [[80, 40, 80, 400]],
            [[560, 40, 560, 400]],
            [[80, 355, 560, 355]],
            [[80, 378, 560, 378]],
        ],
        dtype=np.int32,
    )
    monkeypatch.setattr(
        cv2,
        "HoughLinesP",
        lambda *args, **kwargs: detected_lines,
    )

    _, bottom, _, _, _ = AutomaticA4Registrar()._find_paper_edges(
        np.zeros((480, 640, 3), dtype=np.uint8),
        np.array([1.0, 0.0, -320.0], dtype=np.float64),
    )

    assert bottom is not None
    y_at_yellow = -(bottom[0] * 320.0 + bottom[2]) / bottom[1]
    assert y_at_yellow == pytest.approx(378.0, abs=1e-6)


def test_registration_fails_without_any_reliable_side_edge():
    frame = np.full((480, 640, 3), 205, dtype=np.uint8)
    cv2.fillConvexPoly(
        frame,
        np.array([[0, 40], [639, 25], [639, 479], [0, 479]], dtype=np.int32),
        (24, 27, 29),
    )
    cv2.line(frame, (320, 32), (320, 370), (0, 220, 255), 8, cv2.LINE_AA)

    result = AutomaticA4Registrar().register(
        frame,
        make_intrinsics(),
    )

    assert not result.success
    assert result.failure_reason == "paper_edges_not_found"


def test_registration_fails_atomically_without_yellow_divider():
    corners = np.array(
        [[90.0, 40.0], [550.0, 25.0], [565.0, 365.0], [80.0, 380.0]]
    )

    result = AutomaticA4Registrar().register(
        make_scene(corners, include_yellow=False),
        make_intrinsics(),
    )

    assert not result.success
    assert result.failure_reason == "yellow_divider_not_found"
    assert result.raw_corners_px is None
    assert result.left_region_mask is None
    assert result.calibration is None
