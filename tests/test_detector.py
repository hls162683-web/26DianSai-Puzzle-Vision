from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from piece_vision.config import (
    ContourFilterParams,
    DetectionParams,
    PolygonParams,
)
from piece_vision.detector import PieceDetector
from piece_vision.types import RejectReason


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_two_piece_frame() -> np.ndarray:
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    cv2.fillPoly(
        frame,
        [np.array([[30, 30], [130, 30], [80, 110]], dtype=np.int32)],
        (255, 255, 255),
    )
    cv2.rectangle(frame, (220, 130), (320, 220), (255, 255, 255), thickness=-1)
    cv2.line(frame, (0, 260), (399, 260), (0, 255, 255), thickness=8)
    return frame


def test_print_notch_on_straight_edge_uses_physical_hull_geometry():
    contour = np.array(
        [[40, 40], [240, 40], [240, 160], [150, 130], [40, 160]],
        dtype=np.int32,
    ).reshape(-1, 1, 2)

    vertices, _ = PieceDetector._approximate_polygon(
        contour,
        PolygonParams(min_vertices=3, max_vertices=5, epsilon_ratio=0.010),
    )

    assert vertices is not None
    assert len(vertices) == 4
    assert vertices.tolist() == [[40, 40], [240, 40], [240, 160], [40, 160]]


def test_print_detour_group_returning_to_same_edge_is_merged():
    contour = np.array(
        [
            [40, 40],
            [240, 40],
            [240, 160],
            [170, 160],
            [150, 130],
            [130, 160],
            [40, 160],
        ],
        dtype=np.int32,
    ).reshape(-1, 1, 2)
    polygon = contour[:, 0, :].astype(np.float32)

    vertices = PieceDetector._refine_and_merge_polygon_edges(
        contour,
        polygon,
        PolygonParams(min_vertices=3, max_vertices=7, epsilon_ratio=0.010),
    )

    assert vertices is not None
    assert len(vertices) == 4
    assert vertices.tolist() == [[40, 40], [240, 40], [240, 160], [40, 160]]


def test_real_material_protrusion_is_not_cut_off_as_print_detour():
    contour = np.array(
        [
            [40, 40],
            [160, 40],
            [160, 140],
            [105, 140],
            [88, 180],
            [70, 140],
            [40, 140],
        ],
        dtype=np.int32,
    ).reshape(-1, 1, 2)

    vertices = PieceDetector._refine_and_merge_polygon_edges(
        contour,
        contour[:, 0, :].astype(np.float32),
        PolygonParams(min_vertices=3, max_vertices=8, epsilon_ratio=0.010),
    )

    assert vertices is not None
    assert [88, 180] in vertices.tolist()
    assert abs(float(cv2.contourArea(vertices)) - float(cv2.contourArea(contour))) < 250.0


def test_short_rounded_card_corner_arc_collapses_to_one_physical_corner():
    contour = np.array(
        [[58, 40], [220, 40], [220, 160], [40, 160], [40, 58]],
        dtype=np.int32,
    ).reshape(-1, 1, 2)

    vertices = PieceDetector._refine_and_merge_polygon_edges(
        contour,
        contour[:, 0, :].astype(np.float32),
        PolygonParams(min_vertices=3, max_vertices=5, epsilon_ratio=0.010),
    )

    assert vertices is not None
    assert len(vertices) == 4
    assert [220, 40] in vertices.tolist()
    assert [220, 160] in vertices.tolist()
    assert [40, 160] in vertices.tolist()
    assert min(vertices.tolist(), key=lambda point: point[0] + point[1]) == [40, 40]


def test_print_completion_runs_when_white_seed_is_valid_but_incomplete():
    frame = np.zeros((220, 260, 3), dtype=np.uint8)
    cv2.rectangle(frame, (55, 50), (115, 155), (255, 255, 255), -1)
    cv2.rectangle(frame, (108, 50), (180, 155), (0, 0, 220), -1)
    cv2.rectangle(frame, (105, 88), (122, 118), (255, 255, 255), -1)
    params = DetectionParams(
        contour=ContourFilterParams(
            min_area_ratio=0.015,
            max_area_ratio=0.45,
            border_margin_px=2,
        )
    )

    result = PieceDetector().detect(frame, params=params, debug=True)

    assert len(result.pieces) == 1
    x, _, width, _ = cv2.boundingRect(result.pieces[0].contour)
    assert x + width >= 176
    assert result.pieces[0].area_px2 > 12000


def test_print_completion_can_be_disabled_for_plain_white_modes():
    frame = np.zeros((220, 260, 3), dtype=np.uint8)
    cv2.rectangle(frame, (55, 50), (115, 155), (255, 255, 255), -1)
    cv2.rectangle(frame, (108, 50), (180, 155), (0, 0, 220), -1)
    cv2.rectangle(frame, (105, 88), (122, 118), (255, 255, 255), -1)
    params = DetectionParams(
        contour=ContourFilterParams(
            min_area_ratio=0.015,
            max_area_ratio=0.45,
            border_margin_px=2,
        )
    )

    result = PieceDetector().detect(
        frame,
        params=params,
        print_material_recovery=False,
        debug=True,
    )

    assert len(result.pieces) == 1
    x, _, width, _ = cv2.boundingRect(result.pieces[0].contour)
    assert x + width < 130
    assert result.pieces[0].area_px2 < 8000


def test_accepted_piece_contour_is_physical_outline_from_vertices():
    contour = np.array(
        [[40, 40], [240, 40], [240, 160], [170, 160], [150, 130], [130, 160], [40, 160]],
        dtype=np.int32,
    ).reshape(-1, 1, 2)
    vertices = np.array(
        [[40, 40], [240, 40], [240, 160], [40, 160]],
        dtype=np.int32,
    )

    piece = PieceDetector._make_piece(contour, vertices, float(cv2.contourArea(contour)))

    np.testing.assert_array_equal(piece.contour[:, 0, :], vertices)
    assert len(piece.contour) == len(piece.vertices_px)
    assert piece.area_px2 == pytest.approx(24000.0)


def test_material_coverage_restores_real_region_left_outside_polygon():
    contour = np.array(
        [[40, 40], [160, 40], [160, 140], [105, 140], [88, 180], [70, 140], [40, 140]],
        dtype=np.int32,
    ).reshape(-1, 1, 2)
    over_simplified = np.array(
        [[40, 40], [160, 40], [160, 140], [40, 140]],
        dtype=np.int32,
    )

    piece = PieceDetector._make_piece(
        contour,
        over_simplified,
        float(cv2.contourArea(contour)),
    )

    assert [88, 180] in piece.vertices_px.tolist()
    assert cv2.contourArea(piece.contour) == pytest.approx(
        cv2.contourArea(contour),
        abs=280.0,
    )


def test_material_coverage_can_be_disabled_for_plain_white_modes():
    contour = np.array(
        [[40, 40], [160, 40], [160, 140], [105, 140], [88, 180], [70, 140], [40, 140]],
        dtype=np.int32,
    ).reshape(-1, 1, 2)
    over_simplified = np.array(
        [[40, 40], [160, 40], [160, 140], [40, 140]],
        dtype=np.int32,
    )

    piece = PieceDetector._make_piece(
        contour,
        over_simplified,
        float(cv2.contourArea(contour)),
        preserve_material_coverage=False,
    )

    assert [88, 180] not in piece.vertices_px.tolist()
    np.testing.assert_array_equal(piece.vertices_px, over_simplified)


def test_image_material_support_restores_visible_wedge_outside_contour():
    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    physical = np.array(
        [[92, 44], [182, 58], [135, 196], [112, 158], [78, 134]],
        dtype=np.int32,
    )
    observed = np.array(
        [[92, 44], [182, 58], [135, 196], [112, 158]],
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [physical], (245, 245, 245))
    cv2.circle(frame, (122, 92), 10, (0, 0, 210), thickness=-1)
    cv2.circle(frame, (105, 120), 8, (0, 0, 210), thickness=-1)

    piece = PieceDetector._make_piece(
        observed.reshape(-1, 1, 2),
        observed,
        float(cv2.contourArea(observed)),
        frame_bgr=frame,
    )

    assert cv2.pointPolygonTest(piece.contour, (80.0, 134.0), False) >= 0
    assert cv2.contourArea(piece.contour) > cv2.contourArea(observed) + 450.0


def test_image_material_support_ignores_shallow_edge_jitter():
    frame = np.zeros((260, 520, 3), dtype=np.uint8)
    base = np.array(
        [[40, 80], [450, 96], [468, 154], [250, 224]],
        dtype=np.int32,
    )
    shallow_jitter = np.array(
        [[38, 72], [432, 84], [466, 94], [468, 154], [252, 225]],
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [shallow_jitter], (245, 245, 245))

    piece = PieceDetector._make_piece(
        base.reshape(-1, 1, 2),
        base,
        float(cv2.contourArea(base)),
        frame_bgr=frame,
    )

    assert len(piece.vertices_px) == 4
    np.testing.assert_array_equal(piece.vertices_px, base)


@pytest.mark.parametrize(
    "frame",
    [
        None,
        np.empty((0, 0, 3), dtype=np.uint8),
        np.zeros((20, 20), dtype=np.uint8),
        np.zeros((20, 20, 4), dtype=np.uint8),
        np.zeros((20, 20, 3), dtype=np.float32),
    ],
)
def test_detect_rejects_invalid_bgr_frames(frame):
    with pytest.raises(ValueError, match="frame"):
        PieceDetector().detect(frame)


def test_detect_returns_ordered_pieces_and_debug_stages():
    frame = make_two_piece_frame()

    result = PieceDetector().detect(frame, debug=True)

    assert [piece.instance_id for piece in result.pieces] == [1, 2]
    assert len(result.pieces) == 2
    assert result.debug is not None
    assert result.debug.raw_white_mask.shape == frame.shape[:2]
    assert result.debug.cleaned_white_mask.shape == frame.shape[:2]
    assert sum(candidate.accepted for candidate in result.debug.candidates) == 2
    for piece in result.pieces:
        assert 3 <= len(piece.vertices_px) <= 5
        assert (
            cv2.pointPolygonTest(
                piece.contour,
                piece.grip_point_px,
                measureDist=False,
            )
            >= 0
        )
        assert piece.grip_clearance_px > 0


def test_debug_false_does_not_retain_intermediate_images():
    params = DetectionParams()

    result = PieceDetector().detect(make_two_piece_frame(), params=params)

    assert result.params is params
    assert result.debug is None
    assert len(result.pieces) == 2


def test_region_mask_rejects_white_object_clipped_by_its_boundary():
    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    cv2.rectangle(frame, (50, 70), (110, 130), (255, 255, 255), -1)
    cv2.rectangle(frame, (90, 0), (180, 45), (255, 255, 255), -1)
    region_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.rectangle(region_mask, (20, 20), (210, 180), 255, -1)

    result = PieceDetector().detect(
        frame,
        region_mask=region_mask,
        debug=True,
    )

    assert len(result.pieces) == 1
    assert result.pieces[0].centroid_px == pytest.approx((80.0, 100.0))
    assert result.debug is not None
    assert any(
        RejectReason.TOUCHES_REGION_BOUNDARY in item.reject_reasons
        for item in result.debug.candidates
    )


def test_explicit_divider_boundary_allows_a4_outer_edge_but_rejects_divider():
    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    cv2.rectangle(frame, (20, 70), (80, 130), (255, 255, 255), -1)
    cv2.rectangle(frame, (185, 70), (210, 130), (255, 255, 255), -1)
    region_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.rectangle(region_mask, (20, 20), (210, 180), 255, -1)
    divider_reject_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.rectangle(divider_reject_mask, (204, 20), (210, 180), 255, -1)

    result = PieceDetector().detect(
        frame,
        region_mask=region_mask,
        boundary_reject_mask=divider_reject_mask,
        debug=True,
    )

    assert len(result.pieces) == 1
    assert result.pieces[0].centroid_px == pytest.approx((50.0, 100.0))
    assert result.debug is not None
    assert any(
        RejectReason.TOUCHES_REGION_BOUNDARY in item.reject_reasons
        for item in result.debug.candidates
    )


@pytest.mark.parametrize(
    "region_mask",
    [
        np.zeros((200, 400), dtype=np.uint8),
        np.zeros((100, 400), dtype=np.uint8),
        np.zeros((200, 400), dtype=np.float32),
        "not-a-mask",
    ],
)
def test_detect_rejects_invalid_explicit_region_mask(region_mask):
    with pytest.raises(ValueError, match="region_mask"):
        PieceDetector().detect(
            np.zeros((200, 400, 3), dtype=np.uint8),
            region_mask=region_mask,
        )


def test_per_call_params_do_not_leak_into_the_next_call():
    detector = PieceDetector()
    defaults = DetectionParams()
    strict = replace(
        defaults,
        contour=ContourFilterParams(
            min_area_ratio=0.08,
            max_area_ratio=0.10,
            border_margin_px=2,
        ),
    )

    strict_result = detector.detect(make_two_piece_frame(), params=strict)
    default_result = detector.detect(make_two_piece_frame())

    assert strict_result.pieces == []
    assert len(default_result.pieces) == 2


def test_debug_candidates_explain_area_and_border_rejections():
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    cv2.rectangle(frame, (0, 20), (70, 100), (255, 255, 255), thickness=-1)
    cv2.rectangle(frame, (350, 20), (355, 25), (255, 255, 255), thickness=-1)
    cv2.rectangle(frame, (100, 140), (280, 270), (255, 255, 255), thickness=-1)

    result = PieceDetector().detect(frame, debug=True)

    assert result.debug is not None
    rejection_sets = [
        set(candidate.reject_reasons) for candidate in result.debug.candidates
    ]
    assert any(RejectReason.TOUCHES_BORDER in reasons for reasons in rejection_sets)
    assert any(RejectReason.AREA_TOO_SMALL in reasons for reasons in rejection_sets)
    assert any(RejectReason.AREA_TOO_LARGE in reasons for reasons in rejection_sets)


def test_narrow_black_gap_keeps_neighboring_pieces_separate():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(frame, (50, 50), (110, 130), (255, 255, 255), thickness=-1)
    cv2.rectangle(frame, (113, 50), (173, 130), (255, 255, 255), thickness=-1)

    result = PieceDetector().detect(frame)

    assert len(result.pieces) == 2


def test_internal_edge_fallback_splits_touching_white_pieces():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(frame, (50, 50), (110, 150), (255, 255, 255), -1)
    cv2.rectangle(frame, (110, 50), (170, 150), (255, 255, 255), -1)
    cv2.line(frame, (110, 50), (110, 150), (180, 180, 180), thickness=2)
    params = DetectionParams(
        contour=ContourFilterParams(
            min_area_ratio=0.005,
            max_area_ratio=0.30,
            border_margin_px=2,
        )
    )

    ordinary = PieceDetector().detect(frame, params=params)
    fallback = PieceDetector().detect(
        frame,
        params=params,
        split_internal_edges=True,
    )

    assert len(ordinary.pieces) == 1
    assert len(fallback.pieces) == 2


def test_vertices_are_clockwise_and_start_from_topmost_leftmost_point():
    result = PieceDetector().detect(make_two_piece_frame())

    for piece in result.pieces:
        vertices = piece.vertices_px
        expected_start = min(
            vertices.tolist(),
            key=lambda point: (point[1], point[0]),
        )
        signed_twice_area = float(
            np.dot(vertices[:, 0], np.roll(vertices[:, 1], -1))
            - np.dot(vertices[:, 1], np.roll(vertices[:, 0], -1))
        )
        assert vertices[0].tolist() == expected_start
        assert signed_twice_area > 0


@pytest.mark.parametrize(
    "image_name",
    [
        "黑底白纸1.jpg",
        "黑底白纸2.jpg",
        "黑底白纸3.jpg",
        "黑底白纸4.jpg",
        "黑底白纸5.jpg",
    ],
)
def test_real_sample_contains_fixed_four_piece_geometry(image_name):
    image_path = PROJECT_ROOT / image_name
    if not image_path.exists():
        pytest.skip(f"real sample not available: {image_path}")
    frame = cv2.imread(str(image_path))
    params = DetectionParams(
        polygon=PolygonParams(epsilon_ratio=0.0125),
    )

    result = PieceDetector().detect(frame, params=params, debug=True)

    assert len(result.pieces) == 4
    assert sorted(len(piece.vertices_px) for piece in result.pieces) == [
        3,
        4,
        4,
        4,
    ]
    assert result.params.polygon.epsilon_ratio == 0.0125
    assert result.debug is not None
    assert sum(candidate.accepted for candidate in result.debug.candidates) == 4
