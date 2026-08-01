import time

import cv2
import numpy as np
import pytest

from piece_vision.metric_types import MetricPieceObservation
from piece_vision.poker_feature_extractor import (
    extract_poker_pieces_with_pixel_data,
)
from piece_vision.poker_puzzle_solver import (
    PokerPuzzleSolver,
    _align_layout_to_portrait,
    _plans_from_layout,
    _rank_corner_pair_pose_ok,
    _select_card_orientation,
    _validate_poker_rectangle_frame,
)
from piece_vision.poker_layout_search import (
    rectangle_quality,
    refine_completed_state_alignments,
    total_overlap_area,
)
from piece_vision.poker_types import (
    PokerEdgeMatch,
    PokerLayoutState,
    PokerPiece,
    PokerPiecePose,
    PokerSolverParams,
    PokerTarget,
    RankCornerCandidate,
)


def rectangle_points(center, size):
    cx, cy = center
    w, h = size
    return np.array(
        [
            [cx - w / 2.0, cy - h / 2.0],
            [cx + w / 2.0, cy - h / 2.0],
            [cx + w / 2.0, cy + h / 2.0],
            [cx - w / 2.0, cy + h / 2.0],
        ],
        dtype=np.float32,
    )


def symmetric_ink_points(center):
    cx, cy = center
    local = []
    for x in (-8.0, -4.0, 0.0, 4.0, 8.0):
        for y in (-8.0, -4.0, 0.0, 4.0, 8.0):
            if abs(x) <= 1e-6 or abs(y) <= 1e-6:
                local.append((cx + x, cy + y))
    return np.asarray(local, dtype=np.float32)


def make_observation_and_piece(index, center, *, with_ink=True):
    vertices = rectangle_points(center, (30.0, 42.0))
    observation = MetricPieceObservation(
        instance_id=index,
        vertices_mm=vertices,
        centroid_mm=center,
        grip_point_mm=center,
    )
    piece = PokerPiece(
        instance_id=index,
        vertices_mm=vertices,
        centroid_mm=center,
        grip_point_mm=center,
        ink_points_mm=(
            symmetric_ink_points(center)
            if with_ink
            else np.empty((0, 2), dtype=np.float32)
        ),
    )
    return observation, piece


def make_four_rectangles(*, with_ink=True):
    centers = ((20.0, 20.0), (70.0, 25.0), (25.0, 85.0), (75.0, 82.0))
    observations = []
    pieces = []
    for index, center in enumerate(centers, start=1):
        observation, piece = make_observation_and_piece(
            index,
            center,
            with_ink=with_ink,
        )
        observations.append(observation)
        pieces.append(piece)
    return observations, pieces


def identity_pose(piece):
    return PokerPiecePose(
        piece_id=piece.instance_id,
        polygon_mm=piece.vertices_mm.copy(),
        center_mm=np.asarray(piece.centroid_mm, dtype=np.float32),
        theta_delta_deg=0.0,
        matrix=np.eye(3, dtype=np.float32),
    )


def translated_pose(piece, target_center):
    matrix = np.eye(3, dtype=np.float32)
    source_center = np.asarray(piece.centroid_mm, dtype=np.float32)
    target_center = np.asarray(target_center, dtype=np.float32)
    matrix[:2, 2] = target_center - source_center
    return PokerPiecePose(
        piece_id=piece.instance_id,
        polygon_mm=piece.vertices_mm + matrix[:2, 2],
        center_mm=target_center,
        theta_delta_deg=0.0,
        matrix=matrix,
    )


def rank_candidate(piece_id, vertex_index):
    return RankCornerCandidate(
        piece_id=piece_id,
        vertex_index=vertex_index,
        axis_x=np.zeros(2, dtype=np.float32),
        axis_y=np.zeros(2, dtype=np.float32),
        crop=np.zeros((4, 4), dtype=np.uint8),
        pair_similarity=0.92,
    )


def rank_candidate_with_axes(piece_id, vertex_index, axis_x, axis_y):
    return RankCornerCandidate(
        piece_id=piece_id,
        vertex_index=vertex_index,
        axis_x=np.asarray(axis_x, dtype=np.float32),
        axis_y=np.asarray(axis_y, dtype=np.float32),
        crop=np.zeros((4, 4), dtype=np.uint8),
        pair_similarity=0.92,
    )


def make_assembled_card_pieces():
    data = (
        (1, (15.0, 21.0)),
        (2, (45.0, 21.0)),
        (3, (45.0, 63.0)),
        (4, (15.0, 63.0)),
    )
    pieces = [
        PokerPiece(
            instance_id=piece_id,
            vertices_mm=rectangle_points(center, (30.0, 42.0)),
            centroid_mm=center,
            grip_point_mm=center,
            ink_points_mm=symmetric_ink_points(center),
            polygon_px=rectangle_points(center, (30.0, 42.0)),
        )
        for piece_id, center in data
    ]
    return pieces


def test_feature_extractor_preserves_detector_vertex_order():
    frame = np.full((100, 100, 3), 255, dtype=np.uint8)
    vertices_px = rectangle_points((40.0, 42.0), (30.0, 42.0))
    contour_px = np.roll(vertices_px, 2, axis=0).astype(np.int32).reshape(-1, 1, 2)
    mask_px = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask_px, [contour_px], -1, 255, cv2.FILLED)
    observation = MetricPieceObservation(
        instance_id=1,
        vertices_mm=rectangle_points((15.0, 21.0), (30.0, 42.0)),
        centroid_mm=(15.0, 21.0),
        grip_point_mm=(15.0, 21.0),
    )

    pieces = extract_poker_pieces_with_pixel_data(
        frame,
        [observation],
        [contour_px],
        [mask_px],
        PokerSolverParams(),
        piece_vertices_px=[vertices_px],
    )

    assert len(pieces) == 1
    np.testing.assert_allclose(pieces[0].polygon_px, vertices_px)
    np.testing.assert_allclose(pieces[0].vertices_mm, observation.vertices_mm)


def test_feature_extractor_simplifies_paired_short_rectangle_artifact():
    frame = np.full((100, 100, 3), 255, dtype=np.uint8)
    vertices_px = np.array(
        [[20.0, 20.0], [55.0, 20.0], [55.0, 65.0], [23.0, 68.0], [20.0, 62.0]],
        dtype=np.float32,
    )
    vertices_mm = np.array(
        [[0.0, 0.0], [30.0, 0.0], [30.0, 42.0], [2.0, 45.0], [0.0, 39.0]],
        dtype=np.float32,
    )
    contour_px = vertices_px.astype(np.int32).reshape(-1, 1, 2)
    mask_px = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask_px, [contour_px], -1, 255, cv2.FILLED)
    observation = MetricPieceObservation(
        instance_id=1,
        vertices_mm=vertices_mm,
        centroid_mm=(15.0, 21.0),
        grip_point_mm=(15.0, 21.0),
    )

    pieces = extract_poker_pieces_with_pixel_data(
        frame,
        [observation],
        [contour_px],
        [mask_px],
        PokerSolverParams(),
        piece_vertices_px=[vertices_px],
    )

    assert len(pieces[0].polygon_px) == 4
    assert len(pieces[0].vertices_mm) == 4


def test_rectangular_quadrant_fallback_solves_four_card_blocks():
    observations, pieces = make_four_rectangles(with_ink=True)
    solver = PokerPuzzleSolver()

    result = solver._solve_rectangular_quadrants(
        observations,
        pieces,
        PokerTarget(),
        PokerSolverParams(placement_clearance_mm=0.0),
        started_at=time.monotonic(),
    )

    assert result is not None
    assert result.success
    assert len(result.plans) == 4
    assert result.diagnostics.strategy == "rectangular_quadrant_fallback"
    assert result.diagnostics.confidence >= 0.58
    assert result.diagnostics.visual_score <= 0.42
    assert result.inferred_size_mm == pytest.approx((60.0, 84.0), abs=1.0)


def test_place_grip_offset_rotates_with_piece():
    observation = MetricPieceObservation(
        instance_id=1,
        vertices_mm=rectangle_points((20.0, 20.0), (20.0, 30.0)),
        centroid_mm=(20.0, 20.0),
        grip_point_mm=(30.0, 20.0),
    )
    pose = PokerPiecePose(
        piece_id=1,
        polygon_mm=rectangle_points((100.0, 120.0), (30.0, 20.0)),
        center_mm=np.array([100.0, 120.0], dtype=np.float32),
        theta_delta_deg=90.0,
        matrix=np.eye(3, dtype=np.float32),
    )

    plans = _plans_from_layout([observation], {1: pose})

    assert len(plans) == 1
    assert plans[0].pick_grip_mm == pytest.approx((30.0, 20.0))
    assert plans[0].place_grip_mm == pytest.approx((100.0, 130.0))


def test_complete_layout_is_aligned_to_portrait_as_one_rigid_body():
    pieces = make_assembled_card_pieces()
    theta = np.deg2rad(37.0)
    rotation = np.array(
        [
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta), np.cos(theta)],
        ],
        dtype=np.float32,
    )
    layout = {}
    for piece in pieces:
        matrix = np.eye(3, dtype=np.float32)
        matrix[:2, :2] = rotation
        layout[piece.instance_id] = PokerPiecePose(
            piece_id=piece.instance_id,
            polygon_mm=piece.vertices_mm @ rotation.T,
            center_mm=np.asarray(piece.centroid_mm) @ rotation.T,
            theta_delta_deg=37.0,
            matrix=matrix,
        )

    aligned = _align_layout_to_portrait(layout, pieces)
    points = np.vstack([pose.polygon_mm for pose in aligned.values()])
    width, height = points.max(axis=0) - points.min(axis=0)

    assert height > width
    assert height / width == pytest.approx(1.4, abs=0.03)
    before = np.linalg.norm(layout[1].center_mm - layout[3].center_mm)
    after = np.linalg.norm(aligned[1].center_mm - aligned[3].center_mm)
    assert after == pytest.approx(before, abs=1e-4)


def test_rectangular_quadrant_fallback_rejects_untextured_rectangles():
    observations, pieces = make_four_rectangles(with_ink=False)
    solver = PokerPuzzleSolver()

    result = solver._solve_rectangular_quadrants(
        observations,
        pieces,
        PokerTarget(),
        PokerSolverParams(placement_clearance_mm=0.0),
        started_at=time.monotonic(),
    )

    assert result is None


def test_rectangular_fallback_ignores_same_side_rank_mispair():
    observations, pieces = make_four_rectangles(with_ink=True)
    solver = PokerPuzzleSolver()
    corner_pair = (rank_candidate(1, 0), rank_candidate(2, 0))

    result = solver._solve_rectangular_quadrants(
        observations,
        pieces,
        PokerTarget(),
        PokerSolverParams(placement_clearance_mm=0.0),
        started_at=time.monotonic(),
        corner_pairs=(corner_pair,),
    )

    assert result is not None
    assert result.success


def test_rank_corner_pose_requires_tl_and_br_orientation():
    pieces = make_assembled_card_pieces()
    layout = {piece.instance_id: identity_pose(piece) for piece in pieces}
    corner_pair = (rank_candidate(1, 0), rank_candidate(3, 2))

    assert _rank_corner_pair_pose_ok(pieces, layout, corner_pair)

    wrong_layout = dict(layout)
    wrong_layout[3] = translated_pose(pieces[2], pieces[1].centroid_mm)

    assert not _rank_corner_pair_pose_ok(pieces, wrong_layout, corner_pair)


def test_orientation_selection_rejects_inconsistent_rank_vertex():
    pieces = make_assembled_card_pieces()
    layout = {piece.instance_id: identity_pose(piece) for piece in pieces}
    corner_pair = (rank_candidate(1, 0), rank_candidate(3, 0))

    assert (
        _select_card_orientation(
            layout,
            pieces,
            corner_pair=corner_pair,
        )
        is None
    )


def test_orientation_selection_accepts_later_valid_rank_pair():
    pieces = make_assembled_card_pieces()
    layout = {piece.instance_id: identity_pose(piece) for piece in pieces}
    wrong_pair = (rank_candidate(1, 1), rank_candidate(3, 0))
    valid_pair = (rank_candidate(1, 0), rank_candidate(3, 2))

    result = _select_card_orientation(
        layout,
        pieces,
        corner_pairs=(wrong_pair, valid_pair),
    )

    assert result is not None


def test_rank_corner_pose_uses_candidate_axis_semantics():
    pieces = make_assembled_card_pieces()
    layout = {piece.instance_id: identity_pose(piece) for piece in pieces}
    valid_pair = (
        rank_candidate_with_axes(1, 0, (1.0, 0.0), (0.0, 1.0)),
        rank_candidate_with_axes(3, 2, (-1.0, 0.0), (0.0, -1.0)),
    )
    wrong_axis_pair = (
        rank_candidate_with_axes(1, 0, (0.0, 1.0), (1.0, 0.0)),
        rank_candidate_with_axes(3, 2, (-1.0, 0.0), (0.0, -1.0)),
    )

    assert _rank_corner_pair_pose_ok(pieces, layout, valid_pair)
    assert not _rank_corner_pair_pose_ok(pieces, layout, wrong_axis_pair)


def test_poker_rectangle_frame_gate_accepts_complete_layout():
    pieces = make_assembled_card_pieces()
    layout = {piece.instance_id: identity_pose(piece) for piece in pieces}

    result = _validate_poker_rectangle_frame(layout)

    assert result.success
    assert result.failure_reason is None


def test_poker_rectangle_frame_gate_rejects_non_rectangular_candidate():
    pieces = make_assembled_card_pieces()
    layout = {piece.instance_id: identity_pose(piece) for piece in pieces}
    layout[4] = translated_pose(pieces[3], (15.0, 92.0))

    result = _validate_poker_rectangle_frame(layout)

    assert not result.success
    assert result.failure_reason in {
        "area_mismatch",
        "rectangle_has_gap",
        "layout_has_hole",
        "piece_missing_outer_edge",
    }


def test_completed_layout_refines_short_seam_endpoint_offsets():
    pieces = [
        PokerPiece(
            instance_id=piece_id,
            vertices_mm=rectangle_points((15.0, 21.0), (30.0, 42.0)),
            centroid_mm=(15.0, 21.0),
            grip_point_mm=(15.0, 21.0),
        )
        for piece_id in range(1, 5)
    ]
    by_id = {piece.instance_id: piece for piece in pieces}
    poses = {
        1: identity_pose(by_id[1]),
        2: translated_pose(by_id[2], (45.0, 22.0)),
        4: translated_pose(by_id[4], (16.0, 63.0)),
        3: translated_pose(by_id[3], (45.0, 64.0)),
    }

    def match(a_piece, a_edge, b_piece, b_edge, a0, a1, b0, b1):
        return PokerEdgeMatch(
            a_piece=a_piece,
            a_edge=a_edge,
            b_piece=b_piece,
            b_edge=b_edge,
            score=0.05,
            geometry_score=0.02,
            texture_score=0.03,
            a_p0_mm=np.asarray(a0, dtype=np.float32),
            a_p1_mm=np.asarray(a1, dtype=np.float32),
            b_p0_mm=np.asarray(b0, dtype=np.float32),
            b_p1_mm=np.asarray(b1, dtype=np.float32),
        )

    state = PokerLayoutState(
        poses=poses,
        used_matches=[
            match(1, 1, 2, 3, (30, 0), (30, 42), (0, 40), (0, 0)),
            match(1, 2, 4, 0, (30, 42), (0, 42), (0, 0), (28, 0)),
            match(2, 2, 3, 0, (30, 42), (0, 42), (0, 0), (30, 0)),
        ],
    )

    refined = refine_completed_state_alignments(state, by_id)

    assert rectangle_quality(refined.poses) < rectangle_quality(state.poses)
    assert total_overlap_area(refined.poses) <= 0.01
    points = np.vstack([pose.polygon_mm for pose in refined.poses.values()])
    np.testing.assert_allclose(points.min(axis=0), (0.0, 0.0), atol=0.01)
    np.testing.assert_allclose(points.max(axis=0), (60.0, 84.0), atol=0.01)
