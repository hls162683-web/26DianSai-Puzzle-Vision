import cv2
import numpy as np
import pytest

from geometric_fixtures import (
    FOUR_FAN_PIECES,
    ONE_RECTANGLE,
    PARTIAL_DIAGONAL_PIECES,
    observations_from_target_polygons,
)
from piece_vision.geometric_solver import (
    GeometricPuzzleSolver,
    GeometricSolverParams,
    GeometricTarget,
)
from piece_vision.geometric_solver.search import AssemblyCandidate
from piece_vision.geometric_solver.validation import LayoutMetrics
from piece_vision.rectangle_frame_solver import (
    RectangleFrame,
    RectangleFrameValidation,
)


FOUR_POSES = [
    (18.0, (20.0, 20.0)),
    (-42.0, (90.0, 15.0)),
    (73.0, (80.0, 120.0)),
    (-95.0, (15.0, 125.0)),
]


def target_vertices_by_id(observations, plans):
    observations_by_id = {
        observation.instance_id: observation for observation in observations
    }
    result = {}
    for plan in plans:
        observation = observations_by_id[plan.instance_id]
        theta = np.deg2rad(plan.delta_theta_deg)
        rotation = np.array(
            [
                [np.cos(theta), -np.sin(theta)],
                [np.sin(theta), np.cos(theta)],
            ],
            dtype=np.float64,
        )
        result[plan.instance_id] = (
            observation.vertices_mm
            - np.asarray(observation.centroid_mm, dtype=np.float64)
        ) @ rotation.T + np.asarray(plan.target_centroid_mm)
    return result


def test_solver_places_long_side_on_y_at_right_half_center():
    observations = observations_from_target_polygons(
        FOUR_FAN_PIECES,
        FOUR_POSES,
    )

    result = GeometricPuzzleSolver().solve(
        observations,
        target=GeometricTarget(),
        params=GeometricSolverParams(placement_clearance_mm=0.0),
    )

    assert result.success
    assert result.failure_reason is None
    assert result.diagnostics is not None
    assert result.diagnostics.strategy == "rectangle_frame_ranked_edge_search"
    assert result.diagnostics.complete_candidate_count > 0
    assert len(result.plans) == 4
    assert result.inferred_size_mm == pytest.approx((100.0, 60.0), abs=1e-4)
    assert all(
        -180.0 <= plan.delta_theta_deg < 180.0 for plan in result.plans
    )
    polygons = target_vertices_by_id(observations, result.plans)
    points = np.vstack(list(polygons.values())).astype(np.float32)
    rectangle_center, sides, _ = cv2.minAreaRect(points)
    assert rectangle_center == pytest.approx((222.75, 105.0), abs=1e-4)
    assert max(sides) == pytest.approx(100.0, abs=1e-4)
    assert min(sides) == pytest.approx(60.0, abs=1e-4)
    assert points[:, 1].max() - points[:, 1].min() == pytest.approx(
        100.0,
        abs=1e-4,
    )
    assert points[:, 0].min() > 148.5


def test_solver_plans_partial_edge_assembly_without_requiring_full_edges():
    observations = observations_from_target_polygons(
        PARTIAL_DIAGONAL_PIECES,
        FOUR_POSES,
    )

    result = GeometricPuzzleSolver().solve(
        observations,
        target=GeometricTarget(),
        params=GeometricSolverParams(
            placement_clearance_mm=0.0,
            max_solver_time_ms=15000,
        ),
    )

    assert result.success
    assert len(result.plans) == 4
    assert result.inferred_size_mm == pytest.approx((100.0, 60.0), abs=1e-4)
    polygons = target_vertices_by_id(observations, result.plans)
    points = np.vstack(list(polygons.values())).astype(np.float32)
    rectangle_center, sides, _ = cv2.minAreaRect(points)
    assert rectangle_center == pytest.approx((222.75, 105.0), abs=1e-4)
    assert max(sides) == pytest.approx(100.0, abs=1e-4)
    assert min(sides) == pytest.approx(60.0, abs=1e-4)


def test_solver_rotates_grip_offset_into_place_point():
    observation = observations_from_target_polygons(
        ONE_RECTANGLE,
        [(30.0, (20.0, 20.0))],
    )[0]
    observation = type(observation)(
        instance_id=observation.instance_id,
        vertices_mm=observation.vertices_mm,
        centroid_mm=observation.centroid_mm,
        grip_point_mm=(
            observation.centroid_mm[0] + 5.0,
            observation.centroid_mm[1],
        ),
    )

    result = GeometricPuzzleSolver().solve(
        [observation],
        target=GeometricTarget(),
        params=GeometricSolverParams(placement_clearance_mm=0.0),
    )

    assert result.success
    plan = result.plans[0]
    theta = np.deg2rad(plan.delta_theta_deg)
    expected = np.asarray(plan.target_centroid_mm) + np.array(
        [5.0 * np.cos(theta), 5.0 * np.sin(theta)]
    )
    assert plan.pick_grip_mm == observation.grip_point_mm
    assert plan.place_grip_mm == pytest.approx(tuple(expected))
    assert plan.current_theta_deg == 0.0
    assert plan.target_theta_deg == plan.delta_theta_deg
    assert plan.template_id == plan.instance_id


def test_clearance_is_applied_once_and_keeps_target_valid():
    observations = observations_from_target_polygons(
        FOUR_FAN_PIECES,
        FOUR_POSES,
    )
    exact = GeometricPuzzleSolver().solve(
        observations,
        target=GeometricTarget(),
        params=GeometricSolverParams(placement_clearance_mm=0.0),
    )
    cleared = GeometricPuzzleSolver().solve(
        observations,
        target=GeometricTarget(),
        params=GeometricSolverParams(placement_clearance_mm=3.0),
    )

    assert exact.success and cleared.success
    assert [plan.target_centroid_mm for plan in exact.plans] != [
        plan.target_centroid_mm for plan in cleared.plans
    ]
    polygons = target_vertices_by_id(observations, cleared.plans)
    points = np.vstack(list(polygons.values())).astype(np.float32)
    rectangle_center, _, _ = cv2.minAreaRect(points)
    assert rectangle_center == pytest.approx((222.75, 105.0), abs=1e-4)
    assert points[:, 0].min() >= 148.5
    assert points[:, 0].max() <= 297.0
    assert points[:, 1].min() >= 0.0
    assert points[:, 1].max() <= 210.0
    for first_index, first in enumerate(polygons.values()):
        for second in list(polygons.values())[first_index + 1 :]:
            area, _ = cv2.intersectConvexConvex(
                first.astype(np.float32),
                second.astype(np.float32),
            )
            assert area <= 80.0


def test_plan_order_is_target_y_then_x_and_is_repeatable():
    observations = observations_from_target_polygons(
        FOUR_FAN_PIECES,
        FOUR_POSES,
    )
    solver = GeometricPuzzleSolver()

    first = solver.solve(observations, target=GeometricTarget())
    second = solver.solve(observations, target=GeometricTarget())

    assert first.success and second.success
    first_order = [plan.instance_id for plan in first.plans]
    assert first_order == [plan.instance_id for plan in second.plans]
    sort_keys = [
        (
            plan.target_centroid_mm[1],
            plan.target_centroid_mm[0],
            plan.instance_id,
        )
        for plan in first.plans
    ]
    assert sort_keys == sorted(sort_keys)


def test_solver_rejects_complete_nonrectangle_with_frame_diagnostics():
    bad = observations_from_target_polygons(
        [
            np.array([[0, 0], [40, 0], [0, 30]], dtype=float),
            np.array([[0, 0], [37, 0], [0, 22]], dtype=float),
        ],
        [(0.0, (20.0, 20.0)), (0.0, (100.0, 20.0))],
    )

    result = GeometricPuzzleSolver().solve(bad, target=GeometricTarget())

    assert result.success is False
    assert result.plans == []
    assert result.inferred_size_mm is None
    assert result.failure_reason == "rectangle_frame_invalid"
    assert result.diagnostics is not None
    assert result.diagnostics.stage == "rectangle_frame_rejected"
    assert result.diagnostics.warning in {
        "area_mismatch",
        "rectangle_has_gap",
        "layout_has_hole",
        "piece_missing_outer_edge",
        "corner_angle_closure_invalid",
    }


def test_solver_soft_accepts_moderate_rectangle_frame_area_mismatch():
    frame = RectangleFrame(
        center_mm=(50.0, 30.0),
        axis_x=np.array([1.0, 0.0], dtype=np.float64),
        axis_y=np.array([0.0, 1.0], dtype=np.float64),
        width_mm=100.0,
        height_mm=60.0,
    )
    validation = RectangleFrameValidation(
        success=False,
        failure_reason="area_mismatch",
        frame=frame,
        area_error_ratio=0.09,
        diagnostics={
            "piece_area_sum_mm2": 6540.0,
            "frame_area_mm2": 6000.0,
        },
    )

    assert GeometricPuzzleSolver._can_accept_soft_frame_failure(validation)
    confidence = GeometricPuzzleSolver._soft_frame_confidence(validation)
    assert 0.25 <= confidence < 1.0


def test_solver_soft_accepts_loose_four_piece_best_effort_without_blanking():
    frame = RectangleFrame(
        center_mm=(50.0, 40.0),
        axis_x=np.array([1.0, 0.0], dtype=np.float64),
        axis_y=np.array([0.0, 1.0], dtype=np.float64),
        width_mm=102.0,
        height_mm=83.0,
    )
    validation = RectangleFrameValidation(
        success=False,
        failure_reason="area_mismatch",
        frame=frame,
        area_error_ratio=0.27,
        overlap_area_mm2=60.0,
        gap_area_mm2=2300.0,
        diagnostics={
            "piece_area_sum_mm2": 6200.0,
            "frame_area_mm2": 8466.0,
        },
    )

    assert GeometricPuzzleSolver._can_accept_soft_frame_failure(
        validation,
        piece_count=4,
    )
    assert GeometricPuzzleSolver._soft_frame_confidence(validation) < 0.35


def test_solver_marks_unclosed_best_effort_as_invalid_for_execution():
    candidate = AssemblyCandidate(
        placements={},
        matches=(),
        metrics=LayoutMetrics(
            long_side_mm=102.0,
            short_side_mm=83.0,
            piece_area_sum_mm2=6200.0,
            rectangle_area_mm2=8466.0,
            overlap_area_mm2=60.0,
            gap_area_mm2=2300.0,
            defect_ratio=0.38,
            dimension_error_ratio=0.0,
            boundary_error_mm=6.0,
            max_pair_overlap_mm2=60.0,
            union_area_mm2=6140.0,
            hole_area_mm2=0.0,
            component_count=1,
            fill_ratio=0.73,
            center_mm=(50.0, 40.0),
            long_axis_unit=np.array([1.0, 0.0], dtype=np.float64),
        ),
        contact_error_mm=0.0,
        quality_score=(),
        search_signature=(),
        unmatched_internal_boundary_ratio=0.49,
        connected_component_count=1,
        verified_seam_length_mm=20.0,
    )

    assert (
        GeometricPuzzleSolver._best_effort_invalid_reason(candidate)
        == "unmatched_internal_boundary_high"
    )


def test_solver_keeps_extreme_overlap_as_hard_frame_failure():
    frame = RectangleFrame(
        center_mm=(50.0, 30.0),
        axis_x=np.array([1.0, 0.0], dtype=np.float64),
        axis_y=np.array([0.0, 1.0], dtype=np.float64),
        width_mm=100.0,
        height_mm=60.0,
    )
    validation = RectangleFrameValidation(
        success=False,
        failure_reason="pieces_overlap",
        frame=frame,
        overlap_area_mm2=120.0,
        diagnostics={"overlap_area_mm2": 120.0},
    )

    assert not GeometricPuzzleSolver._can_accept_soft_frame_failure(validation)


def test_solver_keeps_complete_plan_when_target_extends_beyond_a4():
    observations = observations_from_target_polygons(
        FOUR_FAN_PIECES,
        FOUR_POSES,
    )

    result = GeometricPuzzleSolver().solve(
        observations,
        target=GeometricTarget(center_xy_mm=(330.0, 105.0)),
        params=GeometricSolverParams(placement_clearance_mm=0.0),
    )

    assert result.success is True
    assert result.failure_reason is None
    assert len(result.plans) == 4
    assert max(
        plan.target_centroid_mm[0] for plan in result.plans
    ) > 297.0


def test_solver_names_invalid_piece_count_for_empty_input():
    result = GeometricPuzzleSolver().solve([], target=GeometricTarget())

    assert result.success is False
    assert result.failure_reason == "invalid_piece_count"
    assert result.diagnostics is not None
    assert result.diagnostics.stage == "search_complete"


def test_solver_rejects_untyped_target():
    with pytest.raises(ValueError, match="target"):
        GeometricPuzzleSolver().solve([], target=(222.75, 105.0))
