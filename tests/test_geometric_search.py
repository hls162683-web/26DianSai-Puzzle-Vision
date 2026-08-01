import numpy as np
import pytest

from geometric_fixtures import (
    FOUR_FAN_PIECES,
    ONE_RECTANGLE,
    PARTIAL_DIAGONAL_PIECES,
    THREE_VERTICAL_STRIPS,
    TWO_DIAGONAL_PIECES,
    observations_from_target_polygons,
)
from piece_vision.geometric_solver.contacts import ContactKind
from piece_vision.geometric_solver.search import (
    MatchedEdge,
    _rectangle_frame_quality_key,
    _verified_seam_metrics,
    search_best_assembly,
)
from piece_vision.geometric_solver.types import GeometricSolverParams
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


def test_search_recovers_four_scattered_convex_pieces():
    observations = observations_from_target_polygons(
        FOUR_FAN_PIECES,
        FOUR_POSES,
    )

    result = search_best_assembly(observations, GeometricSolverParams())

    assert result.success
    best = result.best_candidate
    assert best is not None
    assert best.metrics.long_side_mm == pytest.approx(100.0, abs=1e-4)
    assert best.metrics.short_side_mm == pytest.approx(60.0, abs=1e-4)
    assert best.metrics.defect_ratio == pytest.approx(0.0, abs=1e-5)
    assert best.rectangle_frame is not None
    assert best.rectangle_frame.success
    assert len(best.placements) == 4
    assert len(best.matches) == 3
    assert result.diagnostics.contact_count > 0
    assert result.diagnostics.complete_candidate_count > 0


def test_nominal_10x6_area_uses_budgeted_frame_first_roots():
    observations = observations_from_target_polygons(
        FOUR_FAN_PIECES,
        FOUR_POSES,
    )

    result = search_best_assembly(observations, GeometricSolverParams())

    assert result.success
    assert result.diagnostics.piece_area_sum_mm2 == pytest.approx(6000.0)
    assert result.diagnostics.frame_first_root_count > 0
    assert result.diagnostics.frame_first_expanded_state_count > 0
    assert result.best_candidate is not None
    assert result.best_candidate.rectangle_frame is not None
    assert result.best_candidate.rectangle_frame.success


def test_area_mismatch_ranking_penalizes_overlap_evidence():
    frame = RectangleFrame(
        center_mm=(50.0, 30.0),
        axis_x=np.array([1.0, 0.0], dtype=np.float64),
        axis_y=np.array([0.0, 1.0], dtype=np.float64),
        width_mm=100.0,
        height_mm=60.0,
    )
    low_overlap = RectangleFrameValidation(
        success=False,
        failure_reason="area_mismatch",
        frame=frame,
        area_error_ratio=0.08,
        overlap_area_mm2=20.0,
        gap_area_mm2=100.0,
    )
    high_overlap = RectangleFrameValidation(
        success=False,
        failure_reason="area_mismatch",
        frame=frame,
        area_error_ratio=0.08,
        overlap_area_mm2=950.0,
        gap_area_mm2=100.0,
    )

    assert (
        _rectangle_frame_quality_key(
            low_overlap,
            6200.0,
            metrics_overlap_area_mm2=20.0,
            metrics_gap_area_mm2=100.0,
        )
        < _rectangle_frame_quality_key(
            high_overlap,
            6200.0,
            metrics_overlap_area_mm2=950.0,
            metrics_gap_area_mm2=100.0,
        )
    )


def test_unmatched_internal_boundary_tracks_unclosed_seams():
    frame = RectangleFrame(
        center_mm=(50.0, 30.0),
        axis_x=np.array([1.0, 0.0], dtype=np.float64),
        axis_y=np.array([0.0, 1.0], dtype=np.float64),
        width_mm=100.0,
        height_mm=60.0,
    )
    polygons = {
        0: np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 60.0], [0.0, 60.0]]),
        1: np.array([[50.0, 0.0], [100.0, 0.0], [100.0, 60.0], [50.0, 60.0]]),
    }

    open_metrics = _verified_seam_metrics(polygons, (), frame)
    closed_metrics = _verified_seam_metrics(
        polygons,
        (
            MatchedEdge(
                placed_piece=0,
                placed_edge=1,
                new_piece=1,
                new_edge=3,
                residual_mm=0.0,
                kind=ContactKind.COMPLETE,
                mode="complete",
                placed_interval=(0.0, 1.0),
                new_interval=(0.0, 1.0),
                overlap_ratio=1.0,
                normalized_length_error=0.0,
            ),
        ),
        frame,
    )

    assert open_metrics.unmatched_internal_boundary_ratio == pytest.approx(1.0)
    assert open_metrics.connected_component_count == 2
    assert open_metrics.verified_seam_length_mm == pytest.approx(0.0)
    assert closed_metrics.unmatched_internal_boundary_ratio == pytest.approx(0.0)
    assert closed_metrics.connected_component_count == 1
    assert closed_metrics.verified_seam_length_mm == pytest.approx(60.0)


def test_search_solves_split_diagonal_with_partial_contact():
    observations = observations_from_target_polygons(
        PARTIAL_DIAGONAL_PIECES,
        FOUR_POSES,
    )

    result = search_best_assembly(
        observations,
        GeometricSolverParams(max_solver_time_ms=15000),
    )

    assert result.success
    best = result.best_candidate
    assert best is not None
    assert best.metrics.long_side_mm == pytest.approx(100.0, abs=0.05)
    assert best.metrics.short_side_mm == pytest.approx(60.0, abs=0.05)
    assert best.metrics.defect_ratio <= 1e-5
    assert best.rectangle_frame is not None
    assert best.rectangle_frame.success
    assert any(
        match.kind is ContactKind.PARTIAL for match in best.matches
    )


def test_search_does_not_assume_the_fixed_100x60_rectangle_size():
    polygons = (
        np.array([[0, 0], [40, 0], [40, 90], [0, 90]], dtype=float),
        np.array([[40, 0], [80, 0], [80, 90], [40, 90]], dtype=float),
        np.array([[80, 0], [120, 0], [120, 90], [80, 90]], dtype=float),
    )
    observations = observations_from_target_polygons(
        polygons,
        [(18.0, (20.0, 20.0)), (-42.0, (90.0, 15.0)), (73.0, (80.0, 120.0))],
    )

    result = search_best_assembly(observations, GeometricSolverParams())

    assert result.success
    best = result.best_candidate
    assert best is not None
    assert best.rectangle_frame is not None
    assert best.rectangle_frame.success
    assert best.metrics.long_side_mm == pytest.approx(120.0, abs=1e-4)
    assert best.metrics.short_side_mm == pytest.approx(90.0, abs=1e-4)
    assert best.metrics.dimension_error_ratio == pytest.approx(0.0, abs=1e-6)


def test_search_is_deterministic():
    observations = observations_from_target_polygons(
        FOUR_FAN_PIECES,
        FOUR_POSES,
    )

    first = search_best_assembly(observations, GeometricSolverParams())
    second = search_best_assembly(observations, GeometricSolverParams())

    assert first.best_candidate is not None
    assert second.best_candidate is not None
    assert (
        first.best_candidate.search_signature
        == second.best_candidate.search_signature
    )


@pytest.mark.parametrize(
    "polygons",
    [
        ONE_RECTANGLE,
        TWO_DIAGONAL_PIECES,
        THREE_VERTICAL_STRIPS,
        FOUR_FAN_PIECES,
    ],
)
def test_search_supports_one_to_four_pieces(polygons):
    poses = [
        (
            17.0 + index * 23.0,
            (20.0 + index * 45.0, 20.0 + index * 31.0),
        )
        for index in range(len(polygons))
    ]

    result = search_best_assembly(
        observations_from_target_polygons(polygons, poses),
        GeometricSolverParams(),
    )

    assert result.success
    assert result.best_candidate is not None
    assert len(result.best_candidate.placements) == len(polygons)


def test_nonrectangular_complete_layout_is_scored_instead_of_deleted():
    observations = observations_from_target_polygons(
        [
            np.array([[0, 0], [40, 0], [0, 30]], dtype=float),
            np.array([[0, 0], [37, 0], [0, 22]], dtype=float),
        ],
        [(0.0, (20.0, 20.0)), (0.0, (100.0, 20.0))],
    )

    result = search_best_assembly(observations, GeometricSolverParams())

    assert result.success
    assert result.best_candidate is not None
    assert result.best_candidate.metrics.defect_ratio > 0.0


class _TimeoutAfterFirstCompleteClock:
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return 0.0 if self.calls <= 7 else 10.0


def test_timeout_returns_best_complete_candidate_instead_of_failure():
    observations = observations_from_target_polygons(
        [
            np.array([[0, 0], [40, 0], [0, 30]], dtype=float),
            np.array([[0, 0], [37, 0], [0, 22]], dtype=float),
        ],
        [(15.0, (20.0, 20.0)), (-30.0, (100.0, 30.0))],
    )

    result = search_best_assembly(
        observations,
        GeometricSolverParams(max_solver_time_ms=5000),
        clock=_TimeoutAfterFirstCompleteClock(),
    )

    assert result.success
    assert result.best_candidate is not None
    assert result.diagnostics.search_complete is False
    assert result.diagnostics.best_effort is True
    assert result.diagnostics.warning == "solver_timeout_best_effort"


def test_search_rejects_non_a4_metric_frame():
    observation = observations_from_target_polygons(
        ONE_RECTANGLE,
        [(0.0, (20.0, 20.0))],
    )[0]
    invalid = type(observation)(
        instance_id=observation.instance_id,
        vertices_mm=observation.vertices_mm,
        centroid_mm=observation.centroid_mm,
        grip_point_mm=observation.grip_point_mm,
        frame_id="camera",
    )

    with pytest.raises(ValueError, match="frame_id"):
        search_best_assembly([invalid], GeometricSolverParams())
