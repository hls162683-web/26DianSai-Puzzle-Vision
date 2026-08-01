import math

import numpy as np

from piece_vision.rectangle_frame_solver import (
    FrameEdgeKind,
    RectangleFrame,
    RectangleFrameParams,
    classify_frame_edge_segments,
    validate_rectangle_frame_layout,
)


def make_frame(*, rotated=False):
    if not rotated:
        return RectangleFrame(
            center_mm=(50.0, 30.0),
            axis_x=np.array([1.0, 0.0]),
            axis_y=np.array([0.0, 1.0]),
            width_mm=100.0,
            height_mm=60.0,
        )
    theta = math.radians(27.0)
    axis_x = np.array([math.cos(theta), math.sin(theta)])
    axis_y = np.array([-math.sin(theta), math.cos(theta)])
    return RectangleFrame(
        center_mm=(120.0, 80.0),
        axis_x=axis_x,
        axis_y=axis_y,
        width_mm=100.0,
        height_mm=60.0,
    )


def to_global(frame, top_left_points):
    points = np.asarray(top_left_points, dtype=np.float64)
    local = points - np.array([frame.width_mm * 0.5, frame.height_mm * 0.5])
    center = np.asarray(frame.center_mm, dtype=np.float64)
    return (
        center
        + local[:, [0]] * frame.axis_x.reshape(1, 2)
        + local[:, [1]] * frame.axis_y.reshape(1, 2)
    )


def test_rectangle_frame_accepts_four_rectangular_blocks():
    frame = make_frame(rotated=True)
    pieces = {
        1: to_global(frame, [[0, 0], [50, 0], [50, 30], [0, 30]]),
        2: to_global(frame, [[50, 0], [100, 0], [100, 30], [50, 30]]),
        3: to_global(frame, [[50, 30], [100, 30], [100, 60], [50, 60]]),
        4: to_global(frame, [[0, 30], [50, 30], [50, 60], [0, 60]]),
    }

    result = validate_rectangle_frame_layout(pieces, frame)

    assert result.success
    assert result.failure_reason is None
    assert result.overlap_area_mm2 <= 3.0
    assert result.area_error_ratio <= 0.01
    assert [item.piece_id for item in result.piece_evidence] == [1, 2, 3, 4]


def test_rectangle_frame_accepts_slanted_internal_seam():
    frame = make_frame()
    pieces = {
        1: to_global(frame, [[0, 0], [40, 0], [70, 60], [0, 60]]),
        2: to_global(frame, [[40, 0], [100, 0], [100, 60], [70, 60]]),
    }

    result = validate_rectangle_frame_layout(pieces, frame)

    assert result.success
    assert result.failure_reason is None
    assert all(item.outer_length_mm >= 5.0 for item in result.piece_evidence)


def test_rectangle_frame_rejects_shifted_non_rectangle_even_if_area_matches():
    frame = make_frame()
    pieces = {
        1: to_global(frame, [[0, 0], [50, 0], [50, 60], [0, 60]]),
        2: to_global(frame, [[50, 10], [110, 10], [110, 60], [50, 60]]),
    }

    result = validate_rectangle_frame_layout(pieces, frame)

    assert not result.success
    assert result.failure_reason == "rectangle_has_gap"


def test_rectangle_frame_accepts_corner_group_angles():
    frame = make_frame()
    pieces = {
        1: to_global(frame, [[0, 0], [50, 0], [30, 30]]),
        2: to_global(frame, [[0, 0], [30, 30], [0, 60]]),
        3: to_global(frame, [[50, 0], [100, 0], [100, 60], [0, 60], [30, 30]]),
    }

    result = validate_rectangle_frame_layout(
        pieces,
        frame,
        RectangleFrameParams(angle_tolerance_deg=6.0),
    )

    assert result.success
    assert result.angle_error_deg <= 6.0
    assert len(result.piece_evidence) == 3


def test_rectangle_frame_rejects_piece_without_outer_contribution():
    frame = make_frame()
    pieces = {
        1: to_global(frame, [[0, 0], [100, 0], [100, 60], [0, 60]]),
        2: to_global(frame, [[40, 20], [60, 20], [60, 40], [40, 40]]),
    }

    result = validate_rectangle_frame_layout(
        pieces,
        frame,
        RectangleFrameParams(
            max_area_error_ratio=0.20,
            max_overlap_area_mm2=500.0,
        ),
    )

    assert not result.success
    assert result.failure_reason == "piece_missing_outer_edge"


def test_frame_edge_classification_separates_outer_and_internal_edges():
    frame = make_frame(rotated=True)
    pieces = {
        1: to_global(frame, [[0, 0], [40, 0], [70, 60], [0, 60]]),
        2: to_global(frame, [[40, 0], [100, 0], [100, 60], [70, 60]]),
    }

    assignments = classify_frame_edge_segments(pieces, frame)

    outer = [item for item in assignments if item.kind is FrameEdgeKind.OUTER]
    internal = [item for item in assignments if item.kind is FrameEdgeKind.INTERNAL]
    assert {item.side for item in outer} == {"left", "right", "top", "bottom"}
    assert len(internal) == 2
    assert all(item.side is None for item in internal)


def test_frame_edge_classification_marks_outside_edge_unassigned():
    frame = make_frame()
    pieces = {
        1: to_global(frame, [[0, 0], [50, 0], [50, 60], [0, 60]]),
        2: to_global(frame, [[50, 8], [110, 8], [110, 60], [50, 60]]),
    }

    assignments = classify_frame_edge_segments(pieces, frame)

    assert any(item.kind is FrameEdgeKind.UNASSIGNED for item in assignments)
