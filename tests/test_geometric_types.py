from dataclasses import asdict

import pytest

from piece_vision.geometric_solver import (
    GeometricSolverParams,
    GeometricTarget,
    TargetAxis,
)


def test_geometric_defaults_are_explicit_and_serializable():
    assert asdict(GeometricTarget()) == {
        "center_xy_mm": (222.75, 105.0),
        "long_axis": TargetAxis.Y,
        "frame_id": "a4_landscape_top_left_mm",
    }
    assert asdict(GeometricSolverParams()) == {
        "placement_clearance_mm": 3.0,
        "max_solver_time_ms": 5000,
        "target_long_side_range_mm": (90.0, 125.0),
        "target_short_side_range_mm": (50.0, 95.0),
        "max_frame_area_error_ratio": 0.08,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("placement_clearance_mm", -0.1),
        ("placement_clearance_mm", 5.1),
        ("max_solver_time_ms", 0),
        ("max_solver_time_ms", True),
        ("target_long_side_range_mm", (0.0, 125.0)),
        ("target_long_side_range_mm", (125.0, 90.0)),
        ("target_short_side_range_mm", (50.0, float("nan"))),
        ("max_frame_area_error_ratio", -0.01),
        ("max_frame_area_error_ratio", 0.26),
    ],
)
def test_invalid_geometric_parameter_names_field(field, value):
    with pytest.raises(ValueError, match=field):
        GeometricSolverParams(**{field: value})


@pytest.mark.parametrize(
    "center",
    [
        (1.0,),
        (1.0, 2.0, 3.0),
        (float("nan"), 2.0),
        "not-a-point",
    ],
)
def test_target_rejects_invalid_center(center):
    with pytest.raises(ValueError, match="center_xy_mm"):
        GeometricTarget(center_xy_mm=center)


def test_target_rejects_non_a4_frame():
    with pytest.raises(ValueError, match="frame_id"):
        GeometricTarget(frame_id="camera")


def test_target_rejects_untyped_axis():
    with pytest.raises(ValueError, match="long_axis"):
        GeometricTarget(long_axis="y")
