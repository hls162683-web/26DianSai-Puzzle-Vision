from dataclasses import FrozenInstanceError, asdict

import numpy as np
import pytest

from piece_vision.metric_types import (
    FixedPuzzleResult,
    MetricPieceObservation,
    PiecePlacementPlan,
    PieceTemplate,
    SolverDiagnostics,
    TargetPlacement,
    TemplateMatch,
    TemplateMatchingResult,
    TemplateMatchParams,
)


def make_observation(**overrides):
    values = {
        "instance_id": 7,
        "vertices_mm": [[0, 0], [10, 0], [0, 10]],
        "centroid_mm": (10 / 3, 10 / 3),
        "grip_point_mm": (2, 2),
    }
    values.update(overrides)
    return MetricPieceObservation(**values)


def test_metric_observation_copies_points_as_read_only_float64():
    source = np.array([[0, 0], [10, 0], [0, 10]], dtype=np.int32)
    observation = make_observation(vertices_mm=source)
    source[0] = (99, 99)

    assert observation.vertices_mm.dtype == np.float64
    assert observation.vertices_mm[0].tolist() == [0.0, 0.0]
    assert not observation.vertices_mm.flags.writeable
    assert observation.centroid_mm == pytest.approx((10 / 3, 10 / 3))
    assert observation.grip_point_mm == (2.0, 2.0)
    assert observation.frame_id == "a4_landscape_top_left_mm"


def test_piece_template_copies_points_and_is_frozen():
    source = np.array([[0, 0], [10, 0], [0, 10]], dtype=np.float32)
    template = PieceTemplate(template_id=1, vertices_local_mm=source)
    source[0] = (99, 99)

    assert template.vertices_local_mm.dtype == np.float64
    assert template.vertices_local_mm[0].tolist() == [0.0, 0.0]
    assert not template.vertices_local_mm.flags.writeable
    with pytest.raises(FrozenInstanceError):
        template.template_id = 2


def test_target_and_match_params_are_transparent_dataclasses():
    assert asdict(TargetPlacement(origin_xy_mm=(175, 75))) == {
        "origin_xy_mm": (175.0, 75.0),
        "rotation_deg": 0.0,
        "frame_id": "a4_landscape_top_left_mm",
    }
    assert asdict(TemplateMatchParams()) == {"max_fit_rms_mm": 2.0}


@pytest.mark.parametrize("instance_id", [0, -1, 1.0, True])
def test_observation_rejects_invalid_instance_id(instance_id):
    with pytest.raises(ValueError, match="instance_id"):
        make_observation(instance_id=instance_id)


@pytest.mark.parametrize(
    "vertices",
    [
        [[0, 0], [1, 1]],
        [0, 1, 2],
        [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        [[0, 0], [1, 0], [0, np.nan]],
    ],
)
def test_observation_rejects_invalid_vertices(vertices):
    with pytest.raises(ValueError, match="vertices_mm"):
        make_observation(vertices_mm=vertices)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("centroid_mm", (1,)),
        ("centroid_mm", (1, np.inf)),
        ("grip_point_mm", (1, 2, 3)),
        ("grip_point_mm", (np.nan, 2)),
    ],
)
def test_observation_rejects_invalid_xy_fields(field_name, value):
    with pytest.raises(ValueError, match=field_name):
        make_observation(**{field_name: value})


@pytest.mark.parametrize("frame_id", ["", 123])
def test_observation_rejects_invalid_frame_id(frame_id):
    with pytest.raises(ValueError, match="frame_id"):
        make_observation(frame_id=frame_id)


@pytest.mark.parametrize("template_id", [0, -1, 1.0, True])
def test_piece_template_rejects_invalid_template_id(template_id):
    with pytest.raises(ValueError, match="template_id"):
        PieceTemplate(
            template_id=template_id,
            vertices_local_mm=[[0, 0], [10, 0], [0, 10]],
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"origin_xy_mm": (1,)}, "origin_xy_mm"),
        ({"origin_xy_mm": (1, np.inf)}, "origin_xy_mm"),
        ({"origin_xy_mm": (1, 2), "rotation_deg": np.nan}, "rotation_deg"),
        ({"origin_xy_mm": (1, 2), "frame_id": ""}, "frame_id"),
    ],
)
def test_target_placement_rejects_invalid_values(kwargs, message):
    with pytest.raises(ValueError, match=message):
        TargetPlacement(**kwargs)


@pytest.mark.parametrize("threshold", [0, -1, np.nan, np.inf])
def test_match_params_reject_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="max_fit_rms_mm"):
        TemplateMatchParams(max_fit_rms_mm=threshold)


def test_match_and_plan_normalize_public_numeric_values():
    match = TemplateMatch(
        instance_id=1,
        template_id=2,
        current_centroid_mm=(3, 4),
        current_theta_deg=25,
        fit_rms_mm=0,
    )
    plan = PiecePlacementPlan(
        instance_id=match.instance_id,
        template_id=match.template_id,
        current_centroid_mm=match.current_centroid_mm,
        current_theta_deg=match.current_theta_deg,
        target_centroid_mm=(200, 100),
        target_theta_deg=0,
        delta_theta_deg=-25,
        pick_grip_mm=(2, 3),
        place_grip_mm=(199, 99),
        fit_rms_mm=match.fit_rms_mm,
    )

    assert match.current_centroid_mm == (3.0, 4.0)
    assert match.current_theta_deg == 25.0
    assert plan.place_grip_mm == (199.0, 99.0)
    assert plan.delta_theta_deg == -25.0


@pytest.mark.parametrize(
    ("constructor", "kwargs", "message"),
    [
        (
            TemplateMatch,
            {
                "instance_id": 1,
                "template_id": 1,
                "current_centroid_mm": (0, 0),
                "current_theta_deg": np.nan,
                "fit_rms_mm": 0,
            },
            "current_theta_deg",
        ),
        (
            TemplateMatch,
            {
                "instance_id": 1,
                "template_id": 1,
                "current_centroid_mm": (0, 0),
                "current_theta_deg": 0,
                "fit_rms_mm": -0.1,
            },
            "fit_rms_mm",
        ),
        (
            PiecePlacementPlan,
            {
                "instance_id": 1,
                "template_id": 1,
                "current_centroid_mm": (0, 0),
                "current_theta_deg": 0,
                "target_centroid_mm": (10, 10),
                "target_theta_deg": 0,
                "delta_theta_deg": 0,
                "pick_grip_mm": (1, 1),
                "place_grip_mm": (np.inf, 1),
                "fit_rms_mm": 0,
            },
            "place_grip_mm",
        ),
    ],
)
def test_match_and_plan_reject_invalid_values(constructor, kwargs, message):
    with pytest.raises(ValueError, match=message):
        constructor(**kwargs)


def test_result_types_keep_success_payloads_explicit():
    diagnostics = SolverDiagnostics(
        stage="search",
        piece_count=4,
        vertex_counts=(4, 3, 4, 4),
        vision_uncertainty_mm=1.25,
        contact_count=72,
        expanded_state_count=130,
        complete_candidate_count=8,
        elapsed_ms=24.5,
        search_complete=False,
        best_effort=True,
        inferred_size_mm=(100.2, 59.7),
        piece_area_sum_mm2=6001.0,
        gap_area_mm2=12.0,
        overlap_area_mm2=3.0,
        hole_area_mm2=2.0,
        defect_ratio=0.0025,
        boundary_error_mm=0.05,
        contact_error_mm=0.8,
        template_rms_mm=2.7,
        template_rms_by_instance_mm=((1, 2.5), (2, 2.9)),
        warning="solver_timeout_best_effort",
    )
    matching = TemplateMatchingResult(
        success=False,
        matches=[],
        failure_reason="wrong_piece_count",
    )
    puzzle = FixedPuzzleResult(
        success=False,
        plans=[],
        failure_reason="wrong_piece_count",
        diagnostics=diagnostics,
    )

    assert matching.matches == []
    assert matching.failure_reason == "wrong_piece_count"
    assert puzzle.diagnostics is diagnostics
    assert asdict(diagnostics)["vertex_counts"] == (4, 3, 4, 4)
    assert puzzle.plans == []
    assert puzzle.failure_reason == "wrong_piece_count"
