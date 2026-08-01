import numpy as np
import pytest

from piece_vision.fixed_puzzle_solver import FixedPuzzleSolver
from piece_vision.fixed_templates import (
    fixed_e_problem_templates,
    polygon_centroid_mm,
)
from piece_vision.metric_types import (
    FixedTemplatePoseCorrection,
    MetricPieceObservation,
    TargetPlacement,
    TemplateMatchParams,
)


def rotation_matrix_deg(theta_deg):
    theta = np.deg2rad(theta_deg)
    return np.array(
        [
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta), np.cos(theta)],
        ],
        dtype=np.float64,
    )


def transform_points(points, theta_deg, translation):
    rotation = rotation_matrix_deg(theta_deg)
    return (
        rotation @ np.asarray(points, dtype=np.float64).T
    ).T + np.asarray(translation, dtype=np.float64)


def wrap_angle_deg(theta_deg):
    return (theta_deg + 180.0) % 360.0 - 180.0


def make_observations(
    *,
    angles=(30.0, -45.0, 100.0, -170.0),
    translations=((15, 20), (80, 10), (25, 95), (105, 70)),
    instance_ids=(14, 42, 23, 31),
    grip_offsets=((5, -2), (-3, 4), (2.5, 1.5), (-4, -1)),
):
    observations = []
    for template, angle, translation, instance_id, grip_offset in zip(
        fixed_e_problem_templates(),
        angles,
        translations,
        instance_ids,
        grip_offsets,
    ):
        vertices = transform_points(
            template.vertices_local_mm,
            angle,
            translation,
        )
        centroid = transform_points(
            [polygon_centroid_mm(template.vertices_local_mm)],
            angle,
            translation,
        )[0]
        observations.append(
            MetricPieceObservation(
                instance_id=instance_id,
                vertices_mm=vertices,
                centroid_mm=centroid,
                grip_point_mm=centroid + np.asarray(grip_offset),
            )
        )
    return observations


def test_solver_returns_target_pose_and_preserves_current_measurements():
    observations = make_observations()
    target = TargetPlacement(origin_xy_mm=(175.0, 75.0))

    result = FixedPuzzleSolver().solve(
        [observations[index] for index in (2, 0, 3, 1)],
        templates=fixed_e_problem_templates(),
        target=target,
        params=TemplateMatchParams(max_fit_rms_mm=2.0),
    )

    assert result.success is True
    assert result.failure_reason is None
    assert [plan.template_id for plan in result.plans] == [1, 2, 3, 4]
    assert [plan.instance_id for plan in result.plans] == [14, 42, 23, 31]
    for plan, template, observation in zip(
        result.plans,
        fixed_e_problem_templates(),
        observations,
    ):
        local_centroid = np.asarray(
            polygon_centroid_mm(template.vertices_local_mm)
        )
        assert plan.current_centroid_mm == pytest.approx(
            observation.centroid_mm
        )
        assert plan.pick_grip_mm == pytest.approx(
            observation.grip_point_mm
        )
        assert plan.target_centroid_mm == pytest.approx(
            np.asarray(target.origin_xy_mm) + local_centroid
        )
        assert plan.target_theta_deg == 0.0
        assert plan.fit_rms_mm == pytest.approx(0.0, abs=1e-10)


def test_solver_rotates_target_centroids_about_explicit_target_origin():
    observations = make_observations()
    target = TargetPlacement(
        origin_xy_mm=(180.0, 60.0),
        rotation_deg=90.0,
    )

    result = FixedPuzzleSolver().solve(
        observations,
        templates=fixed_e_problem_templates(),
        target=target,
    )

    assert result.success is True
    target_rotation = rotation_matrix_deg(target.rotation_deg)
    for plan, template in zip(result.plans, fixed_e_problem_templates()):
        local_centroid = np.asarray(
            polygon_centroid_mm(template.vertices_local_mm)
        )
        expected = (
            np.asarray(target.origin_xy_mm)
            + target_rotation @ local_centroid
        )
        assert plan.target_centroid_mm == pytest.approx(expected)
        assert plan.target_theta_deg == 90.0


def test_solver_rotates_current_grip_offset_into_target_pose():
    observations = make_observations()
    target = TargetPlacement(
        origin_xy_mm=(175.0, 75.0),
        rotation_deg=20.0,
    )

    result = FixedPuzzleSolver().solve(
        observations,
        templates=fixed_e_problem_templates(),
        target=target,
    )

    assert result.success is True
    for plan, observation in zip(result.plans, observations):
        expected_delta = wrap_angle_deg(
            target.rotation_deg - plan.current_theta_deg
        )
        current_offset = (
            np.asarray(observation.grip_point_mm)
            - np.asarray(observation.centroid_mm)
        )
        expected_place = (
            np.asarray(plan.target_centroid_mm)
            + rotation_matrix_deg(expected_delta) @ current_offset
        )
        assert plan.delta_theta_deg == pytest.approx(expected_delta)
        assert plan.place_grip_mm == pytest.approx(expected_place)


def test_solver_applies_pick_translation_without_changing_place_or_theta():
    observations = make_observations()
    kwargs = {
        "templates": fixed_e_problem_templates(),
        "target": TargetPlacement(origin_xy_mm=(175.0, 75.0)),
    }
    baseline = FixedPuzzleSolver().solve(observations, **kwargs)
    tuned = FixedPuzzleSolver().solve(
        observations,
        **kwargs,
        pose_corrections=(
            FixedTemplatePoseCorrection(
                template_id=2,
                pick_translation_xy_mm=(1.5, -2.0),
            ),
        ),
    )

    assert baseline.success
    assert tuned.success
    baseline_plan = baseline.plans[1]
    tuned_plan = tuned.plans[1]
    assert tuned_plan.pick_grip_mm == pytest.approx(
        np.asarray(baseline_plan.pick_grip_mm) + (1.5, -2.0)
    )
    assert tuned_plan.place_grip_mm == pytest.approx(
        baseline_plan.place_grip_mm
    )
    assert tuned_plan.target_centroid_mm == pytest.approx(
        baseline_plan.target_centroid_mm
    )
    assert tuned_plan.delta_theta_deg == baseline_plan.delta_theta_deg
    assert tuned.plans[0] == baseline.plans[0]
    assert tuned.plans[2] == baseline.plans[2]
    assert tuned.plans[3] == baseline.plans[3]


def test_solver_normalizes_positive_180_degree_delta_to_negative_180():
    observations = make_observations(
        angles=(180.0, 0.0, 0.0, 0.0),
    )

    result = FixedPuzzleSolver().solve(
        observations,
        templates=fixed_e_problem_templates(),
        target=TargetPlacement(origin_xy_mm=(175.0, 75.0)),
    )

    assert result.success is True
    assert result.plans[0].current_theta_deg == pytest.approx(180.0)
    assert result.plans[0].delta_theta_deg == pytest.approx(-180.0)


def test_solver_keeps_target_angle_explicit_while_wrapping_only_delta():
    observations = make_observations(
        angles=(90.0, 90.0, 90.0, 90.0),
    )
    target = TargetPlacement(
        origin_xy_mm=(175.0, 75.0),
        rotation_deg=450.0,
    )

    result = FixedPuzzleSolver().solve(
        observations,
        templates=fixed_e_problem_templates(),
        target=target,
    )

    assert result.success is True
    assert all(plan.target_theta_deg == 450.0 for plan in result.plans)
    assert all(
        plan.delta_theta_deg == pytest.approx(0.0)
        for plan in result.plans
    )


def test_solver_propagates_match_failure_without_partial_plans():
    result = FixedPuzzleSolver().solve(
        make_observations()[:3],
        templates=fixed_e_problem_templates(),
        target=TargetPlacement(origin_xy_mm=(175.0, 75.0)),
    )

    assert result.success is False
    assert result.plans == []
    assert result.failure_reason == "wrong_piece_count"


def test_solver_keeps_template_plans_when_rms_exceeds_diagnostic_threshold():
    observations = make_observations()
    first = observations[0]
    distorted = first.vertices_mm.copy()
    distorted[0] += (10.0, -7.0)
    observations[0] = MetricPieceObservation(
        instance_id=first.instance_id,
        vertices_mm=distorted,
        centroid_mm=first.centroid_mm,
        grip_point_mm=first.grip_point_mm,
    )

    result = FixedPuzzleSolver().solve(
        observations,
        templates=fixed_e_problem_templates(),
        target=TargetPlacement(origin_xy_mm=(175.0, 75.0)),
        params=TemplateMatchParams(max_fit_rms_mm=0.1),
    )

    assert result.success is True
    assert result.failure_reason is None
    assert [plan.template_id for plan in result.plans] == [1, 2, 3, 4]
    assert result.plans[0].fit_rms_mm > 0.1


def test_solver_keeps_exact_fixed_template_geometry_despite_clearance_setting():
    observations = make_observations()
    target = TargetPlacement(
        origin_xy_mm=(175.0, 75.0),
        rotation_deg=90.0,
    )

    exact = FixedPuzzleSolver().solve(
        observations,
        templates=fixed_e_problem_templates(),
        target=target,
        placement_clearance_mm=0.0,
    )
    configured = FixedPuzzleSolver().solve(
        observations,
        templates=fixed_e_problem_templates(),
        target=target,
        placement_clearance_mm=5.0,
    )

    assert exact.success and configured.success
    for exact_plan, configured_plan in zip(exact.plans, configured.plans):
        assert configured_plan.target_centroid_mm == pytest.approx(
            exact_plan.target_centroid_mm
        )
        assert configured_plan.place_grip_mm == pytest.approx(
            exact_plan.place_grip_mm
        )


def test_solver_rejects_target_frame_different_from_observations():
    with pytest.raises(ValueError, match="frame_id"):
        FixedPuzzleSolver().solve(
            make_observations(),
            templates=fixed_e_problem_templates(),
            target=TargetPlacement(
                origin_xy_mm=(175.0, 75.0),
                frame_id="other_frame",
            ),
        )


def test_solver_rejects_wrong_target_type():
    with pytest.raises(ValueError, match="target"):
        FixedPuzzleSolver().solve(
            make_observations(),
            templates=fixed_e_problem_templates(),
            target={"origin_xy_mm": (175.0, 75.0)},
        )


def test_public_package_exports_complete_fixed_puzzle_api():
    from piece_vision import (
        FixedPuzzleResult,
        FixedPuzzleSolver as PublicSolver,
        FixedTemplateMatcher,
        MetricPieceObservation as PublicObservation,
        PiecePlacementPlan,
        PieceTemplate,
        TargetPlacement as PublicTarget,
        TemplateMatch,
        TemplateMatchingResult,
        TemplateMatchParams as PublicParams,
        fixed_e_problem_templates as public_templates,
    )

    assert FixedPuzzleResult.__name__ == "FixedPuzzleResult"
    assert FixedTemplateMatcher.__name__ == "FixedTemplateMatcher"
    assert PublicObservation.__name__ == "MetricPieceObservation"
    assert PiecePlacementPlan.__name__ == "PiecePlacementPlan"
    assert PieceTemplate.__name__ == "PieceTemplate"
    assert TemplateMatch.__name__ == "TemplateMatch"
    assert TemplateMatchingResult.__name__ == "TemplateMatchingResult"

    result = PublicSolver().solve(
        make_observations(),
        templates=public_templates(),
        target=PublicTarget(origin_xy_mm=(175.0, 75.0)),
        params=PublicParams(max_fit_rms_mm=2.0),
    )

    assert result.success is True
    assert [plan.template_id for plan in result.plans] == [1, 2, 3, 4]
    assert result.failure_reason is None
