import numpy as np
import pytest

from piece_vision.fixed_templates import (
    fixed_e_problem_templates,
    polygon_centroid_mm,
)
from piece_vision.metric_types import (
    MetricPieceObservation,
    PieceTemplate,
    TemplateMatchParams,
)
from piece_vision.template_matcher import FixedTemplateMatcher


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


def make_observations(
    *,
    angles=(25.0, -70.0, 135.0, -179.0),
    translations=((20, 30), (90, 15), (45, 110), (120, 80)),
    instance_ids=(41, 12, 33, 24),
    cyclic_shifts=(1, 2, 3, 1),
):
    observations = []
    for template, angle, translation, instance_id, shift in zip(
        fixed_e_problem_templates(),
        angles,
        translations,
        instance_ids,
        cyclic_shifts,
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
                vertices_mm=np.roll(vertices, shift, axis=0),
                centroid_mm=centroid,
                grip_point_mm=centroid + np.array([1.5, -0.5]),
            )
        )
    return observations


def assert_failed(result, reason):
    assert result.success is False
    assert result.matches == []
    assert result.failure_reason == reason


def test_match_recovers_identity_pose_and_input_centroid_after_shuffle():
    observations = make_observations()
    shuffled = [observations[index] for index in (2, 0, 3, 1)]

    result = FixedTemplateMatcher().match(
        shuffled,
        templates=fixed_e_problem_templates(),
    )

    assert result.success is True
    assert result.failure_reason is None
    assert [match.template_id for match in result.matches] == [1, 2, 3, 4]
    assert [match.instance_id for match in result.matches] == [41, 12, 33, 24]
    assert [match.current_theta_deg for match in result.matches] == pytest.approx(
        [25.0, -70.0, 135.0, -179.0],
        abs=1e-6,
    )
    for match, observation in zip(result.matches, observations):
        assert match.current_centroid_mm == pytest.approx(
            observation.centroid_mm
        )
        assert match.fit_rms_mm == pytest.approx(0.0, abs=1e-10)


def test_match_accepts_small_vertex_noise_within_rms_threshold():
    observations = make_observations()
    noisy = []
    noise = np.array(
        [[0.25, -0.10], [-0.15, 0.20], [0.10, 0.05], [-0.20, -0.10]]
    )
    for observation in observations:
        count = len(observation.vertices_mm)
        noisy.append(
            MetricPieceObservation(
                instance_id=observation.instance_id,
                vertices_mm=observation.vertices_mm + noise[:count],
                centroid_mm=observation.centroid_mm,
                grip_point_mm=observation.grip_point_mm,
            )
        )

    result = FixedTemplateMatcher().match(
        noisy,
        templates=fixed_e_problem_templates(),
        params=TemplateMatchParams(max_fit_rms_mm=0.5),
    )

    assert result.success is True
    assert [match.template_id for match in result.matches] == [1, 2, 3, 4]
    assert all(match.fit_rms_mm < 0.5 for match in result.matches)


@pytest.mark.parametrize("count", [3, 5])
def test_match_returns_wrong_piece_count_without_partial_matches(count):
    observations = make_observations()
    if count == 3:
        observations = observations[:3]
    else:
        extra = observations[0]
        observations.append(
            MetricPieceObservation(
                instance_id=99,
                vertices_mm=extra.vertices_mm,
                centroid_mm=extra.centroid_mm,
                grip_point_mm=extra.grip_point_mm,
            )
        )
    result = FixedTemplateMatcher().match(
        observations,
        templates=fixed_e_problem_templates(),
    )

    assert_failed(result, "wrong_piece_count")


def test_match_returns_unmatchable_vertex_count_for_five_vertices():
    observations = make_observations()
    first = observations[0]
    observations[0] = MetricPieceObservation(
        instance_id=first.instance_id,
        vertices_mm=np.vstack([first.vertices_mm, [[10, 10]]]),
        centroid_mm=first.centroid_mm,
        grip_point_mm=first.grip_point_mm,
    )

    result = FixedTemplateMatcher().match(
        observations,
        templates=fixed_e_problem_templates(),
    )

    assert_failed(result, "unmatchable_vertex_count")


def test_match_returns_no_assignment_when_two_observations_are_triangles():
    observations = make_observations()
    first = observations[0]
    observations[0] = MetricPieceObservation(
        instance_id=first.instance_id,
        vertices_mm=first.vertices_mm[:3],
        centroid_mm=first.centroid_mm,
        grip_point_mm=first.grip_point_mm,
    )

    result = FixedTemplateMatcher().match(
        observations,
        templates=fixed_e_problem_templates(),
    )

    assert_failed(result, "no_complete_assignment")


def test_match_rejects_fit_above_rms_threshold():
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

    result = FixedTemplateMatcher().match(
        observations,
        templates=fixed_e_problem_templates(),
        params=TemplateMatchParams(max_fit_rms_mm=0.1),
    )

    assert_failed(result, "fit_rms_exceeded")


def test_match_does_not_accept_mirrored_geometry_as_rotation():
    observations = make_observations(
        angles=(0, 0, 0, 0),
        translations=((20, 20), (20, 20), (20, 20), (20, 20)),
        cyclic_shifts=(0, 0, 0, 0),
    )
    first = observations[0]
    mirrored = first.vertices_mm.copy()
    mirrored[:, 0] = 80.0 - mirrored[:, 0]
    mirrored = mirrored[::-1]
    observations[0] = MetricPieceObservation(
        instance_id=first.instance_id,
        vertices_mm=mirrored,
        centroid_mm=first.centroid_mm,
        grip_point_mm=first.grip_point_mm,
    )

    result = FixedTemplateMatcher().match(
        observations,
        templates=fixed_e_problem_templates(),
        params=TemplateMatchParams(max_fit_rms_mm=0.01),
    )

    assert_failed(result, "fit_rms_exceeded")


def test_match_does_not_fit_scale():
    observations = make_observations()
    first = observations[0]
    center = np.asarray(first.centroid_mm)
    scaled = center + 1.2 * (first.vertices_mm - center)
    observations[0] = MetricPieceObservation(
        instance_id=first.instance_id,
        vertices_mm=scaled,
        centroid_mm=first.centroid_mm,
        grip_point_mm=first.grip_point_mm,
    )

    result = FixedTemplateMatcher().match(
        observations,
        templates=fixed_e_problem_templates(),
        params=TemplateMatchParams(max_fit_rms_mm=0.1),
    )

    assert_failed(result, "fit_rms_exceeded")


def test_match_rejects_duplicate_observation_ids():
    observations = make_observations()
    second = observations[1]
    observations[1] = MetricPieceObservation(
        instance_id=observations[0].instance_id,
        vertices_mm=second.vertices_mm,
        centroid_mm=second.centroid_mm,
        grip_point_mm=second.grip_point_mm,
    )

    with pytest.raises(ValueError, match="instance_id"):
        FixedTemplateMatcher().match(
            observations,
            templates=fixed_e_problem_templates(),
        )


def test_match_rejects_mixed_observation_frames():
    observations = make_observations()
    second = observations[1]
    observations[1] = MetricPieceObservation(
        instance_id=second.instance_id,
        vertices_mm=second.vertices_mm,
        centroid_mm=second.centroid_mm,
        grip_point_mm=second.grip_point_mm,
        frame_id="other_frame",
    )

    with pytest.raises(ValueError, match="frame_id"):
        FixedTemplateMatcher().match(
            observations,
            templates=fixed_e_problem_templates(),
        )


def test_match_rejects_non_four_or_duplicate_templates():
    templates = list(fixed_e_problem_templates())
    observations = make_observations()

    with pytest.raises(ValueError, match="exactly four"):
        FixedTemplateMatcher().match(
            observations,
            templates=templates[:3],
        )

    templates[1] = PieceTemplate(
        template_id=templates[0].template_id,
        vertices_local_mm=templates[1].vertices_local_mm,
    )
    with pytest.raises(ValueError, match="template_id"):
        FixedTemplateMatcher().match(
            observations,
            templates=templates,
        )


def test_match_rejects_wrong_parameter_type():
    with pytest.raises(ValueError, match="params"):
        FixedTemplateMatcher().match(
            make_observations(),
            templates=fixed_e_problem_templates(),
            params={"max_fit_rms_mm": 2.0},
        )
