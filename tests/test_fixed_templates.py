import numpy as np
import pytest

from piece_vision.fixed_templates import (
    fixed_e_problem_templates,
    polygon_centroid_mm,
)


EXPECTED_VERTICES = {
    1: [[0, 0], [20, 0], [36, 12], [0, 20]],
    2: [[20, 0], [100, 0], [100, 60]],
    3: [[0, 20], [36, 12], [76, 42], [0, 30]],
    4: [[0, 30], [76, 42], [100, 60], [0, 60]],
}

EXPECTED_AREAS_MM2 = {
    1: 480.0,
    2: 2400.0,
    3: 1080.0,
    4: 2040.0,
}

EXPECTED_CENTROIDS_MM = {
    1: (13.666666666666666, 9.0),
    2: (73.33333333333333, 20.0),
    3: (33.111111111111114, 26.77777777777778),
    4: (40.03921568627451, 48.411764705882355),
}


def signed_polygon_area(vertices):
    points = np.asarray(vertices, dtype=np.float64)
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * float(
        np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    )


def test_fixed_templates_have_exact_ids_vertices_and_vertex_counts():
    templates = fixed_e_problem_templates()

    assert isinstance(templates, tuple)
    assert [template.template_id for template in templates] == [1, 2, 3, 4]
    assert [len(template.vertices_local_mm) for template in templates] == [
        4,
        3,
        4,
        4,
    ]
    for template in templates:
        np.testing.assert_allclose(
            template.vertices_local_mm,
            EXPECTED_VERTICES[template.template_id],
        )


def test_fixed_templates_are_clockwise_and_cover_the_target_rectangle():
    templates = fixed_e_problem_templates()
    areas = {
        template.template_id: signed_polygon_area(template.vertices_local_mm)
        for template in templates
    }

    assert areas == pytest.approx(EXPECTED_AREAS_MM2)
    assert sum(areas.values()) == pytest.approx(100.0 * 60.0)
    assert all(area > 0 for area in areas.values())


def test_polygon_centroids_match_exact_template_geometry():
    for template in fixed_e_problem_templates():
        assert polygon_centroid_mm(
            template.vertices_local_mm
        ) == pytest.approx(EXPECTED_CENTROIDS_MM[template.template_id])


def test_template_vertices_are_read_only():
    template = fixed_e_problem_templates()[0]

    assert not template.vertices_local_mm.flags.writeable
    with pytest.raises(ValueError):
        template.vertices_local_mm[0] = (99, 99)


@pytest.mark.parametrize(
    "vertices",
    [
        [[0, 0], [1, 1], [2, 2]],
        [[0, 0], [1, 0], [2, 0], [3, 0]],
    ],
)
def test_polygon_centroid_rejects_zero_area(vertices):
    with pytest.raises(ValueError, match="area"):
        polygon_centroid_mm(vertices)
