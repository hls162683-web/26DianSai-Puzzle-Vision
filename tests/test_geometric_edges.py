import cv2
import numpy as np
import pytest

from piece_vision.geometric_solver.edges import (
    extract_edges,
    normalize_convex_polygon,
)
from piece_vision.geometric_solver.transforms import (
    align_reversed_edge,
    apply_rigid,
    rotation_matrix_deg,
    wrap_angle_deg,
)
def test_normalize_convex_polygon_preserves_shape_and_makes_positive_winding():
    source = np.array(
        [[0.0, 0.0], [0.0, 60.0], [100.0, 60.0], [100.0, 0.0]]
    )
    before = source.copy()

    normalized = normalize_convex_polygon(source)

    assert normalized.shape == (4, 2)
    assert normalized.dtype == np.float64
    assert normalized.flags.writeable is False
    assert cv2.contourArea(normalized.astype(np.float32), oriented=True) > 0
    np.testing.assert_array_equal(source, before)


@pytest.mark.parametrize(
    "vertices",
    [
        [[0, 0], [1, 1]],
        [[0, 0], [1, 0], [1, 1], [0.5, 0.5], [0, 1]],
        [[0, 0], [1, 0], [float("nan"), 1]],
        np.zeros((3, 1)),
    ],
)
def test_normalize_convex_polygon_rejects_invalid_geometry(vertices):
    with pytest.raises(ValueError, match="vertices_mm"):
        normalize_convex_polygon(vertices)


def test_extract_edges_keeps_polygon_connection_order():
    edges = extract_edges(
        3,
        np.array(
            [[0.0, 0.0], [100.0, 0.0], [100.0, 60.0], [0.0, 60.0]]
        ),
    )

    assert [(edge.piece_index, edge.edge_index) for edge in edges] == [
        (3, 0),
        (3, 1),
        (3, 2),
        (3, 3),
    ]
    assert edges[0].length_mm == pytest.approx(100.0)
    np.testing.assert_allclose(edges[-1].end_mm, [0.0, 0.0])
    assert all(not edge.start_mm.flags.writeable for edge in edges)
    assert all(not edge.end_mm.flags.writeable for edge in edges)


def test_align_reversed_edge_matches_midpoint_and_opposite_direction():
    source = extract_edges(
        1, np.array([[0, 0], [40, 0], [0, 20]], dtype=float)
    )[0]
    target = extract_edges(
        0, np.array([[100, 80], [100, 120], [80, 80]], dtype=float)
    )[0]

    rotation, translation, residual = align_reversed_edge(source, target)
    transformed = apply_rigid(
        np.vstack((source.start_mm, source.end_mm)),
        rotation,
        translation,
    )

    np.testing.assert_allclose(transformed[0], target.end_mm, atol=1e-9)
    np.testing.assert_allclose(transformed[1], target.start_mm, atol=1e-9)
    assert residual == pytest.approx(0.0, abs=1e-9)
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_align_reversed_edge_does_not_scale_length_mismatch():
    source = extract_edges(
        1, np.array([[0, 0], [40, 0], [0, 20]], dtype=float)
    )[0]
    target = extract_edges(
        0, np.array([[100, 80], [100, 122], [80, 80]], dtype=float)
    )[0]

    rotation, translation, residual = align_reversed_edge(source, target)
    transformed = apply_rigid(
        np.vstack((source.start_mm, source.end_mm)),
        rotation,
        translation,
    )

    assert np.linalg.norm(transformed[1] - transformed[0]) == pytest.approx(40.0)
    np.testing.assert_allclose(
        transformed.mean(axis=0),
        np.vstack((target.start_mm, target.end_mm)).mean(axis=0),
        atol=1e-9,
    )
    assert residual == pytest.approx(1.0)


def test_rotation_and_angle_helpers_follow_image_coordinate_convention():
    rotated = apply_rigid(
        np.array([[1.0, 0.0]]),
        rotation_matrix_deg(90.0),
        np.zeros(2),
    )
    np.testing.assert_allclose(rotated, [[0.0, 1.0]], atol=1e-9)
    assert wrap_angle_deg(180.0) == -180.0
    assert wrap_angle_deg(270.0) == -90.0
