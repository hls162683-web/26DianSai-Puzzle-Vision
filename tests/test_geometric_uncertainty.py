import numpy as np

from piece_vision.geometric_solver.uncertainty import (
    estimate_vision_uncertainty_mm,
)


def test_uncertainty_is_finite_and_bounded_for_exact_geometry():
    polygons = [
        np.array([[0, 0], [25, 0], [25, 60], [0, 60]], dtype=float)
        for _ in range(4)
    ]

    uncertainty = estimate_vision_uncertainty_mm(polygons)

    assert 0.5 <= uncertainty <= 4.0


def test_area_and_edge_jitter_increase_automatic_uncertainty():
    exact = [
        np.array([[0, 0], [25, 0], [25, 60], [0, 60]], dtype=float)
        for _ in range(4)
    ]
    jittered = [
        exact[0],
        exact[1],
        exact[2],
        np.array([[0, 0], [31, 0], [31, 60], [0, 60]], dtype=float),
    ]

    assert estimate_vision_uncertainty_mm(
        jittered
    ) > estimate_vision_uncertainty_mm(exact)
