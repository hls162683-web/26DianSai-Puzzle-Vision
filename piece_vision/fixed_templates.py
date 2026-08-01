"""Exact target geometry for the fixed four-piece E-problem puzzle."""

from typing import Tuple

import numpy as np

from .metric_types import PieceTemplate, XY


A = (0.0, 0.0)
B = (20.0, 0.0)
C = (100.0, 0.0)
D = (100.0, 60.0)
E = (0.0, 60.0)
F = (0.0, 30.0)
G = (0.0, 20.0)
P = (36.0, 12.0)
Q = (76.0, 42.0)


_FIXED_E_PROBLEM_TEMPLATES = (
    PieceTemplate(template_id=1, vertices_local_mm=[A, B, P, G]),
    PieceTemplate(template_id=2, vertices_local_mm=[B, C, D]),
    PieceTemplate(template_id=3, vertices_local_mm=[G, P, Q, F]),
    PieceTemplate(template_id=4, vertices_local_mm=[F, Q, D, E]),
)


def fixed_e_problem_templates() -> Tuple[PieceTemplate, ...]:
    """Return the immutable templates in deterministic identity order."""

    return _FIXED_E_PROBLEM_TEMPLATES


def polygon_centroid_mm(vertices_mm: object) -> XY:
    """Return a polygon centroid using its connected vertex order."""

    try:
        points = np.asarray(vertices_mm, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("vertices_mm must be a numeric point array") from error
    if points.ndim != 2 or points.shape[1:] != (2,) or len(points) < 3:
        raise ValueError("vertices_mm must have shape (N, 2) with N >= 3")
    if not np.isfinite(points).all():
        raise ValueError("vertices_mm must contain only finite values")

    x = points[:, 0]
    y = points[:, 1]
    next_x = np.roll(x, -1)
    next_y = np.roll(y, -1)
    cross = x * next_y - next_x * y
    twice_area = float(np.sum(cross))
    if twice_area == 0.0:
        raise ValueError("polygon area must be non-zero")

    centroid_x = float(np.sum((x + next_x) * cross) / (3.0 * twice_area))
    centroid_y = float(np.sum((y + next_y) * cross) / (3.0 * twice_area))
    return centroid_x, centroid_y
