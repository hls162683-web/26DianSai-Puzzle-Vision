"""Convex polygon normalization and complete-edge candidates."""

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class PuzzleEdge:
    """One directed edge in a piece polygon's connection order."""

    piece_index: int
    edge_index: int
    start_mm: np.ndarray
    end_mm: np.ndarray
    length_mm: float

    def __post_init__(self) -> None:
        for field_name in ("start_mm", "end_mm"):
            point = np.asarray(
                getattr(self, field_name),
                dtype=np.float64,
            ).copy()
            if point.shape != (2,) or not np.isfinite(point).all():
                raise ValueError(f"{field_name} must contain two finite values")
            point.flags.writeable = False
            object.__setattr__(self, field_name, point)


def normalize_convex_polygon(vertices_mm: object) -> np.ndarray:
    """Return a read-only, positive-winding convex polygon copy."""

    try:
        points = np.asarray(vertices_mm, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("vertices_mm must be a numeric point array") from error
    if (
        points.ndim != 2
        or points.shape[1:] != (2,)
        or not 3 <= len(points) <= 5
        or not np.isfinite(points).all()
    ):
        raise ValueError("vertices_mm must have shape (3..5, 2)")

    contour = points.astype(np.float32)
    if (
        not cv2.isContourConvex(contour)
        or abs(cv2.contourArea(contour, oriented=True)) <= 1e-9
    ):
        raise ValueError("vertices_mm must describe a convex polygon")

    result = points.copy()
    if cv2.contourArea(contour, oriented=True) < 0:
        result = result[::-1].copy()
    result.flags.writeable = False
    return result


def extract_edges(
    piece_index: int,
    polygon_mm: object,
) -> Tuple[PuzzleEdge, ...]:
    """Extract directed edges without changing polygon connection order."""

    if type(piece_index) is not int or piece_index < 0:
        raise ValueError("piece_index must be a non-negative integer")
    polygon = normalize_convex_polygon(polygon_mm)
    edges = []
    for edge_index, start in enumerate(polygon):
        end = polygon[(edge_index + 1) % len(polygon)]
        edges.append(
            PuzzleEdge(
                piece_index=piece_index,
                edge_index=edge_index,
                start_mm=start,
                end_mm=end,
                length_mm=float(np.linalg.norm(end - start)),
            )
        )
    return tuple(edges)
