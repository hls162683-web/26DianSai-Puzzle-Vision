"""Automatic per-frame metric uncertainty derived from observed geometry."""

from typing import Sequence

import numpy as np

from .edges import extract_edges, normalize_convex_polygon


def estimate_vision_uncertainty_mm(
    polygons: Sequence[object],
) -> float:
    """Estimate score/dedup scale without creating an acceptance threshold."""

    try:
        normalized = [
            normalize_convex_polygon(polygon) for polygon in polygons
        ]
    except TypeError as error:
        raise ValueError("polygons must be a non-empty sequence") from error
    if not normalized:
        raise ValueError("polygons must be a non-empty sequence")

    edges_by_piece = [
        extract_edges(piece_index, polygon)
        for piece_index, polygon in enumerate(normalized)
    ]
    nearest_differences = []
    for piece_index, edges in enumerate(edges_by_piece):
        other_lengths = [
            edge.length_mm
            for other_index, other_edges in enumerate(edges_by_piece)
            if other_index != piece_index
            for edge in other_edges
        ]
        if not other_lengths:
            continue
        for edge in edges:
            nearest_differences.append(
                min(
                    abs(edge.length_mm - other_length)
                    for other_length in other_lengths
                )
            )

    edge_evidence = (
        float(np.percentile(nearest_differences, 25.0))
        if nearest_differences
        else 0.0
    )
    scale_floor = np.median(
        [
            edge.length_mm
            for edges in edges_by_piece
            for edge in edges
        ]
    ) * 0.015
    estimate = float(max(edge_evidence, scale_floor))
    return float(np.clip(estimate, 0.5, 4.0))
