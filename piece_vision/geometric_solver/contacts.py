"""Deterministic complete and partial edge-contact candidates."""

from dataclasses import dataclass
from enum import Enum
from typing import Sequence, Tuple

import numpy as np

from .edges import PuzzleEdge


Interval = Tuple[float, float]


class ContactKind(str, Enum):
    """Whether both complete edges or one selected subsegment is shared."""

    COMPLETE = "complete"
    PARTIAL = "partial"


class AlignmentMode(str, Enum):
    """Discrete placement of a shorter edge along a longer edge."""

    COMPLETE = "complete"
    START = "start"
    MIDPOINT = "midpoint"
    END = "end"


@dataclass(frozen=True)
class EdgeContact:
    """One source-edge relation expressed in the target-edge frame."""

    target_piece: int
    target_edge: int
    source_piece: int
    source_edge: int
    kind: ContactKind
    mode: AlignmentMode
    target_interval: Interval
    source_interval: Interval
    overlap_ratio: float
    normalized_length_error: float


def _partial_intervals(ratio: float) -> Tuple[Interval, ...]:
    half_gap = 0.5 * (1.0 - ratio)
    return (
        (0.0, ratio),
        (half_gap, 0.5 * (1.0 + ratio)),
        (1.0 - ratio, 1.0),
    )


def build_edge_contacts(
    target_edges: Sequence[PuzzleEdge],
    source_edges: Sequence[PuzzleEdge],
    vision_uncertainty_mm: float,
) -> Tuple[EdgeContact, ...]:
    """Build every stable source-to-target edge relation."""

    try:
        uncertainty = float(vision_uncertainty_mm)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            "vision_uncertainty_mm must be positive"
        ) from error
    if not np.isfinite(uncertainty) or uncertainty <= 0:
        raise ValueError("vision_uncertainty_mm must be positive")
    try:
        targets = tuple(target_edges)
        sources = tuple(source_edges)
    except TypeError as error:
        raise ValueError("edges must be sequences") from error
    if any(not isinstance(edge, PuzzleEdge) for edge in targets + sources):
        raise ValueError("edges must contain PuzzleEdge instances")

    contacts = []
    for target in targets:
        for source in sources:
            longer = max(target.length_mm, source.length_mm)
            shorter = min(target.length_mm, source.length_mm)
            overlap_ratio = shorter / longer
            normalized_error = abs(
                target.length_mm - source.length_mm
            ) / longer

            if abs(target.length_mm - source.length_mm) <= uncertainty:
                contacts.append(
                    EdgeContact(
                        target_piece=target.piece_index,
                        target_edge=target.edge_index,
                        source_piece=source.piece_index,
                        source_edge=source.edge_index,
                        kind=ContactKind.COMPLETE,
                        mode=AlignmentMode.COMPLETE,
                        target_interval=(0.0, 1.0),
                        source_interval=(0.0, 1.0),
                        overlap_ratio=overlap_ratio,
                        normalized_length_error=normalized_error,
                    )
                )
                continue

            long_intervals = _partial_intervals(overlap_ratio)
            mode_intervals = tuple(
                zip(
                    (
                        AlignmentMode.START,
                        AlignmentMode.MIDPOINT,
                        AlignmentMode.END,
                    ),
                    long_intervals,
                )
            )
            for mode, long_interval in mode_intervals:
                target_interval = (
                    long_interval
                    if target.length_mm == longer
                    else (0.0, 1.0)
                )
                source_interval = (
                    long_interval
                    if source.length_mm == longer
                    else (0.0, 1.0)
                )
                contacts.append(
                    EdgeContact(
                        target_piece=target.piece_index,
                        target_edge=target.edge_index,
                        source_piece=source.piece_index,
                        source_edge=source.edge_index,
                        kind=ContactKind.PARTIAL,
                        mode=mode,
                        target_interval=target_interval,
                        source_interval=source_interval,
                        overlap_ratio=overlap_ratio,
                        normalized_length_error=normalized_error,
                    )
                )

    kind_order = {
        ContactKind.COMPLETE: 0,
        ContactKind.PARTIAL: 1,
    }
    mode_order = {
        AlignmentMode.COMPLETE: 0,
        AlignmentMode.START: 1,
        AlignmentMode.MIDPOINT: 2,
        AlignmentMode.END: 3,
    }
    contacts.sort(
        key=lambda contact: (
            kind_order[contact.kind],
            contact.normalized_length_error,
            contact.target_piece,
            contact.target_edge,
            contact.source_piece,
            contact.source_edge,
            mode_order[contact.mode],
        )
    )
    return tuple(contacts)
