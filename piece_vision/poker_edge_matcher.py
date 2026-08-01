"""Poker edge matching with length grouping and texture scoring.

Ported from E-puzzle-2026 puzzle_solver.py: length_based_matches,
score_edge_pair, texture_distance, and helpers.
"""

from __future__ import annotations

import math
from typing import List

import numpy as np

from piece_vision.poker_types import (
    PokerEdgeFeature,
    PokerEdgeMatch,
    PokerPiece,
    PokerSolverParams,
)


# ---------------------------------------------------------------------------
# Angle helpers
# ---------------------------------------------------------------------------

def _normalize_angle_deg(angle: float) -> float:
    while angle <= -180.0:
        angle += 360.0
    while angle > 180.0:
        angle -= 360.0
    return angle


def _angle_diff_deg(a: float, b: float) -> float:
    return abs(_normalize_angle_deg(a - b))


def _vector_angle_deg(vec: np.ndarray) -> float:
    return _normalize_angle_deg(
        math.degrees(math.atan2(float(vec[1]), float(vec[0])))
    )


def _angle_between_deg(a: np.ndarray, b: np.ndarray) -> float:
    return _angle_diff_deg(_vector_angle_deg(a), _vector_angle_deg(b))


# ---------------------------------------------------------------------------
# Texture distance functions
# ---------------------------------------------------------------------------

def texture_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Weighted L1 distance between two edge descriptors (reversed order)."""
    if len(a) == 0 or len(b) == 0:
        return 1.0
    n = min(len(a), len(b))
    aa = a[:n]
    bb = b[:n][::-1]
    weights = np.array([0.30, 0.85, 0.95, 1.15], dtype=np.float32)
    return float(np.mean(np.abs(aa - bb) * weights))


def informative_texture_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Texture score that does not mistake two blank edges for evidence."""
    if len(a) == 0 or len(b) == 0:
        return 1.0
    n = min(len(a), len(b))
    aa = a[:n]
    bb = b[:n][::-1]
    weights = np.array([0.30, 0.85, 0.95, 1.15], dtype=np.float32)
    base = float(np.mean(np.abs(aa - bb) * weights))
    activity_a = float(np.mean(aa[:, 3]))
    activity_b = float(np.mean(bb[:, 3]))

    # Two blank white edges are geometrically ambiguous, not a perfect match.
    if max(activity_a, activity_b) < 0.012:
        return 0.35
    if min(activity_a, activity_b) < 0.012:
        return float(
            min(1.0, 0.35 + max(activity_a, activity_b) * 1.5 + base * 0.5)
        )
    return float(
        min(1.0, base + abs(activity_a - activity_b) * 0.45)
    )


# ---------------------------------------------------------------------------
# Edge lookup helpers
# ---------------------------------------------------------------------------

def _edge_by_id(
    piece: PokerPiece, edge_id: int
) -> PokerEdgeFeature:
    for edge in piece.edges:
        if edge.edge_id == edge_id:
            return edge
    raise KeyError(edge_id)


def _piece_by_id(
    pieces: List[PokerPiece], piece_id: int
) -> PokerPiece:
    for piece in pieces:
        if piece.instance_id == piece_id:
            return piece
    raise KeyError(piece_id)


# ---------------------------------------------------------------------------
# Length group (used internally)
# ---------------------------------------------------------------------------

class _LengthGroup:
    """Internal helper for grouping edges by length."""

    def __init__(
        self,
        edges: list[tuple[int, int]],
        length: float,
        score: float,
        p0: np.ndarray,
        p1: np.ndarray,
    ):
        self.edges = edges
        self.length = length
        self.score = score
        self.p0 = p0
        self.p1 = p1


# ---------------------------------------------------------------------------
# Score a single edge pair
# ---------------------------------------------------------------------------

def score_edge_pair(
    ea: PokerEdgeFeature,
    eb: PokerEdgeFeature,
    params: PokerSolverParams,
    prefer_texture: bool = False,
) -> PokerEdgeMatch | None:
    """Score one edge pair by combined geometry and texture."""
    length_ratio = abs(ea.length_mm - eb.length_mm) / max(
        ea.length_mm, eb.length_mm, 1.0
    )
    if length_ratio > params.edge_length_tolerance:
        return None

    if prefer_texture:
        tex = informative_texture_distance(ea.descriptor, eb.descriptor)
        score = length_ratio * 0.28 + tex * 0.72
    else:
        tex = texture_distance(ea.descriptor, eb.descriptor)
        score = length_ratio * 0.72 + tex * 0.18

    return PokerEdgeMatch(
        a_piece=ea.piece_id,
        a_edge=ea.edge_id,
        b_piece=eb.piece_id,
        b_edge=eb.edge_id,
        score=float(score),
        geometry_score=float(length_ratio),
        texture_score=float(tex),
        a_p0_mm=ea.p0_mm.copy(),
        a_p1_mm=ea.p1_mm.copy(),
        b_p0_mm=eb.p0_mm.copy(),
        b_p1_mm=eb.p1_mm.copy(),
    )


# ---------------------------------------------------------------------------
# Full length-based matching
# ---------------------------------------------------------------------------

def length_based_matches(
    pieces: List[PokerPiece],
    params: PokerSolverParams,
    max_group_size: int = 2,
    prefer_texture: bool = False,
) -> List[PokerEdgeMatch]:
    """Generate edge match candidates by length grouping + texture scoring.

    This is the core match generator from E-puzzle-2026, adapted to work
    with PokerEdgeFeature (mm-space lengths, 4-channel descriptors).
    """
    by_id = {piece.instance_id: piece for piece in pieces}

    # --- Build singleton groups ---
    groups: List[_LengthGroup] = []
    for piece in pieces:
        for edge in piece.edges:
            groups.append(
                _LengthGroup(
                    edges=[(piece.instance_id, edge.edge_id)],
                    length=edge.length_mm,
                    score=0.0,
                    p0=edge.p0_mm.copy(),
                    p1=edge.p1_mm.copy(),
                )
            )

    # --- Build multi-edge groups (adjacent edges on same piece) ---
    for piece in pieces:
        n = len(piece.edges)
        for size in range(2, min(max_group_size, n) + 1):
            for start in range(n):
                selected = [
                    piece.edges[(start + offset) % n]
                    for offset in range(size)
                ]
                ids = [
                    (edge.piece_id, edge.edge_id) for edge in selected
                ]
                if len(set(ids)) != len(ids):
                    continue
                directions = [
                    edge.p1_mm - edge.p0_mm for edge in selected
                ]
                if any(
                    _angle_between_deg(
                        directions[idx], directions[idx + 1]
                    )
                    > 20.0
                    for idx in range(len(directions) - 1)
                ):
                    continue
                length = sum(edge.length_mm for edge in selected)
                chord = float(
                    np.linalg.norm(
                        selected[-1].p1_mm - selected[0].p0_mm
                    )
                )
                if chord < length * 0.94:
                    continue
                groups.append(
                    _LengthGroup(
                        edges=ids,
                        length=length,
                        score=0.035 * (size - 1),
                        p0=selected[0].p0_mm.copy(),
                        p1=selected[-1].p1_mm.copy(),
                    )
                )

    # --- Cross-group matching ---
    matches: List[PokerEdgeMatch] = []
    for i, ga in enumerate(groups):
        pieces_a = {pid for pid, _ in ga.edges}
        if len(pieces_a) != 1:
            continue
        a_piece = next(iter(pieces_a))
        for gb in groups[i + 1 :]:
            pieces_b = {pid for pid, _ in gb.edges}
            if len(pieces_b) != 1:
                continue
            b_piece = next(iter(pieces_b))
            if a_piece == b_piece:
                continue
            length_ratio = abs(ga.length - gb.length) / max(
                ga.length, gb.length, 1.0
            )
            if length_ratio > params.edge_length_tolerance:
                continue

            # Use the longest edge in each group for descriptor comparison
            aid = max(
                ga.edges,
                key=lambda item: _edge_by_id(
                    by_id[item[0]], item[1]
                ).length_mm,
            )
            bid = max(
                gb.edges,
                key=lambda item: _edge_by_id(
                    by_id[item[0]], item[1]
                ).length_mm,
            )
            ea = _edge_by_id(by_id[aid[0]], aid[1])
            eb = _edge_by_id(by_id[bid[0]], bid[1])

            if prefer_texture:
                tex = informative_texture_distance(
                    ea.descriptor, eb.descriptor
                )
                score = (
                    length_ratio * 0.28
                    + tex * 0.72
                    + ga.score
                    + gb.score
                )
            else:
                tex = texture_distance(ea.descriptor, eb.descriptor)
                score = (
                    length_ratio * 0.72
                    + tex * 0.18
                    + ga.score
                    + gb.score
                )

            matches.append(
                PokerEdgeMatch(
                    a_piece=aid[0],
                    a_edge=aid[1],
                    b_piece=bid[0],
                    b_edge=bid[1],
                    score=float(score),
                    geometry_score=float(length_ratio),
                    texture_score=float(tex),
                    a_p0_mm=ga.p0.copy(),
                    a_p1_mm=ga.p1.copy(),
                    b_p0_mm=gb.p0.copy(),
                    b_p1_mm=gb.p1.copy(),
                    a_edges=tuple(
                        edge_id
                        for _piece_id, edge_id in ga.edges
                    ),
                    b_edges=tuple(
                        edge_id
                        for _piece_id, edge_id in gb.edges
                    ),
                )
            )

    # --- Deduplicate: symmetric (piece, edges) ↔ (piece, edges) ---
    seen: set[
        tuple[
            tuple[int, tuple[int, ...]],
            tuple[int, tuple[int, ...]],
        ]
    ] = set()
    unique: List[PokerEdgeMatch] = []
    for match in sorted(matches, key=lambda item: item.score):
        side_a = (match.a_piece, match.a_edges or (match.a_edge,))
        side_b = (match.b_piece, match.b_edges or (match.b_edge,))
        key = tuple(sorted((side_a, side_b)))
        if key in seen:
            continue
        seen.add(key)
        unique.append(match)
    return unique


# ---------------------------------------------------------------------------
# Match filtering
# ---------------------------------------------------------------------------

def limit_matches_per_piece_pair(
    matches: List[PokerEdgeMatch], per_pair: int = 3
) -> List[PokerEdgeMatch]:
    """Keep at most `per_pair` diverse matches per piece-pair."""
    grouped: dict[
        tuple[int, int], List[PokerEdgeMatch]
    ] = {}
    for match in matches:
        key = tuple(sorted((match.a_piece, match.b_piece)))
        grouped.setdefault(key, []).append(match)

    limited: List[PokerEdgeMatch] = []
    for key in sorted(grouped):
        used_edges: set[
            frozenset[tuple[int, int]]
        ] = set()
        ordered = sorted(grouped[key], key=lambda item: item.score)
        selected: List[PokerEdgeMatch] = []
        for match in ordered:
            edge_a = frozenset(
                (match.a_piece, edge_id)
                for edge_id in match.a_edges or (match.a_edge,)
            )
            edge_b = frozenset(
                (match.b_piece, edge_id)
                for edge_id in match.b_edges or (match.b_edge,)
            )
            if edge_a in used_edges and edge_b in used_edges:
                continue
            selected.append(match)
            used_edges.add(edge_a)
            used_edges.add(edge_b)
            if len(selected) >= per_pair:
                break
        for match in ordered:
            if len(selected) >= per_pair:
                break
            if any(match is kept for kept in selected):
                continue
            selected.append(match)
        limited.extend(selected)
    return sorted(limited, key=lambda item: item.score)


def used_edge_set(
    matches: List[PokerEdgeMatch],
) -> set[tuple[int, int]]:
    """Collect all (piece_id, edge_id) pairs used in matches."""
    used: set[tuple[int, int]] = set()
    for match in matches:
        used.update(
            (match.a_piece, edge_id)
            for edge_id in match.a_edges or (match.a_edge,)
        )
        used.update(
            (match.b_piece, edge_id)
            for edge_id in match.b_edges or (match.b_edge,)
        )
    return used


def match_edge_ids(
    match: PokerEdgeMatch, piece_id: int
) -> tuple[int, ...]:
    """Return edge ids for a given piece in a match."""
    if piece_id == match.a_piece:
        return match.a_edges or (match.a_edge,)
    if piece_id == match.b_piece:
        return match.b_edges or (match.b_edge,)
    raise KeyError(piece_id)
