"""Poker puzzle layout assembly – beam search, rectangle quality, 11-layer strategies.

Ported from E-puzzle-2026 puzzle_solver.py, adapted to mm-space coordinates
and PokerPiece/PokerPiecePose types.
"""

from __future__ import annotations

import heapq
import itertools
import math
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from piece_vision.poker_edge_matcher import (
    limit_matches_per_piece_pair,
    match_edge_ids,
    used_edge_set,
)
from piece_vision.poker_types import (
    PokerEdgeMatch,
    PokerLayoutState,
    PokerPiece,
    PokerPiecePose,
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


# ---------------------------------------------------------------------------
# Rigid transform helpers
# ---------------------------------------------------------------------------

def matrix_identity() -> np.ndarray:
    return np.eye(3, dtype=np.float32)


def apply_matrix(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    pts = points.reshape(-1, 2).astype(np.float32)
    ones = np.ones((len(pts), 1), dtype=np.float32)
    homo = np.hstack([pts, ones])
    mapped = homo @ matrix.T
    return mapped[:, :2]


def transform_from_edge(
    src0: np.ndarray,
    src1: np.ndarray,
    dst0: np.ndarray,
    dst1: np.ndarray,
    alignment: str = "midpoint",
) -> Tuple[np.ndarray, float]:
    """Rigid transform mapping an edge by midpoint or either endpoint."""
    src_vec = src1 - src0
    dst_vec = dst1 - dst0
    src_angle = math.atan2(float(src_vec[1]), float(src_vec[0]))
    dst_angle = math.atan2(float(dst_vec[1]), float(dst_vec[0]))
    theta = dst_angle - src_angle
    c = math.cos(theta)
    s = math.sin(theta)
    r = np.array([[c, -s], [s, c]], dtype=np.float32)
    if alignment == "start":
        t = dst0 - (r @ src0)
    elif alignment == "end":
        t = dst1 - (r @ src1)
    else:
        src_mid = (src0 + src1) * 0.5
        dst_mid = (dst0 + dst1) * 0.5
        t = dst_mid - (r @ src_mid)
    matrix = np.eye(3, dtype=np.float32)
    matrix[:2, :2] = r
    matrix[:2, 2] = t
    return matrix, _normalize_angle_deg(math.degrees(theta))


def make_pose(
    piece: PokerPiece, matrix: np.ndarray, theta_delta: float
) -> PokerPiecePose:
    polygon = apply_matrix(piece.vertices_mm, matrix)
    center = apply_matrix(
        np.array(piece.centroid_mm, dtype=np.float32).reshape(1, 2),
        matrix,
    )[0]
    return PokerPiecePose(
        piece_id=piece.instance_id,
        polygon_mm=polygon,
        center_mm=center,
        theta_delta_deg=_normalize_angle_deg(theta_delta),
        matrix=matrix.copy(),
    )


# ---------------------------------------------------------------------------
# Overlap computation
# ---------------------------------------------------------------------------

def polygon_overlap_area_mm(a: np.ndarray, b: np.ndarray) -> float:
    """Continuous polygon intersection area (shared edge = zero area)."""
    hull_a = cv2.convexHull(a.astype(np.float32)).reshape(-1, 2)
    hull_b = cv2.convexHull(b.astype(np.float32)).reshape(-1, 2)
    try:
        area, _ = cv2.intersectConvexConvex(hull_a, hull_b)
    except cv2.error:
        return 0.0
    return max(0.0, float(area))


def total_overlap_area(poses: Dict[int, PokerPiecePose]) -> float:
    ids = sorted(poses)
    total = 0.0
    for i, a_id in enumerate(ids):
        for b_id in ids[i + 1 :]:
            total += polygon_overlap_area_mm(
                poses[a_id].polygon_mm, poses[b_id].polygon_mm
            )
    return total


def total_overlap_penalty(poses: Dict[int, PokerPiecePose]) -> float:
    ids = sorted(poses)
    penalty = 0.0
    for i, a_id in enumerate(ids):
        a_area = max(
            cv2.contourArea(poses[a_id].polygon_mm.astype(np.float32)),
            1.0,
        )
        for b_id in ids[i + 1 :]:
            overlap = polygon_overlap_area_mm(
                poses[a_id].polygon_mm, poses[b_id].polygon_mm
            )
            b_area = max(
                cv2.contourArea(
                    poses[b_id].polygon_mm.astype(np.float32)
                ),
                1.0,
            )
            penalty += overlap / min(a_area, b_area)
    return penalty


# ---------------------------------------------------------------------------
# Layout quality metrics
# ---------------------------------------------------------------------------

def outer_edge_straightness_metrics(
    poses: Dict[int, PokerPiecePose],
) -> Dict[str, float]:
    if not poses:
        return {
            "error": 10.0,
            "mean_error_mm": float("inf"),
            "p90_error_mm": float("inf"),
        }
    points = np.vstack(
        [pose.polygon_mm for pose in poses.values()]
    ).astype(np.float32)
    hull = cv2.convexHull(points).reshape(-1, 2)
    if len(hull) < 3:
        return {
            "error": 10.0,
            "mean_error_mm": float("inf"),
            "p90_error_mm": float("inf"),
        }
    rect = cv2.minAreaRect(hull)
    rw, rh = rect[1]
    short_side = min(float(rw), float(rh))
    if short_side < 0.5:
        return {
            "error": 10.0,
            "mean_error_mm": float("inf"),
            "p90_error_mm": float("inf"),
        }

    box = cv2.boxPoints(rect).astype(np.float32)
    sample_step = max(0.5, short_side / 55.0)
    samples: List[np.ndarray] = []
    for idx, start in enumerate(hull):
        end = hull[(idx + 1) % len(hull)]
        count = max(
            2, int(math.ceil(float(np.linalg.norm(end - start)) / sample_step))
        )
        for ratio in np.linspace(0.0, 1.0, count, endpoint=False):
            samples.append(start * (1.0 - ratio) + end * ratio)

    sample_array = np.asarray(samples, dtype=np.float32)
    side_vectors = np.roll(box, -1, axis=0) - box
    deltas = sample_array[:, None, :] - box[None, :, :]
    cross = (
        side_vectors[None, :, 0] * deltas[:, :, 1]
        - side_vectors[None, :, 1] * deltas[:, :, 0]
    )
    side_lengths = np.maximum(np.linalg.norm(side_vectors, axis=1), 1e-6)
    distances = np.min(np.abs(cross) / side_lengths[None, :], axis=1)
    mean_error = (
        float(np.mean(distances)) if len(distances) else float("inf")
    )
    p90_error = (
        float(np.percentile(distances, 90))
        if len(distances)
        else float("inf")
    )

    normalized = (
        mean_error / short_side + 0.5 * p90_error / short_side
    )
    return {
        "error": float(normalized),
        "mean_error_mm": mean_error,
        "p90_error_mm": p90_error,
    }


def rectangle_metrics(
    poses: Dict[int, PokerPiecePose],
    gap_tolerance_mm: float = 0.0,
) -> Optional[Dict[str, float]]:
    if not poses:
        return None
    all_pts = np.vstack(
        [pose.polygon_mm for pose in poses.values()]
    ).astype(np.float32)
    hull = cv2.convexHull(all_pts).reshape(-1, 2)
    if len(hull) < 3:
        return None

    rect = cv2.minAreaRect(hull)
    rw, rh = rect[1]
    rect_area = max(float(rw * rh), 1.0)

    # Compute union area via raster (scaled mm → px)
    scale = 4.0  # px per mm for raster operations
    min_xy = np.floor(all_pts.min(axis=0) * scale - 8).astype(int)
    max_xy = np.ceil(all_pts.max(axis=0) * scale + 8).astype(int)
    size = np.maximum(max_xy - min_xy, 1)
    if size[0] > 1800 or size[1] > 1800:
        return None

    mask = np.zeros((int(size[1]), int(size[0])), dtype=np.uint8)
    shift = min_xy.astype(np.float32)
    for pose in poses.values():
        pts_scaled = np.round(pose.polygon_mm * scale - shift).astype(
            np.int32
        )
        cv2.fillPoly(mask, [pts_scaled], 255)

    if gap_tolerance_mm > 0.0:
        close_px = max(3, int(round(gap_tolerance_mm * scale)) | 1)
        close_px = min(close_px, 31)
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (close_px, close_px)
            ),
            iterations=1,
        )

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    union_area = max(float(np.count_nonzero(mask)), 1.0) / (scale * scale)
    fill_ratio = min(union_area / rect_area, 1.0)
    fill_error = 1.0 - fill_ratio

    aspect = max(rw, rh) / max(min(rw, rh), 1.0)
    aspect_error = min(abs(aspect - 1.4) / 1.4, 1.5)

    component_penalty = max(0, len(contours) - 1) * 0.35

    hull_contour = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(hull_contour, True)
    approx = (
        cv2.approxPolyDP(hull_contour, 0.035 * peri, True)
        if peri > 1e-6
        else hull_contour
    )
    vertex_count = len(approx)
    vertex_error = min(abs(vertex_count - 4) / 4.0, 1.5)

    straightness = outer_edge_straightness_metrics(poses)
    quality = (
        fill_error * 2.4
        + aspect_error * 1.8
        + vertex_error * 0.5
        + component_penalty
        + straightness["error"] * 1.8
    )
    return {
        "quality": float(quality),
        "fill_ratio": float(fill_ratio),
        "aspect": float(aspect),
        "vertex_count": float(vertex_count),
        "components": float(len(contours)),
        "straightness_error": float(straightness["error"]),
    }


def rectangle_quality(poses: Dict[int, PokerPiecePose]) -> float:
    metrics = rectangle_metrics(poses)
    if not metrics:
        return 10.0
    return float(metrics["quality"])


def is_rectangle_like(
    poses: Dict[int, PokerPiecePose],
    max_quality: float = 0.95,
) -> bool:
    metrics = rectangle_metrics(poses)
    if not metrics:
        return False
    return bool(
        metrics["quality"] <= max_quality
        and metrics["fill_ratio"] >= 0.84
        and metrics["components"] == 1
        and 4 <= metrics["vertex_count"] <= 10
        and 1.30 <= metrics["aspect"] <= 1.85
        and total_overlap_area(poses) <= 0.5
    )


def spread_penalty(poses: Dict[int, PokerPiecePose]) -> float:
    all_pts = np.vstack(
        [pose.polygon_mm for pose in poses.values()]
    ).astype(np.float32)
    min_xy = all_pts.min(axis=0)
    max_xy = all_pts.max(axis=0)
    size = max(float((max_xy - min_xy).max()), 1.0)
    total_area = sum(
        max(
            cv2.contourArea(pose.polygon_mm.astype(np.float32)), 0.0
        )
        for pose in poses.values()
    )
    return (size * size) / max(total_area, 1.0) * 0.003


# ---------------------------------------------------------------------------
# State scoring and expansion
# ---------------------------------------------------------------------------

def score_state(
    state: PokerLayoutState, complete: bool = False
) -> float:
    edge_score = sum(
        match.score for match in state.used_matches
    )
    overlap = total_overlap_penalty(state.poses)
    rect = rectangle_quality(state.poses) if complete else 0.0
    spread = spread_penalty(state.poses)
    return edge_score + overlap * 5.5 + rect * 5.0 + spread


def _piece_edge(
    piece: PokerPiece, edge_id: int
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(piece.vertices_mm)
    return (
        piece.vertices_mm[edge_id],
        piece.vertices_mm[(edge_id + 1) % n],
    )


def expand_state(
    state: PokerLayoutState,
    pieces_by_id: Dict[int, PokerPiece],
    matches: List[PokerEdgeMatch],
    alignment_modes: Tuple[str, ...] = ("midpoint",),
) -> List[PokerLayoutState]:
    expansions: List[PokerLayoutState] = []
    placed = set(state.poses)
    used_edges = used_edge_set(state.used_matches)

    for match in matches:
        a_placed = match.a_piece in placed
        b_placed = match.b_piece in placed
        if a_placed == b_placed:
            continue

        if a_placed:
            placed_id = match.a_piece
            new_id = match.b_piece
            new_edge_id = match.b_edge
            placed_edge_id = match.a_edge
            match_new_p0 = match.b_p0_mm
            match_new_p1 = match.b_p1_mm
            match_placed_p0 = match.a_p0_mm
            match_placed_p1 = match.a_p1_mm
        else:
            placed_id = match.b_piece
            new_id = match.a_piece
            new_edge_id = match.a_edge
            placed_edge_id = match.b_edge
            match_new_p0 = match.a_p0_mm
            match_new_p1 = match.a_p1_mm
            match_placed_p0 = match.b_p0_mm
            match_placed_p1 = match.b_p1_mm

        # Avoid duplicate pair expansions
        if any(
            {match.a_piece, match.b_piece}
            == {used.a_piece, used.b_piece}
            for used in state.used_matches
        ):
            continue

        match_edges = {
            (match.a_piece, edge_id)
            for edge_id in match.a_edges or (match.a_edge,)
        }
        match_edges.update(
            (match.b_piece, edge_id)
            for edge_id in match.b_edges or (match.b_edge,)
        )
        if used_edges.intersection(match_edges):
            continue

        placed_pose = state.poses[placed_id]
        new_piece = pieces_by_id[new_id]

        # Use match endpoints if available, else fall back to vertex coords
        if (
            match_new_p0 is not None
            and match_new_p1 is not None
            and match_placed_p0 is not None
            and match_placed_p1 is not None
        ):
            new_p0 = match_new_p0
            new_p1 = match_new_p1
            placed_p0_raw = match_placed_p0
            placed_p1_raw = match_placed_p1
        else:
            new_p0, new_p1 = _piece_edge(new_piece, new_edge_id)
            placed_p0_raw, placed_p1_raw = _piece_edge(
                pieces_by_id[placed_id], placed_edge_id
            )

        placed_p0, placed_p1 = apply_matrix(
            np.vstack([placed_p0_raw, placed_p1_raw]),
            placed_pose.matrix,
        )
        # Interior cut edges mate in opposite directions
        dst0, dst1 = placed_p1, placed_p0

        for alignment in alignment_modes:
            matrix, theta = transform_from_edge(
                new_p0, new_p1, dst0, dst1, alignment
            )
            new_pose = make_pose(new_piece, matrix, theta)

            new_poses = dict(state.poses)
            new_poses[new_id] = new_pose
            if total_overlap_penalty(new_poses) > 0.22:
                continue

            expanded = PokerLayoutState(
                new_poses, state.used_matches + [match]
            )
            expanded.score = score_state(expanded, complete=False)
            expansions.append(expanded)

    return expansions


def _rebuild_state_with_alignments(
    state: PokerLayoutState,
    pieces_by_id: Dict[int, PokerPiece],
    alignments: Tuple[str, ...],
) -> Optional[PokerLayoutState]:
    """Rebuild one fixed match tree with alternate seam endpoint alignment."""
    if len(alignments) != len(state.used_matches):
        return None

    identity = matrix_identity()
    root_id = min(
        state.poses,
        key=lambda piece_id: float(
            np.linalg.norm(state.poses[piece_id].matrix - identity)
        ),
    )
    if float(np.linalg.norm(state.poses[root_id].matrix - identity)) > 1e-3:
        return None

    rebuilt: Dict[int, PokerPiecePose] = {
        root_id: make_pose(pieces_by_id[root_id], identity, 0.0)
    }
    for match, alignment in zip(state.used_matches, alignments):
        a_placed = match.a_piece in rebuilt
        b_placed = match.b_piece in rebuilt
        if a_placed == b_placed:
            return None

        if a_placed:
            placed_id = match.a_piece
            new_id = match.b_piece
            new_edge_id = match.b_edge
            placed_edge_id = match.a_edge
            new_p0 = match.b_p0_mm
            new_p1 = match.b_p1_mm
            placed_p0_raw = match.a_p0_mm
            placed_p1_raw = match.a_p1_mm
        else:
            placed_id = match.b_piece
            new_id = match.a_piece
            new_edge_id = match.a_edge
            placed_edge_id = match.b_edge
            new_p0 = match.a_p0_mm
            new_p1 = match.a_p1_mm
            placed_p0_raw = match.b_p0_mm
            placed_p1_raw = match.b_p1_mm

        new_piece = pieces_by_id[new_id]
        if (
            new_p0 is None
            or new_p1 is None
            or placed_p0_raw is None
            or placed_p1_raw is None
        ):
            new_p0, new_p1 = _piece_edge(new_piece, new_edge_id)
            placed_p0_raw, placed_p1_raw = _piece_edge(
                pieces_by_id[placed_id], placed_edge_id
            )

        placed_p0, placed_p1 = apply_matrix(
            np.vstack([placed_p0_raw, placed_p1_raw]),
            rebuilt[placed_id].matrix,
        )
        matrix, theta = transform_from_edge(
            new_p0,
            new_p1,
            placed_p1,
            placed_p0,
            alignment,
        )
        rebuilt[new_id] = make_pose(new_piece, matrix, theta)

    if len(rebuilt) != len(state.poses):
        return None
    candidate = PokerLayoutState(rebuilt, list(state.used_matches))
    candidate.score = score_state(candidate, complete=True)
    return candidate


def refine_completed_state_alignments(
    state: PokerLayoutState,
    pieces_by_id: Dict[int, PokerPiece],
    complete_validator: Optional[
        Callable[[Dict[int, PokerPiecePose]], bool]
    ] = None,
) -> PokerLayoutState:
    """Resolve short detected seam edges without reopening the beam search.

    Midpoint alignment is normally stable. When contour simplification makes
    the two representations of a cut edge slightly different in length, one
    card boundary is shifted. The match tree is already fixed here, so at most
    3^3 layouts are tested for four fragments.
    """
    if len(state.poses) != 4 or len(state.used_matches) != 3:
        return state

    best = state
    best_quality = rectangle_quality(state.poses)
    best_overlap = total_overlap_area(state.poses)
    best_key = (best_quality + best_overlap * 0.04, best_overlap)

    for alignments in itertools.product(
        ("midpoint", "start", "end"), repeat=len(state.used_matches)
    ):
        if all(mode == "midpoint" for mode in alignments):
            continue
        candidate = _rebuild_state_with_alignments(
            state, pieces_by_id, alignments
        )
        if candidate is None:
            continue
        if (
            complete_validator is not None
            and not complete_validator(candidate.poses)
        ):
            continue
        overlap = total_overlap_area(candidate.poses)
        if overlap > 8.0:
            continue
        quality = rectangle_quality(candidate.poses)
        key = (quality + overlap * 0.04, overlap)
        if key < best_key:
            best = candidate
            best_key = key

    return best


# ---------------------------------------------------------------------------
# Beam search assembly (core)
# ---------------------------------------------------------------------------

def solve_layout_exhaustive(
    pieces: List[PokerPiece],
    matches: List[PokerEdgeMatch],
    params: PokerSolverParams,
    per_pair: int = 3,
    max_states_per_depth: int = 120,
    corner_code_ids: Optional[set[int]] = None,
    complete_validator: Optional[
        Callable[[Dict[int, PokerPiecePose]], bool]
    ] = None,
) -> Dict[int, PokerPiecePose]:
    """Beam search to find the best rectangular assembly of poker fragments."""
    if len(pieces) < 2 or len(pieces) > 4:
        return {}

    limited_matches = limit_matches_per_piece_pair(
        matches, per_pair=per_pair
    )
    if not limited_matches:
        return {}

    pieces_by_id = {p.instance_id: p for p in pieces}

    # Initialize: each piece alone as a state
    states: List[PokerLayoutState] = []
    for piece in pieces:
        states.append(
            PokerLayoutState(
                {
                    piece.instance_id: make_pose(
                        piece, matrix_identity(), 0.0
                    )
                },
                [],
            )
        )

    deadline = time.monotonic() + params.max_solver_time_ms / 1000.0
    complete_candidates: List[PokerLayoutState] = []

    # Beam search loop
    for depth in range(len(pieces) - 1):
        next_states: List[PokerLayoutState] = []
        for state in states:
            if time.monotonic() > deadline:
                break
            expansions = expand_state(
                state, pieces_by_id, limited_matches
            )
            for expanded in expansions:
                if len(expanded.poses) == len(pieces):
                    if (
                        complete_validator is not None
                        and not complete_validator(expanded.poses)
                    ):
                        continue
                    expanded.score = score_state(
                        expanded, complete=True
                    )
                    complete_candidates.append(expanded)
                else:
                    next_states.append(expanded)

        if time.monotonic() > deadline:
            break

        # Keep best states for next depth
        next_states.sort(key=lambda s: s.score)
        states = next_states[:max_states_per_depth]

    if not complete_candidates:
        # Best-effort: return the most complete partial state
        all_states = states + complete_candidates
        if not all_states:
            return {}
        best = min(all_states, key=lambda s: s.score)
        return best.poses if len(best.poses) == len(pieces) else {}

    # Refine only the best few midpoint layouts. This keeps the general beam
    # search small while correcting truncated seam endpoints on four fragments.
    complete_candidates.sort(
        key=lambda s: (
            rectangle_quality(s.poses),
            total_overlap_area(s.poses),
            s.score,
        )
    )
    refine_count = min(1, len(complete_candidates))
    for index in range(refine_count):
        complete_candidates[index] = refine_completed_state_alignments(
            complete_candidates[index],
            pieces_by_id,
            complete_validator,
        )

    # Rank complete candidates
    complete_candidates.sort(
        key=lambda s: (
            rectangle_quality(s.poses),
            total_overlap_area(s.poses),
            s.score,
        )
    )
    return complete_candidates[0].poses


# ---------------------------------------------------------------------------
# Layout bounds and normalization
# ---------------------------------------------------------------------------

def layout_bounds_rect(
    poses: Dict[int, PokerPiecePose],
) -> Tuple[float, float, float, float]:
    """Return (min_x, min_y, max_x, max_y) of the layout."""
    all_pts = np.vstack(
        [pose.polygon_mm for pose in poses.values()]
    ).astype(np.float32)
    return (
        float(all_pts[:, 0].min()),
        float(all_pts[:, 1].min()),
        float(all_pts[:, 0].max()),
        float(all_pts[:, 1].max()),
    )


def rotate_layout_180(
    poses: Dict[int, PokerPiecePose],
) -> Dict[int, PokerPiecePose]:
    """Rotate all pieces by 180° around the layout center."""
    if not poses:
        return {}
    min_x, min_y, max_x, max_y = layout_bounds_rect(poses)
    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5
    r = np.array([[-1, 0], [0, -1]], dtype=np.float32)
    t = np.array([2 * cx, 2 * cy], dtype=np.float32)

    result: Dict[int, PokerPiecePose] = {}
    for pid, pose in poses.items():
        new_poly = pose.polygon_mm @ r.T + t
        new_center = pose.center_mm @ r.T + t
        new_matrix = pose.matrix.copy()
        new_matrix[:2, :2] = new_matrix[:2, :2] @ r.T
        new_matrix[:2, 2] = (
            new_matrix[:2, :2] @ pose.center_mm
            + t
            - new_matrix[:2, :2] @ pose.center_mm
            if False
            else new_center - new_matrix[:2, :2] @ pose.center_mm
        )
        # Simpler approach: just compute from scratch
        result[pid] = PokerPiecePose(
            piece_id=pid,
            polygon_mm=new_poly,
            center_mm=new_center,
            theta_delta_deg=_normalize_angle_deg(
                pose.theta_delta_deg + 180.0
            ),
            matrix=new_matrix,
        )
    return result


def separate_layout_no_overlap(
    poses: Dict[int, PokerPiecePose],
    clearance_mm: float = 0.0,
    max_iterations: int = 8,
) -> Dict[int, PokerPiecePose]:
    """Radially separate overlapping pieces until no overlap remains."""
    if len(poses) <= 1:
        return dict(poses)

    result = {pid: PokerPiecePose(
        piece_id=pose.piece_id,
        polygon_mm=pose.polygon_mm.copy(),
        center_mm=pose.center_mm.copy(),
        theta_delta_deg=pose.theta_delta_deg,
        matrix=pose.matrix.copy(),
    ) for pid, pose in poses.items()}

    ids = sorted(result)
    for _ in range(max_iterations):
        moved = False
        for i, a_id in enumerate(ids):
            for b_id in ids[i + 1 :]:
                overlap = polygon_overlap_area_mm(
                    result[a_id].polygon_mm,
                    result[b_id].polygon_mm,
                )
                if overlap <= clearance_mm * 0.1:
                    continue
                # Push apart along centroid vector
                ca = result[a_id].center_mm
                cb = result[b_id].center_mm
                direction = ca - cb
                dist = float(np.linalg.norm(direction))
                if dist < 1e-6:
                    direction = np.array([1.0, 0.0], dtype=np.float32)
                    dist = 1.0
                direction = direction / dist
                push = direction * (clearance_mm * 0.6)

                for pid, sign in [(a_id, 1), (b_id, -1)]:
                    pose = result[pid]
                    offset = push * sign
                    new_poly = pose.polygon_mm + offset
                    new_center = pose.center_mm + offset
                    new_matrix = pose.matrix.copy()
                    new_matrix[:2, 2] += offset
                    result[pid] = PokerPiecePose(
                        piece_id=pid,
                        polygon_mm=new_poly,
                        center_mm=new_center,
                        theta_delta_deg=pose.theta_delta_deg,
                        matrix=new_matrix,
                    )
                moved = True
        if not moved:
            break
    return result
