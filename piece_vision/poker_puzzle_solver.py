"""Top-level Mode-3 poker-card puzzle solver.

Orchestrates: feature extraction → corner matching → edge matching →
beam-search assembly → plan generation.  Outputs PiecePlacementPlan
compatible with the existing READY/PICK/PLACE state machine.
"""

from __future__ import annotations

import math
import itertools
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from piece_vision.metric_types import (
    MetricPieceObservation,
    PiecePlacementPlan,
    SolverDiagnostics,
    XY,
)
from piece_vision.poker_corner_matcher import detect_rank_corner_pairs
from piece_vision.poker_edge_matcher import (
    length_based_matches,
    limit_matches_per_piece_pair,
)
from piece_vision.poker_feature_extractor import (
    extract_poker_pieces_with_pixel_data,
)
from piece_vision.poker_layout_search import (
    layout_bounds_rect,
    make_pose,
    matrix_identity,
    expand_state,
    rectangle_quality,
    rectangle_metrics,
    rotate_layout_180,
    separate_layout_no_overlap,
    score_state,
    solve_layout_exhaustive,
    total_overlap_area,
)
from piece_vision.poker_types import (
    PokerPiece,
    PokerLayoutState,
    PokerPiecePose,
    PokerPuzzleResult,
    PokerSolverParams,
    PokerTarget,
    RankCornerCandidate,
    TargetAxis,
)
from piece_vision.rectangle_frame_solver import (
    RectangleFrameParams,
    RectangleFrameValidation,
    infer_rectangle_frame_from_polygons,
    validate_rectangle_frame_layout,
)


RANK_CORNER_THETA_TOLERANCE_DEG = 20.0


def _normalize_angle_deg(angle: float) -> float:
    while angle <= -180.0:
        angle += 360.0
    while angle > 180.0:
        angle -= 360.0
    return angle


class PokerPuzzleSolver:
    """Solves the poker-card puzzle given detected fragments and a BGR frame."""

    def solve(
        self,
        observations: Sequence[MetricPieceObservation],
        *,
        frame_bgr: np.ndarray,
        piece_contours_px: Sequence[np.ndarray],
        piece_masks_px: Sequence[np.ndarray],
        piece_vertices_px: Sequence[np.ndarray] | None = None,
        target: PokerTarget,
        params: PokerSolverParams,
    ) -> PokerPuzzleResult:
        """Run the complete poker-puzzle solving pipeline.

        Args:
            observations: Metric pieces in A4 mm coordinates.
            frame_bgr: Original 640×480 BGR camera frame.
            piece_contours_px: Raw pixel contours (one per observation).
            piece_masks_px: Per-piece binary masks (same size as frame).
            target: Where to place the assembled card on the A4 sheet.
            params: Solver tuning parameters.

        Returns:
            PokerPuzzleResult with PiecePlacementPlan list or failure reason.
        """
        t_start = time.monotonic()
        piece_count = len(observations)

        # --- Gate 1: piece count ---
        if piece_count < 2:
            return PokerPuzzleResult(
                success=False,
                plans=[],
                inferred_size_mm=None,
                failure_reason="too_few_pieces_for_poker",
            )
        if piece_count > 4:
            return PokerPuzzleResult(
                success=False,
                plans=[],
                inferred_size_mm=None,
                failure_reason="too_many_pieces_for_poker",
            )

        # --- Gate 2: extract poker features ---
        try:
            poker_pieces = extract_poker_pieces_with_pixel_data(
                frame_bgr,
                observations,
                piece_contours_px,
                piece_masks_px,
                params,
                piece_vertices_px=piece_vertices_px,
            )
        except Exception as exc:
            return PokerPuzzleResult(
                success=False,
                plans=[],
                inferred_size_mm=None,
                failure_reason=f"feature_extraction_failed:{type(exc).__name__}",
            )

        if not poker_pieces:
            return PokerPuzzleResult(
                success=False,
                plans=[],
                inferred_size_mm=None,
                failure_reason="no_valid_poker_pieces",
            )

        # --- Gate 3: corner rank pair detection ---
        corner_pairs = detect_rank_corner_pairs(
            frame_bgr, poker_pieces, params, max_pairs=12
        )
        corner_pair = corner_pairs[0] if corner_pairs else None
        corner_failure: str | None = None
        if corner_pair is None:
            corner_failure = "corner_pair_not_found"

        rectangular_result = self._solve_rectangular_quadrants(
            observations,
            poker_pieces,
            target,
            params,
            started_at=t_start,
            corner_pairs=corner_pairs,
        )
        if rectangular_result is not None and rectangular_result.success:
            return rectangular_result
        # --- Gate 4: edge matching ---
        edge_matches = length_based_matches(
            poker_pieces,
            params,
            prefer_texture=True,
        )
        if not edge_matches and corner_pair is not None:
            return self._rectangular_fallback_or_failure(
                observations,
                poker_pieces,
                target,
                params,
                started_at=t_start,
                primary_failure="no_edge_matches_found",
                corner_pairs=corner_pairs,
            )

        # --- Layer 1: Corner-constrained search ---
        # With two or three fragments, repeated suit marks are easily mistaken
        # for the repeated rank label.  Assemble the small search space from
        # real cut edges first, then use corner marks only to choose 0/180 deg.
        layout = {}
        if not layout and piece_count < 4 and edge_matches:
            layout = solve_layout_exhaustive(
                poker_pieces,
                edge_matches,
                params,
                per_pair=6,
                max_states_per_depth=240,
            )

        # --- Fallback: unconstrained beam search ---
        if (
            not layout
            and edge_matches
        ):
            layout = solve_layout_exhaustive(
                poker_pieces,
                edge_matches,
                params,
            )

        if not layout:
            return self._rectangular_fallback_or_failure(
                observations,
                poker_pieces,
                target,
                params,
                started_at=t_start,
                primary_failure=corner_failure or "layout_search_failed",
                corner_pairs=corner_pairs,
            )

        # --- Quality gate ---
        rect_quality = rectangle_quality(layout)
        overlap = total_overlap_area(layout)
        if rect_quality > 2.5 and overlap > 5.0:
            elapsed = (time.monotonic() - t_start) * 1000.0
            return PokerPuzzleResult(
                success=False,
                plans=[],
                inferred_size_mm=None,
                failure_reason="layout_quality_too_low",
                diagnostics=SolverDiagnostics(
                    stage="quality_rejected",
                    piece_count=piece_count,
                    defect_ratio=rect_quality,
                    overlap_area_mm2=overlap,
                    elapsed_ms=elapsed,
                ),
            )

        relaxed_corner_orientation = bool(corner_pairs)
        oriented = _select_card_orientation(
            layout,
            poker_pieces,
            corner_pairs=(),
        )
        if oriented is None:
            fallback_result = self._rectangular_fallback_or_failure(
                observations,
                poker_pieces,
                target,
                params,
                started_at=t_start,
                primary_failure="layout_not_rectangular",
                corner_pairs=corner_pairs,
            )
            if fallback_result.success:
                return fallback_result
            elapsed = (time.monotonic() - t_start) * 1000.0
            return PokerPuzzleResult(
                success=False,
                plans=[],
                inferred_size_mm=None,
                failure_reason="layout_not_rectangular",
                diagnostics=SolverDiagnostics(
                    stage="orientation_rejected",
                    piece_count=piece_count,
                    elapsed_ms=elapsed,
                    strategy="corner_edge_search",
                    confidence=0.0,
                    rectangle_quality=rect_quality,
                    overlap_area_mm2=overlap,
                    warning="layout_not_rectangular",
                ),
            )
        best_layout, visual_score, seam_score, confidence = oriented
        best_layout = _align_layout_to_portrait(
            best_layout,
            poker_pieces,
            corner_pairs=(),
        )
        rect_quality = rectangle_quality(best_layout)
        overlap = total_overlap_area(best_layout)
        if params.placement_clearance_mm > 0.0:
            best_layout = separate_layout_no_overlap(
                best_layout,
                clearance_mm=min(params.placement_clearance_mm, 0.75),
            )
            rect_quality = rectangle_quality(best_layout)
            overlap = total_overlap_area(best_layout)
        frame_validation = _validate_poker_rectangle_frame(best_layout)
        permitted_gap_failure = bool(
            frame_validation.failure_reason
            in {"area_mismatch", "layout_has_hole", "rectangle_has_gap"}
            and rect_quality <= 1.30
            and overlap <= 0.5
        )
        permitted_corner_noise = bool(
            frame_validation.failure_reason == "corner_angle_closure_invalid"
            and rect_quality <= 0.75
            and overlap <= 0.5
        )
        if (
            not frame_validation.success
            and not permitted_gap_failure
            and not permitted_corner_noise
        ):
            min_x, min_y, max_x, max_y = layout_bounds_rect(best_layout)
            inferred_size_mm = (round(max_x - min_x, 1), round(max_y - min_y, 1))
            elapsed = (time.monotonic() - t_start) * 1000.0
            return PokerPuzzleResult(
                success=False,
                plans=[],
                inferred_size_mm=inferred_size_mm,
                failure_reason="rectangle_frame_invalid",
                diagnostics=SolverDiagnostics(
                    stage="rectangle_frame_rejected",
                    piece_count=piece_count,
                    elapsed_ms=elapsed,
                    inferred_size_mm=inferred_size_mm,
                    defect_ratio=rect_quality,
                    overlap_area_mm2=overlap,
                    strategy="corner_edge_search",
                    confidence=0.0,
                    rectangle_quality=rect_quality,
                    visual_score=visual_score,
                    seam_score=seam_score,
                    warning=frame_validation.failure_reason,
                ),
            )

        # --- Infer target card size ---
        min_x, min_y, max_x, max_y = layout_bounds_rect(best_layout)
        inferred_w = max_x - min_x
        inferred_h = max_y - min_y
        inferred_size_mm = (round(inferred_w, 1), round(inferred_h, 1))

        # --- Global rotation: align long axis to target ---
        if inferred_w < inferred_h:
            # Already portrait (long axis = Y), which matches TargetAxis.Y
            pass
        else:
            # Landscape → rotate 90° for TargetAxis.Y
            # (In a full implementation this would apply 90° rotation;
            #  for simplicity we note that poker cards are usually portrait)
            pass

        # Try both 0° and 180° to minimize total rotation
        # --- Translate to target center ---
        min_x, min_y, max_x, max_y = layout_bounds_rect(best_layout)
        layout_center_x = (min_x + max_x) * 0.5
        layout_center_y = (min_y + max_y) * 0.5
        tx = target.center_xy_mm[0] - layout_center_x
        ty = target.center_xy_mm[1] - layout_center_y

        centered_layout: Dict[int, PokerPiecePose] = {}
        for pid, pose in best_layout.items():
            new_poly = pose.polygon_mm + np.array(
                [tx, ty], dtype=np.float32
            )
            new_center = pose.center_mm + np.array(
                [tx, ty], dtype=np.float32
            )
            new_matrix = pose.matrix.copy()
            new_matrix[:2, 2] += np.array([tx, ty], dtype=np.float32)
            centered_layout[pid] = PokerPiecePose(
                piece_id=pid,
                polygon_mm=new_poly,
                center_mm=new_center,
                theta_delta_deg=pose.theta_delta_deg,
                matrix=new_matrix,
            )

        # --- Apply placement clearance ---
        if params.placement_clearance_mm > 0:
            final_layout = separate_layout_no_overlap(
                centered_layout,
                clearance_mm=min(params.placement_clearance_mm, 0.75),
            )
        else:
            final_layout = centered_layout

        # --- Generate PiecePlacementPlan for each piece ---
        plans = _plans_from_layout(observations, final_layout)

        if len(plans) != piece_count:
            elapsed = (time.monotonic() - t_start) * 1000.0
            return PokerPuzzleResult(
                success=False,
                plans=[],
                inferred_size_mm=inferred_size_mm,
                failure_reason="plan_count_mismatch",
                diagnostics=SolverDiagnostics(
                    stage="plan_generation",
                    piece_count=piece_count,
                    elapsed_ms=elapsed,
                ),
            )

        elapsed = (time.monotonic() - t_start) * 1000.0
        diagnostics = SolverDiagnostics(
            stage="complete",
            piece_count=piece_count,
            elapsed_ms=elapsed,
            inferred_size_mm=inferred_size_mm,
            defect_ratio=rect_quality,
            overlap_area_mm2=overlap,
            strategy="corner_edge_search",
            confidence=confidence,
            rectangle_quality=rect_quality,
            visual_score=visual_score,
            seam_score=seam_score,
            warning=(
                "rank_corner_angle_relaxed"
                if relaxed_corner_orientation
                else None
            ),
        )

        return PokerPuzzleResult(
            success=True,
            plans=plans,
            inferred_size_mm=inferred_size_mm,
            failure_reason=None,
            diagnostics=diagnostics,
        )

    def _rectangular_fallback_or_failure(
        self,
        observations: Sequence[MetricPieceObservation],
        poker_pieces: Sequence[PokerPiece],
        target: PokerTarget,
        params: PokerSolverParams,
        *,
        started_at: float,
        primary_failure: str,
        corner_pairs: Sequence[
            tuple[RankCornerCandidate, RankCornerCandidate]
        ] | None = None,
    ) -> PokerPuzzleResult:
        result = self._solve_rectangular_quadrants(
            observations,
            poker_pieces,
            target,
            params,
            started_at=started_at,
            corner_pairs=corner_pairs,
        )
        if result is not None:
            return result
        elapsed = (time.monotonic() - started_at) * 1000.0
        return PokerPuzzleResult(
            success=False,
            plans=[],
            inferred_size_mm=None,
            failure_reason=primary_failure,
            diagnostics=SolverDiagnostics(
                stage=primary_failure,
                piece_count=len(observations),
                elapsed_ms=elapsed,
                strategy="rectangular_fallback_rejected",
                confidence=0.0,
                warning="rectangular_fallback_low_confidence",
            ),
        )

    def _solve_rectangular_quadrants(
        self,
        observations: Sequence[MetricPieceObservation],
        poker_pieces: Sequence[PokerPiece],
        target: PokerTarget,
        params: PokerSolverParams,
        *,
        started_at: float,
        corner_pairs: Sequence[
            tuple[RankCornerCandidate, RankCornerCandidate]
        ] | None = None,
    ) -> PokerPuzzleResult | None:
        if len(poker_pieces) != 4:
            return None
        if not all(_is_near_rectangle(piece) for piece in poker_pieces):
            return None

        total_area = sum(
            max(cv2.contourArea(piece.vertices_mm.astype(np.float32)), 1.0)
            for piece in poker_pieces
        )
        card_h = math.sqrt(total_area * 1.4)
        card_w = total_area / max(card_h, 1.0)
        if not (
            30.0 <= card_w <= 90.0
            and 45.0 <= card_h <= 130.0
            and 1.25 <= card_h / max(card_w, 1.0) <= 1.85
        ):
            return None

        target_center = np.asarray(target.center_xy_mm, dtype=np.float32)
        slots = ("tl", "tr", "br", "bl")
        best: tuple[float, float, dict[int, PokerPiecePose], dict[str, float]] | None = None
        ordered = tuple(poker_pieces)
        corner_piece_id_sets = tuple(
            {
                pair[0].piece_id,
                pair[1].piece_id,
            }
            for pair in (corner_pairs or ())
        )
        for permutation in itertools.permutations(ordered):
            if corner_piece_id_sets and not any(
                {
                    permutation[0].instance_id,
                    permutation[2].instance_id,
                }
                == pair_ids
                for pair_ids in corner_piece_id_sets
            ):
                continue
            base_rotations = tuple(
                -_estimate_theta_deg(piece.vertices_mm)
                for piece in permutation
            )
            for rotations in itertools.product((0.0, 90.0, 180.0, 270.0), repeat=4):
                layout = {}
                for piece, slot, base_rotation, rotation in zip(
                    permutation,
                    slots,
                    base_rotations,
                    rotations,
                ):
                    theta = base_rotation + rotation
                    pose = _pose_at(
                        piece,
                        target_center,
                        theta,
                    )
                    min_x, min_y = pose.polygon_mm.min(axis=0)
                    max_x, max_y = pose.polygon_mm.max(axis=0)
                    seam_delta = {
                        "tl": (target_center[0] - max_x, target_center[1] - max_y),
                        "tr": (target_center[0] - min_x, target_center[1] - max_y),
                        "br": (target_center[0] - min_x, target_center[1] - min_y),
                        "bl": (target_center[0] - max_x, target_center[1] - min_y),
                    }[slot]
                    layout[piece.instance_id] = _pose_at(
                        piece,
                        pose.center_mm + np.asarray(seam_delta, dtype=np.float32),
                        theta,
                    )
                min_x, min_y, max_x, max_y = layout_bounds_rect(layout)
                if (
                    target.long_axis is TargetAxis.Y
                    and (max_y - min_y) <= (max_x - min_x)
                ):
                    continue
                if corner_pairs and not _rank_corner_pairs_pose_ok(
                    poker_pieces,
                    layout,
                    corner_pairs,
                ):
                    continue
                metrics = rectangle_metrics(layout, gap_tolerance_mm=2.0)
                if not metrics:
                    continue
                overlap = total_overlap_area(layout)
                visual_score = _ink_symmetry_score(layout, ordered)
                seam_score = float(metrics["quality"])
                confidence = _rectangular_confidence(
                    metrics,
                    overlap,
                    visual_score,
                    seam_score,
                )
                if confidence < 0.58:
                    continue
                if visual_score > 0.42:
                    continue
                if metrics["fill_ratio"] < 0.80 or overlap > 8.0:
                    continue
                score = (
                    float(metrics["quality"]) * 1.8
                    + visual_score * 2.4
                    + overlap * 0.04
                    - confidence
                )
                if best is None or score < best[0]:
                    best = (
                        score,
                        confidence,
                        layout,
                        {
                            "rectangle_quality": float(metrics["quality"]),
                            "visual_score": float(visual_score),
                            "seam_score": seam_score,
                            "overlap_area_mm2": float(overlap),
                            "fill_ratio": float(metrics["fill_ratio"]),
                            "aspect": float(metrics["aspect"]),
                        },
                    )
        if best is None:
            return None

        _score, confidence, layout, metrics = best
        final_layout = (
            separate_layout_no_overlap(
                layout,
                clearance_mm=min(params.placement_clearance_mm, 0.75),
            )
            if params.placement_clearance_mm > 0.0
            else layout
        )
        plans = _plans_from_layout(observations, final_layout)
        if len(plans) != len(observations):
            return None
        min_x, min_y, max_x, max_y = layout_bounds_rect(final_layout)
        inferred_size_mm = (round(max_x - min_x, 1), round(max_y - min_y, 1))
        elapsed = (time.monotonic() - started_at) * 1000.0
        diagnostics = SolverDiagnostics(
            stage="complete",
            piece_count=len(observations),
            elapsed_ms=elapsed,
            inferred_size_mm=inferred_size_mm,
            defect_ratio=metrics["rectangle_quality"],
            overlap_area_mm2=metrics["overlap_area_mm2"],
            strategy="rectangular_quadrant_fallback",
            confidence=confidence,
            rectangle_quality=metrics["rectangle_quality"],
            visual_score=metrics["visual_score"],
            seam_score=metrics["seam_score"],
        )
        return PokerPuzzleResult(
            success=True,
            plans=plans,
            inferred_size_mm=inferred_size_mm,
            failure_reason=None,
            diagnostics=diagnostics,
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _solve_rank_anchored_layout(
    pieces: Sequence[PokerPiece],
    matches,
    corner_pairs: Sequence[
        tuple[RankCornerCandidate, RankCornerCandidate]
    ],
) -> Dict[int, PokerPiecePose]:
    """Fix the repeated rank at TL/BR, then place only the remaining pieces."""
    if len(pieces) != 4 or not corner_pairs:
        return {}
    by_id = {piece.instance_id: piece for piece in pieces}
    limited = limit_matches_per_piece_pair(list(matches), per_pair=4)
    total_area = sum(
        max(cv2.contourArea(piece.vertices_mm.astype(np.float32)), 1.0)
        for piece in pieces
    )
    card_width = math.sqrt(total_area / 1.4)
    card_height = total_area / max(card_width, 1.0)
    tl_target = np.array([0.0, 0.0], dtype=np.float32)
    br_target = np.array([card_width, card_height], dtype=np.float32)
    complete: list[PokerLayoutState] = []

    outer_corner_layouts: list[Dict[int, PokerPiecePose]] = []
    slot_data = (
        (
            np.array([card_width, 0.0], dtype=np.float32),
            np.array([-1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
        ),
        (
            np.array([0.0, card_height], dtype=np.float32),
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, -1.0], dtype=np.float32),
        ),
    )

    for pair in corner_pairs[:3]:
        for tl_candidate, br_candidate in (pair, pair[::-1]):
            tl_piece = by_id.get(tl_candidate.piece_id)
            br_piece = by_id.get(br_candidate.piece_id)
            if tl_piece is None or br_piece is None:
                continue
            rank_outer_edges = {
                tl_piece.instance_id: {
                    (tl_candidate.vertex_index - 1) % len(tl_piece.edges),
                    tl_candidate.vertex_index % len(tl_piece.edges),
                },
                br_piece.instance_id: {
                    (br_candidate.vertex_index - 1) % len(br_piece.edges),
                    br_candidate.vertex_index % len(br_piece.edges),
                },
            }

            def uses_rank_outer_edge(match) -> bool:
                for piece_id, edge_ids in rank_outer_edges.items():
                    if match.a_piece == piece_id:
                        matched = set(match.a_edges or (match.a_edge,))
                    elif match.b_piece == piece_id:
                        matched = set(match.b_edges or (match.b_edge,))
                    else:
                        continue
                    if matched.intersection(edge_ids):
                        return True
                return False

            internal_matches = [
                match for match in limited if not uses_rank_outer_edge(match)
            ]
            anchored = {
                tl_piece.instance_id: _rank_anchor_pose(
                    tl_piece,
                    tl_candidate,
                    tl_target,
                    bottom_right=False,
                ),
                br_piece.instance_id: _rank_anchor_pose(
                    br_piece,
                    br_candidate,
                    br_target,
                    bottom_right=True,
                ),
            }
            remaining = [
                piece
                for piece in pieces
                if piece.instance_id not in anchored
            ]
            for ordered in (remaining, remaining[::-1]):
                candidate_lists = [
                    _geometric_corner_candidates(piece) for piece in ordered
                ]
                for geometric_pair in itertools.product(*candidate_lists):
                    layout = dict(anchored)
                    for piece, candidate, slot in zip(
                        ordered, geometric_pair, slot_data
                    ):
                        target_corner, target_x, target_y = slot
                        layout[piece.instance_id] = _corner_anchor_pose(
                            piece,
                            candidate,
                            target_corner,
                            target_x,
                            target_y,
                        )
                    outer_corner_layouts.append(layout)
            states = [
                PokerLayoutState(
                    poses=anchored,
                    used_matches=[],
                )
            ]
            for _depth in range(2):
                next_states: list[PokerLayoutState] = []
                for state in states:
                    next_states.extend(
                        expand_state(
                            state,
                            by_id,
                            internal_matches,
                            alignment_modes=("midpoint", "start", "end"),
                        )
                    )
                next_states.sort(key=lambda state: state.score)
                states = next_states[:120]
            for state in states:
                if len(state.poses) != len(pieces):
                    continue
                state.score = score_state(state, complete=True)
                complete.append(state)

    if outer_corner_layouts:
        outer_corner_layouts.sort(
            key=lambda layout: (
                rectangle_quality(layout) + total_overlap_area(layout) * 0.04,
                total_overlap_area(layout),
            )
        )
        best_outer = outer_corner_layouts[0]
        if rectangle_quality(best_outer) <= 0.95:
            return best_outer
    if not complete:
        return {}

    def frame_error(state: PokerLayoutState) -> float:
        points = np.vstack([pose.polygon_mm for pose in state.poses.values()])
        min_x, min_y = points.min(axis=0)
        max_x, max_y = points.max(axis=0)
        overflow = (
            max(0.0, -float(min_x))
            + max(0.0, -float(min_y))
            + max(0.0, float(max_x) - card_width)
            + max(0.0, float(max_y) - card_height)
        )
        bounds_error = (
            abs(float(min_x))
            + abs(float(min_y))
            + abs(float(max_x) - card_width)
            + abs(float(max_y) - card_height)
        )
        return overflow * 4.0 + bounds_error

    complete.sort(
        key=lambda state: (
            frame_error(state),
            rectangle_quality(state.poses),
            total_overlap_area(state.poses),
            state.score,
        )
    )
    return complete[0].poses


def _geometric_corner_candidates(
    piece: PokerPiece,
) -> list[RankCornerCandidate]:
    candidates: list[RankCornerCandidate] = []
    polygon = piece.polygon_px.astype(np.float32)
    for vertex_index, corner in enumerate(polygon):
        previous = polygon[(vertex_index - 1) % len(polygon)] - corner
        following = polygon[(vertex_index + 1) % len(polygon)] - corner
        previous /= max(float(np.linalg.norm(previous)), 1e-6)
        following /= max(float(np.linalg.norm(following)), 1e-6)
        angle = math.degrees(
            math.acos(float(np.clip(np.dot(previous, following), -1.0, 1.0)))
        )
        if not 72.0 <= angle <= 108.0:
            continue
        if float(np.cross(previous, following)) > 0.0:
            axis_x, axis_y = previous, following
        else:
            axis_x, axis_y = following, previous
        candidates.append(
            RankCornerCandidate(
                piece_id=piece.instance_id,
                vertex_index=vertex_index,
                axis_x=axis_x.astype(np.float32),
                axis_y=axis_y.astype(np.float32),
                crop=np.empty((0, 0), dtype=np.uint8),
            )
        )
    return candidates

def _select_card_orientation(
    layout: Dict[int, PokerPiecePose],
    pieces: Sequence[PokerPiece],
    *,
    corner_pairs: Sequence[
        tuple[RankCornerCandidate, RankCornerCandidate]
    ] | None = None,
    corner_pair: tuple[RankCornerCandidate, RankCornerCandidate] | None = None,
) -> tuple[Dict[int, PokerPiecePose], float, float, float] | None:
    if corner_pairs is None:
        corner_pairs = (corner_pair,) if corner_pair is not None else ()
    else:
        corner_pairs = tuple(corner_pairs)
    candidates = [layout, rotate_layout_180(layout)]
    candidates.extend(_row_pair_rotation_candidates(layout))
    ranked: list[tuple[float, Dict[int, PokerPiecePose], float, float, float]] = []
    seen: set[tuple[tuple[int, tuple[float, float], float], ...]] = set()
    for candidate in candidates:
        if not candidate:
            continue
        signature = tuple(
            sorted(
                (
                    piece_id,
                    (
                        round(float(pose.center_mm[0]), 2),
                        round(float(pose.center_mm[1]), 2),
                    ),
                    round(float(pose.theta_delta_deg), 2),
                )
                for piece_id, pose in candidate.items()
            )
        )
        if signature in seen:
            continue
        seen.add(signature)
        if corner_pairs and not _rank_corner_pairs_pose_ok(
            pieces,
            candidate,
            corner_pairs,
        ):
            continue
        metrics = rectangle_metrics(candidate, gap_tolerance_mm=2.0)
        if not metrics:
            continue
        overlap = total_overlap_area(candidate)
        visual_score = _ink_symmetry_score(candidate, pieces)
        seam_score = float(metrics["quality"])
        confidence = _corner_edge_confidence(
            metrics,
            overlap,
            visual_score,
            seam_score,
            has_corner_pair=bool(corner_pairs),
        )
        score = (
            seam_score * 1.4
            + visual_score * 1.8
            + overlap * 0.04
            + _total_rotation_cost(candidate) * 0.01
            - confidence
        )
        ranked.append((score, candidate, visual_score, seam_score, confidence))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[0])
    _score, best, visual_score, seam_score, confidence = ranked[0]
    return best, visual_score, seam_score, confidence


def _validate_poker_rectangle_frame(
    layout: Dict[int, PokerPiecePose],
) -> RectangleFrameValidation:
    polygons = {
        piece_id: pose.polygon_mm.astype(np.float64)
        for piece_id, pose in layout.items()
    }
    frame = infer_rectangle_frame_from_polygons(polygons)
    return validate_rectangle_frame_layout(
        polygons,
        frame,
        RectangleFrameParams(
            boundary_tolerance_mm=3.0,
            angle_tolerance_deg=18.0,
            max_overlap_area_mm2=8.0,
            max_gap_ratio=0.08,
            max_hole_area_mm2=20.0,
            max_area_error_ratio=0.08,
            min_outer_contribution_mm=4.0,
            raster_scale_px_per_mm=2.0,
        ),
    )


def _row_pair_rotation_candidates(
    layout: Dict[int, PokerPiecePose],
) -> list[Dict[int, PokerPiecePose]]:
    if len(layout) != 4:
        return []
    ordered = sorted(layout, key=lambda piece_id: float(layout[piece_id].center_mm[1]))
    top = tuple(ordered[:2])
    bottom = tuple(ordered[-2:])
    return [
        _rotate_piece_group_180(layout, top),
        _rotate_piece_group_180(layout, bottom),
        _rotate_piece_group_180(_rotate_piece_group_180(layout, top), bottom),
    ]


def _rotate_piece_group_180(
    layout: Dict[int, PokerPiecePose],
    group_ids: Sequence[int],
) -> Dict[int, PokerPiecePose]:
    group_ids = tuple(group_ids)
    if not group_ids:
        return dict(layout)
    points = np.vstack([layout[piece_id].polygon_mm for piece_id in group_ids])
    center = (points.min(axis=0) + points.max(axis=0)) * 0.5
    matrix = np.eye(3, dtype=np.float32)
    matrix[0, 0] = -1.0
    matrix[1, 1] = -1.0
    matrix[0, 2] = float(center[0] * 2.0)
    matrix[1, 2] = float(center[1] * 2.0)
    rotated = dict(layout)
    for piece_id in group_ids:
        pose = layout[piece_id]
        rotated[piece_id] = PokerPiecePose(
            piece_id=piece_id,
            polygon_mm=_transform_points(pose.polygon_mm, matrix),
            center_mm=_transform_points(pose.center_mm.reshape(1, 2), matrix)[0],
            theta_delta_deg=_normalize_angle_deg(pose.theta_delta_deg + 180.0),
            matrix=matrix @ pose.matrix,
        )
    return rotated


def _transform_layout_rigid(
    layout: Dict[int, PokerPiecePose],
    *,
    center_mm: np.ndarray,
    theta_deg: float,
) -> Dict[int, PokerPiecePose]:
    theta = math.radians(theta_deg)
    rotation = np.array(
        [
            [math.cos(theta), -math.sin(theta)],
            [math.sin(theta), math.cos(theta)],
        ],
        dtype=np.float32,
    )
    center = np.asarray(center_mm, dtype=np.float32)
    global_matrix = np.eye(3, dtype=np.float32)
    global_matrix[:2, :2] = rotation
    global_matrix[:2, 2] = center - rotation @ center

    transformed: Dict[int, PokerPiecePose] = {}
    for piece_id, pose in layout.items():
        transformed[piece_id] = PokerPiecePose(
            piece_id=piece_id,
            polygon_mm=_transform_points(pose.polygon_mm, global_matrix),
            center_mm=_transform_points(
                pose.center_mm.reshape(1, 2), global_matrix
            )[0],
            theta_delta_deg=_normalize_angle_deg(
                pose.theta_delta_deg + theta_deg
            ),
            matrix=global_matrix @ pose.matrix,
        )
    return transformed


def _align_layout_to_portrait(
    layout: Dict[int, PokerPiecePose],
    pieces: Sequence[PokerPiece],
    *,
    corner_pairs: Sequence[
        tuple[RankCornerCandidate, RankCornerCandidate]
    ] = (),
) -> Dict[int, PokerPiecePose]:
    """Rotate a solved assembly as one rigid body onto the portrait axes."""
    if not layout:
        return {}
    points = np.vstack(
        [pose.polygon_mm for pose in layout.values()]
    ).astype(np.float32)
    rectangle = cv2.minAreaRect(points)
    box = cv2.boxPoints(rectangle).astype(np.float32)
    edge_vectors = np.roll(box, -1, axis=0) - box
    long_edge = edge_vectors[
        int(np.argmax(np.linalg.norm(edge_vectors, axis=1)))
    ]
    long_angle_deg = math.degrees(
        math.atan2(float(long_edge[1]), float(long_edge[0]))
    )
    base_theta = _normalize_angle_deg(90.0 - long_angle_deg)
    center = np.asarray(rectangle[0], dtype=np.float32)
    candidates = [
        _transform_layout_rigid(
            layout,
            center_mm=center,
            theta_deg=theta,
        )
        for theta in (
            base_theta,
            _normalize_angle_deg(base_theta + 180.0),
        )
    ]

    def rank(candidate: Dict[int, PokerPiecePose]) -> tuple[int, float]:
        corner_valid = bool(
            corner_pairs
            and _rank_corner_pairs_pose_ok(
                pieces,
                candidate,
                corner_pairs,
            )
        )
        return (0 if corner_valid else 1, _total_rotation_cost(candidate))

    return min(candidates, key=rank)


def _rank_corner_pair_pose_ok(
    pieces: Sequence[PokerPiece],
    layout: Dict[int, PokerPiecePose],
    corner_pair: tuple[RankCornerCandidate, RankCornerCandidate],
) -> bool:
    if len(layout) < 2 or len(layout) > 4:
        return False
    min_x, min_y, max_x, max_y = layout_bounds_rect(layout)
    width = max_x - min_x
    height = max_y - min_y
    destinations = {
        "tl": np.array([min_x, min_y], dtype=np.float32),
        "br": np.array([max_x, max_y], dtype=np.float32),
    }
    by_id = {piece.instance_id: piece for piece in pieces}
    assigned: dict[str, tuple[RankCornerCandidate, PokerPiecePose]] = {}
    max_distance = max(5.0, min(width, height) * 0.22)
    for candidate in corner_pair:
        piece = by_id.get(candidate.piece_id)
        pose = layout.get(candidate.piece_id)
        if (
            piece is None
            or pose is None
            or candidate.vertex_index >= len(piece.vertices_mm)
        ):
            return False
        source_corner = piece.vertices_mm[candidate.vertex_index].reshape(1, 2)
        mapped = _transform_points(source_corner, pose.matrix)[0]
        side = min(
            destinations,
            key=lambda name: float(np.linalg.norm(mapped - destinations[name])),
        )
        if (
            side in assigned
            or float(np.linalg.norm(mapped - destinations[side])) > max_distance
        ):
            return False
        assigned[side] = (candidate, pose)
    if set(assigned) != set(destinations):
        return False

    for side, (candidate, pose) in assigned.items():
        piece = by_id[candidate.piece_id]
        expected = _rank_anchor_pose(
            piece,
            candidate,
            destinations[side],
            bottom_right=side == "br",
        )
        if (
            abs(_normalize_angle_deg(pose.theta_delta_deg - expected.theta_delta_deg))
            > RANK_CORNER_THETA_TOLERANCE_DEG
        ):
            return False
    return True


def _rank_corner_pairs_pose_ok(
    pieces: Sequence[PokerPiece],
    layout: Dict[int, PokerPiecePose],
    corner_pairs: Sequence[tuple[RankCornerCandidate, RankCornerCandidate]],
) -> bool:
    return any(
        _rank_corner_pair_pose_ok(pieces, layout, corner_pair)
        for corner_pair in corner_pairs
    )


def _layout_has_rank_corner_diagonal(
    pieces: Sequence[PokerPiece],
    layout: Dict[int, PokerPiecePose],
    corner_pairs: Sequence[tuple[RankCornerCandidate, RankCornerCandidate]],
) -> bool:
    if not corner_pairs or len(layout) < 2:
        return False
    min_x, min_y, max_x, max_y = layout_bounds_rect(layout)
    width = max_x - min_x
    height = max_y - min_y
    destinations = {
        "tl": np.array([min_x, min_y], dtype=np.float32),
        "br": np.array([max_x, max_y], dtype=np.float32),
    }
    max_distance = max(5.0, min(width, height) * 0.22)
    by_id = {piece.instance_id: piece for piece in pieces}
    for corner_pair in corner_pairs:
        sides: set[str] = set()
        for candidate in corner_pair:
            piece = by_id.get(candidate.piece_id)
            pose = layout.get(candidate.piece_id)
            if piece is None or pose is None or candidate.vertex_index >= len(piece.vertices_mm):
                break
            source_corner = piece.vertices_mm[candidate.vertex_index].reshape(1, 2)
            mapped = _transform_points(source_corner, pose.matrix)[0]
            side = min(
                destinations,
                key=lambda name: float(np.linalg.norm(mapped - destinations[name])),
            )
            if float(np.linalg.norm(mapped - destinations[side])) > max_distance:
                break
            sides.add(side)
        if sides == set(destinations):
            return True
    return False


def _rank_anchor_pose(
    piece: PokerPiece,
    candidate: RankCornerCandidate,
    target_corner: np.ndarray,
    *,
    bottom_right: bool,
) -> PokerPiecePose:
    axis_x, axis_y = _rank_corner_axes_mm(piece, candidate)
    source_x = axis_x / max(float(np.linalg.norm(axis_x)), 1e-6)
    source_y = np.array([-source_x[1], source_x[0]], dtype=np.float32)
    if float(np.dot(source_y, axis_y)) < 0.0:
        source_y = -source_y
    target_x = np.array(
        [-1.0, 0.0] if bottom_right else [1.0, 0.0],
        dtype=np.float32,
    )
    target_y = np.array(
        [0.0, -1.0] if bottom_right else [0.0, 1.0],
        dtype=np.float32,
    )
    rotation = np.outer(target_x, source_x) + np.outer(target_y, source_y)
    source_corner = piece.vertices_mm[candidate.vertex_index]
    matrix = np.eye(3, dtype=np.float32)
    matrix[:2, :2] = rotation
    matrix[:2, 2] = target_corner - rotation @ source_corner
    theta = math.degrees(math.atan2(float(rotation[1, 0]), float(rotation[0, 0])))
    return _pose_with_matrix(piece, matrix, theta)


def _corner_anchor_pose(
    piece: PokerPiece,
    candidate: RankCornerCandidate,
    target_corner: np.ndarray,
    target_x: np.ndarray,
    target_y: np.ndarray,
) -> PokerPiecePose:
    polygon = piece.vertices_mm.astype(np.float32)
    vertex_index = candidate.vertex_index
    corner = polygon[vertex_index]
    previous = polygon[(vertex_index - 1) % len(polygon)] - corner
    following = polygon[(vertex_index + 1) % len(polygon)] - corner
    target_handedness = float(np.cross(target_x, target_y))
    if float(np.cross(previous, following)) * target_handedness >= 0.0:
        axis_x, axis_y = previous, following
    else:
        axis_x, axis_y = following, previous

    source_x = axis_x / max(float(np.linalg.norm(axis_x)), 1e-6)
    source_y = np.array([-source_x[1], source_x[0]], dtype=np.float32)
    if float(np.dot(source_y, axis_y)) < 0.0:
        source_y = -source_y

    rotation = np.outer(target_x, source_x) + np.outer(target_y, source_y)
    matrix = np.eye(3, dtype=np.float32)
    matrix[:2, :2] = rotation
    matrix[:2, 2] = target_corner - rotation @ corner
    theta = math.degrees(math.atan2(float(rotation[1, 0]), float(rotation[0, 0])))
    return _pose_with_matrix(piece, matrix, theta)


def _rank_corner_axes_mm(
    piece: PokerPiece,
    candidate: RankCornerCandidate,
) -> tuple[np.ndarray, np.ndarray]:
    vertex_index = candidate.vertex_index
    polygon = piece.vertices_mm.astype(np.float32)
    n = len(polygon)
    if (
        0 <= vertex_index < n
        and len(piece.polygon_px) == n
        and np.linalg.norm(candidate.axis_x) > 1e-6
        and np.linalg.norm(candidate.axis_y) > 1e-6
    ):
        pixel_polygon = piece.polygon_px.astype(np.float32)
        corner_px = pixel_polygon[vertex_index]
        previous_px = pixel_polygon[(vertex_index - 1) % n] - corner_px
        following_px = pixel_polygon[(vertex_index + 1) % n] - corner_px
        previous_px = previous_px / max(float(np.linalg.norm(previous_px)), 1e-6)
        following_px = following_px / max(float(np.linalg.norm(following_px)), 1e-6)
        axis_x_px = candidate.axis_x / max(
            float(np.linalg.norm(candidate.axis_x)), 1e-6
        )
        x_is_previous = float(np.dot(axis_x_px, previous_px)) >= float(
            np.dot(axis_x_px, following_px)
        )
        previous_mm = polygon[(vertex_index - 1) % n] - polygon[vertex_index]
        following_mm = polygon[(vertex_index + 1) % n] - polygon[vertex_index]
        if x_is_previous:
            return previous_mm.astype(np.float32), following_mm.astype(np.float32)
        return following_mm.astype(np.float32), previous_mm.astype(np.float32)

    corner = polygon[vertex_index]
    previous = polygon[(vertex_index - 1) % n] - corner
    following = polygon[(vertex_index + 1) % n] - corner
    previous = previous / max(float(np.linalg.norm(previous)), 1e-6)
    following = following / max(float(np.linalg.norm(following)), 1e-6)
    if float(np.cross(previous, following)) > 0.0:
        return previous.astype(np.float32), following.astype(np.float32)
    return following.astype(np.float32), previous.astype(np.float32)


def _pose_with_matrix(
    piece: PokerPiece,
    matrix: np.ndarray,
    theta_delta_deg: float,
) -> PokerPiecePose:
    return PokerPiecePose(
        piece_id=piece.instance_id,
        polygon_mm=_transform_points(piece.vertices_mm, matrix),
        center_mm=_transform_points(
            np.asarray(piece.centroid_mm, dtype=np.float32).reshape(1, 2),
            matrix,
        )[0],
        theta_delta_deg=_normalize_angle_deg(theta_delta_deg),
        matrix=matrix.astype(np.float32),
    )


def _corner_edge_confidence(
    metrics: dict[str, float],
    overlap_area_mm2: float,
    visual_score: float,
    seam_score: float,
    *,
    has_corner_pair: bool,
) -> float:
    base = _rectangular_confidence(
        metrics,
        overlap_area_mm2,
        visual_score,
        seam_score,
    )
    if has_corner_pair:
        base = min(1.0, base + 0.22)
    return float(np.clip(base, 0.0, 1.0))


def _estimate_theta_deg(vertices_mm: np.ndarray) -> float:
    """Estimate piece rotation angle from its vertex PCA."""
    pts = vertices_mm.astype(np.float32)
    pts -= pts.mean(axis=0)
    if len(pts) < 2:
        return 0.0
    cov = np.cov(pts.T)
    vals, vecs = np.linalg.eig(cov)
    vec = vecs[:, int(np.argmax(vals))]
    return _normalize_angle_deg(
        math.degrees(math.atan2(float(vec[1]), float(vec[0])))
    )


def _is_near_rectangle(piece: PokerPiece) -> bool:
    if len(piece.vertices_mm) != 4:
        return False
    vertices = piece.vertices_mm.astype(np.float32)
    area = max(float(cv2.contourArea(vertices)), 1.0)
    rect = cv2.minAreaRect(vertices)
    rw, rh = rect[1]
    rect_area = max(float(rw * rh), 1.0)
    rectangularity = area / rect_area
    aspect = max(float(rw), float(rh)) / max(min(float(rw), float(rh)), 1.0)
    return bool(rectangularity >= 0.82 and aspect <= 2.4)


def _pose_at(
    piece: PokerPiece,
    target_center: np.ndarray,
    theta_delta_deg: float,
) -> PokerPiecePose:
    theta = math.radians(theta_delta_deg)
    rotation = np.array(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=np.float32,
    )
    source_center = np.asarray(piece.centroid_mm, dtype=np.float32)
    matrix = np.eye(3, dtype=np.float32)
    matrix[:2, :2] = rotation
    matrix[:2, 2] = target_center - rotation @ source_center
    polygon = _transform_points(piece.vertices_mm, matrix)
    center = _transform_points(source_center.reshape(1, 2), matrix)[0]
    return PokerPiecePose(
        piece_id=piece.instance_id,
        polygon_mm=polygon,
        center_mm=center,
        theta_delta_deg=_normalize_angle_deg(theta_delta_deg),
        matrix=matrix,
    )


def _transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    homogeneous = np.column_stack(
        (pts, np.ones(len(pts), dtype=np.float32))
    )
    return (homogeneous @ matrix.T)[:, :2].astype(np.float32)


def _ink_symmetry_score(
    layout: Dict[int, PokerPiecePose],
    pieces: Sequence[PokerPiece],
) -> float:
    transformed = []
    for piece in pieces:
        if len(piece.ink_points_mm) == 0:
            continue
        pose = layout.get(piece.instance_id)
        if pose is None:
            continue
        transformed.append(_transform_points(piece.ink_points_mm, pose.matrix))
    if not transformed:
        return 1.0
    points = np.vstack(transformed).astype(np.float32)
    if len(points) < 30:
        return 0.75
    if len(points) > 300:
        step = max(1, len(points) // 300)
        points = points[::step]
    min_x, min_y, max_x, max_y = layout_bounds_rect(layout)
    center = np.array([(min_x + max_x) * 0.5, (min_y + max_y) * 0.5])
    mirrored = (2.0 * center - points).astype(np.float32)
    deltas = points[:, None, :] - mirrored[None, :, :]
    distances = np.sqrt(np.sum(deltas * deltas, axis=2))
    nearest = np.min(distances, axis=1)
    normalizer = max(min(max_x - min_x, max_y - min_y), 1.0)
    return float(np.clip(float(np.mean(nearest)) / normalizer, 0.0, 1.0))


def _rectangular_confidence(
    metrics: dict[str, float],
    overlap_area_mm2: float,
    visual_score: float,
    seam_score: float,
) -> float:
    aspect_error = abs(float(metrics["aspect"]) - 1.4) / 0.5
    penalty = (
        min(float(metrics["quality"]) / 1.1, 1.0) * 0.42
        + min(aspect_error, 1.0) * 0.16
        + min(overlap_area_mm2 / 30.0, 1.0) * 0.18
        + min(visual_score / 0.35, 1.0) * 0.18
        + min(seam_score / 1.1, 1.0) * 0.06
    )
    return float(np.clip(1.0 - penalty, 0.0, 1.0))


def _plans_from_layout(
    observations: Sequence[MetricPieceObservation],
    layout: Dict[int, PokerPiecePose],
) -> List[PiecePlacementPlan]:
    plans: List[PiecePlacementPlan] = []
    for obs in observations:
        pose = layout.get(obs.instance_id)
        if pose is None:
            continue
        cur_centroid = obs.centroid_mm
        cur_theta = _estimate_theta_deg(obs.vertices_mm)
        target_centroid: XY = (
            float(pose.center_mm[0]),
            float(pose.center_mm[1]),
        )
        delta_theta = _normalize_angle_deg(pose.theta_delta_deg)
        target_theta = _normalize_angle_deg(cur_theta + delta_theta)
        grip_offset = (
            obs.grip_point_mm[0] - cur_centroid[0],
            obs.grip_point_mm[1] - cur_centroid[1],
        )
        theta_rad = math.radians(delta_theta)
        grip_rotation = np.array(
            [
                [math.cos(theta_rad), -math.sin(theta_rad)],
                [math.sin(theta_rad), math.cos(theta_rad)],
            ],
            dtype=np.float32,
        )
        target_grip_offset = grip_rotation @ np.asarray(
            grip_offset,
            dtype=np.float32,
        )
        plans.append(
            PiecePlacementPlan(
                instance_id=obs.instance_id,
                template_id=obs.instance_id,
                current_centroid_mm=cur_centroid,
                current_theta_deg=cur_theta,
                target_centroid_mm=target_centroid,
                target_theta_deg=target_theta,
                delta_theta_deg=delta_theta,
                pick_grip_mm=(
                    cur_centroid[0] + grip_offset[0],
                    cur_centroid[1] + grip_offset[1],
                ),
                place_grip_mm=(
                    target_centroid[0] + float(target_grip_offset[0]),
                    target_centroid[1] + float(target_grip_offset[1]),
                ),
                fit_rms_mm=0.0,
            )
        )
    return plans


def _total_rotation_cost(
    layout: Dict[int, PokerPiecePose],
) -> float:
    """Sum of absolute rotation deltas for a layout."""
    return sum(
        abs(_normalize_angle_deg(pose.theta_delta_deg))
        for pose in layout.values()
    )
