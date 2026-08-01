"""Best-first exhaustive enumeration of connected edge assemblies."""

from dataclasses import dataclass
import heapq
import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from piece_vision.metric_types import MetricPieceObservation, SolverDiagnostics
from piece_vision.rectangle_frame_solver import (
    FrameEdgeKind,
    RectangleFrame,
    RectangleFrameParams,
    RectangleFrameValidation,
    classify_frame_edge_segments,
    validate_rectangle_frame_layout,
    infer_rectangle_frame_from_polygons,
)

from .contacts import (
    AlignmentMode,
    ContactKind,
    EdgeContact,
    build_edge_contacts,
)
from .edges import extract_edges, normalize_convex_polygon
from .transforms import align_reversed_intervals, apply_rigid
from .types import GeometricSolverParams
from .uncertainty import estimate_vision_uncertainty_mm
from .validation import LayoutMetrics, intersection_area, measure_layout


@dataclass(frozen=True)
class RigidPlacement:
    """One piece-local to temporary-assembly rigid transform."""

    piece_index: int
    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self) -> None:
        rotation = np.asarray(self.rotation, dtype=np.float64).copy()
        translation = np.asarray(self.translation, dtype=np.float64).copy()
        rotation.flags.writeable = False
        translation.flags.writeable = False
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)

    def transform(self, points: np.ndarray) -> np.ndarray:
        return apply_rigid(points, self.rotation, self.translation)


@dataclass(frozen=True)
class MatchedEdge:
    """One contact relation used by the assembly spanning tree."""

    placed_piece: int
    placed_edge: int
    new_piece: int
    new_edge: int
    residual_mm: float
    kind: ContactKind
    mode: AlignmentMode
    placed_interval: Tuple[float, float]
    new_interval: Tuple[float, float]
    overlap_ratio: float
    normalized_length_error: float


@dataclass(frozen=True)
class AssemblyCandidate:
    """One complete connected layout with measured rectangle quality."""

    placements: Dict[int, RigidPlacement]
    matches: Tuple[MatchedEdge, ...]
    metrics: LayoutMetrics
    contact_error_mm: float
    quality_score: Tuple[object, ...]
    search_signature: Tuple[Tuple[object, ...], ...]
    rectangle_frame: Optional[RectangleFrameValidation] = None
    unmatched_internal_boundary_ratio: float = 0.0
    connected_component_count: int = 0
    verified_seam_length_mm: float = 0.0


@dataclass(frozen=True)
class _SeamMetrics:
    unmatched_internal_boundary_ratio: float
    connected_component_count: int
    verified_seam_length_mm: float


@dataclass(frozen=True)
class AssemblySearchResult:
    """Best complete candidate plus an account of bounded enumeration."""

    best_candidate: Optional[AssemblyCandidate]
    diagnostics: SolverDiagnostics
    failure_reason: Optional[str]

    @property
    def success(self) -> bool:
        return self.best_candidate is not None


@dataclass(frozen=True)
class _PreparedContact:
    contact: EdgeContact
    rotation: np.ndarray
    translation: np.ndarray
    residual_mm: float
    score_error_mm: float
    ordering_error: float


@dataclass
class _SearchState:
    placements: Dict[int, RigidPlacement]
    matches: Tuple[MatchedEdge, ...]
    contact_error_sum_mm: float
    ordering_error_sum: float
    state_key: Tuple[object, ...]
    rank: Tuple[object, ...]
    frame: Optional[RectangleFrame] = None


def _layout_polygons(
    local_polygons: Sequence[np.ndarray],
    placements: Dict[int, RigidPlacement],
) -> Dict[int, np.ndarray]:
    return {
        piece_index: placement.transform(local_polygons[piece_index])
        for piece_index, placement in placements.items()
    }


def _prepare_contacts(
    local_edges: Sequence[Sequence[object]],
    vision_uncertainty_mm: float,
) -> Dict[Tuple[int, int], Tuple[_PreparedContact, ...]]:
    prepared: Dict[Tuple[int, int], Tuple[_PreparedContact, ...]] = {}
    for target_piece in range(len(local_edges)):
        for source_piece in range(len(local_edges)):
            if target_piece == source_piece:
                continue
            relations = []
            for contact in build_edge_contacts(
                local_edges[target_piece],
                local_edges[source_piece],
                vision_uncertainty_mm,
            ):
                source_edge = local_edges[source_piece][contact.source_edge]
                target_edge = local_edges[target_piece][contact.target_edge]
                rotation, translation, residual = align_reversed_intervals(
                    source_edge,
                    contact.source_interval,
                    target_edge,
                    contact.target_interval,
                )
                relations.append(
                    _PreparedContact(
                        contact=contact,
                        rotation=rotation,
                        translation=translation,
                        residual_mm=residual,
                        score_error_mm=residual,
                        ordering_error=contact.normalized_length_error,
                    )
                )
            prepared[(target_piece, source_piece)] = tuple(relations)
    return prepared


def _compose_placement(
    placed: RigidPlacement,
    new_piece: int,
    relation: _PreparedContact,
) -> RigidPlacement:
    return RigidPlacement(
        piece_index=new_piece,
        rotation=placed.rotation @ relation.rotation,
        translation=(
            placed.rotation @ relation.translation + placed.translation
        ),
    )


def _search_signature(
    matches: Sequence[MatchedEdge],
) -> Tuple[Tuple[object, ...], ...]:
    return tuple(
        (
            match.placed_piece,
            match.placed_edge,
            match.new_piece,
            match.new_edge,
            match.kind.value,
            match.mode.value,
            round(match.placed_interval[0], 9),
            round(match.placed_interval[1], 9),
            round(match.new_interval[0], 9),
            round(match.new_interval[1], 9),
        )
        for match in matches
    )


def _edge_interval_is_available(
    matches: Sequence[MatchedEdge],
    *,
    piece_index: int,
    edge_index: int,
    interval: Tuple[float, float],
) -> bool:
    occupied = []
    for match in matches:
        if (
            match.placed_piece == piece_index
            and match.placed_edge == edge_index
        ):
            occupied.append(match.placed_interval)
        if (
            match.new_piece == piece_index
            and match.new_edge == edge_index
        ):
            occupied.append(match.new_interval)
    return all(
        min(interval[1], existing[1])
        - max(interval[0], existing[0])
        <= 1e-9
        for existing in occupied
    )


def _state_key(
    placements: Dict[int, RigidPlacement],
    *,
    translation_quantum_mm: float,
    angle_quantum_deg: float,
) -> Tuple[object, ...]:
    values: List[object] = []
    for piece_index in sorted(placements):
        placement = placements[piece_index]
        angle = math.degrees(
            math.atan2(
                float(placement.rotation[1, 0]),
                float(placement.rotation[0, 0]),
            )
        )
        values.extend(
            (
                piece_index,
                int(round(
                    float(placement.translation[0])
                    / translation_quantum_mm
                )),
                int(round(
                    float(placement.translation[1])
                    / translation_quantum_mm
                )),
                int(round(angle / angle_quantum_deg)),
            )
        )
    return tuple(values)


def _state_key_with_frame(
    placements: Dict[int, RigidPlacement],
    frame: RectangleFrame | None,
    *,
    translation_quantum_mm: float,
    angle_quantum_deg: float,
) -> Tuple[object, ...]:
    key = _state_key(
        placements,
        translation_quantum_mm=translation_quantum_mm,
        angle_quantum_deg=angle_quantum_deg,
    )
    if frame is None:
        return ("edge",) + key
    return (
        "frame",
        int(round(frame.width_mm / translation_quantum_mm)),
        int(round(frame.height_mm / translation_quantum_mm)),
    ) + key


def _partial_geometry_score(
    polygons: Sequence[np.ndarray],
    placed_area_sum_mm2: float,
    total_piece_area_mm2: float,
    *,
    target_long_side_range_mm: tuple[float, float],
    target_short_side_range_mm: tuple[float, float],
) -> Tuple[float, float, float, float]:
    points = np.vstack(polygons).astype(np.float32)
    rectangle = cv2.minAreaRect(points)
    width, height = rectangle[1]
    rectangle_area = max(float(width) * float(height), 1e-9)
    pair_overlap = sum(
        intersection_area(polygons[first], polygons[second])
        for first in range(len(polygons))
        for second in range(first + 1, len(polygons))
    )
    optimistic_gap = max(0.0, rectangle_area - total_piece_area_mm2)
    lower_bound = (optimistic_gap + pair_overlap) / max(
        total_piece_area_mm2,
        1e-9,
    )
    long_side, short_side = sorted(
        (float(width), float(height)),
        reverse=True,
    )
    dimension_excess = (
        _range_excess_ratio(long_side, target_long_side_range_mm)
        + _range_excess_ratio(short_side, target_short_side_range_mm)
        + max(0.0, rectangle_area - total_piece_area_mm2)
        / max(total_piece_area_mm2, 1e-9)
    )
    _ = placed_area_sum_mm2
    return (
        float(lower_bound),
        float(pair_overlap),
        float(dimension_excess),
        float(rectangle_area),
    )


def _range_excess_ratio(
    value: float,
    allowed_range: tuple[float, float],
) -> float:
    low, high = allowed_range
    if low <= value <= high:
        return 0.0
    if value < low:
        return (low - value) / max(low, 1e-9)
    return (value - high) / max(high, 1e-9)


def _candidate_quality(
    metrics: LayoutMetrics,
    *,
    contact_error_mm: float,
    vision_uncertainty_mm: float,
    signature: Tuple[Tuple[object, ...], ...],
    rectangle_frame: Optional[RectangleFrameValidation] = None,
    piece_count: int = 4,
    unmatched_internal_boundary_ratio: float = 0.0,
) -> Tuple[object, ...]:
    area = max(metrics.piece_area_sum_mm2, 1e-9)
    frame_rank, frame_score, frame_reason = _rectangle_frame_quality_key(
        rectangle_frame,
        area,
        piece_count=piece_count,
        metrics_gap_area_mm2=metrics.gap_area_mm2,
        metrics_overlap_area_mm2=metrics.overlap_area_mm2,
        metrics_hole_area_mm2=metrics.hole_area_mm2,
    )
    return (
        frame_rank,
        frame_score,
        frame_reason,
        max(0.0, metrics.rectangle_area_mm2 - area) / area,
        unmatched_internal_boundary_ratio,
        metrics.defect_ratio,
        metrics.gap_area_mm2 / area,
        metrics.overlap_area_mm2 / area,
        metrics.dimension_error_ratio,
        metrics.rectangle_area_mm2,
        contact_error_mm / vision_uncertainty_mm,
        signature,
    )


def _rectangle_frame_quality_key(
    rectangle_frame: Optional[RectangleFrameValidation],
    piece_area_sum_mm2: float,
    *,
    piece_count: int = 4,
    metrics_gap_area_mm2: float | None = None,
    metrics_overlap_area_mm2: float | None = None,
    metrics_hole_area_mm2: float | None = None,
) -> Tuple[int, float, str]:
    if rectangle_frame is None:
        return 3, 1e6, "rectangle_frame_unavailable"
    if rectangle_frame.success:
        return 0, float(rectangle_frame.score), ""

    reason = rectangle_frame.failure_reason or "rectangle_frame_invalid"
    if piece_count < 3:
        return 1, 1e6, reason
    diagnostics = dict(rectangle_frame.diagnostics or {})
    frame_area = rectangle_frame.frame.width_mm * rectangle_frame.frame.height_mm
    area_error = float(rectangle_frame.area_error_ratio)
    if area_error <= 0.0 and frame_area > 1e-9:
        area_error = abs(piece_area_sum_mm2 - frame_area) / frame_area
    gap_area = (
        float(metrics_gap_area_mm2)
        if metrics_gap_area_mm2 is not None
        else float(rectangle_frame.gap_area_mm2)
    )
    overlap_area = (
        float(metrics_overlap_area_mm2)
        if metrics_overlap_area_mm2 is not None
        else float(rectangle_frame.overlap_area_mm2)
    )
    hole_area = (
        float(metrics_hole_area_mm2)
        if metrics_hole_area_mm2 is not None
        else float(rectangle_frame.hole_area_mm2)
    )
    gap_ratio = gap_area / max(frame_area, 1e-9)
    overlap_ratio = overlap_area / max(
        piece_area_sum_mm2,
        1e-9,
    )
    hole_ratio = hole_area / max(frame_area, 1e-9)
    angle_error = float(
        diagnostics.get(
            "angle_error_deg",
            rectangle_frame.angle_error_deg,
        )
    )

    if reason == "area_mismatch":
        return 1, area_error + gap_ratio + overlap_ratio * 3.0 + hole_ratio * 4.0, reason
    if reason == "rectangle_has_gap":
        return 1, gap_ratio + overlap_ratio * 2.0, reason
    if reason == "piece_missing_outer_edge":
        return 1, gap_ratio + area_error + 0.02, reason
    if reason == "corner_angle_closure_invalid":
        return 1, angle_error / 90.0 + gap_ratio, reason
    if reason == "layout_has_hole":
        return 2, hole_ratio + gap_ratio + 0.5, reason
    if reason == "pieces_overlap":
        return 2, overlap_ratio + 0.5, reason
    if reason == "layout_disconnected":
        return 2, 1.0 + gap_ratio, reason
    return 3, 1e6, reason


def _validate_candidate_rectangle_frame(
    polygons_by_index: Dict[int, np.ndarray],
    params: GeometricSolverParams,
    *,
    frame: RectangleFrame | None = None,
) -> RectangleFrameValidation:
    active_frame = frame or infer_rectangle_frame_from_polygons(polygons_by_index)
    return validate_rectangle_frame_layout(
        polygons_by_index,
        active_frame,
        RectangleFrameParams(
            boundary_tolerance_mm=2.5,
            angle_tolerance_deg=16.0,
            max_overlap_area_mm2=5.0,
            max_gap_ratio=0.055,
            max_hole_area_mm2=14.0,
            max_area_error_ratio=params.max_frame_area_error_ratio,
            min_outer_contribution_mm=4.0,
            raster_scale_px_per_mm=2.0,
        ),
    )


def _verified_seam_metrics(
    polygons_by_index: Dict[int, np.ndarray],
    matches: Sequence[MatchedEdge],
    frame: RectangleFrame,
) -> _SeamMetrics:
    assignments = classify_frame_edge_segments(
        polygons_by_index,
        frame,
        RectangleFrameParams(
            boundary_tolerance_mm=2.5,
            angle_tolerance_deg=16.0,
            max_overlap_area_mm2=5.0,
            max_gap_ratio=0.055,
            max_hole_area_mm2=14.0,
            max_area_error_ratio=0.35,
            min_outer_contribution_mm=4.0,
            raster_scale_px_per_mm=2.0,
        ),
    )
    intervals_by_edge: dict[tuple[int, int], list[tuple[float, float]]] = {}
    parent = {piece_id: piece_id for piece_id in polygons_by_index}
    verified_seam_length = 0.0

    def find(piece_id: int) -> int:
        root = parent[piece_id]
        while root != parent[root]:
            root = parent[root]
        while piece_id != root:
            next_id = parent[piece_id]
            parent[piece_id] = root
            piece_id = next_id
        return root

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    for match in matches:
        verified = _verified_match_intervals(polygons_by_index, match)
        if verified is None:
            continue
        placed_interval, new_interval, seam_length = verified
        intervals_by_edge.setdefault(
            (match.placed_piece, match.placed_edge),
            [],
        ).append(placed_interval)
        intervals_by_edge.setdefault(
            (match.new_piece, match.new_edge),
            [],
        ).append(new_interval)
        verified_seam_length += seam_length
        union(match.placed_piece, match.new_piece)

    total = 0.0
    unmatched = 0.0
    for assignment in assignments:
        if assignment.kind is FrameEdgeKind.OUTER:
            continue
        edge_key = (assignment.piece_id, assignment.edge_index)
        length = float(assignment.length_mm)
        if length <= 1e-9:
            continue
        covered_fraction = _covered_interval_fraction(
            intervals_by_edge.get(edge_key, ()),
        )
        total += length
        unmatched += length * max(0.0, 1.0 - covered_fraction)
    if total <= 1e-9:
        ratio = 0.0
    else:
        ratio = float(max(0.0, min(1.0, unmatched / total)))
    component_count = len({find(piece_id) for piece_id in parent})
    return _SeamMetrics(
        unmatched_internal_boundary_ratio=ratio,
        connected_component_count=component_count,
        verified_seam_length_mm=float(verified_seam_length),
    )


def _verified_match_intervals(
    polygons_by_index: Dict[int, np.ndarray],
    match: MatchedEdge,
) -> tuple[tuple[float, float], tuple[float, float], float] | None:
    first = _edge_endpoints(
        polygons_by_index,
        match.placed_piece,
        match.placed_edge,
    )
    second = _edge_endpoints(
        polygons_by_index,
        match.new_piece,
        match.new_edge,
    )
    if first is None or second is None:
        return None
    first_start, first_end = first
    second_start, second_end = second
    first_vector = first_end - first_start
    second_vector = second_end - second_start
    first_length = float(np.linalg.norm(first_vector))
    second_length = float(np.linalg.norm(second_vector))
    if first_length <= 1e-9 or second_length <= 1e-9:
        return None
    axis = first_vector / first_length
    second_axis = second_vector / second_length
    if abs(float(np.dot(axis, second_axis))) < math.cos(math.radians(18.0)):
        return None
    normal = np.array([-axis[1], axis[0]], dtype=np.float64)
    normal_distances = (
        abs(float((second_start - first_start) @ normal)),
        abs(float((second_end - first_start) @ normal)),
    )
    if max(normal_distances) > 2.5:
        return None

    second_projection = sorted(
        (
            float((second_start - first_start) @ axis),
            float((second_end - first_start) @ axis),
        )
    )
    low = max(0.0, second_projection[0])
    high = min(first_length, second_projection[1])
    overlap = max(0.0, high - low)
    min_required = max(4.0, min(first_length, second_length) * 0.18)
    if overlap < min_required:
        return None
    placed_interval = (low / first_length, high / first_length)
    second_low = float((first_start + axis * low - second_start) @ second_axis)
    second_high = float((first_start + axis * high - second_start) @ second_axis)
    new_interval = (
        max(0.0, min(second_low, second_high) / second_length),
        min(1.0, max(second_low, second_high) / second_length),
    )
    if new_interval[1] <= new_interval[0]:
        return None
    return placed_interval, new_interval, overlap


def _edge_endpoints(
    polygons_by_index: Dict[int, np.ndarray],
    piece_index: int,
    edge_index: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    polygon = polygons_by_index.get(piece_index)
    if polygon is None or not 0 <= edge_index < len(polygon):
        return None
    return polygon[edge_index], polygon[(edge_index + 1) % len(polygon)]


def _covered_interval_fraction(
    intervals: Sequence[tuple[float, float]],
) -> float:
    clipped = []
    for start, end in intervals:
        low = max(0.0, min(float(start), float(end)))
        high = min(1.0, max(float(start), float(end)))
        if high > low:
            clipped.append((low, high))
    if not clipped:
        return 0.0
    clipped.sort()
    merged: list[list[float]] = []
    for low, high in clipped:
        if not merged or low > merged[-1][1]:
            merged.append([low, high])
        else:
            merged[-1][1] = max(merged[-1][1], high)
    return float(sum(high - low for low, high in merged))


def _rotation_from_unit_vectors(
    source: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    angle = math.atan2(float(target[1]), float(target[0])) - math.atan2(
        float(source[1]),
        float(source[0]),
    )
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)


def _angle_between_deg(first: np.ndarray, second: np.ndarray) -> float:
    first_unit = first / max(float(np.linalg.norm(first)), 1e-9)
    second_unit = second / max(float(np.linalg.norm(second)), 1e-9)
    cosine = float(np.clip(np.dot(first_unit, second_unit), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _frame_hypotheses(
    total_piece_area_mm2: float,
    params: GeometricSolverParams,
) -> tuple[RectangleFrame, ...]:
    long_low, long_high = params.target_long_side_range_mm
    short_low, short_high = params.target_short_side_range_mm
    ratios = (1.0, 1.15, 4.0 / 3.0, 1.5, 1.75, 2.0)
    frames: list[RectangleFrame] = []
    seen: set[tuple[int, int]] = set()
    for ratio in ratios:
        long_side = math.sqrt(total_piece_area_mm2 * ratio)
        short_side = total_piece_area_mm2 / max(long_side, 1e-9)
        if long_side < short_side:
            long_side, short_side = short_side, long_side
        if not (
            long_low <= long_side <= long_high
            and short_low <= short_side <= short_high
        ):
            continue
        key = (int(round(short_side * 10.0)), int(round(long_side * 10.0)))
        if key in seen:
            continue
        seen.add(key)
        frames.append(
            RectangleFrame(
                center_mm=(short_side * 0.5, long_side * 0.5),
                axis_x=np.array([1.0, 0.0], dtype=np.float64),
                axis_y=np.array([0.0, 1.0], dtype=np.float64),
                width_mm=short_side,
                height_mm=long_side,
            )
        )
    return tuple(frames)


def _corner_anchor_states(
    local_polygons: Sequence[np.ndarray],
    frames: Sequence[RectangleFrame],
    *,
    translation_quantum_mm: float,
    angle_quantum_deg: float,
    root_limit: int = 32,
) -> list[_SearchState]:
    corner_specs = (
        (0, "tl", (np.array([1.0, 0.0]), np.array([0.0, 1.0]))),
        (1, "tr", (np.array([-1.0, 0.0]), np.array([0.0, 1.0]))),
        (2, "br", (np.array([-1.0, 0.0]), np.array([0.0, -1.0]))),
        (3, "bl", (np.array([1.0, 0.0]), np.array([0.0, -1.0]))),
    )
    roots = []
    for frame_index, frame in enumerate(frames):
        corners = {
            "tl": np.array([0.0, 0.0], dtype=np.float64),
            "tr": np.array([frame.width_mm, 0.0], dtype=np.float64),
            "br": np.array([frame.width_mm, frame.height_mm], dtype=np.float64),
            "bl": np.array([0.0, frame.height_mm], dtype=np.float64),
        }
        for piece_index, polygon in enumerate(local_polygons):
            for vertex_index, vertex in enumerate(polygon):
                incident = (
                    polygon[(vertex_index - 1) % len(polygon)] - vertex,
                    polygon[(vertex_index + 1) % len(polygon)] - vertex,
                )
                if min(float(np.linalg.norm(vector)) for vector in incident) <= 1e-9:
                    continue
                for corner_index, corner_name, directions in corner_specs:
                    corner = corners[corner_name]
                    for swap_index, target_dirs in enumerate(
                        (directions, (directions[1], directions[0]))
                    ):
                        rotation = _rotation_from_unit_vectors(
                            incident[0],
                            target_dirs[0],
                        )
                        angle_error = _angle_between_deg(
                            rotation @ incident[1],
                            target_dirs[1],
                        )
                        if angle_error > 28.0:
                            continue
                        translation = corner - rotation @ vertex
                        placement = RigidPlacement(
                            piece_index=piece_index,
                            rotation=rotation,
                            translation=translation,
                        )
                        placements = {piece_index: placement}
                        key = _state_key_with_frame(
                            placements,
                            frame,
                            translation_quantum_mm=translation_quantum_mm,
                            angle_quantum_deg=angle_quantum_deg,
                        )
                        roots.append(
                            (
                                angle_error,
                                frame_index,
                                piece_index,
                                vertex_index,
                                corner_name,
                                swap_index,
                                _SearchState(
                                    placements=placements,
                                    matches=(),
                                    contact_error_sum_mm=0.0,
                                    ordering_error_sum=0.0,
                                    state_key=key,
                                    rank=(
                                        round(angle_error, 6),
                                        frame_index,
                                        piece_index,
                                        vertex_index,
                                        corner_index,
                                        swap_index,
                                    ),
                                    frame=frame,
                                ),
                            )
                        )
    roots.sort(key=lambda item: item[:6])
    return [item[-1] for item in roots[:root_limit]]


def _side_anchor_states(
    local_polygons: Sequence[np.ndarray],
    frames: Sequence[RectangleFrame],
    *,
    translation_quantum_mm: float,
    angle_quantum_deg: float,
) -> list[_SearchState]:
    roots = []
    side_modes = (0.0, 0.5, 1.0)
    for frame_index, frame in enumerate(frames):
        width = frame.width_mm
        height = frame.height_mm
        side_specs = (
            ("top", np.array([0.0, 0.0]), np.array([width, 0.0])),
            ("right", np.array([width, 0.0]), np.array([width, height])),
            ("bottom", np.array([width, height]), np.array([0.0, height])),
            ("left", np.array([0.0, height]), np.array([0.0, 0.0])),
        )
        for piece_index, polygon in enumerate(local_polygons):
            centroid = np.mean(polygon, axis=0)
            for edge_index, start in enumerate(polygon):
                end = polygon[(edge_index + 1) % len(polygon)]
                edge_vector = end - start
                edge_length = float(np.linalg.norm(edge_vector))
                if edge_length <= 1e-9:
                    continue
                for side_index, (side_name, side_start, side_end) in enumerate(
                    side_specs
                ):
                    side_vector = side_end - side_start
                    side_length = float(np.linalg.norm(side_vector))
                    if edge_length > side_length + 3.0:
                        continue
                    usable_span = max(0.0, side_length - edge_length)
                    for mode_index, fraction in enumerate(side_modes):
                        offset = usable_span * fraction
                        side_unit = side_vector / max(side_length, 1e-9)
                        target_start = side_start + side_unit * offset
                        target_end = target_start + side_unit * edge_length
                        for reversed_index, (source_start, source_end) in enumerate(
                            ((start, end), (end, start))
                        ):
                            rotation = _rotation_from_unit_vectors(
                                source_end - source_start,
                                target_end - target_start,
                            )
                            translation = target_start - rotation @ source_start
                            placement = RigidPlacement(
                                piece_index=piece_index,
                                rotation=rotation,
                                translation=translation,
                            )
                            transformed = placement.transform(polygon)
                            local = frame.to_local(transformed)
                            excess_x = np.maximum(
                                np.abs(local[:, 0]) - width * 0.5,
                                0.0,
                            )
                            excess_y = np.maximum(
                                np.abs(local[:, 1]) - height * 0.5,
                                0.0,
                            )
                            outside_penalty = float(np.sum(excess_x + excess_y))
                            if outside_penalty > 8.0:
                                continue
                            placed_centroid = rotation @ centroid + translation
                            centroid_local = _frame_point_to_local(
                                frame,
                                placed_centroid,
                            )
                            centroid_penalty = float(
                                max(abs(centroid_local[0]) - width * 0.5, 0.0)
                                + max(abs(centroid_local[1]) - height * 0.5, 0.0)
                            )
                            placements = {piece_index: placement}
                            key = _state_key_with_frame(
                                placements,
                                frame,
                                translation_quantum_mm=translation_quantum_mm,
                                angle_quantum_deg=angle_quantum_deg,
                            )
                            rank = (
                                round(outside_penalty, 6),
                                round(centroid_penalty, 6),
                                frame_index,
                                side_index,
                                mode_index,
                                -round(edge_length, 6),
                                piece_index,
                                edge_index,
                                reversed_index,
                            )
                            roots.append(
                                (
                                    rank,
                                    _SearchState(
                                        placements=placements,
                                        matches=(),
                                        contact_error_sum_mm=0.0,
                                        ordering_error_sum=0.0,
                                        state_key=key,
                                        rank=rank,
                                        frame=frame,
                                    ),
                                )
                            )
    roots.sort(key=lambda item: item[0])
    return [item[-1] for item in roots]


def _frame_anchor_states(
    local_polygons: Sequence[np.ndarray],
    frames: Sequence[RectangleFrame],
    *,
    translation_quantum_mm: float,
    angle_quantum_deg: float,
    root_limit: int,
) -> list[_SearchState]:
    candidates = (
        _corner_anchor_states(
            local_polygons,
            frames,
            translation_quantum_mm=translation_quantum_mm,
            angle_quantum_deg=angle_quantum_deg,
            root_limit=root_limit * 2,
        )
        + _side_anchor_states(
            local_polygons,
            frames,
            translation_quantum_mm=translation_quantum_mm,
            angle_quantum_deg=angle_quantum_deg,
        )
    )
    best_by_key: dict[Tuple[object, ...], _SearchState] = {}
    for state in candidates:
        previous = best_by_key.get(state.state_key)
        if previous is None or state.rank < previous.rank:
            best_by_key[state.state_key] = state
    return sorted(best_by_key.values(), key=lambda state: state.rank)[:root_limit]


def _frame_first_root_limit(total_piece_area_mm2: float) -> int:
    """Keep nominal 10x6 cases frame-aware without starving edge fallback."""

    if 5200.0 <= total_piece_area_mm2 <= 6800.0:
        return 6
    return 32


def _frame_first_expansion_budget(
    *,
    root_count: int,
    contact_count: int,
    piece_count: int,
) -> int:
    if root_count <= 0:
        return 0
    return max(
        120,
        min(
            1200,
            root_count * 40,
        ),
    )


def _frame_point_to_local(frame: RectangleFrame, point: np.ndarray) -> np.ndarray:
    offset = np.asarray(point, dtype=np.float64) - np.asarray(
        frame.center_mm,
        dtype=np.float64,
    )
    return np.asarray(
        [float(offset @ frame.axis_x), float(offset @ frame.axis_y)],
        dtype=np.float64,
    )


def _diagnostics(
    *,
    observation_list: Sequence[MetricPieceObservation],
    vision_uncertainty_mm: Optional[float],
    contact_count: int,
    expanded_state_count: int,
    complete_candidate_count: int,
    frame_first_root_count: int,
    frame_first_expanded_state_count: int,
    elapsed_ms: float,
    search_complete: bool,
    best_effort: bool,
    best_candidate: Optional[AssemblyCandidate],
    warning: Optional[str],
) -> SolverDiagnostics:
    metrics = (
        best_candidate.metrics if best_candidate is not None else None
    )
    return SolverDiagnostics(
        stage="search_complete" if search_complete else "search_stopped",
        piece_count=len(observation_list),
        vertex_counts=tuple(
            len(observation.vertices_mm)
            for observation in observation_list
        ),
        vision_uncertainty_mm=vision_uncertainty_mm,
        contact_count=contact_count,
        expanded_state_count=expanded_state_count,
        frame_first_root_count=frame_first_root_count,
        frame_first_expanded_state_count=frame_first_expanded_state_count,
        complete_candidate_count=complete_candidate_count,
        elapsed_ms=elapsed_ms,
        search_complete=search_complete,
        best_effort=best_effort,
        inferred_size_mm=(
            (metrics.long_side_mm, metrics.short_side_mm)
            if metrics is not None
            else None
        ),
        piece_area_sum_mm2=(
            metrics.piece_area_sum_mm2 if metrics is not None else None
        ),
        gap_area_mm2=(
            metrics.gap_area_mm2 if metrics is not None else None
        ),
        overlap_area_mm2=(
            metrics.overlap_area_mm2 if metrics is not None else None
        ),
        hole_area_mm2=(
            metrics.hole_area_mm2 if metrics is not None else None
        ),
        defect_ratio=(
            metrics.defect_ratio if metrics is not None else None
        ),
        unmatched_internal_boundary_ratio=(
            best_candidate.unmatched_internal_boundary_ratio
            if best_candidate is not None
            else None
        ),
        connected_component_count=(
            best_candidate.connected_component_count
            if best_candidate is not None
            else None
        ),
        verified_seam_length_mm=(
            best_candidate.verified_seam_length_mm
            if best_candidate is not None
            else None
        ),
        boundary_error_mm=(
            metrics.boundary_error_mm if metrics is not None else None
        ),
        contact_error_mm=(
            best_candidate.contact_error_mm
            if best_candidate is not None
            else None
        ),
        warning=warning,
    )


def search_best_assembly(
    observations: Sequence[MetricPieceObservation],
    params: GeometricSolverParams,
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> AssemblySearchResult:
    """Enumerate unique connected layouts until exhaustion or deadline."""

    if not isinstance(params, GeometricSolverParams):
        raise ValueError("params must be GeometricSolverParams")
    try:
        observation_list = list(observations)
    except TypeError as error:
        raise ValueError("observations must be a sequence") from error
    if any(
        not isinstance(observation, MetricPieceObservation)
        for observation in observation_list
    ):
        raise ValueError(
            "observations must contain MetricPieceObservation"
        )
    if any(
        observation.frame_id != "a4_landscape_top_left_mm"
        for observation in observation_list
    ):
        raise ValueError("frame_id must be a4_landscape_top_left_mm")

    started_at = clock()
    if not 1 <= len(observation_list) <= 4:
        diagnostics = _diagnostics(
            observation_list=observation_list,
            vision_uncertainty_mm=None,
            contact_count=0,
            expanded_state_count=0,
            complete_candidate_count=0,
            frame_first_root_count=0,
            frame_first_expanded_state_count=0,
            elapsed_ms=max(0.0, (clock() - started_at) * 1000.0),
            search_complete=True,
            best_effort=False,
            best_candidate=None,
            warning=None,
        )
        return AssemblySearchResult(
            best_candidate=None,
            diagnostics=diagnostics,
            failure_reason="invalid_piece_count",
        )

    local_polygons = [
        normalize_convex_polygon(
            observation.vertices_mm
            - np.asarray(observation.centroid_mm, dtype=np.float64)
        )
        for observation in observation_list
    ]
    vision_uncertainty_mm = estimate_vision_uncertainty_mm(
        local_polygons
    )
    local_edges = [
        extract_edges(piece_index, polygon)
        for piece_index, polygon in enumerate(local_polygons)
    ]
    prepared_contacts = _prepare_contacts(
        local_edges,
        vision_uncertainty_mm,
    )
    contact_count = sum(
        len(relations) for relations in prepared_contacts.values()
    )
    piece_areas = [
        abs(float(cv2.contourArea(polygon.astype(np.float32))))
        for polygon in local_polygons
    ]
    median_radius = float(
        np.median(
            [
                np.linalg.norm(point)
                for polygon in local_polygons
                for point in polygon
            ]
        )
    )
    translation_quantum = max(0.1, 0.25 * vision_uncertainty_mm)
    angle_quantum = max(
        0.05,
        math.degrees(
            translation_quantum / max(median_radius, 1.0)
        ),
    )
    defect_quantum = max(
        0.006,
        vision_uncertainty_mm
        * (120.0 if len(observation_list) >= 3 else 320.0)
        / 6000.0,
    )
    dimension_quantum = max(
        0.005,
        vision_uncertainty_mm / 60.0,
    )

    piece_area_sum = sum(piece_areas)
    frame_roots = (
        _frame_anchor_states(
            local_polygons,
            _frame_hypotheses(piece_area_sum, params),
            translation_quantum_mm=translation_quantum,
            angle_quantum_deg=angle_quantum,
            root_limit=_frame_first_root_limit(piece_area_sum),
        )
        if len(local_polygons) >= 3
        else []
    )
    frame_first_expansion_budget = _frame_first_expansion_budget(
        root_count=len(frame_roots),
        contact_count=contact_count,
        piece_count=len(local_polygons),
    )
    root = RigidPlacement(
        piece_index=0,
        rotation=np.eye(2, dtype=np.float64),
        translation=np.zeros(2, dtype=np.float64),
    )
    root_placements = {0: root}
    root_key = _state_key_with_frame(
        root_placements,
        None,
        translation_quantum_mm=translation_quantum,
        angle_quantum_deg=angle_quantum,
    )
    root_state = _SearchState(
        placements=root_placements,
        matches=(),
        contact_error_sum_mm=0.0,
        ordering_error_sum=0.0,
        state_key=root_key,
        rank=(1.0, 0.0, 0.0, 0.0),
    )
    root_states = frame_roots + [root_state]
    queue: List[Tuple[object, ...]] = []
    serial = 0
    best_rank_by_key = {}
    for root_item in root_states:
        serial += 1
        heapq.heappush(
            queue,
            (
                root_item.rank,
                -len(root_item.placements),
                serial,
                root_item,
            ),
        )
        previous_rank = best_rank_by_key.get(root_item.state_key)
        if previous_rank is None or root_item.rank < previous_rank:
            best_rank_by_key[root_item.state_key] = root_item.rank
    candidate_keys = set()
    best_candidate: Optional[AssemblyCandidate] = None
    expanded_state_count = 0
    frame_first_expanded_state_count = 0
    complete_candidate_count = 0
    deadline = started_at + params.max_solver_time_ms / 1000.0
    timed_out = False
    optimal_candidate_found = False

    def evaluate_complete(state: _SearchState) -> None:
        nonlocal best_candidate
        nonlocal complete_candidate_count
        nonlocal optimal_candidate_found
        if state.state_key in candidate_keys:
            return
        candidate_keys.add(state.state_key)
        polygons_by_index = _layout_polygons(
            local_polygons,
            state.placements,
        )
        metrics = measure_layout(
            [
                polygons_by_index[index]
                for index in sorted(polygons_by_index)
            ],
            measure_topology=False,
            target_long_side_range_mm=params.target_long_side_range_mm,
            target_short_side_range_mm=params.target_short_side_range_mm,
        )
        signature = _search_signature(state.matches)
        contact_error = (
            state.contact_error_sum_mm / max(len(state.matches), 1)
        )
        rectangle_frame = _validate_candidate_rectangle_frame(
            polygons_by_index,
            params,
            frame=state.frame,
        )
        seam_metrics = _verified_seam_metrics(
            polygons_by_index,
            state.matches,
            rectangle_frame.frame,
        )
        quality = _candidate_quality(
            metrics,
            contact_error_mm=contact_error,
            vision_uncertainty_mm=vision_uncertainty_mm,
            signature=signature,
            rectangle_frame=rectangle_frame,
            piece_count=len(local_polygons),
            unmatched_internal_boundary_ratio=(
                seam_metrics.unmatched_internal_boundary_ratio
            ),
        )
        candidate = AssemblyCandidate(
            placements=dict(state.placements),
            matches=state.matches,
            metrics=metrics,
            contact_error_mm=contact_error,
            quality_score=quality,
            search_signature=signature,
            rectangle_frame=rectangle_frame,
            unmatched_internal_boundary_ratio=(
                seam_metrics.unmatched_internal_boundary_ratio
            ),
            connected_component_count=seam_metrics.connected_component_count,
            verified_seam_length_mm=seam_metrics.verified_seam_length_mm,
        )
        complete_candidate_count += 1
        if (
            best_candidate is None
            or candidate.quality_score < best_candidate.quality_score
        ):
            best_candidate = candidate
        if (
            rectangle_frame.success
            and metrics.defect_ratio <= 1e-8
            and contact_error <= 1e-8
        ):
            optimal_candidate_found = True

    while queue:
        _, _, _, state = heapq.heappop(queue)
        if best_rank_by_key.get(state.state_key) != state.rank:
            continue
        if len(state.placements) == len(local_polygons):
            evaluate_complete(state)
            if optimal_candidate_found:
                break
            if clock() >= deadline and queue:
                timed_out = True
                break
            continue
        if clock() >= deadline:
            timed_out = True
            break
        if (
            state.frame is not None
            and frame_first_expanded_state_count
            >= frame_first_expansion_budget
        ):
            continue

        placed_polygons = _layout_polygons(
            local_polygons,
            state.placements,
        )
        unplaced_indices = [
            index
            for index in range(len(local_polygons))
            if index not in state.placements
        ]
        stop_expansion = False
        for new_index in unplaced_indices:
            for placed_index in sorted(state.placements):
                placed = state.placements[placed_index]
                for relation in prepared_contacts[
                    (placed_index, new_index)
                ]:
                    expanded_state_count += 1
                    if state.frame is not None:
                        frame_first_expanded_state_count += 1
                    contact = relation.contact
                    if not _edge_interval_is_available(
                        state.matches,
                        piece_index=placed_index,
                        edge_index=contact.target_edge,
                        interval=contact.target_interval,
                    ):
                        continue
                    new_placement = _compose_placement(
                        placed,
                        new_index,
                        relation,
                    )
                    placements = dict(state.placements)
                    placements[new_index] = new_placement
                    key = _state_key_with_frame(
                        placements,
                        state.frame,
                        translation_quantum_mm=translation_quantum,
                        angle_quantum_deg=angle_quantum,
                    )
                    polygons_by_index = dict(placed_polygons)
                    polygons_by_index[new_index] = (
                        new_placement.transform(local_polygons[new_index])
                    )
                    indices = sorted(polygons_by_index)
                    polygons = [
                        polygons_by_index[index] for index in indices
                    ]
                    (
                        lower_bound_defect,
                        overlap,
                        dimension_excess,
                        rectangle_area,
                    ) = (
                        _partial_geometry_score(
                            polygons,
                            sum(piece_areas[index] for index in indices),
                            sum(piece_areas),
                            target_long_side_range_mm=(
                                params.target_long_side_range_mm
                            ),
                            target_short_side_range_mm=(
                                params.target_short_side_range_mm
                            ),
                        )
                    )
                    match = MatchedEdge(
                        placed_piece=placed_index,
                        placed_edge=contact.target_edge,
                        new_piece=new_index,
                        new_edge=contact.source_edge,
                        residual_mm=relation.residual_mm,
                        kind=contact.kind,
                        mode=contact.mode,
                        placed_interval=contact.target_interval,
                        new_interval=contact.source_interval,
                        overlap_ratio=contact.overlap_ratio,
                        normalized_length_error=(
                            contact.normalized_length_error
                        ),
                    )
                    matches = state.matches + (match,)
                    contact_error_sum = (
                        state.contact_error_sum_mm
                        + relation.score_error_mm
                    )
                    ordering_error_sum = (
                        state.ordering_error_sum
                        + relation.ordering_error
                    )
                    signature = _search_signature(matches)
                    partial_count = sum(
                        item.kind is ContactKind.PARTIAL
                        for item in matches
                    )
                    rank = (
                        int(round(
                            lower_bound_defect / defect_quantum
                        )),
                        int(round(
                            dimension_excess / dimension_quantum
                        )),
                        -len(placements),
                        ordering_error_sum,
                        partial_count,
                        round(
                            contact_error_sum
                            / max(vision_uncertainty_mm, 1e-9),
                            6,
                        ),
                        round(overlap, 6),
                        rectangle_area,
                        signature,
                    )
                    previous_rank = best_rank_by_key.get(key)
                    if previous_rank is not None and previous_rank <= rank:
                        continue
                    best_rank_by_key[key] = rank
                    serial += 1
                    next_state = _SearchState(
                        placements=placements,
                        matches=matches,
                        contact_error_sum_mm=contact_error_sum,
                        ordering_error_sum=ordering_error_sum,
                        state_key=key,
                        rank=rank,
                        frame=state.frame,
                    )
                    if len(placements) == len(local_polygons):
                        evaluate_complete(next_state)
                    else:
                        heapq.heappush(
                            queue,
                            (
                                rank,
                                -len(placements),
                                serial,
                                next_state,
                            ),
                        )
                    if optimal_candidate_found:
                        stop_expansion = True
                        break
                    if clock() >= deadline:
                        timed_out = True
                        stop_expansion = True
                        break
                if stop_expansion:
                    break
            if stop_expansion:
                break
        if stop_expansion:
            if optimal_candidate_found:
                break
            break

    finished_at = clock()
    search_complete = not timed_out
    best_effort = timed_out and best_candidate is not None
    warning = (
        "solver_timeout_best_effort" if best_effort else None
    )
    diagnostics = _diagnostics(
        observation_list=observation_list,
        vision_uncertainty_mm=vision_uncertainty_mm,
        contact_count=contact_count,
        expanded_state_count=expanded_state_count,
        complete_candidate_count=complete_candidate_count,
        frame_first_root_count=len(frame_roots),
        frame_first_expanded_state_count=frame_first_expanded_state_count,
        elapsed_ms=max(0.0, (finished_at - started_at) * 1000.0),
        search_complete=search_complete,
        best_effort=best_effort,
        best_candidate=best_candidate,
        warning=warning,
    )
    if best_candidate is None:
        failure_reason = (
            "solver_timeout_no_complete_candidate"
            if timed_out
            else "no_complete_connected_candidate"
        )
    else:
        failure_reason = None
    return AssemblySearchResult(
        best_candidate=best_candidate,
        diagnostics=diagnostics,
        failure_reason=failure_reason,
    )


def search_assemblies(
    observations: Sequence[MetricPieceObservation],
    params: GeometricSolverParams,
) -> List[AssemblyCandidate]:
    """Compatibility wrapper returning at most the best complete layout."""

    result = search_best_assembly(observations, params)
    return (
        [result.best_candidate]
        if result.best_candidate is not None
        else []
    )
