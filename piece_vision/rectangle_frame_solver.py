"""Rectangle-frame validation primitives shared by puzzle solvers.

This module deliberately validates one proposed layout; it does not search.
Existing mode-specific solvers can keep their candidate generation while this
layer provides common hard constraints and comparable scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class RectangleFrame:
    center_mm: tuple[float, float]
    axis_x: np.ndarray
    axis_y: np.ndarray
    width_mm: float
    height_mm: float

    def __post_init__(self) -> None:
        center = _point(self.center_mm, "center_mm")
        axis_x = _unit(self.axis_x, "axis_x")
        axis_y = _unit(self.axis_y, "axis_y")
        dot = abs(float(np.dot(axis_x, axis_y)))
        if dot > 0.08:
            raise ValueError("frame_axes_must_be_nearly_orthogonal")
        width = _positive(self.width_mm, "width_mm")
        height = _positive(self.height_mm, "height_mm")
        object.__setattr__(self, "center_mm", center)
        object.__setattr__(self, "axis_x", axis_x)
        object.__setattr__(self, "axis_y", axis_y)
        object.__setattr__(self, "width_mm", width)
        object.__setattr__(self, "height_mm", height)

    def to_local(self, points: np.ndarray) -> np.ndarray:
        pts = _polygon(points) - np.asarray(self.center_mm, dtype=np.float64)
        return np.column_stack((pts @ self.axis_x, pts @ self.axis_y))

    def corners(self) -> np.ndarray:
        center = np.asarray(self.center_mm, dtype=np.float64)
        half_x = self.axis_x * (self.width_mm * 0.5)
        half_y = self.axis_y * (self.height_mm * 0.5)
        return np.asarray(
            [
                center - half_x - half_y,
                center + half_x - half_y,
                center + half_x + half_y,
                center - half_x + half_y,
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class RectangleFrameParams:
    boundary_tolerance_mm: float = 2.0
    angle_tolerance_deg: float = 12.0
    max_overlap_area_mm2: float = 3.0
    max_gap_ratio: float = 0.035
    max_hole_area_mm2: float = 8.0
    max_area_error_ratio: float = 0.045
    min_outer_contribution_mm: float = 5.0
    raster_scale_px_per_mm: float = 3.0

    def __post_init__(self) -> None:
        for name in (
            "boundary_tolerance_mm",
            "angle_tolerance_deg",
            "max_overlap_area_mm2",
            "max_gap_ratio",
            "max_hole_area_mm2",
            "max_area_error_ratio",
            "min_outer_contribution_mm",
            "raster_scale_px_per_mm",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name}_must_be_nonnegative")
            object.__setattr__(self, name, value)
        if self.raster_scale_px_per_mm <= 0:
            raise ValueError("raster_scale_px_per_mm_must_be_positive")


@dataclass(frozen=True)
class PieceFrameEvidence:
    piece_id: int
    outer_length_mm: float
    side_lengths_mm: Mapping[str, float]


class FrameEdgeKind(str, Enum):
    OUTER = "outer"
    INTERNAL = "internal"
    UNASSIGNED = "unassigned"


@dataclass(frozen=True)
class FrameEdgeAssignment:
    piece_id: int
    edge_index: int
    kind: FrameEdgeKind
    length_mm: float
    side: str | None = None
    distance_error_mm: float | None = None
    angle_error_deg: float | None = None


@dataclass(frozen=True)
class RectangleFrameValidation:
    success: bool
    failure_reason: str | None
    frame: RectangleFrame
    piece_evidence: tuple[PieceFrameEvidence, ...] = ()
    overlap_area_mm2: float = 0.0
    gap_area_mm2: float = 0.0
    hole_area_mm2: float = 0.0
    area_error_ratio: float = 0.0
    boundary_error_mm: float = 0.0
    angle_error_deg: float = 0.0
    score: float = 0.0
    diagnostics: dict[str, object] = field(default_factory=dict)


def validate_rectangle_frame_layout(
    polygons_by_piece: Mapping[int, np.ndarray],
    frame: RectangleFrame,
    params: RectangleFrameParams | None = None,
) -> RectangleFrameValidation:
    effective = params or RectangleFrameParams()
    polygons = {
        int(piece_id): _polygon(polygon)
        for piece_id, polygon in polygons_by_piece.items()
    }
    if not polygons:
        return _failure("no_pieces", frame)

    piece_area = sum(_area(polygon) for polygon in polygons.values())
    frame_area = frame.width_mm * frame.height_mm
    area_error = abs(piece_area - frame_area) / max(frame_area, 1e-9)
    if area_error > effective.max_area_error_ratio:
        return _failure(
            "area_mismatch",
            frame,
            piece_area_sum_mm2=piece_area,
            frame_area_mm2=frame_area,
            area_error_ratio=area_error,
        )

    raster = _raster_metrics(polygons, frame, effective)
    if raster["component_count"] != 1:
        return _failure("layout_disconnected", frame, **raster)
    if raster["overlap_area_mm2"] > effective.max_overlap_area_mm2:
        return _failure("pieces_overlap", frame, **raster)
    if raster["gap_area_mm2"] / max(frame_area, 1e-9) > effective.max_gap_ratio:
        return _failure("rectangle_has_gap", frame, **raster)
    if raster["hole_area_mm2"] > effective.max_hole_area_mm2:
        return _failure("layout_has_hole", frame, **raster)

    evidence = tuple(
        _piece_outer_evidence(piece_id, polygon, frame, effective)
        for piece_id, polygon in sorted(polygons.items())
    )
    weak = [
        item.piece_id
        for item in evidence
        if item.outer_length_mm < effective.min_outer_contribution_mm
    ]
    if weak:
        return _failure(
            "piece_missing_outer_edge",
            frame,
            weak_piece_ids=weak,
            piece_evidence=[_evidence_dict(item) for item in evidence],
            **raster,
        )

    angle_error = _corner_group_angle_error(polygons, frame, effective)
    if angle_error > effective.angle_tolerance_deg:
        return _failure(
            "corner_angle_closure_invalid",
            frame,
            angle_error_deg=angle_error,
            **raster,
        )

    boundary_error = _boundary_error(polygons.values(), frame, effective)
    score = (
        boundary_error
        + raster["overlap_area_mm2"] * 0.20
        + raster["gap_area_mm2"] * 0.05
        + angle_error * 0.04
        + area_error * 8.0
    )
    return RectangleFrameValidation(
        success=True,
        failure_reason=None,
        frame=frame,
        piece_evidence=evidence,
        overlap_area_mm2=raster["overlap_area_mm2"],
        gap_area_mm2=raster["gap_area_mm2"],
        hole_area_mm2=raster["hole_area_mm2"],
        area_error_ratio=area_error,
        boundary_error_mm=boundary_error,
        angle_error_deg=angle_error,
        score=float(score),
        diagnostics={
            **raster,
            "piece_area_sum_mm2": piece_area,
            "frame_area_mm2": frame_area,
            "piece_evidence": [_evidence_dict(item) for item in evidence],
        },
    )


def infer_rectangle_frame_from_polygons(
    polygons_by_piece: Mapping[int, np.ndarray],
) -> RectangleFrame:
    polygons = [_polygon(polygon) for polygon in polygons_by_piece.values()]
    if not polygons:
        raise ValueError("no_polygons")
    points = np.vstack(polygons).astype(np.float32)
    rect = cv2.minAreaRect(points)
    center, sides, _ = rect
    width = float(sides[0])
    height = float(sides[1])
    if width <= 1e-9 or height <= 1e-9:
        raise ValueError("polygons_span_zero_rectangle")
    box = cv2.boxPoints(rect).astype(np.float64)
    edges = np.roll(box, -1, axis=0) - box
    lengths = np.linalg.norm(edges, axis=1)
    x_index = int(np.argmax(lengths))
    y_index = (x_index + 1) % 4
    axis_x = edges[x_index] / max(float(lengths[x_index]), 1e-9)
    axis_y = edges[y_index] / max(float(lengths[y_index]), 1e-9)
    return RectangleFrame(
        center_mm=(float(center[0]), float(center[1])),
        axis_x=axis_x,
        axis_y=axis_y,
        width_mm=float(lengths[x_index]),
        height_mm=float(lengths[y_index]),
    )


def classify_frame_edge_segments(
    polygons_by_piece: Mapping[int, np.ndarray],
    frame: RectangleFrame,
    params: RectangleFrameParams | None = None,
) -> tuple[FrameEdgeAssignment, ...]:
    effective = params or RectangleFrameParams()
    assignments: list[FrameEdgeAssignment] = []
    for piece_id, polygon_value in sorted(polygons_by_piece.items()):
        polygon = _polygon(polygon_value)
        local = frame.to_local(polygon)
        for edge_index, start in enumerate(polygon):
            end = polygon[(edge_index + 1) % len(polygon)]
            local_start = local[edge_index]
            local_end = local[(edge_index + 1) % len(polygon)]
            length = float(np.linalg.norm(end - start))
            if length <= 1e-9:
                continue
            outer = _outer_edge_side(
                start,
                end,
                local_start,
                local_end,
                frame,
                effective,
            )
            if outer is not None:
                side, distance_error, angle_error = outer
                assignments.append(
                    FrameEdgeAssignment(
                        piece_id=int(piece_id),
                        edge_index=edge_index,
                        kind=FrameEdgeKind.OUTER,
                        length_mm=length,
                        side=side,
                        distance_error_mm=distance_error,
                        angle_error_deg=angle_error,
                    )
                )
            elif _edge_inside_frame(local_start, local_end, frame, effective):
                assignments.append(
                    FrameEdgeAssignment(
                        piece_id=int(piece_id),
                        edge_index=edge_index,
                        kind=FrameEdgeKind.INTERNAL,
                        length_mm=length,
                    )
                )
            else:
                assignments.append(
                    FrameEdgeAssignment(
                        piece_id=int(piece_id),
                        edge_index=edge_index,
                        kind=FrameEdgeKind.UNASSIGNED,
                        length_mm=length,
                    )
                )
    return tuple(assignments)


def _piece_outer_evidence(
    piece_id: int,
    polygon: np.ndarray,
    frame: RectangleFrame,
    params: RectangleFrameParams,
) -> PieceFrameEvidence:
    local = frame.to_local(polygon)
    half_w = frame.width_mm * 0.5
    half_h = frame.height_mm * 0.5
    side_lengths = {"left": 0.0, "right": 0.0, "top": 0.0, "bottom": 0.0}
    axes = {
        "left": (0, -half_w, frame.axis_y),
        "right": (0, half_w, frame.axis_y),
        "top": (1, -half_h, frame.axis_x),
        "bottom": (1, half_h, frame.axis_x),
    }
    for index, start in enumerate(polygon):
        end = polygon[(index + 1) % len(polygon)]
        local_start = local[index]
        local_end = local[(index + 1) % len(polygon)]
        edge = end - start
        edge_length = float(np.linalg.norm(edge))
        if edge_length <= 1e-9:
            continue
        unit = edge / edge_length
        for side, (axis_index, boundary, direction) in axes.items():
            distances = (
                abs(float(local_start[axis_index] - boundary)),
                abs(float(local_end[axis_index] - boundary)),
            )
            if max(distances) > params.boundary_tolerance_mm:
                continue
            if abs(float(np.dot(unit, direction))) < 0.92:
                continue
            side_lengths[side] += edge_length
    return PieceFrameEvidence(
        piece_id=piece_id,
        outer_length_mm=sum(side_lengths.values()),
        side_lengths_mm=side_lengths,
    )


def _outer_edge_side(
    start: np.ndarray,
    end: np.ndarray,
    local_start: np.ndarray,
    local_end: np.ndarray,
    frame: RectangleFrame,
    params: RectangleFrameParams,
) -> tuple[str, float, float] | None:
    edge = end - start
    length = float(np.linalg.norm(edge))
    if length <= 1e-9:
        return None
    unit = edge / length
    half_w = frame.width_mm * 0.5
    half_h = frame.height_mm * 0.5
    sides = {
        "left": (0, -half_w, frame.axis_y),
        "right": (0, half_w, frame.axis_y),
        "top": (1, -half_h, frame.axis_x),
        "bottom": (1, half_h, frame.axis_x),
    }
    best: tuple[float, str, float, float] | None = None
    for side, (axis_index, boundary, direction) in sides.items():
        distance_error = max(
            abs(float(local_start[axis_index] - boundary)),
            abs(float(local_end[axis_index] - boundary)),
        )
        if distance_error > params.boundary_tolerance_mm:
            continue
        cosine = min(1.0, abs(float(np.dot(unit, direction))))
        angle_error = float(np.degrees(np.arccos(cosine)))
        if angle_error > params.angle_tolerance_deg:
            continue
        score = distance_error + angle_error * 0.08
        if best is None or score < best[0]:
            best = (score, side, distance_error, angle_error)
    if best is None:
        return None
    _score, side, distance_error, angle_error = best
    return side, distance_error, angle_error


def _edge_inside_frame(
    local_start: np.ndarray,
    local_end: np.ndarray,
    frame: RectangleFrame,
    params: RectangleFrameParams,
) -> bool:
    tol = params.boundary_tolerance_mm
    return bool(
        -frame.width_mm * 0.5 - tol <= local_start[0] <= frame.width_mm * 0.5 + tol
        and -frame.width_mm * 0.5 - tol <= local_end[0] <= frame.width_mm * 0.5 + tol
        and -frame.height_mm * 0.5 - tol <= local_start[1] <= frame.height_mm * 0.5 + tol
        and -frame.height_mm * 0.5 - tol <= local_end[1] <= frame.height_mm * 0.5 + tol
    )


def _corner_group_angle_error(
    polygons: Mapping[int, np.ndarray],
    frame: RectangleFrame,
    params: RectangleFrameParams,
) -> float:
    local_corners = (
        np.array([-frame.width_mm * 0.5, -frame.height_mm * 0.5]),
        np.array([frame.width_mm * 0.5, -frame.height_mm * 0.5]),
        np.array([frame.width_mm * 0.5, frame.height_mm * 0.5]),
        np.array([-frame.width_mm * 0.5, frame.height_mm * 0.5]),
    )
    errors = []
    for corner in local_corners:
        angle_sum = 0.0
        for polygon in polygons.values():
            local = frame.to_local(polygon)
            for index, point in enumerate(local):
                if float(np.linalg.norm(point - corner)) > params.boundary_tolerance_mm:
                    continue
                angle_sum += _interior_angle_deg(local, index)
        if angle_sum <= 1e-6:
            errors.append(90.0)
        else:
            errors.append(abs(angle_sum - 90.0))
    return float(max(errors, default=0.0))


def _boundary_error(
    polygons: Sequence[np.ndarray],
    frame: RectangleFrame,
    params: RectangleFrameParams,
) -> float:
    errors = []
    for polygon in polygons:
        local = frame.to_local(polygon)
        for point in local:
            dx = min(
                abs(float(point[0] + frame.width_mm * 0.5)),
                abs(float(point[0] - frame.width_mm * 0.5)),
            )
            dy = min(
                abs(float(point[1] + frame.height_mm * 0.5)),
                abs(float(point[1] - frame.height_mm * 0.5)),
            )
            distance_to_border = min(dx, dy)
            if distance_to_border <= params.boundary_tolerance_mm:
                errors.append(distance_to_border)
    return float(np.mean(errors)) if errors else 0.0


def _raster_metrics(
    polygons: Mapping[int, np.ndarray],
    frame: RectangleFrame,
    params: RectangleFrameParams,
) -> dict[str, object]:
    frame_polygon = frame.corners()
    all_points = np.vstack([frame_polygon, *polygons.values()])
    minimum = all_points.min(axis=0)
    maximum = all_points.max(axis=0)
    scale = params.raster_scale_px_per_mm
    padding = 4
    size = np.ceil((maximum - minimum) * scale).astype(int)
    width = max(1, int(size[0]) + 2 * padding + 1)
    height = max(1, int(size[1]) + 2 * padding + 1)

    def to_px(points: np.ndarray) -> np.ndarray:
        return np.rint((points - minimum) * scale).astype(np.int32) + padding

    frame_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(frame_mask, [to_px(frame_polygon)], 255)
    coverage_count = np.zeros((height, width), dtype=np.uint16)
    union_mask = np.zeros((height, width), dtype=np.uint8)
    for polygon in polygons.values():
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [to_px(polygon)], 1)
        interior = cv2.erode(
            mask,
            np.ones((3, 3), dtype=np.uint8),
            iterations=1,
        )
        coverage_count += interior.astype(np.uint16)
        union_mask = cv2.bitwise_or(union_mask, (mask * 255).astype(np.uint8))

    overlap_pixels = int(np.count_nonzero(coverage_count > 1))
    gap_pixels = int(
        np.count_nonzero((frame_mask > 0) & (union_mask == 0))
    )
    outside_pixels = int(
        np.count_nonzero((union_mask > 0) & (frame_mask == 0))
    )
    label_count, _ = cv2.connectedComponents(union_mask, connectivity=8)

    holes_source = np.where(union_mask == 0, 255, 0).astype(np.uint8)
    cv2.floodFill(holes_source, None, (0, 0), 0)
    hole_pixels = int(np.count_nonzero((holes_source > 0) & (frame_mask > 0)))
    area_per_pixel = 1.0 / (scale * scale)
    return {
        "overlap_area_mm2": float(overlap_pixels * area_per_pixel),
        "gap_area_mm2": float((gap_pixels + outside_pixels) * area_per_pixel),
        "hole_area_mm2": float(hole_pixels * area_per_pixel),
        "component_count": max(0, int(label_count) - 1),
    }


def _interior_angle_deg(points: np.ndarray, index: int) -> float:
    current = points[index]
    previous = points[(index - 1) % len(points)] - current
    following = points[(index + 1) % len(points)] - current
    previous_norm = previous / max(float(np.linalg.norm(previous)), 1e-9)
    following_norm = following / max(float(np.linalg.norm(following)), 1e-9)
    cosine = float(np.clip(np.dot(previous_norm, following_norm), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _failure(
    reason: str,
    frame: RectangleFrame,
    **diagnostics,
) -> RectangleFrameValidation:
    area_error = 0.0
    if "piece_area_sum_mm2" in diagnostics and "frame_area_mm2" in diagnostics:
        piece_area = float(diagnostics["piece_area_sum_mm2"])
        frame_area = max(float(diagnostics["frame_area_mm2"]), 1e-9)
        area_error = abs(piece_area - frame_area) / frame_area
    return RectangleFrameValidation(
        success=False,
        failure_reason=reason,
        frame=frame,
        overlap_area_mm2=float(diagnostics.get("overlap_area_mm2", 0.0)),
        gap_area_mm2=float(diagnostics.get("gap_area_mm2", 0.0)),
        hole_area_mm2=float(diagnostics.get("hole_area_mm2", 0.0)),
        area_error_ratio=area_error,
        angle_error_deg=float(diagnostics.get("angle_error_deg", 0.0)),
        diagnostics=dict(diagnostics),
    )


def _evidence_dict(evidence: PieceFrameEvidence) -> dict[str, object]:
    return {
        "piece_id": evidence.piece_id,
        "outer_length_mm": evidence.outer_length_mm,
        "side_lengths_mm": dict(evidence.side_lengths_mm),
    }


def _point(value: object, field_name: str) -> tuple[float, float]:
    try:
        point = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name}_must_be_xy") from error
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError(f"{field_name}_must_be_xy")
    return float(point[0]), float(point[1])


def _unit(value: object, field_name: str) -> np.ndarray:
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name}_must_be_vector") from error
    if vector.shape != (2,) or not np.isfinite(vector).all():
        raise ValueError(f"{field_name}_must_be_vector")
    length = float(np.linalg.norm(vector))
    if length <= 1e-9:
        raise ValueError(f"{field_name}_must_be_nonzero")
    result = vector / length
    result.flags.writeable = False
    return result


def _positive(value: object, field_name: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise ValueError(f"{field_name}_must_be_positive")
    return number


def _polygon(value: object) -> np.ndarray:
    try:
        polygon = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("polygon_must_be_numeric_nx2") from error
    if (
        polygon.ndim != 2
        or polygon.shape[1] != 2
        or len(polygon) < 3
        or not np.isfinite(polygon).all()
    ):
        raise ValueError("polygon_must_be_numeric_nx2")
    return polygon


def _area(polygon: np.ndarray) -> float:
    x = polygon[:, 0]
    y = polygon[:, 1]
    return abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))) * 0.5
