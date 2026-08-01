"""Overlap and minimum-rectangle measurements for candidate assemblies."""

from dataclasses import dataclass
from itertools import combinations
from typing import Sequence, Tuple

import cv2
import numpy as np

from .types import GeometricSolverParams


XY = Tuple[float, float]


@dataclass(frozen=True)
class LayoutMetrics:
    """Geometry measurements used to accept and order one assembly."""

    long_side_mm: float
    short_side_mm: float
    piece_area_sum_mm2: float
    rectangle_area_mm2: float
    overlap_area_mm2: float
    gap_area_mm2: float
    defect_ratio: float
    dimension_error_ratio: float
    boundary_error_mm: float
    max_pair_overlap_mm2: float
    union_area_mm2: float
    hole_area_mm2: float
    component_count: int
    fill_ratio: float
    center_mm: XY
    long_axis_unit: np.ndarray

    def __post_init__(self) -> None:
        axis = np.asarray(self.long_axis_unit, dtype=np.float64).copy()
        axis.flags.writeable = False
        object.__setattr__(self, "long_axis_unit", axis)


def _polygon_array(value: object) -> np.ndarray:
    try:
        polygon = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("polygons must contain numeric point arrays") from error
    if (
        polygon.ndim != 2
        or polygon.shape[1:] != (2,)
        or len(polygon) < 3
        or not np.isfinite(polygon).all()
    ):
        raise ValueError("polygons must contain arrays shaped (N, 2)")
    return polygon


def intersection_area(poly_a: object, poly_b: object) -> float:
    """Return the intersection area of two convex polygons in square mm."""

    polygon_a = _polygon_array(poly_a)
    polygon_b = _polygon_array(poly_b)
    if not cv2.isContourConvex(
        polygon_a.astype(np.float32)
    ) or not cv2.isContourConvex(
        polygon_b.astype(np.float32)
    ):
        raise ValueError("intersection polygons must be convex")
    area, _ = cv2.intersectConvexConvex(
        polygon_a.astype(np.float32),
        polygon_b.astype(np.float32),
    )
    area = max(0.0, float(area))

    polygon_areas = (
        _shoelace_area(polygon_a),
        _shoelace_area(polygon_b),
    )
    smaller_index = int(polygon_areas[1] < polygon_areas[0])
    smaller_area = polygon_areas[smaller_index]
    if area < smaller_area * (1.0 - 1e-6):
        return area

    smaller = (polygon_a, polygon_b)[smaller_index]
    larger = (polygon_b, polygon_a)[smaller_index]
    larger_float = larger.astype(np.float32)
    genuinely_contained = all(
        cv2.pointPolygonTest(
            larger_float,
            (float(point[0]), float(point[1])),
            True,
        )
        >= -1e-6
        for point in smaller
    )
    if genuinely_contained:
        return area

    intersection = _convex_intersection_polygon(polygon_a, polygon_b)
    return _shoelace_area(intersection)


def _signed_area(polygon: np.ndarray) -> float:
    if len(polygon) < 3:
        return 0.0
    x = polygon[:, 0]
    y = polygon[:, 1]
    return 0.5 * float(
        np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    )


def _shoelace_area(polygon: np.ndarray) -> float:
    return abs(_signed_area(polygon))


def _line_intersection(
    segment_start: np.ndarray,
    segment_end: np.ndarray,
    clip_start: np.ndarray,
    clip_end: np.ndarray,
) -> np.ndarray:
    segment = segment_end - segment_start
    clip = clip_end - clip_start
    denominator = float(
        segment[0] * clip[1] - segment[1] * clip[0]
    )
    if abs(denominator) <= 1e-12:
        return 0.5 * (segment_start + segment_end)
    offset = clip_start - segment_start
    parameter = float(
        (offset[0] * clip[1] - offset[1] * clip[0])
        / denominator
    )
    return segment_start + parameter * segment


def _convex_intersection_polygon(
    subject_polygon: np.ndarray,
    clip_polygon: np.ndarray,
) -> np.ndarray:
    subject = np.asarray(subject_polygon, dtype=np.float64)
    clip = np.asarray(clip_polygon, dtype=np.float64)
    if _signed_area(subject) < 0:
        subject = subject[::-1]
    if _signed_area(clip) < 0:
        clip = clip[::-1]

    output = subject.copy()
    epsilon = 1e-9
    for clip_index, clip_start in enumerate(clip):
        if len(output) == 0:
            break
        clip_end = clip[(clip_index + 1) % len(clip)]
        clip_vector = clip_end - clip_start

        def inside(point: np.ndarray) -> bool:
            offset = point - clip_start
            cross = (
                clip_vector[0] * offset[1]
                - clip_vector[1] * offset[0]
            )
            return bool(cross >= -epsilon)

        input_points = output
        output_points = []
        previous = input_points[-1]
        previous_inside = inside(previous)
        for current in input_points:
            current_inside = inside(current)
            if current_inside:
                if not previous_inside:
                    output_points.append(
                        _line_intersection(
                            previous,
                            current,
                            clip_start,
                            clip_end,
                        )
                    )
                output_points.append(current)
            elif previous_inside:
                output_points.append(
                    _line_intersection(
                        previous,
                        current,
                        clip_start,
                        clip_end,
                    )
                )
            previous = current
            previous_inside = current_inside
        output = np.asarray(output_points, dtype=np.float64).reshape(-1, 2)
    return output


def _convex_subset_intersection_area(
    polygons: Sequence[np.ndarray],
) -> float:
    intersection = polygons[0].astype(np.float64)
    for polygon in polygons[1:]:
        intersection = _convex_intersection_polygon(
            intersection,
            polygon,
        )
        if len(intersection) < 3:
            return 0.0
    return _shoelace_area(intersection)


def _union_area(polygons: Sequence[np.ndarray]) -> float:
    area = 0.0
    for subset_size in range(1, len(polygons) + 1):
        sign = 1.0 if subset_size % 2 == 1 else -1.0
        area += sign * sum(
            _convex_subset_intersection_area(subset)
            for subset in combinations(polygons, subset_size)
        )
    return max(0.0, float(area))


def _raster_topology(
    polygons: Sequence[np.ndarray],
    scale: float,
) -> Tuple[int, float]:
    all_points = np.vstack(polygons)
    minimum = all_points.min(axis=0)
    maximum = all_points.max(axis=0)
    padding_px = 2
    extent_px = np.ceil((maximum - minimum) * scale).astype(int)
    width = max(1, int(extent_px[0]) + 2 * padding_px + 1)
    height = max(1, int(extent_px[1]) + 2 * padding_px + 1)
    union_mask = np.zeros((height, width), dtype=np.uint8)

    for polygon in polygons:
        points_px = np.rint(
            (polygon - minimum) * scale
        ).astype(np.int32)
        points_px += padding_px
        cv2.fillPoly(union_mask, [points_px], 255)

    label_count, _ = cv2.connectedComponents(
        union_mask,
        connectivity=8,
    )
    component_count = max(0, int(label_count) - 1)

    background = np.where(union_mask == 0, 255, 0).astype(np.uint8)
    cv2.floodFill(background, None, (0, 0), 0)
    hole_pixels = int(np.count_nonzero(background))
    hole_area = hole_pixels / (scale * scale)
    return component_count, float(hole_area)


def measure_layout(
    polygons: Sequence[object],
    *,
    raster_scale_px_per_mm: float = 2.0,
    measure_topology: bool = True,
    target_long_side_range_mm: tuple[float, float] = (90.0, 125.0),
    target_short_side_range_mm: tuple[float, float] = (50.0, 95.0),
) -> LayoutMetrics:
    """Measure rectangle dimensions, pair overlap, and effective fill."""

    try:
        raster_scale = float(raster_scale_px_per_mm)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            "raster_scale_px_per_mm must be positive"
        ) from error
    if not np.isfinite(raster_scale) or raster_scale <= 0:
        raise ValueError("raster_scale_px_per_mm must be positive")
    try:
        polygon_list = [_polygon_array(polygon) for polygon in polygons]
    except TypeError as error:
        raise ValueError("polygons must be a non-empty sequence") from error
    if not polygon_list:
        raise ValueError("polygons must be a non-empty sequence")

    pair_areas = [
        intersection_area(polygon_a, polygon_b)
        for polygon_a, polygon_b in combinations(polygon_list, 2)
    ]
    max_pair_overlap = float(max(pair_areas, default=0.0))
    piece_area_sum = float(
        sum(_shoelace_area(polygon) for polygon in polygon_list)
    )

    all_points = np.vstack(polygon_list).astype(np.float32)
    rectangle = cv2.minAreaRect(all_points)
    center, sides, _ = rectangle
    long_side, short_side = sorted(
        (float(sides[0]), float(sides[1])),
        reverse=True,
    )
    rectangle_area = max(long_side * short_side, 1e-9)

    union_area = _union_area(polygon_list)
    overlap_area = max(0.0, piece_area_sum - union_area)
    gap_area = max(0.0, rectangle_area - union_area)
    defect_ratio = (gap_area + overlap_area) / max(
        piece_area_sum,
        1e-9,
    )
    dimension_error_ratio = (
        _range_error_ratio(long_side, target_long_side_range_mm)
        + _range_error_ratio(short_side, target_short_side_range_mm)
        + abs(rectangle_area - piece_area_sum) / max(piece_area_sum, 1e-9)
    )
    rectangle_perimeter = max(
        2.0 * (long_side + short_side),
        1e-9,
    )
    boundary_error = (
        gap_area + overlap_area
    ) / rectangle_perimeter
    fill_ratio = float(
        np.clip(union_area / rectangle_area, 0.0, 1.0)
    )
    if type(measure_topology) is not bool:
        raise ValueError("measure_topology must be bool")
    if measure_topology:
        component_count, hole_area = _raster_topology(
            polygon_list,
            raster_scale,
        )
    else:
        component_count, hole_area = 1, 0.0

    box = cv2.boxPoints(rectangle).astype(np.float64)
    edge_vectors = np.roll(box, -1, axis=0) - box
    edge_lengths = np.linalg.norm(edge_vectors, axis=1)
    longest_vector = edge_vectors[int(np.argmax(edge_lengths))]
    longest_length = float(np.linalg.norm(longest_vector))
    if longest_length <= 1e-9:
        raise ValueError("polygons must span a non-zero rectangle")
    long_axis_unit = longest_vector / longest_length

    return LayoutMetrics(
        long_side_mm=long_side,
        short_side_mm=short_side,
        piece_area_sum_mm2=piece_area_sum,
        rectangle_area_mm2=rectangle_area,
        overlap_area_mm2=overlap_area,
        gap_area_mm2=gap_area,
        defect_ratio=defect_ratio,
        dimension_error_ratio=dimension_error_ratio,
        boundary_error_mm=boundary_error,
        max_pair_overlap_mm2=max_pair_overlap,
        union_area_mm2=union_area,
        hole_area_mm2=hole_area,
        component_count=component_count,
        fill_ratio=fill_ratio,
        center_mm=(float(center[0]), float(center[1])),
        long_axis_unit=long_axis_unit,
    )


def layout_is_allowed(
    metrics: LayoutMetrics,
    params: GeometricSolverParams,
) -> bool:
    """Compatibility shim: complete-layout quality is ranked, not gated."""

    if not isinstance(metrics, LayoutMetrics):
        raise ValueError("metrics must be LayoutMetrics")
    if not isinstance(params, GeometricSolverParams):
        raise ValueError("params must be GeometricSolverParams")
    return True


def _range_error_ratio(
    value: float,
    allowed_range: tuple[float, float],
) -> float:
    low, high = allowed_range
    if low <= value <= high:
        return 0.0
    if value < low:
        return (low - value) / max(low, 1e-9)
    return (value - high) / max(high, 1e-9)
