"""Pure OpenCV puzzle-piece detection with explicit per-call parameters."""

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import DetectionParams, PolygonParams
from .types import (
    CandidateDebug,
    DetectionDebugData,
    DetectionResult,
    PieceObservation,
    RejectReason,
)


class PieceDetector:
    """Detect white polygonal puzzle pieces in one BGR image.

    The detector owns no mutable configuration. Every behavior-affecting
    threshold is supplied through ``DetectionParams`` for each call.
    """

    def detect(
        self,
        frame: np.ndarray,
        params: Optional[DetectionParams] = None,
        *,
        region_mask: Optional[np.ndarray] = None,
        boundary_reject_mask: Optional[np.ndarray] = None,
        split_internal_edges: bool = False,
        print_material_recovery: bool = True,
        debug: bool = False,
    ) -> DetectionResult:
        self._validate_frame(frame)
        effective_params = DetectionParams() if params is None else params
        if not isinstance(effective_params, DetectionParams):
            raise ValueError(
                "params must be a DetectionParams instance or None, "
                f"got {type(effective_params).__name__}"
            )

        raw_mask = self._build_white_mask(frame, effective_params)
        inner_region: np.ndarray | None = None
        if region_mask is not None:
            self._validate_region_mask(region_mask, frame.shape[:2])
            raw_mask = cv2.bitwise_and(raw_mask, region_mask)
            if boundary_reject_mask is None:
                inner_region = cv2.erode(
                    region_mask,
                    np.ones((7, 7), dtype=np.uint8),
                    iterations=1,
                )
        if boundary_reject_mask is not None:
            self._validate_region_mask(
                boundary_reject_mask,
                frame.shape[:2],
                field_name="boundary_reject_mask",
            )
        if not isinstance(split_internal_edges, bool):
            raise ValueError("split_internal_edges_must_be_bool")
        if not isinstance(print_material_recovery, bool):
            raise ValueError("print_material_recovery_must_be_bool")
        cleaned_mask = self._clean_mask(raw_mask, effective_params)
        if split_internal_edges:
            cleaned_mask = self._split_internal_edges(frame, cleaned_mask)
        contours = self._extract_contours(cleaned_mask)

        frame_height, frame_width = frame.shape[:2]
        image_area = float(frame_height * frame_width)
        pieces: List[PieceObservation] = []
        candidate_debugs: List[CandidateDebug] = []

        for candidate_id, contour in enumerate(contours, start=1):
            area = float(cv2.contourArea(contour))
            area_ratio = area / image_area
            bounding_rect = tuple(int(value) for value in cv2.boundingRect(contour))
            reasons = self._contour_reject_reasons(
                area_ratio,
                bounding_rect,
                (frame_width, frame_height),
                effective_params,
            )
            if (
                inner_region is not None
                and self._touches_region_boundary(contour, inner_region)
            ):
                reasons.append(RejectReason.TOUCHES_REGION_BOUNDARY)
            if (
                boundary_reject_mask is not None
                and self._touches_reject_mask(
                    contour,
                    boundary_reject_mask,
                )
            ):
                reasons.append(RejectReason.TOUCHES_REGION_BOUNDARY)

            vertices: Optional[np.ndarray] = None
            epsilon_used: Optional[float] = None
            effective_contour = contour
            effective_area = area
            recoverable_reasons = {RejectReason.AREA_TOO_SMALL}
            may_recover = bool(reasons) and set(reasons).issubset(recoverable_reasons)
            if print_material_recovery and may_recover:
                recovered = self._best_print_completed_contour(
                    frame,
                    effective_contour,
                    vertices=None,
                    force=bool(reasons),
                )
                if recovered is not effective_contour:
                    recovered_area = float(cv2.contourArea(recovered))
                    recovered_ratio = recovered_area / image_area
                    recovered_reasons = self._contour_reject_reasons(
                        recovered_ratio,
                        tuple(int(value) for value in cv2.boundingRect(recovered)),
                        (frame_width, frame_height),
                        effective_params,
                    )
                    if (
                        not recovered_reasons
                        and inner_region is not None
                        and self._touches_region_boundary(recovered, inner_region)
                    ):
                        recovered_reasons.append(RejectReason.TOUCHES_REGION_BOUNDARY)
                    if (
                        not recovered_reasons
                        and boundary_reject_mask is not None
                        and self._touches_reject_mask(
                            recovered,
                            boundary_reject_mask,
                        )
                    ):
                        recovered_reasons.append(RejectReason.TOUCHES_REGION_BOUNDARY)
                    if not recovered_reasons:
                        recovered_vertices, recovered_epsilon = (
                            self._approximate_polygon(
                                recovered,
                                effective_params.polygon,
                            )
                        )
                        if recovered_vertices is not None:
                            effective_contour = recovered
                            effective_area = recovered_area
                            vertices = recovered_vertices
                            epsilon_used = recovered_epsilon
                            reasons = []

            if not reasons:
                vertices, epsilon_used = self._approximate_polygon(
                    effective_contour,
                    effective_params.polygon,
                )
                if print_material_recovery:
                    recovered = self._best_print_completed_contour(
                        frame,
                        effective_contour,
                        vertices=vertices,
                        force=vertices is None,
                    )
                    if recovered is not effective_contour:
                        recovered_area = float(cv2.contourArea(recovered))
                        recovered_ratio = recovered_area / image_area
                        recovered_reasons = self._contour_reject_reasons(
                            recovered_ratio,
                            tuple(int(value) for value in cv2.boundingRect(recovered)),
                            (frame_width, frame_height),
                            effective_params,
                        )
                        if (
                            not recovered_reasons
                            and inner_region is not None
                            and self._touches_region_boundary(recovered, inner_region)
                        ):
                            recovered_reasons.append(
                                RejectReason.TOUCHES_REGION_BOUNDARY
                            )
                        if (
                            not recovered_reasons
                            and boundary_reject_mask is not None
                            and self._touches_reject_mask(
                                recovered,
                                boundary_reject_mask,
                            )
                        ):
                            recovered_reasons.append(
                                RejectReason.TOUCHES_REGION_BOUNDARY
                            )
                        if not recovered_reasons:
                            recovered_vertices, recovered_epsilon = (
                                self._approximate_polygon(
                                    recovered,
                                    effective_params.polygon,
                                )
                            )
                            if recovered_vertices is not None:
                                effective_contour = recovered
                                effective_area = recovered_area
                                vertices = recovered_vertices
                                epsilon_used = recovered_epsilon
                if vertices is None:
                    reasons.append(RejectReason.INVALID_VERTEX_COUNT)

            accepted = not reasons
            if accepted and vertices is not None:
                pieces.append(
                    self._make_piece(
                        contour=effective_contour,
                        vertices=vertices,
                        area=effective_area,
                        frame_bgr=(
                            frame if print_material_recovery else None
                        ),
                        preserve_material_coverage=print_material_recovery,
                    )
                )

            if debug:
                candidate_debugs.append(
                    CandidateDebug(
                        candidate_id=candidate_id,
                        contour=effective_contour,
                        approximated_vertices=vertices,
                        area_px2=effective_area,
                        area_ratio=effective_area / image_area,
                        bounding_rect=tuple(
                            int(value) for value in cv2.boundingRect(effective_contour)
                        ),
                        epsilon_ratio_used=epsilon_used,
                        reject_reasons=tuple(reasons),
                        accepted=accepted,
                    )
                )

        pieces.sort(key=lambda piece: (piece.centroid_px[1], piece.centroid_px[0]))
        for instance_id, piece in enumerate(pieces, start=1):
            piece.instance_id = instance_id

        debug_data = None
        if debug:
            debug_data = DetectionDebugData(
                raw_white_mask=raw_mask,
                cleaned_white_mask=cleaned_mask,
                candidates=candidate_debugs,
            )
        return DetectionResult(
            pieces=pieces,
            params=effective_params,
            debug=debug_data,
        )

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> None:
        if not isinstance(frame, np.ndarray):
            raise ValueError("frame must be a numpy.ndarray BGR image")
        if frame.size == 0:
            raise ValueError("frame must not be empty")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                "frame must have shape (height, width, 3) in BGR order, "
                f"got {frame.shape}"
            )
        if frame.dtype != np.uint8:
            raise ValueError(f"frame dtype must be uint8, got {frame.dtype}")

    @staticmethod
    def _validate_region_mask(
        region_mask: np.ndarray,
        frame_shape: tuple[int, int],
        *,
        field_name: str = "region_mask",
    ) -> None:
        if (
            not isinstance(region_mask, np.ndarray)
            or region_mask.dtype != np.uint8
            or region_mask.shape != frame_shape
            or not np.any(region_mask)
        ):
            raise ValueError(
                f"{field_name} must be a non-empty uint8 image matching "
                "the frame height and width"
            )

    @staticmethod
    def _touches_region_boundary(
        contour: np.ndarray,
        inner_region: np.ndarray,
    ) -> bool:
        points = contour[:, 0, :]
        return bool(
            np.any(inner_region[points[:, 1], points[:, 0]] == 0)
        )

    @staticmethod
    def _touches_reject_mask(
        contour: np.ndarray,
        reject_mask: np.ndarray,
    ) -> bool:
        points = contour[:, 0, :]
        return bool(np.any(reject_mask[points[:, 1], points[:, 0]] != 0))

    @staticmethod
    def _build_white_mask(
        frame: np.ndarray,
        params: DetectionParams,
    ) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array([0, 0, params.mask.value_min], dtype=np.uint8)
        upper = np.array(
            [179, params.mask.saturation_max, 255],
            dtype=np.uint8,
        )
        return cv2.inRange(hsv, lower, upper)

    @staticmethod
    def _clean_mask(
        raw_mask: np.ndarray,
        params: DetectionParams,
    ) -> np.ndarray:
        if params.mask.morph_open_iterations == 0:
            return raw_mask.copy()
        kernel_size = params.mask.morph_kernel_size
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        return cv2.morphologyEx(
            raw_mask,
            cv2.MORPH_OPEN,
            kernel,
            iterations=params.mask.morph_open_iterations,
        )

    @staticmethod
    def _split_internal_edges(
        frame: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """Cut only contrast edges that lie inside an otherwise white blob.

        This path is intentionally opt-in: normal pieces stay on the plain
        white-mask contour route, while a missing-piece retry can use an
        observable internal seam without changing the regular detector.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 30, 90)
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        interior = (distance >= 2.0).astype(np.uint8) * 255
        internal_edges = cv2.bitwise_and(edges, interior)
        cut = cv2.dilate(
            internal_edges,
            np.ones((7, 3), dtype=np.uint8),
            iterations=1,
        )
        return cv2.bitwise_and(mask, cv2.bitwise_not(cut))

    @staticmethod
    def _extract_contours(mask: np.ndarray) -> List[np.ndarray]:
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        return sorted(
            contours,
            key=lambda contour: (
                cv2.boundingRect(contour)[1],
                cv2.boundingRect(contour)[0],
            ),
        )

    @staticmethod
    def _contour_reject_reasons(
        area_ratio: float,
        bounding_rect: Tuple[int, int, int, int],
        image_size: Tuple[int, int],
        params: DetectionParams,
    ) -> List[RejectReason]:
        reasons: List[RejectReason] = []
        if area_ratio < params.contour.min_area_ratio:
            reasons.append(RejectReason.AREA_TOO_SMALL)
        if area_ratio > params.contour.max_area_ratio:
            reasons.append(RejectReason.AREA_TOO_LARGE)

        x, y, width, height = bounding_rect
        image_width, image_height = image_size
        margin = params.contour.border_margin_px
        if (
            x <= margin
            or y <= margin
            or x + width >= image_width - margin
            or y + height >= image_height - margin
        ):
            reasons.append(RejectReason.TOUCHES_BORDER)
        return reasons

    @classmethod
    def _approximate_polygon(
        cls,
        contour: np.ndarray,
        params: PolygonParams,
    ) -> Tuple[Optional[np.ndarray], Optional[float]]:
        perimeter = float(cv2.arcLength(contour, closed=True))
        if perimeter <= 0:
            return None, None

        epsilon = params.epsilon_ratio
        approximation = cv2.approxPolyDP(
            contour,
            epsilon * perimeter,
            closed=True,
        )

        if len(approximation) > params.max_vertices:
            while epsilon < params.epsilon_max:
                epsilon = min(
                    params.epsilon_max,
                    epsilon + params.epsilon_step,
                )
                approximation = cv2.approxPolyDP(
                    contour,
                    epsilon * perimeter,
                    closed=True,
                )
                if len(approximation) <= params.max_vertices:
                    break
        elif len(approximation) < params.min_vertices:
            while epsilon > params.epsilon_min:
                epsilon = max(
                    params.epsilon_min,
                    epsilon - params.epsilon_step,
                )
                approximation = cv2.approxPolyDP(
                    contour,
                    epsilon * perimeter,
                    closed=True,
                )
                if len(approximation) >= params.min_vertices:
                    break

        if not params.min_vertices <= len(approximation) <= params.max_vertices:
            hull_result = cls._approximate_hull_polygon(contour, params)
            if hull_result[0] is not None:
                return hull_result
            return None, epsilon

        vertices = cls._refine_and_merge_polygon_edges(
            contour,
            approximation[:, 0, :],
            params,
        )
        hull_vertices, hull_epsilon = cls._approximate_hull_polygon(contour, params)
        if cls._should_use_hull_polygon(
            contour,
            approximation[:, 0, :],
            vertices,
            hull_vertices,
        ):
            return hull_vertices, hull_epsilon
        return vertices, epsilon

    @classmethod
    def _approximate_hull_polygon(
        cls,
        contour: np.ndarray,
        params: PolygonParams,
    ) -> Tuple[Optional[np.ndarray], Optional[float]]:
        hull = cv2.convexHull(contour)
        perimeter = float(cv2.arcLength(hull, closed=True))
        if perimeter <= 0:
            return None, None
        best: np.ndarray | None = None
        best_epsilon: float | None = None
        epsilon_values = (
            params.epsilon_ratio,
            0.018,
            0.024,
            0.030,
            0.036,
            0.042,
            0.050,
            0.060,
            0.075,
        )
        for epsilon in epsilon_values:
            approximation = cv2.approxPolyDP(
                hull,
                float(epsilon) * perimeter,
                closed=True,
            )
            if params.min_vertices <= len(approximation) <= params.max_vertices:
                vertices = cls._refine_and_merge_polygon_edges(
                    hull,
                    approximation[:, 0, :],
                    params,
                )
                return vertices, float(epsilon)
            if len(approximation) >= params.min_vertices:
                best = approximation
                best_epsilon = float(epsilon)
        if best is None or len(best) > params.max_vertices:
            return None, best_epsilon
        vertices = cls._refine_and_merge_polygon_edges(hull, best[:, 0, :], params)
        return vertices, best_epsilon

    @classmethod
    def _refine_and_merge_polygon_edges(
        cls,
        contour: np.ndarray,
        polygon: np.ndarray,
        params: PolygonParams,
    ) -> Optional[np.ndarray]:
        edge_contour = cv2.convexHull(contour)
        refined = cls._refine_polygon_edges(edge_contour, polygon)
        merged = cls._merge_collinear_fitted_edges(edge_contour, refined)
        if len(merged) < len(refined):
            refined = cls._refine_polygon_edges(edge_contour, merged)
        else:
            refined = merged
        rounded = cls._merge_short_corner_arc_edges(edge_contour, refined)
        if len(rounded) < len(refined):
            refined = cls._refine_polygon_edges(edge_contour, rounded)
        if not params.min_vertices <= len(refined) <= params.max_vertices:
            return None
        return cls._normalize_vertices(np.round(refined).astype(np.int32))

    @classmethod
    def _should_use_hull_polygon(
        cls,
        contour: np.ndarray,
        raw_polygon: np.ndarray,
        refined_polygon: Optional[np.ndarray],
        hull_polygon: Optional[np.ndarray],
    ) -> bool:
        if refined_polygon is None or hull_polygon is None:
            return hull_polygon is not None
        if len(hull_polygon) >= len(refined_polygon):
            return False
        contour_area = abs(float(cv2.contourArea(contour)))
        hull_area = max(abs(float(cv2.contourArea(cv2.convexHull(contour)))), 1.0)
        fill_ratio = contour_area / hull_area
        if fill_ratio < 0.82:
            return False
        raw = np.asarray(raw_polygon, dtype=np.float32).reshape(-1, 2)
        refined = np.asarray(refined_polygon, dtype=np.float32).reshape(-1, 2)
        if cls._has_reentrant_vertex(raw) or cls._has_reentrant_vertex(refined):
            return True
        area_ratio = abs(float(cv2.contourArea(refined))) / max(
            abs(float(cv2.contourArea(hull_polygon))),
            1.0,
        )
        return area_ratio >= 0.90 and len(refined) - len(hull_polygon) >= 2

    @staticmethod
    def _has_reentrant_vertex(polygon: np.ndarray) -> bool:
        points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        if len(points) < 4:
            return False
        signed_area = float(cv2.contourArea(points, oriented=True))
        if abs(signed_area) < 1.0:
            return False
        orientation = 1.0 if signed_area > 0 else -1.0
        edge_lengths = [
            float(np.linalg.norm(points[(index + 1) % len(points)] - points[index]))
            for index in range(len(points))
        ]
        scale = max(float(np.median(edge_lengths)), 1.0)
        for index in range(len(points)):
            previous = points[index] - points[(index - 1) % len(points)]
            following = points[(index + 1) % len(points)] - points[index]
            cross = float(previous[0] * following[1] - previous[1] * following[0])
            if cross * orientation < -max(8.0, scale * 0.08):
                return True
        return False

    @classmethod
    def _refine_polygon_edges(
        cls,
        contour: np.ndarray,
        polygon: np.ndarray,
    ) -> np.ndarray:
        poly = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        if len(poly) < 3:
            return poly
        bbox = cv2.boundingRect(contour)
        max_shift = max(10.0, math.hypot(float(bbox[2]), float(bbox[3])) * 0.16)
        lines = []
        for index in range(len(poly)):
            p0 = poly[index]
            p1 = poly[(index + 1) % len(poly)]
            lines.append(cls._fit_line_near_edge(contour, p0, p1))

        refined = []
        for index in range(len(poly)):
            previous_origin, previous_unit = lines[(index - 1) % len(lines)]
            current_origin, current_unit = lines[index]
            point = cls._intersect_lines(
                previous_origin,
                previous_unit,
                current_origin,
                current_unit,
            )
            previous_length = float(
                np.linalg.norm(poly[index] - poly[(index - 1) % len(poly)])
            )
            next_length = float(
                np.linalg.norm(poly[(index + 1) % len(poly)] - poly[index])
            )
            vertex_max_shift = min(
                max_shift,
                max(3.0, min(previous_length, next_length) * 0.06),
            )
            if point is None or float(np.linalg.norm(point - poly[index])) > vertex_max_shift:
                point = poly[index]
            refined.append(point)
        return cls._order_polygon_clockwise(np.asarray(refined, dtype=np.float32))

    @classmethod
    def _merge_collinear_fitted_edges(
        cls,
        contour: np.ndarray,
        polygon: np.ndarray,
    ) -> np.ndarray:
        result = cls._order_polygon_clockwise(polygon)
        changed = True
        while changed and len(result) > 3:
            changed = False
            for index, vertex in enumerate(result):
                previous = result[(index - 1) % len(result)]
                following = result[(index + 1) % len(result)]
                prev_origin, prev_unit = cls._fit_line_near_edge(
                    contour,
                    previous,
                    vertex,
                )
                next_origin, next_unit = cls._fit_line_near_edge(
                    contour,
                    vertex,
                    following,
                )
                parallel = abs(float(np.dot(prev_unit, next_unit)))
                if parallel < 0.985:
                    continue
                normal = np.array([-prev_unit[1], prev_unit[0]], dtype=np.float32)
                line_gap = abs(float((next_origin - prev_origin) @ normal))
                edge_scale = max(
                    1.0,
                    min(
                        float(np.linalg.norm(vertex - previous)),
                        float(np.linalg.norm(following - vertex)),
                    ),
                )
                if line_gap > max(2.8, edge_scale * 0.08):
                    continue
                candidate = np.delete(result, index, axis=0)
                original_area = max(abs(float(cv2.contourArea(result))), 1.0)
                candidate_area = abs(float(cv2.contourArea(candidate)))
                area_loss = abs(original_area - candidate_area) / original_area
                if area_loss > 0.16:
                    continue
                result = cls._order_polygon_clockwise(candidate)
                changed = True
                break
            if changed:
                continue
            for run_length in (2, 3):
                if len(result) - run_length < 3:
                    continue
                for start in range(len(result)):
                    previous = result[(start - 1) % len(result)]
                    first = result[start]
                    last = result[(start + run_length - 1) % len(result)]
                    following = result[(start + run_length) % len(result)]
                    if not cls._can_remove_collinear_detour(
                        contour,
                        result,
                        previous,
                        first,
                        last,
                        following,
                        start,
                        run_length,
                    ):
                        continue
                    keep = np.ones(len(result), dtype=bool)
                    for offset in range(run_length):
                        keep[(start + offset) % len(result)] = False
                    result = cls._order_polygon_clockwise(result[keep])
                    changed = True
                    break
                if changed:
                    break
        return result

    @classmethod
    def _can_remove_collinear_detour(
        cls,
        contour: np.ndarray,
        polygon: np.ndarray,
        previous: np.ndarray,
        first: np.ndarray,
        last: np.ndarray,
        following: np.ndarray,
        start: int,
        run_length: int,
    ) -> bool:
        before_origin, before_unit = cls._fit_line_near_edge(contour, previous, first)
        after_origin, after_unit = cls._fit_line_near_edge(contour, last, following)
        parallel = abs(float(np.dot(before_unit, after_unit)))
        if parallel < 0.985:
            return False
        normal = np.array([-before_unit[1], before_unit[0]], dtype=np.float32)
        line_gap = abs(float((after_origin - before_origin) @ normal))
        bridge_length = float(np.linalg.norm(following - previous))
        if line_gap > max(3.2, bridge_length * 0.045):
            return False
        indices = [(start + offset) % len(polygon) for offset in range(run_length)]
        detour_depths = [
            abs(float((polygon[index] - before_origin) @ normal)) for index in indices
        ]
        if max(detour_depths, default=0.0) < 2.0:
            return False
        candidate = np.delete(polygon, indices, axis=0)
        original_area = max(abs(float(cv2.contourArea(polygon))), 1.0)
        candidate_area = abs(float(cv2.contourArea(candidate)))
        if candidate_area < original_area - max(8.0, original_area * 0.01):
            return False
        area_delta = abs(candidate_area - original_area) / original_area
        if area_delta > 0.22:
            return False
        return True

    @classmethod
    def _merge_short_corner_arc_edges(
        cls,
        contour: np.ndarray,
        polygon: np.ndarray,
    ) -> np.ndarray:
        result = cls._order_polygon_clockwise(polygon)
        changed = True
        while changed and len(result) > 3:
            changed = False
            vectors = np.roll(result, -1, axis=0) - result
            lengths = np.linalg.norm(vectors, axis=1)
            perimeter = float(np.sum(lengths))
            if perimeter <= 1.0:
                break
            threshold = max(10.0, perimeter * 0.065)
            for edge_index in np.argsort(lengths):
                edge_length = float(lengths[int(edge_index)])
                if edge_length >= threshold:
                    break
                index = int(edge_index)
                previous = result[(index - 1) % len(result)]
                first = result[index]
                second = result[(index + 1) % len(result)]
                following = result[(index + 2) % len(result)]
                previous_length = float(np.linalg.norm(first - previous))
                following_length = float(np.linalg.norm(following - second))
                if min(previous_length, following_length) < edge_length * 1.45:
                    continue
                prev_origin, prev_unit = cls._fit_line_near_edge(
                    contour,
                    previous,
                    first,
                )
                next_origin, next_unit = cls._fit_line_near_edge(
                    contour,
                    second,
                    following,
                )
                direction_cosine = abs(float(np.dot(prev_unit, next_unit)))
                if direction_cosine > 0.82:
                    continue
                corner = cls._intersect_lines(
                    prev_origin,
                    prev_unit,
                    next_origin,
                    next_unit,
                )
                if corner is None:
                    continue
                endpoint_distance = min(
                    float(np.linalg.norm(corner - first)),
                    float(np.linalg.norm(corner - second)),
                )
                if endpoint_distance > max(24.0, edge_length * 3.2):
                    continue
                candidate_points = []
                for point_index, point in enumerate(result):
                    if point_index == (index + 1) % len(result):
                        continue
                    if point_index == index:
                        candidate_points.append(corner)
                    else:
                        candidate_points.append(point)
                candidate = cls._order_polygon_clockwise(
                    np.asarray(candidate_points, dtype=np.float32)
                )
                original_area = max(abs(float(cv2.contourArea(result))), 1.0)
                candidate_area = abs(float(cv2.contourArea(candidate)))
                area_delta = abs(candidate_area - original_area) / original_area
                if area_delta > 0.10:
                    continue
                result = candidate
                changed = True
                break
        return result

    @staticmethod
    def _order_polygon_clockwise(polygon: np.ndarray) -> np.ndarray:
        points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        center = points.mean(axis=0)
        order = np.argsort(
            np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
        )
        return points[order]

    @classmethod
    def _fit_line_near_edge(
        cls,
        contour: np.ndarray,
        p0: np.ndarray,
        p1: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        points = contour.reshape(-1, 2).astype(np.float32)
        origin, unit = cls._line_from_points(p0.astype(np.float32), p1.astype(np.float32))
        if len(points) < 4:
            return origin, unit

        first_index = int(np.argmin(np.linalg.norm(points - p0, axis=1)))
        second_index = int(np.argmin(np.linalg.norm(points - p1, axis=1)))

        def contour_arc(start: int, end: int) -> np.ndarray:
            if start <= end:
                return points[start : end + 1]
            return np.vstack([points[start:], points[: end + 1]])

        forward = contour_arc(first_index, second_index)
        backward = contour_arc(second_index, first_index)[::-1]
        normal = np.array([-unit[1], unit[0]], dtype=np.float32)

        def arc_score(arc: np.ndarray) -> float:
            if len(arc) < 2:
                return float("inf")
            distances = np.abs((arc - origin) @ normal)
            return float(np.mean(np.minimum(distances, 30.0)) + len(arc) * 0.002)

        selected = forward if arc_score(forward) <= arc_score(backward) else backward
        if len(selected) < 4:
            return origin, unit

        trim = min(max(1, len(selected) // 12), max(1, (len(selected) - 4) // 2))
        core = selected[trim:-trim] if len(selected) - trim * 2 >= 4 else selected
        distances = np.abs((core - origin) @ normal)
        cutoff = max(2.5, float(np.percentile(distances, 85)) + 0.5)
        inliers = core[distances <= cutoff]
        if len(inliers) < 4:
            inliers = core

        vx, vy, x, y = cv2.fitLine(
            inliers.reshape(-1, 1, 2),
            cv2.DIST_L1,
            0,
            0.01,
            0.01,
        ).flatten()
        fitted_unit = np.array([vx, vy], dtype=np.float32)
        fitted_unit /= max(float(np.linalg.norm(fitted_unit)), 1e-6)
        if float(np.dot(fitted_unit, unit)) < 0:
            fitted_unit = -fitted_unit
        return np.array([x, y], dtype=np.float32), fitted_unit

    @staticmethod
    def _line_from_points(
        p0: np.ndarray,
        p1: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        vector = p1 - p0
        length = float(np.linalg.norm(vector))
        if length < 1e-6:
            return p0.astype(np.float32), np.array([1.0, 0.0], dtype=np.float32)
        return p0.astype(np.float32), (vector / length).astype(np.float32)

    @staticmethod
    def _intersect_lines(
        first_origin: np.ndarray,
        first_unit: np.ndarray,
        second_origin: np.ndarray,
        second_unit: np.ndarray,
    ) -> np.ndarray | None:
        cross = float(
            first_unit[0] * second_unit[1] - first_unit[1] * second_unit[0]
        )
        if abs(cross) < 1e-4:
            return None
        delta = second_origin - first_origin
        scale = float((delta[0] * second_unit[1] - delta[1] * second_unit[0]) / cross)
        return (first_origin + first_unit * scale).astype(np.float32)

    @staticmethod
    def _normalize_vertices(vertices: np.ndarray) -> np.ndarray:
        ordered = np.asarray(vertices, dtype=np.int32).copy()
        x_coordinates = ordered[:, 0].astype(np.float64)
        y_coordinates = ordered[:, 1].astype(np.float64)
        signed_twice_area = float(
            np.dot(x_coordinates, np.roll(y_coordinates, -1))
            - np.dot(y_coordinates, np.roll(x_coordinates, -1))
        )
        if signed_twice_area < 0:
            ordered = ordered[::-1]

        start_index = min(
            range(len(ordered)),
            key=lambda index: (int(ordered[index, 1]), int(ordered[index, 0])),
        )
        return np.roll(ordered, -start_index, axis=0)

    @classmethod
    def _make_piece(
        cls,
        contour: np.ndarray,
        vertices: np.ndarray,
        area: float,
        frame_bgr: np.ndarray | None = None,
        preserve_material_coverage: bool = True,
    ) -> PieceObservation:
        if preserve_material_coverage:
            vertices = cls._preserve_material_coverage(
                contour,
                vertices,
                frame_bgr=frame_bgr,
            )
        physical_contour = np.asarray(vertices, dtype=np.int32).reshape(-1, 1, 2)
        physical_area = float(cv2.contourArea(physical_contour))
        moments = cv2.moments(physical_contour)
        centroid = (
            float(moments["m10"] / moments["m00"]),
            float(moments["m01"] / moments["m00"]),
        )
        grip_point, grip_clearance = cls._compute_grip_point(physical_contour)
        return PieceObservation(
            instance_id=0,
            contour=physical_contour,
            vertices_px=vertices,
            centroid_px=centroid,
            grip_point_px=grip_point,
            grip_clearance_px=grip_clearance,
            area_px2=physical_area if physical_area > 0.0 else area,
            perimeter_px=float(cv2.arcLength(physical_contour, closed=True)),
        )

    @classmethod
    def _preserve_material_coverage(
        cls,
        contour: np.ndarray,
        vertices: np.ndarray,
        *,
        frame_bgr: np.ndarray | None = None,
    ) -> np.ndarray:
        points = np.asarray(vertices, dtype=np.int32).reshape(-1, 2)
        if len(points) < 3:
            return points
        material_contour = contour
        used_image_support = False
        if frame_bgr is not None:
            support_contour = cls._image_material_support_contour(
                frame_bgr,
                contour,
                points,
            )
            if support_contour is not None:
                material_contour = support_contour
                used_image_support = True
        x, y, width, height = cv2.boundingRect(material_contour)
        if width <= 0 or height <= 0:
            return points
        offset = np.array([[[x, y]]], dtype=np.int32)
        local_contour = material_contour - offset
        local_polygon = points.reshape(-1, 1, 2) - offset
        material_mask = np.zeros((height, width), dtype=np.uint8)
        polygon_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(material_mask, [local_contour], -1, 255, cv2.FILLED)
        cv2.drawContours(polygon_mask, [local_polygon], -1, 255, cv2.FILLED)
        missing = cv2.bitwise_and(material_mask, cv2.bitwise_not(polygon_mask))
        missing_pixels = int(np.count_nonzero(missing))
        material_pixels = max(int(np.count_nonzero(material_mask)), 1)
        missing = cv2.morphologyEx(
            missing,
            cv2.MORPH_OPEN,
            np.ones((3, 3), dtype=np.uint8),
            iterations=1,
        )
        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
            missing,
            connectivity=8,
        )
        largest_missing = 0
        for label in range(1, component_count):
            largest_missing = max(
                largest_missing,
                int(stats[label, cv2.CC_STAT_AREA]),
            )
        missing_ratio = missing_pixels / float(material_pixels)
        if missing_ratio < 0.008 and largest_missing < max(18, material_pixels * 0.004):
            return points
        if largest_missing < max(24, material_pixels * 0.006):
            return points

        perimeter = float(cv2.arcLength(material_contour, closed=True))
        if perimeter <= 0:
            return points
        approximation = cv2.approxPolyDP(
            material_contour,
            0.010 * perimeter,
            closed=True,
        )
        if len(approximation) > 8:
            approximation = cv2.approxPolyDP(
                material_contour,
                0.018 * perimeter,
                closed=True,
            )
        if not 3 <= len(approximation) <= 8:
            return points
        candidate = cls._normalize_vertices(approximation[:, 0, :])
        if used_image_support:
            if len(candidate) > len(points) + 1:
                return points
            if len(candidate) > len(points) and not cls._has_material_protrusion(
                candidate,
                points,
            ):
                return points
            base_area = max(abs(float(cv2.contourArea(points))), 1.0)
            candidate_area = abs(float(cv2.contourArea(candidate)))
            area_gain = (candidate_area - base_area) / base_area
            if not 0.08 <= area_gain <= 0.45:
                return points
        candidate_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(
            candidate_mask,
            [candidate.reshape(-1, 1, 2) - offset],
            -1,
            255,
            cv2.FILLED,
        )
        candidate_missing = cv2.bitwise_and(
            material_mask,
            cv2.bitwise_not(candidate_mask),
        )
        if np.count_nonzero(candidate_missing) >= missing_pixels * 0.55:
            return points
        return candidate

    @staticmethod
    def _has_material_protrusion(
        candidate: np.ndarray,
        base_polygon: np.ndarray,
    ) -> bool:
        candidate_points = np.asarray(candidate, dtype=np.float32).reshape(-1, 2)
        base_points = np.asarray(base_polygon, dtype=np.float32).reshape(-1, 2)
        if len(candidate_points) <= len(base_points) or len(base_points) < 3:
            return False
        bx, by, bw, bh = cv2.boundingRect(base_points.astype(np.int32))
        depth_threshold = max(20.0, math.hypot(float(bw), float(bh)) * 0.08)

        max_depth = 0.0
        for point in candidate_points:
            distances = []
            for index, start in enumerate(base_points):
                end = base_points[(index + 1) % len(base_points)]
                edge = end - start
                edge_len_sq = max(float(np.dot(edge, edge)), 1e-6)
                t = float(np.dot(point - start, edge) / edge_len_sq)
                t = min(1.0, max(0.0, t))
                nearest = start + edge * t
                distances.append(float(np.linalg.norm(point - nearest)))
            max_depth = max(max_depth, min(distances))
        return max_depth >= depth_threshold

    @staticmethod
    def _image_material_support_contour(
        frame_bgr: np.ndarray,
        contour: np.ndarray,
        vertices: np.ndarray,
    ) -> np.ndarray | None:
        frame_h, frame_w = frame_bgr.shape[:2]
        contour_points = contour.reshape(-1, 2).astype(np.int32)
        vertex_points = np.asarray(vertices, dtype=np.int32).reshape(-1, 2)
        all_points = np.vstack([contour_points, vertex_points])
        x, y, width, height = cv2.boundingRect(all_points.reshape(-1, 1, 2))
        diagonal = math.hypot(float(width), float(height))
        pad = int(np.clip(round(diagonal * 0.22), 12, 34))
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(frame_w, x + width + pad)
        y1 = min(frame_h, y + height + pad)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None

        roi = frame_bgr[y0:y1, x0:x1]
        offset = np.array([[[x0, y0]]], dtype=np.int32)
        local_contour = contour - offset
        local_vertices = vertex_points.reshape(-1, 1, 2) - offset
        seed = np.zeros(roi.shape[:2], dtype=np.uint8)
        cv2.drawContours(seed, [local_contour], -1, 255, cv2.FILLED)
        cv2.drawContours(seed, [local_vertices], -1, 255, cv2.FILLED)
        seed_pixels = int(np.count_nonzero(seed))
        if seed_pixels < 80:
            return None

        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        border_width = max(3, min(7, pad // 4))
        border = np.zeros(roi.shape[:2], dtype=bool)
        border[:border_width, :] = True
        border[-border_width:, :] = True
        border[:, :border_width] = True
        border[:, -border_width:] = True
        border_pixels = lab[border]
        if len(border_pixels) < 60:
            return None
        background = np.median(border_pixels, axis=0)
        distances = np.linalg.norm(border_pixels - background, axis=1)
        cutoff = max(float(np.percentile(distances, 70.0)), 3.0)
        inliers = border_pixels[distances <= cutoff]
        if len(inliers) >= 40:
            background = np.median(inliers, axis=0)

        color_distance = np.linalg.norm(lab - background, axis=2)
        border_distance = color_distance[border]
        border_median = float(np.median(border_distance))
        border_mad = float(np.median(np.abs(border_distance - border_median)))
        threshold = max(14.0, border_median + 5.0 * max(border_mad, 1.0))

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        white_like = (hsv[:, :, 2] >= 125) & (hsv[:, :, 1] <= 150)
        printed_like = (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 60)
        material = (
            ((color_distance > threshold) | white_like | printed_like)
            .astype(np.uint8)
            * 255
        )
        grow = int(np.clip(round(diagonal * 0.24), 10, 30))
        distance_from_seed = cv2.distanceTransform(
            cv2.bitwise_not(seed),
            cv2.DIST_L2,
            3,
        )
        near_seed = np.where(distance_from_seed <= grow, 255, 0).astype(np.uint8)
        material = cv2.bitwise_and(material, near_seed)
        material = cv2.bitwise_or(material, seed)
        material = cv2.morphologyEx(
            material,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            iterations=1,
        )

        component_count, labels, _, _ = cv2.connectedComponentsWithStats(
            material,
            connectivity=8,
        )
        best_label = 0
        best_overlap = 0
        for label in range(1, component_count):
            overlap = int(np.count_nonzero((labels == label) & (seed > 0)))
            if overlap > best_overlap:
                best_label = label
                best_overlap = overlap
        if best_label == 0 or best_overlap < seed_pixels * 0.96:
            return None

        support_mask = np.where(labels == best_label, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(
            support_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if not contours:
            return None
        support = max(contours, key=cv2.contourArea) + offset
        support_area = abs(float(cv2.contourArea(support)))
        contour_area = abs(float(cv2.contourArea(contour)))
        if support_area < contour_area * 0.98:
            return None
        sx, sy, sw, sh = cv2.boundingRect(support)
        if sw > width + grow * 2 + 4 or sh > height + grow * 2 + 4:
            return None
        return support

    @staticmethod
    def _compute_grip_point(
        contour: np.ndarray,
    ) -> Tuple[Tuple[float, float], float]:
        x, y, width, height = cv2.boundingRect(contour)
        local_contour = contour.copy()
        local_contour[:, 0, 0] -= x
        local_contour[:, 0, 1] -= y

        piece_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(
            piece_mask,
            [local_contour],
            contourIdx=-1,
            color=255,
            thickness=cv2.FILLED,
        )
        distances = cv2.distanceTransform(piece_mask, cv2.DIST_L2, 5)
        _, max_distance, _, max_location = cv2.minMaxLoc(distances)
        grip_point = (
            float(x + max_location[0]),
            float(y + max_location[1]),
        )
        return grip_point, float(max_distance)

    @classmethod
    def _best_print_completed_contour(
        cls,
        frame_bgr: np.ndarray,
        contour: np.ndarray,
        *,
        vertices: Optional[np.ndarray],
        force: bool = False,
    ) -> np.ndarray:
        regular = cls._compensate_print_touching_contour(
            frame_bgr,
            contour,
            extended=False,
        )
        extended = cls._compensate_print_touching_contour(
            frame_bgr,
            contour,
            extended=True,
        )
        original_hull_area = max(float(cv2.contourArea(cv2.convexHull(contour))), 1.0)
        best = contour
        best_gain = 0.0
        for candidate in (regular, extended):
            if candidate is contour:
                continue
            candidate_area = float(cv2.contourArea(cv2.convexHull(candidate)))
            gain = candidate_area / original_hull_area - 1.0
            if gain > best_gain:
                best = candidate
                best_gain = gain
        if best is contour:
            return contour
        if force:
            return best
        if vertices is not None and cls._has_reentrant_vertex(vertices):
            return best
        if best_gain >= 0.28 and cls._completion_has_print_evidence(
            frame_bgr,
            contour,
            best,
        ):
            return best
        return contour

    @staticmethod
    def _completion_has_print_evidence(
        frame_bgr: np.ndarray,
        original_contour: np.ndarray,
        completed_contour: np.ndarray,
    ) -> bool:
        x, y, width, height = cv2.boundingRect(completed_contour)
        if width <= 0 or height <= 0:
            return False
        roi = frame_bgr[y : y + height, x : x + width]
        offset = np.array([[[x, y]]], dtype=np.int32)
        original_mask = np.zeros((height, width), dtype=np.uint8)
        completed_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(
            original_mask,
            [original_contour - offset],
            -1,
            255,
            cv2.FILLED,
        )
        cv2.drawContours(
            completed_mask,
            [completed_contour - offset],
            -1,
            255,
            cv2.FILLED,
        )
        added = (completed_mask > 0) & (original_mask == 0)
        added_count = int(np.count_nonzero(added))
        if added_count < 40:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        printed = ((hsv[:, :, 1] > 45) | (hsv[:, :, 2] < 135)) & added
        return bool(np.count_nonzero(printed) / max(float(added_count), 1.0) >= 0.28)

    @classmethod
    def _compensate_print_touching_contour(
        cls,
        frame_bgr: np.ndarray,
        contour: np.ndarray,
        *,
        extended: bool = False,
    ) -> np.ndarray:
        """Recover paper area when red/black print touches a cut edge.

        The white mask is a seed. Around that seed we estimate the black mat
        color, then keep the connected component that differs from the mat and
        still contains the original seed. Geometry guards prevent accidental
        mergers with neighbouring fragments.
        """

        fallback = (
            cls._compensate_print_touching_contour(
                frame_bgr,
                contour,
                extended=False,
            )
            if extended
            else cls._legacy_print_edge_compensation(frame_bgr, contour)
        )
        frame_h, frame_w = frame_bgr.shape[:2]
        x, y, width, height = cv2.boundingRect(contour)
        diagonal = math.hypot(float(width), float(height))
        if extended:
            pad = int(np.clip(round(diagonal * 0.90), 36, 72))
        else:
            pad = int(np.clip(round(diagonal * 0.42), 24, 54))
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(frame_w, x + width + pad)
        y1 = min(frame_h, y + height + pad)
        if x1 - x0 < 24 or y1 - y0 < 24:
            return fallback

        roi = frame_bgr[y0:y1, x0:x1]
        offset = np.array([[[x0, y0]]], dtype=np.int32)
        local_contour = contour - offset
        original = np.zeros(roi.shape[:2], dtype=np.uint8)
        cv2.drawContours(original, [local_contour], -1, 255, cv2.FILLED)
        original_pixels = int(np.count_nonzero(original))
        if original_pixels < 100:
            return fallback

        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        border_width = max(3, min(7, pad // 5))
        border = np.zeros(roi.shape[:2], dtype=bool)
        border[:border_width, :] = True
        border[-border_width:, :] = True
        border[:, :border_width] = True
        border[:, -border_width:] = True
        border_pixels = lab[border]
        if len(border_pixels) < 80:
            return fallback

        background = np.median(border_pixels, axis=0)
        for _ in range(2):
            sample_distance = np.linalg.norm(border_pixels - background, axis=1)
            cutoff = float(np.percentile(sample_distance, 70.0))
            inliers = border_pixels[sample_distance <= max(cutoff, 3.0)]
            if len(inliers) >= 50:
                background = np.median(inliers, axis=0)

        color_distance = np.linalg.norm(lab - background, axis=2)
        border_distance = color_distance[border]
        border_median = float(np.median(border_distance))
        border_mad = float(np.median(np.abs(border_distance - border_median)))
        if border_mad > 10.0:
            return fallback
        foreground_threshold = max(
            14.0,
            border_median + 5.5 * max(border_mad, 1.0),
        )

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 45, 135)
        edge_support = cv2.dilate(
            edges,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )
        if extended:
            grow_radius = int(np.clip(round(diagonal * 0.70), 32, 64))
        else:
            grow_radius = int(np.clip(round(diagonal * 0.34), 20, 46))
        distance_from_seed = cv2.distanceTransform(
            cv2.bitwise_not(original),
            cv2.DIST_L2,
            3,
        )
        near = np.where(distance_from_seed <= grow_radius, 255, 0).astype(np.uint8)
        foreground = np.where(
            ((color_distance > foreground_threshold) | (edge_support > 0))
            & (near > 0),
            255,
            0,
        ).astype(np.uint8)
        foreground = cv2.bitwise_or(foreground, original)
        foreground = cv2.morphologyEx(
            foreground,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )

        component_count, labels, _, _ = cv2.connectedComponentsWithStats(
            foreground,
            connectivity=8,
        )
        best_label = 0
        best_overlap = 0
        for label in range(1, component_count):
            overlap = int(np.count_nonzero((labels == label) & (original > 0)))
            if overlap > best_overlap:
                best_label = label
                best_overlap = overlap
        if best_label == 0 or best_overlap < original_pixels * 0.98:
            return fallback

        candidate_mask = np.where(labels == best_label, 255, 0).astype(np.uint8)
        candidate_contours, _ = cv2.findContours(
            candidate_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if not candidate_contours:
            return fallback
        candidate = max(candidate_contours, key=cv2.contourArea) + offset

        original_hull = cv2.convexHull(contour)
        candidate_hull = cv2.convexHull(candidate)
        original_area = max(float(cv2.contourArea(original_hull)), 1.0)
        candidate_area = float(cv2.contourArea(candidate_hull))
        area_gain = (candidate_area - original_area) / original_area
        min_area_gain = 0.16 if not extended else 0.22
        max_area_gain = 1.20 if not extended else 3.20
        if not min_area_gain <= area_gain <= max_area_gain:
            return fallback

        original_center = cls._contour_center(original_hull)
        candidate_center = cls._contour_center(candidate_hull)
        max_center_shift = max(
            8.0 if extended else 5.0,
            diagonal * (0.55 if extended else 0.26),
        )
        if float(np.linalg.norm(candidate_center - original_center)) > max_center_shift:
            return fallback

        added = (candidate_mask > 0) & (original == 0)
        added_count = int(np.count_nonzero(added))
        if added_count < max(45, original_area * 0.025):
            return fallback
        direct_added = added & (color_distance > foreground_threshold)
        direct_ratio = np.count_nonzero(direct_added) / max(float(added_count), 1.0)
        min_direct_ratio = 0.52 if extended else 0.68
        if direct_ratio < min_direct_ratio:
            return fallback

        candidate_pixels = int(np.count_nonzero(candidate_mask))
        hull_mask = np.zeros_like(candidate_mask)
        cv2.drawContours(hull_mask, [candidate_hull - offset], -1, 255, cv2.FILLED)
        hull_pixels = int(np.count_nonzero(hull_mask))
        min_hull_fill = 0.66 if extended else 0.70
        if candidate_pixels / max(float(hull_pixels), 1.0) < min_hull_fill:
            return fallback
        cx, cy, cw, ch = cv2.boundingRect(candidate)
        if cw > width + grow_radius * 2 or ch > height + grow_radius * 2:
            return fallback
        return candidate

    @classmethod
    def _legacy_print_edge_compensation(
        cls,
        frame_bgr: np.ndarray,
        contour: np.ndarray,
    ) -> np.ndarray:
        frame_h, frame_w = frame_bgr.shape[:2]
        x, y, width, height = cv2.boundingRect(contour)
        pad = 18
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(frame_w, x + width + pad)
        y1 = min(frame_h, y + height + pad)
        if x1 - x0 < 24 or y1 - y0 < 24:
            return contour

        roi = frame_bgr[y0:y1, x0:x1]
        offset = np.array([[[x0, y0]]], dtype=np.int32)
        local_contour = contour - offset
        original = np.zeros(roi.shape[:2], dtype=np.uint8)
        cv2.drawContours(original, [local_contour], -1, 255, cv2.FILLED)
        original_pixels = int(np.count_nonzero(original))
        if original_pixels < 100:
            return contour

        outer = cv2.dilate(
            original,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27)),
        )
        inner = cv2.dilate(
            original,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        )
        ring = (outer > 0) & (inner == 0)
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        ring_pixels = lab[ring]
        if len(ring_pixels) < 60:
            return contour
        background = np.median(ring_pixels, axis=0)
        color_distance = np.linalg.norm(lab - background, axis=2)
        ring_distance = color_distance[ring]
        ring_median = float(np.median(ring_distance))
        ring_mad = float(np.median(np.abs(ring_distance - ring_median)))
        if ring_mad > 8.0:
            return contour
        foreground_threshold = max(18.0, ring_median + 5.0 * max(ring_mad, 1.0))

        near = cv2.dilate(
            original,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)),
        )
        foreground = np.where(
            (color_distance > foreground_threshold) & (near > 0),
            255,
            0,
        ).astype(np.uint8)
        foreground = cv2.bitwise_or(foreground, original)
        foreground = cv2.morphologyEx(
            foreground,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )

        component_count, labels, _, _ = cv2.connectedComponentsWithStats(
            foreground,
            connectivity=8,
        )
        best_label = 0
        best_overlap = 0
        for label in range(1, component_count):
            overlap = int(np.count_nonzero((labels == label) & (original > 0)))
            if overlap > best_overlap:
                best_label = label
                best_overlap = overlap
        if best_label == 0 or best_overlap < original_pixels * 0.98:
            return contour

        candidate_mask = np.where(labels == best_label, 255, 0).astype(np.uint8)
        candidate_contours, _ = cv2.findContours(
            candidate_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if not candidate_contours:
            return contour
        candidate = max(candidate_contours, key=cv2.contourArea) + offset

        original_hull = cv2.convexHull(contour)
        candidate_hull = cv2.convexHull(candidate)
        original_area = max(float(cv2.contourArea(original_hull)), 1.0)
        candidate_area = float(cv2.contourArea(candidate_hull))
        area_gain = (candidate_area - original_area) / original_area
        if not 0.14 <= area_gain <= 0.48:
            return contour

        original_center = cls._contour_center(original_hull)
        candidate_center = cls._contour_center(candidate_hull)
        diagonal = math.hypot(float(width), float(height))
        if float(np.linalg.norm(candidate_center - original_center)) > max(
            3.0, diagonal * 0.08
        ):
            return contour

        added = (candidate_mask > 0) & (original == 0)
        added_count = int(np.count_nonzero(added))
        if added_count < original_area * 0.06:
            return contour
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        printed = ((hsv[:, :, 1] > 45) | (hsv[:, :, 2] < 105)) & added
        if np.count_nonzero(printed) / max(float(added_count), 1.0) < 0.55:
            return contour
        return candidate

    @staticmethod
    def _contour_center(contour: np.ndarray) -> np.ndarray:
        moments = cv2.moments(contour)
        if abs(moments["m00"]) < 1e-6:
            pts = contour.reshape(-1, 2).astype(np.float32)
            return pts.mean(axis=0)
        return np.array(
            [moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]],
            dtype=np.float32,
        )
