"""Automatic per-frame registration of the black A4 working plane."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from piece_vision.coordinate_mapper import CoordinateMapper
from piece_vision.coordinate_types import (
    A4PlaneMapping,
    CameraIntrinsics,
    CoordinateCalibration,
    V1_BOARD_SIZE_MM,
    V1_CAMERA_POSE_NAME,
    V1_FRAME_ID,
    V1_IMAGE_SIZE,
    V1_SOURCE_POINT_DOMAIN,
)


@dataclass(frozen=True)
class BoardRegistrationParams:
    yellow_h_min: int = 15
    yellow_h_max: int = 45
    yellow_s_min: int = 70
    yellow_v_min: int = 70
    yellow_min_height_ratio: float = 0.35
    yellow_min_area_px: int = 200
    canny_low: int = 35
    canny_high: int = 100
    hough_threshold: int = 60
    hough_min_line_length_px: int = 110
    hough_max_line_gap_px: int = 30
    horizontal_slope_max: float = 0.25
    vertical_slope_max: float = 0.25
    right_edge_min_offset_px: int = 100
    right_edge_join_tolerance_px: int = 130
    side_edge_min_y_ratio: float = 0.20
    side_edge_max_y_ratio: float = 0.65
    top_boundary_max_y_ratio: float = 0.08
    top_boundary_yellow_gap_px: int = 80
    bottom_refine_max_distance_px: float = 30.0
    corner_image_margin_px: float = 15.0
    min_board_area_ratio: float = 0.25
    max_board_area_ratio: float = 0.75
    min_board_aspect_ratio: float = 1.20
    max_board_aspect_ratio: float = 1.65
    dark_value_max: int = 135
    edge_probe_px: int = 7
    min_edge_sample_fraction: float = 0.45
    min_inside_dark_fraction: float = 0.65


@dataclass(frozen=True)
class BoardRegistrationResult:
    success: bool
    failure_reason: str | None
    raw_corners_px: np.ndarray | None
    yellow_line_px: np.ndarray | None
    left_region_mask: np.ndarray | None
    calibration: CoordinateCalibration | None
    confidence: float = 0.0
    diagnostics: dict[str, object] | None = None

    @classmethod
    def failure(
        cls,
        reason: str,
        diagnostics: dict[str, object] | None = None,
    ) -> "BoardRegistrationResult":
        payload = dict(diagnostics or {})
        payload.setdefault("failure_reason", reason)
        return cls(
            success=False,
            failure_reason=reason,
            raw_corners_px=None,
            yellow_line_px=None,
            left_region_mask=None,
            calibration=None,
            confidence=0.0,
            diagnostics=payload,
        )


def _normalized_line(point_a: np.ndarray, point_b: np.ndarray) -> np.ndarray:
    first = np.asarray(point_a, dtype=np.float64)
    second = np.asarray(point_b, dtype=np.float64)
    direction = second - first
    norm = float(np.linalg.norm(direction))
    if not np.isfinite(norm) or norm < 1e-6:
        raise ValueError("degenerate_line")
    line = np.array(
        [
            direction[1],
            -direction[0],
            direction[0] * first[1] - direction[1] * first[0],
        ],
        dtype=np.float64,
    )
    line /= np.linalg.norm(line[:2])
    return line


def _intersection(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    homogeneous = np.cross(first, second)
    if abs(float(homogeneous[2])) < 1e-6:
        raise ValueError("parallel_lines")
    point = homogeneous[:2] / homogeneous[2]
    if not np.isfinite(point).all():
        raise ValueError("invalid_intersection")
    return point.astype(np.float64)


def _x_at_y(line: np.ndarray, y: float) -> float:
    if abs(float(line[0])) < 1e-6:
        raise ValueError("horizontal_yellow_line")
    return float(-(line[1] * y + line[2]) / line[0])


def _polygon_area(corners: np.ndarray) -> float:
    return abs(float(cv2.contourArea(corners.astype(np.float32))))


class AutomaticA4Registrar:
    def __init__(
        self,
        params: BoardRegistrationParams | None = None,
    ) -> None:
        self._params = params or BoardRegistrationParams()
        if not isinstance(self._params, BoardRegistrationParams):
            raise ValueError("params_must_be_BoardRegistrationParams")

    def register(
        self,
        frame: np.ndarray,
        intrinsics: CameraIntrinsics,
    ) -> BoardRegistrationResult:
        if (
            not isinstance(frame, np.ndarray)
            or frame.shape != (480, 640, 3)
            or frame.dtype != np.uint8
        ):
            return BoardRegistrationResult.failure("invalid_frame")
        if not isinstance(intrinsics, CameraIntrinsics):
            return BoardRegistrationResult.failure("invalid_intrinsics")

        diagnostics: dict[str, object] = {}
        try:
            yellow_line, yellow_segment, yellow_diagnostics = (
                self._find_yellow_line(frame)
            )
            diagnostics.update(yellow_diagnostics)
        except ValueError as error:
            return BoardRegistrationResult.failure(
                str(error),
                diagnostics,
            )
        try:
            top, bottom, right, left, edge_diagnostics = self._find_paper_edges(
                frame,
                yellow_line,
            )
            diagnostics.update(edge_diagnostics)
            top_mid = _intersection(top, yellow_line)
            predicted_bottom = self._predict_bottom_line(
                top,
                yellow_line,
                yellow_segment,
                right,
                left,
            )
            if bottom is not None and (
                np.linalg.norm(
                    _intersection(bottom, yellow_line)
                    - _intersection(predicted_bottom, yellow_line)
                )
                <= self._params.bottom_refine_max_distance_px
            ):
                candidate_mid = _intersection(bottom, yellow_line)
                predicted_direction = np.array(
                    [-predicted_bottom[1], predicted_bottom[0]],
                    dtype=np.float64,
                )
                bottom = _normalized_line(
                    candidate_mid,
                    candidate_mid + predicted_direction,
                )
                bottom_is_observed = True
            else:
                bottom = predicted_bottom
                bottom_is_observed = False
            detected_right = right
            detected_left = left
            try:
                right, left = self._validate_registration_edges(
                    frame,
                    yellow_line,
                    top,
                    bottom,
                    detected_right,
                    detected_left,
                    bottom_is_observed=bottom_is_observed,
                )
            except ValueError:
                if not bottom_is_observed:
                    raise
                bottom = predicted_bottom
                bottom_is_observed = False
                right, left = self._validate_registration_edges(
                    frame,
                    yellow_line,
                    top,
                    bottom,
                    detected_right,
                    detected_left,
                    bottom_is_observed=False,
                )
            bottom_mid = _intersection(bottom, yellow_line)
            if right is not None and left is not None:
                corners = np.vstack(
                    (
                        _intersection(top, left),
                        _intersection(top, right),
                        _intersection(bottom, right),
                        _intersection(bottom, left),
                    )
                )
            elif right is not None:
                top_right = _intersection(top, right)
                bottom_right = _intersection(bottom, right)
                corners = np.vstack(
                    (
                        2.0 * top_mid - top_right,
                        top_right,
                        bottom_right,
                        2.0 * bottom_mid - bottom_right,
                    )
                )
            else:
                if left is None:
                    raise ValueError("paper_edges_not_found")
                top_left = _intersection(top, left)
                bottom_left = _intersection(bottom, left)
                corners = np.vstack(
                    (
                        top_left,
                        2.0 * top_mid - top_left,
                        2.0 * bottom_mid - bottom_left,
                        bottom_left,
                    )
                )
            self._validate_corners(corners, frame.shape[:2])
            calibration = self._build_calibration(
                intrinsics,
                corners,
            )
            left_mask = self._build_left_mask(
                frame.shape[:2],
                corners,
                top_mid,
                bottom_mid,
            )
            quality = self._registration_quality(
                frame,
                corners,
                yellow_segment,
                bottom_is_observed=bottom_is_observed,
            )
            diagnostics.update(quality)
        except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
            diagnostics.setdefault(
                "exception",
                type(error).__name__,
            )
            return BoardRegistrationResult.failure(
                "paper_edges_not_found",
                diagnostics,
            )

        return BoardRegistrationResult(
            success=True,
            failure_reason=None,
            raw_corners_px=corners.copy(),
            yellow_line_px=yellow_segment.copy(),
            left_region_mask=left_mask,
            calibration=calibration,
            confidence=float(quality["confidence"]),
            diagnostics=diagnostics,
        )

    def register_manual_corners(
        self,
        frame: np.ndarray,
        intrinsics: CameraIntrinsics,
        corners_px: object,
        yellow_line_px: object | None = None,
    ) -> BoardRegistrationResult:
        if (
            not isinstance(frame, np.ndarray)
            or frame.shape != (480, 640, 3)
            or frame.dtype != np.uint8
        ):
            return BoardRegistrationResult.failure("invalid_frame")
        if not isinstance(intrinsics, CameraIntrinsics):
            return BoardRegistrationResult.failure("invalid_intrinsics")
        try:
            corners = np.asarray(corners_px, dtype=np.float64)
            self._validate_corners(corners, frame.shape[:2])
            calibration = self._build_calibration(intrinsics, corners)
            (
                top_mid,
                bottom_mid,
                yellow_segment,
                yellow_diagnostics,
            ) = self._manual_yellow_segment(
                corners,
                frame.shape[:2],
                yellow_line_px,
                calibration,
            )
            left_mask = self._build_left_mask(
                frame.shape[:2],
                corners,
                top_mid,
                bottom_mid,
            )
            area_ratio = _polygon_area(corners) / float(frame.shape[0] * frame.shape[1])
            top = np.linalg.norm(corners[1] - corners[0])
            bottom = np.linalg.norm(corners[2] - corners[3])
            left = np.linalg.norm(corners[3] - corners[0])
            right = np.linalg.norm(corners[2] - corners[1])
            aspect = float((top + bottom) / max(left + right, 1e-6))
            diagnostics = {
                "registration_source": "manual_corners",
                "manual_corners": True,
                "confidence": 1.0,
                "board_area_ratio": float(area_ratio),
                "board_aspect_ratio": aspect,
                "inside_dark_fraction": float(
                    self._inside_dark_fraction(frame, corners)
                ),
                "raw_corners_px": [
                    [float(point[0]), float(point[1])] for point in corners
                ],
            }
            diagnostics.update(yellow_diagnostics)
        except (TypeError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
            return BoardRegistrationResult.failure(
                str(error) or "manual_corners_invalid",
                {
                    "registration_source": "manual_corners",
                    "exception": type(error).__name__,
                },
            )
        return BoardRegistrationResult(
            success=True,
            failure_reason=None,
            raw_corners_px=corners.copy(),
            yellow_line_px=yellow_segment.copy(),
            left_region_mask=left_mask,
            calibration=calibration,
            confidence=1.0,
            diagnostics=diagnostics,
        )

    @staticmethod
    def _manual_yellow_segment(
        corners: np.ndarray,
        image_shape: tuple[int, int],
        yellow_line_px: object | None,
        calibration: CoordinateCalibration,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
        default_top = 0.5 * (corners[0] + corners[1])
        default_bottom = 0.5 * (corners[3] + corners[2])
        if yellow_line_px is None:
            segment = np.vstack((default_top, default_bottom))
            return (
                default_top,
                default_bottom,
                segment,
                {
                    "manual_yellow_line": False,
                    "manual_yellow_source": "board_midline",
                    "yellow_line_px": [
                        [float(point[0]), float(point[1])]
                        for point in segment
                    ],
                },
            )

        points = np.asarray(yellow_line_px, dtype=np.float64)
        if points.shape != (2, 2) or not np.isfinite(points).all():
            raise ValueError("manual_yellow_line_invalid")
        height, width = image_shape
        margin = 8.0
        if (
            np.any(points[:, 0] < -margin)
            or np.any(points[:, 0] > width + margin)
            or np.any(points[:, 1] < -margin)
            or np.any(points[:, 1] > height + margin)
        ):
            raise ValueError("manual_yellow_line_outside_image")

        top_edge = _normalized_line(corners[0], corners[1])
        bottom_edge = _normalized_line(corners[3], corners[2])
        left_edge = _normalized_line(corners[0], corners[3])
        right_edge = _normalized_line(corners[1], corners[2])
        yellow = _normalized_line(points[0], points[1])
        top_mid = _intersection(top_edge, yellow)
        bottom_mid = _intersection(bottom_edge, yellow)
        AutomaticA4Registrar._validate_divider_point_on_edge(
            top_mid,
            corners[0],
            corners[1],
            field="manual_yellow_top_outside_board",
        )
        AutomaticA4Registrar._validate_divider_point_on_edge(
            bottom_mid,
            corners[3],
            corners[2],
            field="manual_yellow_bottom_outside_board",
        )
        # The clicked line must split the board, not coincide with an outer edge.
        top_fraction = AutomaticA4Registrar._edge_fraction(
            top_mid,
            corners[0],
            corners[1],
        )
        bottom_fraction = AutomaticA4Registrar._edge_fraction(
            bottom_mid,
            corners[3],
            corners[2],
        )
        if not (0.12 <= top_fraction <= 0.88 and 0.12 <= bottom_fraction <= 0.88):
            raise ValueError("manual_yellow_line_too_close_to_board_edge")

        segment = np.vstack((top_mid, bottom_mid))
        mapped = CoordinateMapper().map_points(segment, calibration=calibration)
        return (
            top_mid,
            bottom_mid,
            segment,
            {
                "manual_yellow_line": True,
                "manual_yellow_source": "clicked_two_points",
                "manual_yellow_clicks_px": [
                    [float(point[0]), float(point[1])] for point in points
                ],
                "yellow_line_px": [
                    [float(point[0]), float(point[1])] for point in segment
                ],
                "yellow_line_a4_mm": [
                    [float(point[0]), float(point[1])] for point in mapped
                ],
                "yellow_origin_x_a4_mm_observed": float(np.mean(mapped[:, 0])),
            },
        )

    @staticmethod
    def _edge_fraction(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
        edge = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
        denom = float(np.dot(edge, edge))
        if denom < 1e-9:
            raise ValueError("degenerate_board_edge")
        return float(np.dot(np.asarray(point, dtype=np.float64) - start, edge) / denom)

    @staticmethod
    def _validate_divider_point_on_edge(
        point: np.ndarray,
        start: np.ndarray,
        end: np.ndarray,
        *,
        field: str,
    ) -> None:
        fraction = AutomaticA4Registrar._edge_fraction(point, start, end)
        edge = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
        projection = np.asarray(start, dtype=np.float64) + fraction * edge
        distance = float(np.linalg.norm(np.asarray(point, dtype=np.float64) - projection))
        if not (-0.04 <= fraction <= 1.04) or distance > 6.0:
            raise ValueError(field)

    def _find_yellow_line(
        self,
        frame: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
        params = self._params
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            np.array(
                [
                    params.yellow_h_min,
                    params.yellow_s_min,
                    params.yellow_v_min,
                ],
                dtype=np.uint8,
            ),
            np.array(
                [params.yellow_h_max, 255, 255],
                dtype=np.uint8,
            ),
        )
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            np.ones((5, 5), dtype=np.uint8),
            iterations=1,
        )
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        height = frame.shape[0]
        candidates: list[tuple[int, int]] = []
        for label in range(1, count):
            _, _, _, component_height, area = stats[label]
            if (
                component_height
                >= params.yellow_min_height_ratio * height
                and area >= params.yellow_min_area_px
            ):
                candidates.append((int(area), label))
        if not candidates:
            raise ValueError("yellow_divider_not_found")
        selected_area, selected = max(candidates)
        ys, xs = np.nonzero(labels == selected)
        points = np.column_stack((xs, ys)).astype(np.float32)
        vx, vy, x0, y0 = cv2.fitLine(
            points,
            cv2.DIST_L2,
            0,
            0.01,
            0.01,
        ).reshape(-1)
        direction = np.array([float(vx), float(vy)])
        if abs(float(direction[1])) < 0.5:
            raise ValueError("yellow_divider_not_found")
        origin = np.array([float(x0), float(y0)])
        line = _normalized_line(origin, origin + direction)
        y_min = float(ys.min())
        y_max = float(ys.max())
        segment = np.array(
            [
                [_x_at_y(line, y_min), y_min],
                [_x_at_y(line, y_max), y_max],
            ],
            dtype=np.float64,
        )
        return line, segment, {
            "yellow_component_count": int(count - 1),
            "yellow_candidate_count": int(len(candidates)),
            "yellow_area_px": int(selected_area),
            "yellow_height_px": float(y_max - y_min + 1.0),
        }

    def _find_paper_edges(
        self,
        frame: np.ndarray,
        yellow_line: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        dict[str, object],
    ]:
        params = self._params
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(
            cv2.GaussianBlur(gray, (5, 5), 0),
            params.canny_low,
            params.canny_high,
        )
        detected = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180.0,
            threshold=params.hough_threshold,
            minLineLength=params.hough_min_line_length_px,
            maxLineGap=params.hough_max_line_gap_px,
        )
        if detected is None:
            raise ValueError("paper_edges_not_found")

        height, width = gray.shape
        horizontals: list[tuple[np.ndarray, np.ndarray, float, float]] = []
        verticals: list[tuple[np.ndarray, np.ndarray, float, float]] = []
        for values in detected[:, 0, :]:
            first = values[:2].astype(np.float64)
            second = values[2:].astype(np.float64)
            delta = second - first
            length = float(np.linalg.norm(delta))
            if length < params.hough_min_line_length_px:
                continue
            if abs(float(delta[1])) <= (
                params.horizontal_slope_max * abs(float(delta[0]))
            ):
                horizontals.append(
                    (first, second, length, float(np.mean(values[[1, 3]])))
                )
            if abs(float(delta[0])) <= (
                params.vertical_slope_max * abs(float(delta[1]))
            ):
                verticals.append(
                    (first, second, length, float(np.mean(values[[0, 2]])))
                )
        diagnostics: dict[str, object] = {
            "hough_line_count": int(len(detected)),
            "horizontal_line_count": int(len(horizontals)),
            "vertical_line_count": int(len(verticals)),
        }

        right_candidates = []
        left_candidates = []
        for first, second, length, mean_x in verticals:
            y_min = min(first[1], second[1])
            y_max = max(first[1], second[1])
            yellow_x = _x_at_y(yellow_line, float((y_min + y_max) / 2.0))
            if (
                mean_x >= yellow_x + params.right_edge_min_offset_px
                and y_min < params.side_edge_max_y_ratio * height
                and y_max > params.side_edge_min_y_ratio * height
            ):
                right_candidates.append((mean_x, length, first, second))
            if (
                mean_x <= yellow_x - params.right_edge_min_offset_px
                and y_min < params.side_edge_max_y_ratio * height
                and y_max > params.side_edge_min_y_ratio * height
            ):
                left_candidates.append((mean_x, -length, first, second))
        if not right_candidates and not left_candidates:
            raise ValueError("paper_edges_not_found")
        diagnostics.update(
            {
                "right_edge_candidate_count": int(len(right_candidates)),
                "left_edge_candidate_count": int(len(left_candidates)),
            }
        )
        right: np.ndarray | None = None
        right_x: float | None = None
        if right_candidates:
            _, _, right_first, right_second = max(right_candidates)
            right = _normalized_line(right_first, right_second)
            right_x = float((right_first[0] + right_second[0]) / 2.0)
        left: np.ndarray | None = None
        left_x: float | None = None
        if left_candidates:
            _, _, left_first, left_second = min(left_candidates)
            left = _normalized_line(left_first, left_second)
            left_x = float((left_first[0] + left_second[0]) / 2.0)

        top_candidates = []
        bottom_candidates = []
        for first, second, length, mean_y in horizontals:
            min_x = min(first[0], second[0])
            max_x = max(first[0], second[0])
            yellow_x = _x_at_y(yellow_line, mean_y)
            reaches_right_edge = (
                right_x is not None
                and max_x > yellow_x + 50.0
                and max_x
                >= right_x - params.right_edge_join_tolerance_px
            )
            reaches_left_edge = (
                left_x is not None
                and min_x < yellow_x - 50.0
                and min_x
                <= left_x + params.right_edge_join_tolerance_px
            )
            yellow_gap = max(
                float(min_x - yellow_x),
                float(yellow_x - max_x),
                0.0,
            )
            clipped_at_top = (
                mean_y
                < params.top_boundary_max_y_ratio * height
                and yellow_gap <= params.top_boundary_yellow_gap_px
            )
            if (
                mean_y < 0.35 * height
                and (
                    reaches_right_edge
                    or reaches_left_edge
                    or clipped_at_top
                )
            ):
                top_candidates.append((mean_y, -length, first, second))
            if (
                0.55 * height < mean_y < 0.90 * height
                and (reaches_right_edge or reaches_left_edge)
            ):
                bottom_candidates.append((mean_y, -length, first, second))
        if not top_candidates:
            raise ValueError("paper_edges_not_found")
        diagnostics.update(
            {
                "top_edge_candidate_count": int(len(top_candidates)),
                "bottom_edge_candidate_count": int(len(bottom_candidates)),
            }
        )

        _, _, top_first, top_second = min(top_candidates)
        top = _normalized_line(top_first, top_second)
        bottom: np.ndarray | None = None
        if bottom_candidates:
            predicted_bottom = self._predict_bottom_from_aspect(
                top,
                yellow_line,
                right,
                left,
            )
            predicted_mid = _intersection(
                predicted_bottom,
                yellow_line,
            )

            def bottom_key(candidate):
                mean_y, negative_length, first, second = candidate
                candidate_line = _normalized_line(first, second)
                distance = float(
                    np.linalg.norm(
                        _intersection(candidate_line, yellow_line)
                        - predicted_mid
                    )
                )
                return (
                    distance,
                    negative_length,
                    mean_y,
                    tuple(first),
                    tuple(second),
                )

            _, _, bottom_first, bottom_second = min(
                bottom_candidates,
                key=bottom_key,
            )
            bottom = _normalized_line(bottom_first, bottom_second)
        return top, bottom, right, left, diagnostics

    @staticmethod
    def _predict_bottom_from_aspect(
        top: np.ndarray,
        yellow: np.ndarray,
        right: np.ndarray | None,
        left: np.ndarray | None,
    ) -> np.ndarray:
        top_mid = _intersection(top, yellow)
        if right is not None and left is not None:
            top_width_px = float(
                np.linalg.norm(
                    _intersection(top, right)
                    - _intersection(top, left)
                )
            )
        elif right is not None:
            top_width_px = 2.0 * float(
                np.linalg.norm(_intersection(top, right) - top_mid)
            )
        elif left is not None:
            top_width_px = 2.0 * float(
                np.linalg.norm(_intersection(top, left) - top_mid)
            )
        else:
            raise ValueError("paper_edges_not_found")
        if not np.isfinite(top_width_px) or top_width_px < 1.0:
            raise ValueError("paper_edges_not_found")

        down = np.array([-yellow[1], yellow[0]], dtype=np.float64)
        if down[1] < 0.0:
            down = -down
        aspect_distance_px = (
            top_width_px * V1_BOARD_SIZE_MM[1] / V1_BOARD_SIZE_MM[0]
        )
        predicted_mid = top_mid + down * aspect_distance_px
        top_direction = np.array([-top[1], top[0]], dtype=np.float64)
        return _normalized_line(
            predicted_mid,
            predicted_mid + top_direction,
        )

    @classmethod
    def _predict_bottom_line(
        cls,
        top: np.ndarray,
        yellow: np.ndarray,
        yellow_segment: np.ndarray,
        right: np.ndarray | None,
        left: np.ndarray | None,
    ) -> np.ndarray:
        top_mid = _intersection(top, yellow)
        aspect_prediction = cls._predict_bottom_from_aspect(
            top,
            yellow,
            right,
            left,
        )
        aspect_mid = _intersection(aspect_prediction, yellow)
        down = np.array([-yellow[1], yellow[0]], dtype=np.float64)
        if down[1] < 0.0:
            down = -down
        aspect_distance_px = float((aspect_mid - top_mid) @ down)
        segment_distances = (
            np.asarray(yellow_segment, dtype=np.float64) - top_mid
        ) @ down
        visible_distance_px = float(np.max(segment_distances))
        if not (
            aspect_distance_px
            <= visible_distance_px
            <= 1.20 * aspect_distance_px
        ):
            return aspect_prediction
        predicted_mid = top_mid + down * visible_distance_px
        top_direction = np.array([-top[1], top[0]], dtype=np.float64)
        return _normalized_line(
            predicted_mid,
            predicted_mid + top_direction,
        )

    def _validated_side_edges(
        self,
        frame: np.ndarray,
        top: np.ndarray,
        bottom: np.ndarray,
        right: np.ndarray | None,
        left: np.ndarray | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if right is not None:
            try:
                self._validate_vertical_edge(
                    gray,
                    top,
                    bottom,
                    right,
                    inside_direction=-1.0,
                )
            except ValueError:
                right = None
        if left is not None:
            try:
                self._validate_vertical_edge(
                    gray,
                    top,
                    bottom,
                    left,
                    inside_direction=1.0,
                )
            except ValueError:
                left = None
        return right, left

    def _validate_registration_edges(
        self,
        frame: np.ndarray,
        yellow: np.ndarray,
        top: np.ndarray,
        bottom: np.ndarray,
        right: np.ndarray | None,
        left: np.ndarray | None,
        *,
        bottom_is_observed: bool,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        right, left = self._validated_side_edges(
            frame,
            top,
            bottom,
            right,
            left,
        )
        if right is None and left is None:
            raise ValueError("paper_edges_not_found")
        self._validate_horizontal_edges(
            frame,
            yellow,
            top,
            bottom,
            right,
            left,
            bottom_is_observed=bottom_is_observed,
        )
        return right, left

    def _validate_horizontal_edges(
        self,
        frame: np.ndarray,
        yellow: np.ndarray,
        top: np.ndarray,
        bottom: np.ndarray,
        right: np.ndarray | None,
        left: np.ndarray | None,
        *,
        bottom_is_observed: bool,
    ) -> None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        side = right if right is not None else left
        if side is None:
            raise ValueError("paper_edges_not_found")
        self._validate_horizontal_edge(
            gray,
            yellow,
            side,
            top,
            inside_sign=1.0,
        )
        if bottom_is_observed:
            self._validate_horizontal_edge(
                gray,
                yellow,
                side,
                bottom,
                inside_sign=-1.0,
            )

    def _validate_horizontal_edge(
        self,
        gray: np.ndarray,
        yellow: np.ndarray,
        side: np.ndarray,
        edge: np.ndarray,
        *,
        inside_sign: float,
    ) -> None:
        params = self._params
        first = _intersection(edge, yellow)
        second = _intersection(edge, side)
        samples = np.linspace(first, second, 15)[2:-2]
        line = _normalized_line(first, second)
        normal = line[:2]
        if normal[1] * inside_sign < 0:
            normal = -normal
        inside = np.rint(
            samples + normal * params.edge_probe_px
        ).astype(int)
        outside = np.rint(
            samples - normal * params.edge_probe_px
        ).astype(int)
        if not self._samples_are_paper(gray, inside, outside):
            raise ValueError("paper_edge_contrast_failed")

    def _validate_vertical_edge(
        self,
        gray: np.ndarray,
        top: np.ndarray,
        bottom: np.ndarray,
        side: np.ndarray,
        *,
        inside_direction: float,
    ) -> None:
        top_side = _intersection(top, side)
        bottom_side = _intersection(bottom, side)
        samples = np.linspace(top_side, bottom_side, 15)[2:-2]
        line = _normalized_line(top_side, bottom_side)
        normal = line[:2]
        if normal[0] * inside_direction < 0:
            normal = -normal
        inside = np.rint(
            samples + normal * self._params.edge_probe_px
        ).astype(int)
        outside = np.rint(
            samples - normal * self._params.edge_probe_px
        ).astype(int)
        if not self._samples_are_paper(gray, inside, outside):
            raise ValueError("paper_edge_contrast_failed")

    def _samples_are_paper(
        self,
        gray: np.ndarray,
        inside: np.ndarray,
        outside: np.ndarray,
    ) -> bool:
        height, width = gray.shape
        inside_in_bounds = (
            (inside[:, 0] >= 0)
            & (inside[:, 0] < width)
            & (inside[:, 1] >= 0)
            & (inside[:, 1] < height)
        )
        if (
            float(np.mean(inside_in_bounds))
            < self._params.min_edge_sample_fraction
        ):
            return False
        inside_values = gray[
            inside[inside_in_bounds, 1],
            inside[inside_in_bounds, 0],
        ]
        if (
            np.mean(inside_values <= self._params.dark_value_max)
            < self._params.min_inside_dark_fraction
        ):
            return False

        outside_in_bounds = (
            (outside[:, 0] >= 0)
            & (outside[:, 0] < width)
            & (outside[:, 1] >= 0)
            & (outside[:, 1] < height)
        )
        paired_in_bounds = outside_in_bounds & inside_in_bounds
        if not np.any(paired_in_bounds):
            return True
        outside_values = gray[
            outside[paired_in_bounds, 1],
            outside[paired_in_bounds, 0],
        ]
        paired_inside_values = gray[
            inside[paired_in_bounds, 1],
            inside[paired_in_bounds, 0],
        ]
        return bool(
            float(np.mean(outside_values))
            >= float(np.mean(paired_inside_values)) + 25.0
        )

    def _validate_corners(
        self,
        corners: np.ndarray,
        image_shape: tuple[int, int],
    ) -> None:
        height, width = image_shape
        if corners.shape != (4, 2) or not np.isfinite(corners).all():
            raise ValueError("invalid_corners")
        margin = self._params.corner_image_margin_px
        if (
            np.any(corners[:, 0] < -margin)
            or np.any(corners[:, 0] > width + margin)
            or np.any(corners[:, 1] < -margin)
            or np.any(corners[:, 1] > height + margin)
        ):
            raise ValueError("corners_outside_image")
        contour = corners.astype(np.float32).reshape(-1, 1, 2)
        if not cv2.isContourConvex(contour):
            raise ValueError("corners_not_convex")
        area_ratio = _polygon_area(corners) / float(width * height)
        if not (
            self._params.min_board_area_ratio
            <= area_ratio
            <= self._params.max_board_area_ratio
        ):
            raise ValueError("invalid_board_area")
        top = np.linalg.norm(corners[1] - corners[0])
        bottom = np.linalg.norm(corners[2] - corners[3])
        left = np.linalg.norm(corners[3] - corners[0])
        right = np.linalg.norm(corners[2] - corners[1])
        aspect = float((top + bottom) / (left + right))
        if not (
            self._params.min_board_aspect_ratio
            <= aspect
            <= self._params.max_board_aspect_ratio
        ):
            raise ValueError("invalid_board_aspect")

    def _registration_quality(
        self,
        frame: np.ndarray,
        corners: np.ndarray,
        yellow_segment: np.ndarray,
        *,
        bottom_is_observed: bool,
    ) -> dict[str, object]:
        height, width = frame.shape[:2]
        area_ratio = _polygon_area(corners) / float(width * height)
        top = np.linalg.norm(corners[1] - corners[0])
        bottom = np.linalg.norm(corners[2] - corners[3])
        left = np.linalg.norm(corners[3] - corners[0])
        right = np.linalg.norm(corners[2] - corners[1])
        aspect = float((top + bottom) / max(left + right, 1e-6))
        expected_aspect = V1_BOARD_SIZE_MM[0] / V1_BOARD_SIZE_MM[1]
        aspect_score = float(
            np.clip(1.0 - abs(aspect - expected_aspect) / 0.25, 0.0, 1.0)
        )
        area_mid = (
            self._params.min_board_area_ratio
            + self._params.max_board_area_ratio
        ) * 0.5
        area_span = (
            self._params.max_board_area_ratio
            - self._params.min_board_area_ratio
        ) * 0.5
        area_score = float(
            np.clip(1.0 - abs(area_ratio - area_mid) / area_span, 0.0, 1.0)
        )
        yellow_height = float(abs(yellow_segment[1, 1] - yellow_segment[0, 1]))
        yellow_score = float(
            np.clip(
                yellow_height
                / max(self._params.yellow_min_height_ratio * height, 1.0),
                0.0,
                1.0,
            )
        )
        dark_fraction = self._inside_dark_fraction(frame, corners)
        dark_score = float(
            np.clip(
                (dark_fraction - self._params.min_inside_dark_fraction)
                / max(1.0 - self._params.min_inside_dark_fraction, 1e-6),
                0.0,
                1.0,
            )
        )
        bottom_score = 1.0 if bottom_is_observed else 0.82
        confidence = float(
            np.clip(
                0.30 * aspect_score
                + 0.20 * area_score
                + 0.20 * yellow_score
                + 0.20 * dark_score
                + 0.10 * bottom_score,
                0.0,
                1.0,
            )
        )
        return {
            "confidence": confidence,
            "board_area_ratio": float(area_ratio),
            "board_aspect_ratio": aspect,
            "inside_dark_fraction": float(dark_fraction),
            "bottom_observed": bool(bottom_is_observed),
            "raw_corners_px": [
                [float(point[0]), float(point[1])] for point in corners
            ],
        }

    def _inside_dark_fraction(
        self,
        frame: np.ndarray,
        corners: np.ndarray,
    ) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 255)
        values = gray[mask > 0]
        if values.size == 0:
            return 0.0
        return float(np.mean(values <= self._params.dark_value_max))

    @staticmethod
    def _build_calibration(
        intrinsics: CameraIntrinsics,
        raw_corners: np.ndarray,
    ) -> CoordinateCalibration:
        undistorted = cv2.undistortPoints(
            raw_corners.reshape(-1, 1, 2),
            intrinsics.camera_matrix,
            intrinsics.dist_coeffs,
            P=intrinsics.camera_matrix,
        ).reshape(-1, 2)
        board = np.array(
            [[0.0, 0.0], [297.0, 0.0], [297.0, 210.0], [0.0, 210.0]],
            dtype=np.float64,
        )
        homography = cv2.getPerspectiveTransform(
            undistorted.astype(np.float32),
            board.astype(np.float32),
        )
        mapping = A4PlaneMapping(
            image_size_px=V1_IMAGE_SIZE,
            board_size_mm=V1_BOARD_SIZE_MM,
            homography=homography,
            raw_image_corners_px=raw_corners,
            undistorted_image_corners_px=undistorted,
            board_corners_mm=board,
            camera_pose_name=V1_CAMERA_POSE_NAME,
            source_point_domain=V1_SOURCE_POINT_DOMAIN,
            frame_id=V1_FRAME_ID,
        )
        return CoordinateCalibration(
            intrinsics=intrinsics,
            plane_mapping=mapping,
        )

    @staticmethod
    def _build_left_mask(
        image_shape: tuple[int, int],
        corners: np.ndarray,
        top_mid: np.ndarray,
        bottom_mid: np.ndarray,
    ) -> np.ndarray:
        height, width = image_shape
        polygon = np.rint(
            np.vstack(
                (
                    corners[0],
                    top_mid,
                    bottom_mid,
                    corners[3],
                )
            )
        ).astype(np.int32)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(mask, polygon, 255, cv2.LINE_8)
        if cv2.countNonZero(mask) == 0:
            raise ValueError("empty_left_region")
        return mask
