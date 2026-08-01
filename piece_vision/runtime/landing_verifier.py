"""Measure assembled pieces in the frozen A4 coordinate frame.

This module never invokes a solver.  It only compares right-board
measurements with the frozen poses that were already sent to the STM32.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import permutations
from typing import Sequence

import cv2
import numpy as np

from piece_vision.config import DetectionParams
from piece_vision.coordinate_mapper import CoordinateMapper
from piece_vision.coordinate_types import CoordinateCalibration
from piece_vision.detector import PieceDetector
from piece_vision.metric_types import MetricPieceObservation, PiecePlacementPlan
from piece_vision.runtime.protocol import PuzzleMode


@dataclass(frozen=True)
class LandingPieceMetric:
    instance_id: int
    detected_instance_id: int
    position_error_mm: tuple[float, float]
    position_error_norm_mm: float
    angle_error_deg: float
    vertex_distances_mm: tuple[float, ...]
    max_vertex_distance_mm: float


@dataclass(frozen=True)
class LandingVerificationResult:
    success: bool
    failure_reason: str | None
    pieces: tuple[LandingPieceMetric, ...]
    total_overlap_area_mm2: float
    expected_polygons_mm: tuple[np.ndarray, ...]
    actual_polygons_mm: tuple[np.ndarray, ...]
    overlay_frame: np.ndarray | None = None


class LandingVerifier:
    """Compare actual metric polygons with the already-issued target poses."""

    def __init__(
        self,
        *,
        detector: PieceDetector | None = None,
        mapper: CoordinateMapper | None = None,
        detection_params: DetectionParams | None = None,
    ) -> None:
        self._detector = detector
        self._mapper = mapper
        self._detection_params = detection_params

    def verify(
        self,
        frame: np.ndarray,
        *,
        calibration: CoordinateCalibration,
        expected_observations: Sequence[MetricPieceObservation],
        plans: Sequence[PiecePlacementPlan],
        mode: PuzzleMode,
    ) -> LandingVerificationResult:
        if (
            self._detector is None
            or self._mapper is None
            or self._detection_params is None
        ):
            return self._failure("landing_verifier_not_configured")
        if not isinstance(mode, PuzzleMode):
            return self._failure("landing_invalid_mode")
        try:
            params = self._detection_params
            if mode is PuzzleMode.FIXED_FOUR:
                params = replace(
                    params,
                    polygon=replace(params.polygon, max_vertices=4),
                )
            detection = self._detector.detect(
                frame,
                params=params,
                region_mask=right_piece_search_mask(
                    frame.shape[:2], calibration
                ),
                debug=True,
            )
            mapping = self._mapper.map_pieces(
                detection.pieces,
                image_size_px=(frame.shape[1], frame.shape[0]),
                calibration=calibration,
            )
        except Exception as error:
            return self._failure(
                f"landing_detection_exception:{type(error).__name__}"
            )
        if not mapping.success:
            return self._failure(
                mapping.failure_reason or "landing_mapping_failed"
            )
        result = self.evaluate(expected_observations, plans, mapping.observations)
        return replace(result, overlay_frame=draw_landing_overlay(result))

    def evaluate(
        self,
        expected_observations: Sequence[MetricPieceObservation],
        plans: Sequence[PiecePlacementPlan],
        actual_observations: Sequence[MetricPieceObservation],
    ) -> LandingVerificationResult:
        expected_by_id = {
            observation.instance_id: observation
            for observation in expected_observations
        }
        plan_list = tuple(plans)
        actual_list = tuple(actual_observations)
        if len(plan_list) != len(expected_by_id):
            return self._failure("landing_expected_plan_mismatch")
        if len(actual_list) != len(plan_list):
            return self._failure("landing_wrong_piece_count")

        expected = []
        for plan in plan_list:
            observation = expected_by_id.get(plan.instance_id)
            if observation is None:
                return self._failure("landing_expected_observation_missing")
            vertices = self._target_vertices(observation, plan)
            expected.append((plan, vertices))
        if sorted(len(vertices) for _, vertices in expected) != sorted(
            len(observation.vertices_mm) for observation in actual_list
        ):
            return self._failure("landing_vertex_count_mismatch")

        assignment = self._best_assignment(expected, actual_list)
        metrics: list[LandingPieceMetric] = []
        actual_polygons: list[np.ndarray] = []
        expected_polygons: list[np.ndarray] = []
        for expected_index, actual_index in enumerate(assignment):
            plan, expected_vertices = expected[expected_index]
            actual = actual_list[actual_index]
            distances, angle = self._vertex_metrics(
                expected_vertices,
                actual.vertices_mm,
            )
            error = (
                np.asarray(actual.centroid_mm, dtype=np.float64)
                - np.asarray(plan.target_centroid_mm, dtype=np.float64)
            )
            metrics.append(
                LandingPieceMetric(
                    instance_id=plan.instance_id,
                    detected_instance_id=actual.instance_id,
                    position_error_mm=(float(error[0]), float(error[1])),
                    position_error_norm_mm=float(np.linalg.norm(error)),
                    angle_error_deg=angle,
                    vertex_distances_mm=tuple(float(value) for value in distances),
                    max_vertex_distance_mm=float(max(distances)),
                )
            )
            expected_polygons.append(expected_vertices)
            actual_polygons.append(
                np.asarray(actual.vertices_mm, dtype=np.float64)
            )

        return LandingVerificationResult(
            success=True,
            failure_reason=None,
            pieces=tuple(metrics),
            total_overlap_area_mm2=self._overlap_area(actual_polygons),
            expected_polygons_mm=tuple(expected_polygons),
            actual_polygons_mm=tuple(actual_polygons),
            overlay_frame=None,
        )

    @staticmethod
    def _failure(reason: str) -> LandingVerificationResult:
        return LandingVerificationResult(
            success=False,
            failure_reason=reason,
            pieces=(),
            total_overlap_area_mm2=0.0,
            expected_polygons_mm=(),
            actual_polygons_mm=(),
            overlay_frame=None,
        )

    @staticmethod
    def _rotation(theta_deg: float) -> np.ndarray:
        theta = np.deg2rad(theta_deg)
        return np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
            dtype=np.float64,
        )

    def _target_vertices(
        self,
        observation: MetricPieceObservation,
        plan: PiecePlacementPlan,
    ) -> np.ndarray:
        centered = (
            np.asarray(observation.vertices_mm, dtype=np.float64)
            - np.asarray(observation.centroid_mm, dtype=np.float64)
        )
        return (
            self._rotation(plan.delta_theta_deg) @ centered.T
        ).T + np.asarray(plan.target_centroid_mm, dtype=np.float64)

    def _best_assignment(
        self,
        expected: Sequence[tuple[PiecePlacementPlan, np.ndarray]],
        actual: Sequence[MetricPieceObservation],
    ) -> tuple[int, ...]:
        best: tuple[float, tuple[int, ...]] | None = None
        for candidate in permutations(range(len(actual))):
            score = 0.0
            for expected_index, actual_index in enumerate(candidate):
                plan, vertices = expected[expected_index]
                observation = actual[actual_index]
                centroid_error = np.linalg.norm(
                    np.asarray(observation.centroid_mm)
                    - np.asarray(plan.target_centroid_mm)
                )
                distances, _ = self._vertex_metrics(
                    vertices,
                    observation.vertices_mm,
                )
                score += float(centroid_error + np.mean(distances))
            candidate_result = (score, candidate)
            if best is None or candidate_result < best:
                best = candidate_result
        assert best is not None
        return best[1]

    @staticmethod
    def _vertex_metrics(
        expected: np.ndarray,
        actual: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        actual_array = np.asarray(actual, dtype=np.float64)
        if expected.shape != actual_array.shape:
            return np.full(len(expected), np.inf), 180.0
        candidates = []
        # The paper is never mirrored.  ``cv2.findContours`` keeps one
        # winding direction, so only cyclic reindexing is permissible here.
        for shift in range(len(actual_array)):
            aligned = np.roll(actual_array, shift, axis=0)
            source = expected - expected.mean(axis=0)
            destination = aligned - aligned.mean(axis=0)
            cross = source.T @ destination
            angle = float(
                np.rad2deg(
                    np.arctan2(
                        cross[0, 1] - cross[1, 0],
                        cross[0, 0] + cross[1, 1],
                    )
                )
            )
            rotation = LandingVerifier._rotation(angle)
            shape_error = float(
                np.sum(
                    np.linalg.norm(
                        source @ rotation.T - destination,
                        axis=1,
                    )
                )
            )
            distances = np.linalg.norm(aligned - expected, axis=1)
            candidates.append((shape_error, aligned, distances, angle))
        _, aligned, distances, angle = min(candidates, key=lambda item: item[0])
        return distances, float((angle + 180.0) % 360.0 - 180.0)

    @staticmethod
    def _overlap_area(polygons: Sequence[np.ndarray]) -> float:
        total = 0.0
        for first in range(len(polygons)):
            for second in range(first + 1, len(polygons)):
                try:
                    area, _ = cv2.intersectConvexConvex(
                        polygons[first].astype(np.float32),
                        polygons[second].astype(np.float32),
                    )
                except cv2.error:
                    area = 0.0
                total += max(0.0, float(area))
        return total


def right_piece_search_mask(
    image_shape: tuple[int, int],
    calibration: CoordinateCalibration,
) -> np.ndarray:
    """Return only the right half of the same frozen A4 registration."""

    corners = np.asarray(
        calibration.plane_mapping.raw_image_corners_px,
        dtype=np.float64,
    )
    if corners.shape != (4, 2):
        raise ValueError("landing_invalid_board_corners")
    top_left, top_right, bottom_right, bottom_left = corners
    top_divider = 0.5 * (top_left + top_right)
    bottom_divider = 0.5 * (bottom_left + bottom_right)
    polygon = np.rint(
        np.vstack(
            (top_divider, top_right, bottom_right, bottom_divider)
        )
    ).astype(np.int32)
    mask = np.zeros(image_shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, polygon, 255, cv2.LINE_8)
    return mask


def draw_landing_overlay(
    result: LandingVerificationResult,
    *,
    scale_px_per_mm: int = 3,
) -> np.ndarray | None:
    """Draw commanded target outlines and measured right-board outlines in A4 mm."""

    if not result.success:
        return None
    canvas = np.full(
        (210 * scale_px_per_mm, 297 * scale_px_per_mm, 3),
        32,
        dtype=np.uint8,
    )
    divider_x = int(148.5 * scale_px_per_mm)
    cv2.line(
        canvas,
        (divider_x, 0),
        (divider_x, canvas.shape[0] - 1),
        (0, 215, 255),
        2,
    )
    polygons = zip(
        result.pieces,
        result.expected_polygons_mm,
        result.actual_polygons_mm,
    )
    for index, (metric, expected, actual) in enumerate(polygons, start=1):
        color = (
            (50 + 55 * index) % 255,
            (185 + 30 * index) % 255,
            (80 + 70 * index) % 255,
        )
        expected_px = np.rint(
            expected * scale_px_per_mm
        ).astype(np.int32).reshape(-1, 1, 2)
        actual_px = np.rint(
            actual * scale_px_per_mm
        ).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [expected_px], True, color, 3, cv2.LINE_AA)
        cv2.polylines(
            canvas,
            [actual_px],
            True,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
        centroid = actual.mean(axis=0) * scale_px_per_mm
        label = (
            f"{index}: d=({metric.position_error_mm[0]:+.1f},"
            f"{metric.position_error_mm[1]:+.1f}) "
            f"a={metric.angle_error_deg:+.1f}"
        )
        cv2.putText(
            canvas,
            label,
            (int(centroid[0]) + 4, int(centroid[1]) - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        canvas,
        f"ACTUAL OVERLAP {result.total_overlap_area_mm2:.1f} mm2",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )
    return canvas
