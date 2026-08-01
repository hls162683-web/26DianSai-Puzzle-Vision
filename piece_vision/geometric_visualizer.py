"""Offline A4-millimeter visualization for unknown geometric puzzles."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .geometric_solver import GeometricPuzzleResult, GeometricTarget
from .metric_types import MetricPieceObservation


_A4_WIDTH_MM = 297.0
_A4_HEIGHT_MM = 210.0
_DIVIDER_X_MM = 148.5
_COLORS = (
    (255, 120, 40),
    (60, 220, 60),
    (80, 80, 255),
    (0, 220, 255),
)


def _rotation_matrix_deg(theta_deg: float) -> np.ndarray:
    theta = np.deg2rad(theta_deg)
    return np.array(
        [
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta), np.cos(theta)],
        ],
        dtype=np.float64,
    )


def _pixel_point(point_mm, scale: int) -> tuple[int, int]:
    point = np.asarray(point_mm, dtype=np.float64)
    return (
        int(round(float(point[0]) * scale)),
        int(round(float(point[1]) * scale)),
    )


def _pixel_polygon(vertices_mm, scale: int) -> np.ndarray:
    vertices = np.asarray(vertices_mm, dtype=np.float64)
    return np.rint(vertices * scale).astype(np.int32).reshape(-1, 1, 2)


def _target_vertices(
    observation: MetricPieceObservation,
    target_centroid_mm,
    delta_theta_deg: float,
) -> np.ndarray:
    local = (
        np.asarray(observation.vertices_mm, dtype=np.float64)
        - np.asarray(observation.centroid_mm, dtype=np.float64)
    )
    rotation = _rotation_matrix_deg(delta_theta_deg)
    return (
        local @ rotation.T
        + np.asarray(target_centroid_mm, dtype=np.float64)
    )


def draw_geometric_solution(
    observations: Sequence[MetricPieceObservation],
    result: GeometricPuzzleResult,
    target: GeometricTarget,
    scale_px_per_mm: int = 3,
) -> np.ndarray:
    """Draw current pieces and the geometry-inferred target assembly."""

    if type(scale_px_per_mm) is not int or scale_px_per_mm <= 0:
        raise ValueError("scale_px_per_mm must be a positive integer")
    if not isinstance(result, GeometricPuzzleResult):
        raise ValueError("result must be a GeometricPuzzleResult")
    if not isinstance(target, GeometricTarget):
        raise ValueError("target must be a GeometricTarget")

    observations_by_id = {
        observation.instance_id: observation for observation in observations
    }
    canvas = np.full(
        (
            int(round(_A4_HEIGHT_MM * scale_px_per_mm)),
            int(round(_A4_WIDTH_MM * scale_px_per_mm)),
            3,
        ),
        32,
        dtype=np.uint8,
    )
    divider_x = int(round(_DIVIDER_X_MM * scale_px_per_mm))
    cv2.line(
        canvas,
        (divider_x, 0),
        (divider_x, canvas.shape[0] - 1),
        (0, 215, 255),
        max(2, scale_px_per_mm),
    )

    all_target_vertices = []
    for sequence, plan in enumerate(result.plans, start=1):
        observation = observations_by_id.get(plan.instance_id)
        if observation is None:
            raise ValueError("plan references unknown observation")
        color = _COLORS[(sequence - 1) % len(_COLORS)]

        current_polygon = _pixel_polygon(
            observation.vertices_mm,
            scale_px_per_mm,
        )
        current_overlay = canvas.copy()
        cv2.fillPoly(current_overlay, [current_polygon], color, cv2.LINE_AA)
        cv2.addWeighted(
            current_overlay,
            0.25,
            canvas,
            0.75,
            0.0,
            canvas,
        )
        cv2.polylines(
            canvas,
            [current_polygon],
            True,
            color,
            2,
            cv2.LINE_AA,
        )

        target_vertices = _target_vertices(
            observation,
            plan.target_centroid_mm,
            plan.delta_theta_deg,
        )
        all_target_vertices.append(target_vertices)
        target_polygon = _pixel_polygon(
            target_vertices,
            scale_px_per_mm,
        )
        target_overlay = canvas.copy()
        cv2.fillPoly(target_overlay, [target_polygon], color, cv2.LINE_AA)
        cv2.addWeighted(
            target_overlay,
            0.55,
            canvas,
            0.45,
            0.0,
            canvas,
        )
        cv2.polylines(
            canvas,
            [target_polygon],
            True,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )

        current_label = _pixel_point(
            observation.centroid_mm,
            scale_px_per_mm,
        )
        target_label = _pixel_point(
            plan.target_centroid_mm,
            scale_px_per_mm,
        )
        cv2.putText(
            canvas,
            f"I{plan.instance_id}",
            (current_label[0] + 5, current_label[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"{sequence}: {plan.delta_theta_deg:+.1f}deg",
            (target_label[0] + 4, target_label[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        pick = _pixel_point(plan.pick_grip_mm, scale_px_per_mm)
        place = _pixel_point(plan.place_grip_mm, scale_px_per_mm)
        cv2.drawMarker(
            canvas,
            pick,
            (255, 0, 255),
            cv2.MARKER_CROSS,
            12,
            2,
        )
        cv2.circle(canvas, place, 5, (0, 255, 255), -1)

    if all_target_vertices:
        rectangle = cv2.minAreaRect(
            np.vstack(all_target_vertices).astype(np.float32)
        )
        outline = np.rint(
            cv2.boxPoints(rectangle) * scale_px_per_mm
        ).astype(np.int32)
        cv2.polylines(
            canvas,
            [outline],
            True,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    size_text = (
        "UNKNOWN TARGET"
        if result.inferred_size_mm is None
        else (
            f"UNKNOWN TARGET {result.inferred_size_mm[0]:.1f}"
            f"x{result.inferred_size_mm[1]:.1f} mm"
        )
    )
    cv2.putText(
        canvas,
        "CURRENT",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        size_text,
        (divider_x + 12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )
    return canvas


def draw_geometric_diagnostic(
    observations: Sequence[MetricPieceObservation],
    *,
    inferred_size_mm=None,
    target: GeometricTarget | None = None,
    failure_reason: str | None = None,
    scale_px_per_mm: int = 3,
) -> np.ndarray:
    """Draw current metric observations and the inferred frame hint."""

    if type(scale_px_per_mm) is not int or scale_px_per_mm <= 0:
        raise ValueError("scale_px_per_mm must be a positive integer")
    canvas = np.full(
        (
            int(round(_A4_HEIGHT_MM * scale_px_per_mm)),
            int(round(_A4_WIDTH_MM * scale_px_per_mm)),
            3,
        ),
        32,
        dtype=np.uint8,
    )
    divider_x = int(round(_DIVIDER_X_MM * scale_px_per_mm))
    cv2.line(
        canvas,
        (divider_x, 0),
        (divider_x, canvas.shape[0] - 1),
        (0, 215, 255),
        max(2, scale_px_per_mm),
    )

    for sequence, observation in enumerate(observations, start=1):
        color = _COLORS[(sequence - 1) % len(_COLORS)]
        polygon = _pixel_polygon(observation.vertices_mm, scale_px_per_mm)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [polygon], color, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0.0, canvas)
        cv2.polylines(canvas, [polygon], True, color, 2, cv2.LINE_AA)
        label = _pixel_point(observation.centroid_mm, scale_px_per_mm)
        cv2.putText(
            canvas,
            f"I{observation.instance_id}",
            (label[0] + 5, label[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )

    if inferred_size_mm is not None and target is not None:
        long_side, short_side = inferred_size_mm
        width = short_side
        height = long_side
        center = np.asarray(target.center_xy_mm, dtype=np.float64)
        corners = np.asarray(
            [
                center + (-width * 0.5, -height * 0.5),
                center + (width * 0.5, -height * 0.5),
                center + (width * 0.5, height * 0.5),
                center + (-width * 0.5, height * 0.5),
            ],
            dtype=np.float64,
        )
        cv2.polylines(
            canvas,
            [_pixel_polygon(corners, scale_px_per_mm)],
            True,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        canvas,
        "CURRENT GEOMETRY",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )
    if inferred_size_mm is not None:
        text = f"FRAME HINT {inferred_size_mm[0]:.1f}x{inferred_size_mm[1]:.1f} mm"
        cv2.putText(
            canvas,
            text,
            (divider_x + 12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
    if failure_reason:
        cv2.putText(
            canvas,
            failure_reason[:42],
            (divider_x + 12, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (80, 180, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas
