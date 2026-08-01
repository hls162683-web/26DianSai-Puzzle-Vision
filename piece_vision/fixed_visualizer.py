"""Offline A4-millimeter visualization for the fixed four-piece solver."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .fixed_templates import polygon_centroid_mm
from .metric_types import (
    FixedPuzzleResult,
    MetricPieceObservation,
    PieceTemplate,
    TargetPlacement,
)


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


def draw_fixed_solution(
    observations: Sequence[MetricPieceObservation],
    result: FixedPuzzleResult,
    templates: Sequence[PieceTemplate],
    target: TargetPlacement,
    scale_px_per_mm: int = 3,
) -> np.ndarray:
    """Draw current measurements and exact fixed-template target polygons."""

    if type(scale_px_per_mm) is not int or scale_px_per_mm <= 0:
        raise ValueError("scale_px_per_mm must be a positive integer")
    if not isinstance(result, FixedPuzzleResult):
        raise ValueError("result must be a FixedPuzzleResult")
    if not isinstance(target, TargetPlacement):
        raise ValueError("target must be a TargetPlacement")

    observations_by_id = {
        observation.instance_id: observation for observation in observations
    }
    templates_by_id = {
        template.template_id: template for template in templates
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

    target_rotation = _rotation_matrix_deg(target.rotation_deg)
    target_origin = np.asarray(target.origin_xy_mm, dtype=np.float64)
    nominal_target_vertices = []

    for sequence, plan in enumerate(result.plans, start=1):
        observation = observations_by_id.get(plan.instance_id)
        template = templates_by_id.get(plan.template_id)
        if observation is None or template is None:
            raise ValueError("plan references unknown observation or template")
        color = _COLORS[(plan.template_id - 1) % len(_COLORS)]

        current_polygon = _pixel_polygon(
            observation.vertices_mm,
            scale_px_per_mm,
        )
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [current_polygon], color, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0.0, canvas)
        cv2.polylines(
            canvas,
            [current_polygon],
            True,
            color,
            2,
            cv2.LINE_AA,
        )

        template_centroid = np.asarray(
            polygon_centroid_mm(template.vertices_local_mm),
            dtype=np.float64,
        )
        target_vertices = (
            target_rotation
            @ (template.vertices_local_mm - template_centroid).T
        ).T + np.asarray(plan.target_centroid_mm, dtype=np.float64)
        nominal_target_vertices.append(
            (
                target_rotation @ template.vertices_local_mm.T
            ).T + target_origin
        )
        target_polygon = _pixel_polygon(
            target_vertices,
            scale_px_per_mm,
        )
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [target_polygon], color, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0.0, canvas)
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
            f"I{plan.instance_id}->T{plan.template_id}",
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

    if nominal_target_vertices:
        rectangle = cv2.minAreaRect(
            np.vstack(nominal_target_vertices).astype(np.float32)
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
        "FIXED TARGET 100x60 mm",
        (divider_x + 12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )
    return canvas
