"""Drawing helpers kept separate from the pure detector."""

from typing import Tuple

import cv2
import numpy as np

from .types import DetectionResult


def _as_int_point(point: Tuple[float, float]) -> Tuple[int, int]:
    return int(round(point[0])), int(round(point[1]))


def draw_detection(frame: np.ndarray, result: DetectionResult) -> np.ndarray:
    """Return a copy annotated with accepted piece geometry."""

    canvas = frame.copy()
    for piece in result.pieces:
        cv2.drawContours(canvas, [piece.contour], -1, (0, 220, 0), 3)
        vertices = np.asarray(piece.vertices_px, dtype=np.int32)
        for vertex_index, vertex in enumerate(vertices, start=1):
            point = int(vertex[0]), int(vertex[1])
            cv2.circle(canvas, point, 5, (0, 255, 255), thickness=-1)
            cv2.putText(
                canvas,
                str(vertex_index),
                (point[0] + 5, point[1] - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

        centroid = _as_int_point(piece.centroid_px)
        cv2.drawMarker(
            canvas,
            centroid,
            (255, 100, 0),
            cv2.MARKER_CROSS,
            16,
            2,
        )
        # The planner now grasps at the mapped polygon centroid.  Keep the
        # magenta marker on that same point instead of displaying the legacy
        # image-space maximum-clearance point.
        cv2.circle(canvas, centroid, 6, (255, 0, 255), thickness=-1)
        cv2.putText(
            canvas,
            f"piece {piece.instance_id}",
            (centroid[0] + 8, centroid[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )
    return canvas


def draw_candidate_debug(frame: np.ndarray, result: DetectionResult) -> np.ndarray:
    """Return a copy annotated with every candidate and its decision."""

    if result.debug is None:
        raise ValueError("result.debug is required to draw candidate decisions")

    canvas = frame.copy()
    for candidate in result.debug.candidates:
        color = (0, 200, 0) if candidate.accepted else (0, 0, 255)
        cv2.drawContours(canvas, [candidate.contour], -1, color, 2)
        x, y, _, _ = candidate.bounding_rect
        if candidate.accepted:
            decision = "accepted"
        else:
            decision = ",".join(
                reason.value for reason in candidate.reject_reasons
            )
        label = f"c{candidate.candidate_id}: {decision}"
        cv2.putText(
            canvas,
            label,
            (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas
