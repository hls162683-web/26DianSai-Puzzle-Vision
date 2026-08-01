"""Texture-preserving visualization for Mode-3 poker assembly."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from piece_vision.metric_types import MetricPieceObservation
from piece_vision.poker_types import PokerPuzzleResult


_A4_WIDTH_MM = 297.0
_A4_HEIGHT_MM = 210.0
_DIVIDER_X_MM = 148.5


def _rotation_matrix_deg(theta_deg: float) -> np.ndarray:
    theta = np.deg2rad(theta_deg)
    return np.array(
        [
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta), np.cos(theta)],
        ],
        dtype=np.float32,
    )


def _target_vertices(observation, plan) -> np.ndarray:
    vertices = np.asarray(observation.vertices_mm, dtype=np.float32)
    local = vertices - np.asarray(observation.centroid_mm, dtype=np.float32)
    return (
        local @ _rotation_matrix_deg(plan.delta_theta_deg).T
        + np.asarray(plan.target_centroid_mm, dtype=np.float32)
    )


def _warp_piece(
    frame: np.ndarray,
    contour: np.ndarray,
    source_vertices: np.ndarray,
    target_vertices: np.ndarray,
    canvas_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray] | None:
    source = np.asarray(source_vertices, dtype=np.float32).reshape(-1, 2)
    target = np.asarray(target_vertices, dtype=np.float32).reshape(-1, 2)
    if len(source) != len(target) or len(source) < 3:
        return None

    source_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.drawContours(source_mask, [contour], -1, 255, cv2.FILLED)
    width, height = canvas_shape
    if len(source) == 3:
        matrix = cv2.getAffineTransform(source, target)
        warped = cv2.warpAffine(frame, matrix, (width, height))
        mask = cv2.warpAffine(
            source_mask,
            matrix,
            (width, height),
            flags=cv2.INTER_NEAREST,
        )
    else:
        matrix, _ = cv2.findHomography(source, target, method=0)
        if matrix is None:
            return None
        warped = cv2.warpPerspective(frame, matrix, (width, height))
        mask = cv2.warpPerspective(
            source_mask,
            matrix,
            (width, height),
            flags=cv2.INTER_NEAREST,
        )
    return warped, mask


def draw_poker_solution(
    frame_bgr: np.ndarray,
    detected_pieces: Sequence[object],
    observations: Sequence[MetricPieceObservation],
    result: PokerPuzzleResult,
) -> np.ndarray:
    """Show the trigger frame beside a true-texture target reconstruction."""

    height, source_width = frame_bgr.shape[:2]
    target_width = source_width
    canvas = np.full((height, source_width + target_width, 3), 24, np.uint8)
    canvas[:, :source_width] = frame_bgr

    margin = 14
    scale = min(
        (target_width - 2 * margin) / _A4_WIDTH_MM,
        (height - 2 * margin) / _A4_HEIGHT_MM,
    )
    origin = np.array([source_width + margin, margin], dtype=np.float32)
    board_br = origin + np.array(
        [_A4_WIDTH_MM * scale, _A4_HEIGHT_MM * scale],
        dtype=np.float32,
    )
    cv2.rectangle(
        canvas,
        tuple(np.rint(origin).astype(int)),
        tuple(np.rint(board_br).astype(int)),
        (90, 90, 90),
        1,
        cv2.LINE_AA,
    )
    divider_x = int(round(float(origin[0] + _DIVIDER_X_MM * scale)))
    cv2.line(
        canvas,
        (divider_x, int(origin[1])),
        (divider_x, int(board_br[1])),
        (0, 215, 255),
        2,
        cv2.LINE_AA,
    )

    observations_by_id = {item.instance_id: item for item in observations}
    detections_by_id = {item.instance_id: item for item in detected_pieces}
    for plan in result.plans:
        observation = observations_by_id.get(plan.instance_id)
        detected = detections_by_id.get(plan.instance_id)
        if observation is None or detected is None:
            continue
        target_mm = _target_vertices(observation, plan)
        target_px = target_mm * scale + origin
        warped = _warp_piece(
            frame_bgr,
            detected.contour,
            detected.vertices_px,
            target_px,
            (canvas.shape[1], canvas.shape[0]),
        )
        if warped is None:
            continue
        texture, mask = warped
        canvas[mask > 0] = texture[mask > 0]
        polygon = np.rint(target_px).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [polygon], True, (80, 230, 80), 1, cv2.LINE_AA)
        center = np.rint(
            np.asarray(plan.target_centroid_mm) * scale + origin
        ).astype(int)
        cv2.putText(
            canvas,
            str(plan.instance_id),
            (int(center[0]) + 3, int(center[1]) - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.line(
        canvas,
        (source_width, 0),
        (source_width, height - 1),
        (0, 215, 255),
        2,
    )
    return canvas
