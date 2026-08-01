"""Small, stateless helpers for planar rigid transformations."""

import math
from typing import Tuple

import numpy as np

from .edges import PuzzleEdge


def rotation_matrix_deg(theta_deg: float) -> np.ndarray:
    """Return the image-coordinate rotation matrix for an angle in degrees."""

    theta = math.radians(float(theta_deg))
    return np.array(
        [
            [math.cos(theta), -math.sin(theta)],
            [math.sin(theta), math.cos(theta)],
        ],
        dtype=np.float64,
    )


def wrap_angle_deg(theta_deg: float) -> float:
    """Normalize an angle into the signed half-open interval [-180, 180)."""

    return float((float(theta_deg) + 180.0) % 360.0 - 180.0)


def apply_rigid(
    points: object,
    rotation: object,
    translation: object,
) -> np.ndarray:
    """Apply one row-vector rigid transform to a point batch."""

    point_array = np.asarray(points, dtype=np.float64)
    rotation_array = np.asarray(rotation, dtype=np.float64)
    translation_array = np.asarray(translation, dtype=np.float64)
    if point_array.ndim != 2 or point_array.shape[1:] != (2,):
        raise ValueError("points must have shape (N, 2)")
    if rotation_array.shape != (2, 2):
        raise ValueError("rotation must have shape (2, 2)")
    if translation_array.shape != (2,):
        raise ValueError("translation must have shape (2,)")
    if not (
        np.isfinite(point_array).all()
        and np.isfinite(rotation_array).all()
        and np.isfinite(translation_array).all()
    ):
        raise ValueError("rigid transform values must be finite")
    return point_array @ rotation_array.T + translation_array


def align_reversed_edge(
    source: PuzzleEdge,
    target: PuzzleEdge,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Align a source edge midpoint to a target with opposite direction."""

    if not isinstance(source, PuzzleEdge) or not isinstance(target, PuzzleEdge):
        raise ValueError("source and target must be PuzzleEdge instances")
    source_vector = source.end_mm - source.start_mm
    reversed_target_vector = target.start_mm - target.end_mm
    if (
        np.linalg.norm(source_vector) <= 1e-9
        or np.linalg.norm(reversed_target_vector) <= 1e-9
    ):
        raise ValueError("edge length must be positive")

    angle = math.atan2(
        reversed_target_vector[1],
        reversed_target_vector[0],
    ) - math.atan2(source_vector[1], source_vector[0])
    rotation = rotation_matrix_deg(math.degrees(angle))
    source_midpoint = (source.start_mm + source.end_mm) * 0.5
    target_midpoint = (target.start_mm + target.end_mm) * 0.5
    translation = target_midpoint - rotation @ source_midpoint

    transformed = apply_rigid(
        np.vstack((source.start_mm, source.end_mm)),
        rotation,
        translation,
    )
    reversed_target = np.vstack((target.end_mm, target.start_mm))
    residual = float(
        np.sqrt(np.mean(np.sum((transformed - reversed_target) ** 2, axis=1)))
    )
    return rotation, translation, residual


def _validated_interval(value: object, name: str) -> Tuple[float, float]:
    try:
        start, end = value
        start = float(start)
        end = float(end)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a normalized interval") from error
    if (
        not np.isfinite((start, end)).all()
        or start < 0.0
        or end > 1.0
        or start >= end
    ):
        raise ValueError(f"{name} must be a normalized interval")
    return start, end


def align_reversed_intervals(
    source: PuzzleEdge,
    source_interval: Tuple[float, float],
    target: PuzzleEdge,
    target_interval: Tuple[float, float],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Rigidly align selected edge intervals in opposite directions."""

    if not isinstance(source, PuzzleEdge) or not isinstance(target, PuzzleEdge):
        raise ValueError("source and target must be PuzzleEdge instances")
    source_start_t, source_end_t = _validated_interval(
        source_interval,
        "source_interval",
    )
    target_start_t, target_end_t = _validated_interval(
        target_interval,
        "target_interval",
    )

    source_vector = source.end_mm - source.start_mm
    target_vector = target.end_mm - target.start_mm
    source_start = source.start_mm + source_start_t * source_vector
    source_end = source.start_mm + source_end_t * source_vector
    target_start = target.start_mm + target_start_t * target_vector
    target_end = target.start_mm + target_end_t * target_vector

    selected_source_vector = source_end - source_start
    reversed_target_vector = target_start - target_end
    if (
        np.linalg.norm(selected_source_vector) <= 1e-9
        or np.linalg.norm(reversed_target_vector) <= 1e-9
    ):
        raise ValueError("edge interval length must be positive")

    angle = math.atan2(
        reversed_target_vector[1],
        reversed_target_vector[0],
    ) - math.atan2(
        selected_source_vector[1],
        selected_source_vector[0],
    )
    rotation = rotation_matrix_deg(math.degrees(angle))
    source_midpoint = 0.5 * (source_start + source_end)
    target_midpoint = 0.5 * (target_start + target_end)
    translation = target_midpoint - rotation @ source_midpoint

    transformed = apply_rigid(
        np.vstack((source_start, source_end)),
        rotation,
        translation,
    )
    reversed_target = np.vstack((target_end, target_start))
    residual = float(
        np.sqrt(
            np.mean(
                np.sum((transformed - reversed_target) ** 2, axis=1)
            )
        )
    )
    return rotation, translation, residual
