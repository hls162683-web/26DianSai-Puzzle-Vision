"""JSON serialization for detector experiments."""

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, Sequence, Union

import numpy as np

from .types import CandidateDebug, DetectionResult, PieceObservation


PathLike = Union[str, Path]


def _points_to_list(points: np.ndarray) -> list:
    return np.asarray(points).reshape(-1, 2).astype(int).tolist()


def _piece_to_dict(piece: PieceObservation) -> Dict[str, Any]:
    return {
        "instance_id": piece.instance_id,
        "contour_px": _points_to_list(piece.contour),
        "vertices_px": _points_to_list(piece.vertices_px),
        "centroid_px": [float(value) for value in piece.centroid_px],
        "grip_point_px": [float(value) for value in piece.grip_point_px],
        "grip_clearance_px": float(piece.grip_clearance_px),
        "area_px2": float(piece.area_px2),
        "perimeter_px": float(piece.perimeter_px),
    }


def _candidate_to_dict(candidate: CandidateDebug) -> Dict[str, Any]:
    approximated_vertices = None
    if candidate.approximated_vertices is not None:
        approximated_vertices = _points_to_list(
            candidate.approximated_vertices
        )
    return {
        "candidate_id": candidate.candidate_id,
        "contour_px": _points_to_list(candidate.contour),
        "approximated_vertices_px": approximated_vertices,
        "area_px2": float(candidate.area_px2),
        "area_ratio": float(candidate.area_ratio),
        "bounding_rect": list(candidate.bounding_rect),
        "epsilon_ratio_used": candidate.epsilon_ratio_used,
        "reject_reasons": [
            reason.value for reason in candidate.reject_reasons
        ],
        "accepted": candidate.accepted,
    }


def detection_result_to_dict(
    image_shape: Sequence[int],
    result: DetectionResult,
) -> Dict[str, Any]:
    """Convert a detection result into JSON-compatible built-in values."""

    if len(image_shape) < 2:
        raise ValueError(f"image_shape must contain height and width: {image_shape}")
    image = {
        "height": int(image_shape[0]),
        "width": int(image_shape[1]),
        "channels": int(image_shape[2]) if len(image_shape) >= 3 else 1,
    }
    candidates = []
    if result.debug is not None:
        candidates = [
            _candidate_to_dict(candidate)
            for candidate in result.debug.candidates
        ]
    return {
        "image": image,
        "piece_count": len(result.pieces),
        "params": asdict(result.params),
        "pieces": [_piece_to_dict(piece) for piece in result.pieces],
        "candidates": candidates,
    }


def save_detection_json(
    path: PathLike,
    image_shape: Sequence[int],
    result: DetectionResult,
) -> None:
    """Write one readable, reproducible detector experiment record."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = detection_result_to_dict(image_shape, result)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
