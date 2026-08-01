"""Typed outputs shared by detection, visualization, and export."""

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np

from .config import DetectionParams


class RejectReason(Enum):
    """Why a contour candidate was not accepted as a puzzle piece."""

    AREA_TOO_SMALL = "area_too_small"
    AREA_TOO_LARGE = "area_too_large"
    TOUCHES_BORDER = "touches_border"
    TOUCHES_REGION_BOUNDARY = "touches_region_boundary"
    INVALID_VERTEX_COUNT = "invalid_vertex_count"


@dataclass
class PieceObservation:
    """Pixel-space geometry for one accepted puzzle piece."""

    instance_id: int
    contour: np.ndarray
    vertices_px: np.ndarray
    centroid_px: Tuple[float, float]
    grip_point_px: Tuple[float, float]
    grip_clearance_px: float
    area_px2: float
    perimeter_px: float


@dataclass
class CandidateDebug:
    """Measurements and decisions made for one external contour."""

    candidate_id: int
    contour: np.ndarray
    approximated_vertices: Optional[np.ndarray]
    area_px2: float
    area_ratio: float
    bounding_rect: Tuple[int, int, int, int]
    epsilon_ratio_used: Optional[float]
    reject_reasons: Tuple[RejectReason, ...]
    accepted: bool


@dataclass
class DetectionDebugData:
    """Large intermediate data retained only for a debug detection call."""

    raw_white_mask: np.ndarray
    cleaned_white_mask: np.ndarray
    candidates: List[CandidateDebug]


@dataclass
class DetectionResult:
    """Accepted pieces, effective parameters, and optional debug payload."""

    pieces: List[PieceObservation]
    params: DetectionParams
    debug: Optional[DetectionDebugData]
