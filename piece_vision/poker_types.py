"""Validated types for the Mode-3 poker-card puzzle solver."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np

from piece_vision.metric_types import PiecePlacementPlan, SolverDiagnostics

XY = Tuple[float, float]


# ---------------------------------------------------------------------------
# Validation helpers – same conventions as metric_types / geometric_solver
# ---------------------------------------------------------------------------

def _finite_float(value: object, field_name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{field_name} must be finite") from error
    if not np.isfinite(number):
        raise ValueError(f"{field_name} must be finite")
    return number


def _nonnegative_float(value: object, field_name: str) -> float:
    number = _finite_float(value, field_name)
    if number < 0:
        raise ValueError(f"{field_name} must be non-negative")
    return number


def _positive_int(value: object, field_name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")
    return value


def _xy(value: object, field_name: str) -> XY:
    try:
        point = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name} must contain two numeric values") from error
    if point.shape != (2,):
        raise ValueError(f"{field_name} must contain exactly two values")
    if not np.isfinite(point).all():
        raise ValueError(f"{field_name} must contain only finite values")
    return float(point[0]), float(point[1])


# ---------------------------------------------------------------------------
# Poker-specific value types
# ---------------------------------------------------------------------------

class TargetAxis(str, Enum):
    """Allowed target rectangle long-axis directions."""
    Y = "y"


@dataclass(frozen=True)
class PokerTarget:
    """Target pose for the assembled poker card in the A4 frame."""

    center_xy_mm: XY = (222.75, 105.0)
    long_axis: TargetAxis = TargetAxis.Y
    frame_id: str = "a4_landscape_top_left_mm"

    def __post_init__(self) -> None:
        try:
            point = np.asarray(self.center_xy_mm, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError("center_xy_mm must contain two finite values") from error
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError("center_xy_mm must contain two finite values")
        if not isinstance(self.long_axis, TargetAxis):
            raise ValueError("long_axis must be a TargetAxis")
        if self.frame_id != "a4_landscape_top_left_mm":
            raise ValueError("frame_id must be a4_landscape_top_left_mm")
        object.__setattr__(self, "center_xy_mm", (float(point[0]), float(point[1])))


@dataclass(frozen=True)
class PokerSolverParams:
    """Operator-facing controls for poker-card puzzle solving."""

    placement_clearance_mm: float = 3.0
    max_solver_time_ms: int = 8000
    texture_weight: float = 0.20
    corner_similarity_threshold: float = 0.80
    corner_uniqueness_margin: float = 0.08
    edge_length_tolerance: float = 0.22
    texture_samples: int = 48
    texture_strip_px: int = 5

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "placement_clearance_mm",
            _finite_float(self.placement_clearance_mm, "placement_clearance_mm"),
        )
        if not 0 <= self.placement_clearance_mm <= 5:
            raise ValueError("placement_clearance_mm must be in [0, 5]")
        if type(self.max_solver_time_ms) is not int or self.max_solver_time_ms <= 0:
            raise ValueError("max_solver_time_ms must be a positive integer")
        object.__setattr__(
            self,
            "texture_weight",
            _finite_float(self.texture_weight, "texture_weight"),
        )
        if not 0.0 <= self.texture_weight <= 1.0:
            raise ValueError("texture_weight must be in [0, 1]")
        object.__setattr__(
            self,
            "corner_similarity_threshold",
            _finite_float(self.corner_similarity_threshold, "corner_similarity_threshold"),
        )
        if not 0.0 <= self.corner_similarity_threshold <= 1.0:
            raise ValueError("corner_similarity_threshold must be in [0, 1]")
        object.__setattr__(
            self,
            "corner_uniqueness_margin",
            _finite_float(self.corner_uniqueness_margin, "corner_uniqueness_margin"),
        )
        object.__setattr__(
            self,
            "edge_length_tolerance",
            _nonnegative_float(self.edge_length_tolerance, "edge_length_tolerance"),
        )
        if type(self.texture_samples) is not int or self.texture_samples < 8:
            raise ValueError("texture_samples must be an integer >= 8")
        if type(self.texture_strip_px) is not int or self.texture_strip_px < 1:
            raise ValueError("texture_strip_px must be a positive integer")


# ---------------------------------------------------------------------------
# Poker edge feature – geometry + texture descriptor
# ---------------------------------------------------------------------------

@dataclass
class PokerEdgeFeature:
    """One edge of a poker-fragment polygon with geometry and texture."""

    piece_id: int
    edge_id: int
    p0_mm: np.ndarray
    p1_mm: np.ndarray
    length_mm: float
    angle_deg: float
    descriptor: np.ndarray  # shape (texture_samples, 4): [gray, dark, red, ink]


# ---------------------------------------------------------------------------
# Poker piece – extended MetricPieceObservation with texture data
# ---------------------------------------------------------------------------

@dataclass
class PokerPiece:
    """One poker fragment in mm space with edges and ink mask for matching."""

    instance_id: int
    vertices_mm: np.ndarray
    centroid_mm: XY
    grip_point_mm: XY
    edges: List[PokerEdgeFeature] = field(default_factory=list)
    ink_points_mm: np.ndarray = field(
        default_factory=lambda: np.empty((0, 2), dtype=np.float32)
    )
    # Pixel-space data retained for corner-crop / texture extraction
    contour_px: np.ndarray = field(
        default_factory=lambda: np.empty((0, 1, 2), dtype=np.int32)
    )
    polygon_px: np.ndarray = field(
        default_factory=lambda: np.empty((0, 2), dtype=np.float32)
    )
    centroid_px: np.ndarray = field(
        default_factory=lambda: np.zeros(2, dtype=np.float32)
    )
    area_px: float = 0.0


# ---------------------------------------------------------------------------
# Corner-mark candidate (rank/suit at a 90° vertex)
# ---------------------------------------------------------------------------

@dataclass
class RankCornerCandidate:
    """One detected rank/suit corner mark on a poker fragment."""

    piece_id: int
    vertex_index: int
    axis_x: np.ndarray
    axis_y: np.ndarray
    crop: np.ndarray
    pair_similarity: float = 0.0


# ---------------------------------------------------------------------------
# Edge match record
# ---------------------------------------------------------------------------

@dataclass
class PokerEdgeMatch:
    """A candidate edge-to-edge match between two poker fragments."""

    a_piece: int
    a_edge: int
    b_piece: int
    b_edge: int
    score: float
    geometry_score: float
    texture_score: float
    a_p0_mm: np.ndarray | None = None
    a_p1_mm: np.ndarray | None = None
    b_p0_mm: np.ndarray | None = None
    b_p1_mm: np.ndarray | None = None
    a_edges: Tuple[int, ...] = ()
    b_edges: Tuple[int, ...] = ()


# ---------------------------------------------------------------------------
# Piece pose in assembled layout
# ---------------------------------------------------------------------------

@dataclass
class PokerPiecePose:
    """One piece's pose within an assembled layout."""

    piece_id: int
    polygon_mm: np.ndarray
    center_mm: np.ndarray
    theta_delta_deg: float
    matrix: np.ndarray


# ---------------------------------------------------------------------------
# Layout state for beam search
# ---------------------------------------------------------------------------

@dataclass
class PokerLayoutState:
    """Intermediate assembly state during beam search."""

    poses: dict[int, PokerPiecePose]
    used_matches: list = field(default_factory=list)
    score: float = 0.0


# ---------------------------------------------------------------------------
# Solver result
# ---------------------------------------------------------------------------

@dataclass
class PokerPuzzleResult:
    """Complete poker-puzzle plan or one public failure reason."""

    success: bool
    plans: List[PiecePlacementPlan]
    inferred_size_mm: Optional[XY]
    failure_reason: Optional[str]
    diagnostics: Optional[SolverDiagnostics] = None
