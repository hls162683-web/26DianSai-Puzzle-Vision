"""Validated public values for the unknown-piece geometric solver."""

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np

from piece_vision.metric_types import PiecePlacementPlan, SolverDiagnostics


XY = Tuple[float, float]


def _finite_float(value: object, field_name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{field_name} must be finite") from error
    if not np.isfinite(number):
        raise ValueError(f"{field_name} must be finite")
    return number


class TargetAxis(str, Enum):
    """Allowed target rectangle long-axis directions."""

    Y = "y"


@dataclass(frozen=True)
class GeometricTarget:
    """Target pose convention for a geometry-inferred rectangle."""

    center_xy_mm: XY = (222.75, 105.0)
    long_axis: TargetAxis = TargetAxis.Y
    frame_id: str = "a4_landscape_top_left_mm"

    def __post_init__(self) -> None:
        try:
            point = np.asarray(self.center_xy_mm, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "center_xy_mm must contain two finite values"
            ) from error
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError("center_xy_mm must contain two finite values")
        if not isinstance(self.long_axis, TargetAxis):
            raise ValueError("long_axis must be a TargetAxis")
        if self.frame_id != "a4_landscape_top_left_mm":
            raise ValueError("frame_id must be a4_landscape_top_left_mm")
        object.__setattr__(
            self,
            "center_xy_mm",
            (float(point[0]), float(point[1])),
        )


@dataclass(frozen=True)
class GeometricSolverParams:
    """The two operator-facing controls for puzzle solving."""

    placement_clearance_mm: float = 3.0
    max_solver_time_ms: int = 5000
    target_long_side_range_mm: XY = (90.0, 125.0)
    target_short_side_range_mm: XY = (50.0, 95.0)
    max_frame_area_error_ratio: float = 0.08

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "placement_clearance_mm",
            _finite_float(
                self.placement_clearance_mm,
                "placement_clearance_mm",
            ),
        )
        if not 0 <= self.placement_clearance_mm <= 5:
            raise ValueError("placement_clearance_mm must be in [0, 5]")
        if (
            type(self.max_solver_time_ms) is not int
            or self.max_solver_time_ms <= 0
        ):
            raise ValueError(
                "max_solver_time_ms must be a positive integer"
            )
        object.__setattr__(
            self,
            "target_long_side_range_mm",
            _range_pair(
                self.target_long_side_range_mm,
                "target_long_side_range_mm",
            ),
        )
        object.__setattr__(
            self,
            "target_short_side_range_mm",
            _range_pair(
                self.target_short_side_range_mm,
                "target_short_side_range_mm",
            ),
        )
        object.__setattr__(
            self,
            "max_frame_area_error_ratio",
            _finite_float(
                self.max_frame_area_error_ratio,
                "max_frame_area_error_ratio",
            ),
        )
        if not 0.0 <= self.max_frame_area_error_ratio <= 0.25:
            raise ValueError("max_frame_area_error_ratio must be in [0, 0.25]")


def _range_pair(value: object, field_name: str) -> XY:
    try:
        pair = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{field_name} must contain two finite values") from error
    if pair.shape != (2,) or not np.isfinite(pair).all():
        raise ValueError(f"{field_name} must contain two finite values")
    low, high = float(pair[0]), float(pair[1])
    if low <= 0.0 or high < low:
        raise ValueError(f"{field_name} must be a positive increasing range")
    return low, high


@dataclass
class GeometricPuzzleResult:
    """Complete direct-placement plans or one public failure."""

    success: bool
    plans: List[PiecePlacementPlan]
    inferred_size_mm: Optional[XY]
    failure_reason: Optional[str]
    diagnostics: Optional[SolverDiagnostics] = None
