"""Validated data crossing the pixel-to-metric puzzle boundary."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


XY = Tuple[float, float]


def _positive_int(value: object, field_name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")
    return value


def _readonly_points(value: object, field_name: str) -> np.ndarray:
    try:
        points = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name} must be a numeric point array") from error
    if points.ndim != 2 or points.shape[1:] != (2,) or len(points) < 3:
        raise ValueError(f"{field_name} must have shape (N, 2) with N >= 3")
    if not np.isfinite(points).all():
        raise ValueError(f"{field_name} must contain only finite values")
    points = points.copy()
    points.flags.writeable = False
    return points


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


def _finite_float(value: object, field_name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name} must be finite") from error
    if not np.isfinite(number):
        raise ValueError(f"{field_name} must be finite")
    return number


def _nonnegative_float(value: object, field_name: str) -> float:
    number = _finite_float(value, field_name)
    if number < 0:
        raise ValueError(f"{field_name} must be non-negative")
    return number


def _frame_id(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("frame_id must be a non-empty string")
    return value


@dataclass(frozen=True)
class MetricPieceObservation:
    """One detected piece expressed in the landscape-A4 millimeter frame."""

    instance_id: int
    vertices_mm: np.ndarray
    centroid_mm: XY
    grip_point_mm: XY
    frame_id: str = "a4_landscape_top_left_mm"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "instance_id",
            _positive_int(self.instance_id, "instance_id"),
        )
        object.__setattr__(
            self,
            "vertices_mm",
            _readonly_points(self.vertices_mm, "vertices_mm"),
        )
        object.__setattr__(
            self,
            "centroid_mm",
            _xy(self.centroid_mm, "centroid_mm"),
        )
        object.__setattr__(
            self,
            "grip_point_mm",
            _xy(self.grip_point_mm, "grip_point_mm"),
        )
        object.__setattr__(self, "frame_id", _frame_id(self.frame_id))


@dataclass(frozen=True)
class PieceTemplate:
    """Exact local geometry for one fixed puzzle-piece identity."""

    template_id: int
    vertices_local_mm: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "template_id",
            _positive_int(self.template_id, "template_id"),
        )
        object.__setattr__(
            self,
            "vertices_local_mm",
            _readonly_points(self.vertices_local_mm, "vertices_local_mm"),
        )


@dataclass(frozen=True)
class TargetPlacement:
    """Pose of the complete target rectangle in the A4 frame."""

    origin_xy_mm: XY
    rotation_deg: float = 0.0
    frame_id: str = "a4_landscape_top_left_mm"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "origin_xy_mm",
            _xy(self.origin_xy_mm, "origin_xy_mm"),
        )
        object.__setattr__(
            self,
            "rotation_deg",
            _finite_float(self.rotation_deg, "rotation_deg"),
        )
        object.__setattr__(self, "frame_id", _frame_id(self.frame_id))


@dataclass(frozen=True)
class TemplateMatchParams:
    """Explicit acceptance parameters for fixed-template fitting."""

    max_fit_rms_mm: float = 2.0

    def __post_init__(self) -> None:
        threshold = _finite_float(self.max_fit_rms_mm, "max_fit_rms_mm")
        if threshold <= 0:
            raise ValueError("max_fit_rms_mm must be positive")
        object.__setattr__(self, "max_fit_rms_mm", threshold)


@dataclass(frozen=True)
class FixedTemplatePoseCorrection:
    """One optional empirical correction for a fixed-piece template."""

    template_id: int
    translation_xy_mm: XY = (0.0, 0.0)
    theta_deg: float = 0.0
    pick_translation_xy_mm: XY = (0.0, 0.0)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "template_id",
            _positive_int(self.template_id, "template_id"),
        )
        object.__setattr__(
            self,
            "translation_xy_mm",
            _xy(self.translation_xy_mm, "translation_xy_mm"),
        )
        object.__setattr__(
            self,
            "theta_deg",
            _finite_float(self.theta_deg, "theta_deg"),
        )
        object.__setattr__(
            self,
            "pick_translation_xy_mm",
            _xy(
                self.pick_translation_xy_mm,
                "pick_translation_xy_mm",
            ),
        )


@dataclass(frozen=True)
class TemplateMatch:
    """Identity and current planar pose recovered for one observation."""

    instance_id: int
    template_id: int
    current_centroid_mm: XY
    current_theta_deg: float
    fit_rms_mm: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "instance_id",
            _positive_int(self.instance_id, "instance_id"),
        )
        object.__setattr__(
            self,
            "template_id",
            _positive_int(self.template_id, "template_id"),
        )
        object.__setattr__(
            self,
            "current_centroid_mm",
            _xy(self.current_centroid_mm, "current_centroid_mm"),
        )
        object.__setattr__(
            self,
            "current_theta_deg",
            _finite_float(self.current_theta_deg, "current_theta_deg"),
        )
        object.__setattr__(
            self,
            "fit_rms_mm",
            _nonnegative_float(self.fit_rms_mm, "fit_rms_mm"),
        )


@dataclass(frozen=True)
class TemplateMatchingResult:
    """Complete fixed-template matching result or one failure reason."""

    success: bool
    matches: List[TemplateMatch]
    failure_reason: Optional[str]


@dataclass(frozen=True)
class SolverDiagnostics:
    """One JSON-safe account of puzzle search quality and progress."""

    stage: str = "not_started"
    piece_count: int = 0
    vertex_counts: Tuple[int, ...] = ()
    vision_uncertainty_mm: Optional[float] = None
    contact_count: int = 0
    expanded_state_count: int = 0
    frame_first_root_count: int = 0
    frame_first_expanded_state_count: int = 0
    complete_candidate_count: int = 0
    elapsed_ms: float = 0.0
    search_complete: bool = False
    best_effort: bool = False
    inferred_size_mm: Optional[XY] = None
    piece_area_sum_mm2: Optional[float] = None
    gap_area_mm2: Optional[float] = None
    overlap_area_mm2: Optional[float] = None
    hole_area_mm2: Optional[float] = None
    defect_ratio: Optional[float] = None
    unmatched_internal_boundary_ratio: Optional[float] = None
    connected_component_count: Optional[int] = None
    verified_seam_length_mm: Optional[float] = None
    boundary_error_mm: Optional[float] = None
    contact_error_mm: Optional[float] = None
    template_rms_mm: Optional[float] = None
    template_rms_by_instance_mm: Tuple[Tuple[int, float], ...] = ()
    strategy: Optional[str] = None
    confidence: Optional[float] = None
    rectangle_quality: Optional[float] = None
    visual_score: Optional[float] = None
    seam_score: Optional[float] = None
    warning: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.stage, str) or not self.stage:
            raise ValueError("stage must be a non-empty string")
        if type(self.piece_count) is not int or self.piece_count < 0:
            raise ValueError("piece_count must be a non-negative integer")
        vertex_counts = tuple(self.vertex_counts)
        if any(type(count) is not int or count < 3 for count in vertex_counts):
            raise ValueError("vertex_counts must contain integers >= 3")
        object.__setattr__(self, "vertex_counts", vertex_counts)
        for field_name in (
            "contact_count",
            "expanded_state_count",
            "frame_first_root_count",
            "frame_first_expanded_state_count",
            "complete_candidate_count",
        ):
            value = getattr(self, field_name)
            if type(value) is not int or value < 0:
                raise ValueError(
                    f"{field_name} must be a non-negative integer"
                )
        object.__setattr__(
            self,
            "elapsed_ms",
            _nonnegative_float(self.elapsed_ms, "elapsed_ms"),
        )
        if type(self.search_complete) is not bool:
            raise ValueError("search_complete must be bool")
        if type(self.best_effort) is not bool:
            raise ValueError("best_effort must be bool")
        if self.inferred_size_mm is not None:
            object.__setattr__(
                self,
                "inferred_size_mm",
                _xy(self.inferred_size_mm, "inferred_size_mm"),
            )
        for field_name in (
            "vision_uncertainty_mm",
            "piece_area_sum_mm2",
            "gap_area_mm2",
            "overlap_area_mm2",
            "hole_area_mm2",
            "defect_ratio",
            "unmatched_internal_boundary_ratio",
            "verified_seam_length_mm",
            "boundary_error_mm",
            "contact_error_mm",
            "template_rms_mm",
            "confidence",
            "rectangle_quality",
            "visual_score",
            "seam_score",
        ):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(
                    self,
                    field_name,
                    _nonnegative_float(value, field_name),
                )
        rms_values = tuple(
            (
                _positive_int(instance_id, "template_rms_instance_id"),
                _nonnegative_float(rms, "template_rms_mm"),
            )
            for instance_id, rms in self.template_rms_by_instance_mm
        )
        object.__setattr__(
            self,
            "template_rms_by_instance_mm",
            rms_values,
        )
        if self.connected_component_count is not None:
            if (
                type(self.connected_component_count) is not int
                or self.connected_component_count < 0
            ):
                raise ValueError("connected_component_count must be a non-negative integer")
        if self.strategy is not None and (
            not isinstance(self.strategy, str) or not self.strategy
        ):
            raise ValueError("strategy must be a non-empty string or None")
        if self.warning is not None and (
            not isinstance(self.warning, str) or not self.warning
        ):
            raise ValueError("warning must be a non-empty string or None")


@dataclass(frozen=True)
class PiecePlacementPlan:
    """One piece's current pose, final pose, and magnet move geometry."""

    instance_id: int
    template_id: int
    current_centroid_mm: XY
    current_theta_deg: float
    target_centroid_mm: XY
    target_theta_deg: float
    delta_theta_deg: float
    pick_grip_mm: XY
    place_grip_mm: XY
    fit_rms_mm: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "instance_id",
            _positive_int(self.instance_id, "instance_id"),
        )
        object.__setattr__(
            self,
            "template_id",
            _positive_int(self.template_id, "template_id"),
        )
        for field_name in (
            "current_centroid_mm",
            "target_centroid_mm",
            "pick_grip_mm",
            "place_grip_mm",
        ):
            object.__setattr__(
                self,
                field_name,
                _xy(getattr(self, field_name), field_name),
            )
        for field_name in (
            "current_theta_deg",
            "target_theta_deg",
            "delta_theta_deg",
        ):
            object.__setattr__(
                self,
                field_name,
                _finite_float(getattr(self, field_name), field_name),
            )
        object.__setattr__(
            self,
            "fit_rms_mm",
            _nonnegative_float(self.fit_rms_mm, "fit_rms_mm"),
        )


@dataclass(frozen=True)
class FixedPuzzleResult:
    """Complete fixed-puzzle plan or one failure reason."""

    success: bool
    plans: List[PiecePlacementPlan]
    failure_reason: Optional[str]
    diagnostics: Optional[SolverDiagnostics] = None
