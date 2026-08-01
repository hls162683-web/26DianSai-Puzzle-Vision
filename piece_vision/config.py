"""Explicit, serializable parameters for the piece detector."""

from dataclasses import dataclass, field


def _require_byte(field_name: str, value: int) -> None:
    if not 0 <= value <= 255:
        raise ValueError(f"{field_name} must be in [0, 255], got {value}")


@dataclass(frozen=True)
class MaskParams:
    """Parameters used to build and clean the white-pixel mask."""

    saturation_max: int = 100
    value_min: int = 150
    morph_kernel_size: int = 3
    morph_open_iterations: int = 1

    def __post_init__(self) -> None:
        _require_byte("saturation_max", self.saturation_max)
        _require_byte("value_min", self.value_min)
        if self.morph_kernel_size < 1 or self.morph_kernel_size % 2 == 0:
            raise ValueError(
                "morph_kernel_size must be a positive odd integer, "
                f"got {self.morph_kernel_size}"
            )
        if self.morph_open_iterations < 0:
            raise ValueError(
                "morph_open_iterations must be non-negative, "
                f"got {self.morph_open_iterations}"
            )


@dataclass(frozen=True)
class ContourFilterParams:
    """Area and image-border rules for contour candidates."""

    min_area_ratio: float = 0.005
    max_area_ratio: float = 0.10
    border_margin_px: int = 2

    def __post_init__(self) -> None:
        if not 0 < self.min_area_ratio < 1:
            raise ValueError(
                "min_area_ratio must be in (0, 1), "
                f"got {self.min_area_ratio}"
            )
        if not 0 < self.max_area_ratio < 1:
            raise ValueError(
                "max_area_ratio must be in (0, 1), "
                f"got {self.max_area_ratio}"
            )
        if self.min_area_ratio >= self.max_area_ratio:
            raise ValueError(
                "min_area_ratio must be smaller than max_area_ratio, "
                f"got {self.min_area_ratio} >= {self.max_area_ratio}"
            )
        if self.border_margin_px < 0:
            raise ValueError(
                "border_margin_px must be non-negative, "
                f"got {self.border_margin_px}"
            )


@dataclass(frozen=True)
class PolygonParams:
    """Adaptive polygon-approximation parameters."""

    epsilon_ratio: float = 0.01
    epsilon_min: float = 0.0025
    epsilon_max: float = 0.04
    epsilon_step: float = 0.005
    min_vertices: int = 3
    max_vertices: int = 5

    def __post_init__(self) -> None:
        if not 0 < self.epsilon_min < 1:
            raise ValueError(
                f"epsilon_min must be in (0, 1), got {self.epsilon_min}"
            )
        if not 0 < self.epsilon_max < 1:
            raise ValueError(
                f"epsilon_max must be in (0, 1), got {self.epsilon_max}"
            )
        if self.epsilon_min > self.epsilon_max:
            raise ValueError(
                "epsilon_min must not exceed epsilon_max, "
                f"got {self.epsilon_min} > {self.epsilon_max}"
            )
        if not self.epsilon_min <= self.epsilon_ratio <= self.epsilon_max:
            raise ValueError(
                "epsilon_ratio must be between epsilon_min and epsilon_max, "
                f"got {self.epsilon_ratio}"
            )
        if self.epsilon_step <= 0:
            raise ValueError(
                f"epsilon_step must be positive, got {self.epsilon_step}"
            )
        if self.min_vertices < 3:
            raise ValueError(
                f"min_vertices must be at least 3, got {self.min_vertices}"
            )
        if self.min_vertices > self.max_vertices:
            raise ValueError(
                "min_vertices must not exceed max_vertices, "
                f"got {self.min_vertices} > {self.max_vertices}"
            )


@dataclass(frozen=True)
class DetectionParams:
    """Complete set of behavior-affecting detector parameters."""

    mask: MaskParams = field(default_factory=MaskParams)
    contour: ContourFilterParams = field(default_factory=ContourFilterParams)
    polygon: PolygonParams = field(default_factory=PolygonParams)

    def __post_init__(self) -> None:
        expected_types = (
            ("mask", self.mask, MaskParams),
            ("contour", self.contour, ContourFilterParams),
            ("polygon", self.polygon, PolygonParams),
        )
        for field_name, value, expected_type in expected_types:
            if not isinstance(value, expected_type):
                raise ValueError(
                    f"{field_name} must be {expected_type.__name__}, "
                    f"got {type(value).__name__}"
                )
