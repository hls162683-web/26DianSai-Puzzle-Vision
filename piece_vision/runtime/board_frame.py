"""Convert A4 millimetre targets into mechanism-home motion vectors."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from piece_vision.metric_types import PiecePlacementPlan


A4_WIDTH_MM = 297.0
A4_HEIGHT_MM = 210.0
MECHANISM_DELTA_FRAME_ID = "mechanism_home_delta_mm"


def _finite(value: object, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{field}_must_be_finite") from error
    if not math.isfinite(result):
        raise ValueError(f"{field}_must_be_finite")
    return result


def _positive_int(value: object, field: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field}_must_be_positive_integer")
    return value


def _pair(value: object, *, field: str) -> tuple[float, float]:
    if isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{field}_must_have_two_values")
    try:
        values = tuple(value)  # type: ignore[arg-type]
    except TypeError as error:
        raise ValueError(f"{field}_must_have_two_values") from error
    if len(values) != 2:
        raise ValueError(f"{field}_must_have_two_values")
    return (
        _finite(values[0], f"{field}_x"),
        _finite(values[1], f"{field}_y"),
    )


def _a4_point(value: object, *, field: str) -> tuple[float, float]:
    x, y = _pair(value, field=field)
    if not 0.0 <= x <= A4_WIDTH_MM or not 0.0 <= y <= A4_HEIGHT_MM:
        raise ValueError(f"{field}_out_of_range")
    return x, y


def _yellow_point(value: object, *, field: str) -> tuple[float, float]:
    x, y = _pair(value, field=field)
    if not -A4_WIDTH_MM / 2.0 <= x <= A4_WIDTH_MM / 2.0:
        raise ValueError(f"{field}_out_of_range")
    if not 0.0 <= y <= A4_HEIGHT_MM:
        raise ValueError(f"{field}_out_of_range")
    return x, y


def _wire_angle(value: object) -> float:
    angle = _finite(value, "delta_theta_deg")
    if not -180.0 <= angle < 180.0:
        raise ValueError("delta_theta_deg_out_of_range")
    return angle


@dataclass(frozen=True)
class MotionFrame:
    """Fixed camera-to-magnet offset expressed in the A4 yellow axes."""

    yellow_origin_x_a4_mm: float = 148.5
    magnet_home_yellow_mm: tuple[float, float] = (0.0, 0.0)
    # Empirical correction applied directly to every sent pick/place vector.
    # Keep it separate from the calibrated home coordinate so its sign is
    # unambiguous during mechanical tuning.
    magnet_motion_correction_yellow_mm: tuple[float, float] = (0.0, 0.0)
    frame_id: str = MECHANISM_DELTA_FRAME_ID

    def __post_init__(self) -> None:
        origin = _finite(
            self.yellow_origin_x_a4_mm,
            "yellow_origin_x_a4_mm",
        )
        if not 0.0 <= origin <= A4_WIDTH_MM:
            raise ValueError("yellow_origin_x_a4_mm_out_of_range")
        magnet_home = _pair(
            self.magnet_home_yellow_mm,
            field="magnet_home_yellow_mm",
        )
        motion_correction = _pair(
            self.magnet_motion_correction_yellow_mm,
            field="magnet_motion_correction_yellow_mm",
        )
        if self.frame_id != MECHANISM_DELTA_FRAME_ID:
            raise ValueError("frame_id_must_be_mechanism_home_delta_mm")
        object.__setattr__(self, "yellow_origin_x_a4_mm", origin)
        object.__setattr__(self, "magnet_home_yellow_mm", magnet_home)
        object.__setattr__(
            self,
            "magnet_motion_correction_yellow_mm",
            motion_correction,
        )


@dataclass(frozen=True)
class ControlMovePlan:
    """One cached pick/place command expressed from mechanism XY home."""

    instance_id: int
    template_id: int
    pick_delta_mm: tuple[float, float]
    place_delta_mm: tuple[float, float]
    delta_theta_deg: float
    frame_id: str = MECHANISM_DELTA_FRAME_ID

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
            "pick_delta_mm",
            _pair(self.pick_delta_mm, field="pick_delta_mm"),
        )
        object.__setattr__(
            self,
            "place_delta_mm",
            _pair(self.place_delta_mm, field="place_delta_mm"),
        )
        object.__setattr__(
            self,
            "delta_theta_deg",
            _wire_angle(self.delta_theta_deg),
        )
        if self.frame_id != MECHANISM_DELTA_FRAME_ID:
            raise ValueError("frame_id_must_be_mechanism_home_delta_mm")


class MotionVectorTransform:
    """Transform A4 targets into signed current magnet displacement."""

    def __init__(self, frame: MotionFrame) -> None:
        if not isinstance(frame, MotionFrame):
            raise ValueError("frame_must_be_MotionFrame")
        self._frame = frame

    @property
    def frame(self) -> MotionFrame:
        return self._frame

    def target_to_delta(
        self,
        point_a4_mm: tuple[float, float],
        *,
        field: str = "point_a4_mm",
        camera_origin_yellow_mm: tuple[float, float] = (0.0, 0.0),
    ) -> tuple[float, float]:
        x_a4, y_a4 = _a4_point(point_a4_mm, field=field)
        camera_x, camera_y = _pair(
            camera_origin_yellow_mm,
            field="camera_origin_yellow_mm",
        )
        offset_x, offset_y = self._frame.magnet_home_yellow_mm
        correction_x, correction_y = (
            self._frame.magnet_motion_correction_yellow_mm
        )
        return (
            x_a4
            - self._frame.yellow_origin_x_a4_mm
            - camera_x
            - offset_x
            + correction_x,
            y_a4 - camera_y - offset_y + correction_y,
        )

    def transform_plan(
        self,
        plan: PiecePlacementPlan,
        *,
        camera_origin_yellow_mm: tuple[float, float] = (0.0, 0.0),
    ) -> ControlMovePlan:
        if not isinstance(plan, PiecePlacementPlan):
            raise ValueError("plan_must_be_PiecePlacementPlan")
        return ControlMovePlan(
            instance_id=plan.instance_id,
            template_id=plan.template_id,
            pick_delta_mm=self.target_to_delta(
                plan.pick_grip_mm,
                field="pick_grip_mm",
                camera_origin_yellow_mm=camera_origin_yellow_mm,
            ),
            place_delta_mm=self.target_to_delta(
                plan.place_grip_mm,
                field="place_grip_mm",
                camera_origin_yellow_mm=camera_origin_yellow_mm,
            ),
            delta_theta_deg=plan.delta_theta_deg,
        )

    def transform_plans(
        self,
        plans: Sequence[PiecePlacementPlan],
        *,
        camera_origin_yellow_mm: tuple[float, float] = (0.0, 0.0),
    ) -> tuple[ControlMovePlan, ...]:
        if isinstance(plans, (str, bytes, bytearray)):
            raise ValueError("plans_must_be_nonempty_PiecePlacementPlan_sequence")
        try:
            plan_tuple = tuple(plans)
        except TypeError as error:
            raise ValueError(
                "plans_must_be_nonempty_PiecePlacementPlan_sequence"
            ) from error
        if not plan_tuple or not all(
            isinstance(plan, PiecePlacementPlan) for plan in plan_tuple
        ):
            raise ValueError(
                "plans_must_be_nonempty_PiecePlacementPlan_sequence"
            )
        return tuple(
            self.transform_plan(
                plan,
                camera_origin_yellow_mm=camera_origin_yellow_mm,
            )
            for plan in plan_tuple
        )
