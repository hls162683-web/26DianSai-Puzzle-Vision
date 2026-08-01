from dataclasses import FrozenInstanceError, replace

import pytest

from piece_vision.metric_types import PiecePlacementPlan
from piece_vision.runtime.board_frame import (
    ControlMovePlan,
    MotionFrame,
    MotionVectorTransform,
)


def make_piece_plan(**overrides):
    values = {
        "instance_id": 1,
        "template_id": 1,
        "current_centroid_mm": (55.0, 75.0),
        "current_theta_deg": 25.0,
        "target_centroid_mm": (215.0, 105.0),
        "target_theta_deg": 0.0,
        "delta_theta_deg": -25.0,
        "pick_grip_mm": (60.0, 80.0),
        "place_grip_mm": (220.0, 110.0),
        "fit_rms_mm": 0.2,
    }
    values.update(overrides)
    return PiecePlacementPlan(**values)


def make_transform(magnet_home=(0.0, 150.0)):
    return MotionVectorTransform(
        MotionFrame(magnet_home_yellow_mm=magnet_home)
    )


def test_target_delta_subtracts_yellow_origin_and_magnet_home():
    transform = make_transform()

    assert transform.target_to_delta((88.5, 60.0)) == (-60.0, -90.0)


def test_target_delta_applies_direct_magnet_motion_correction():
    transform = MotionVectorTransform(
        MotionFrame(
            magnet_home_yellow_mm=(0.0, 150.0),
            magnet_motion_correction_yellow_mm=(-2.0, -1.3),
        )
    )

    assert transform.target_to_delta((88.5, 60.0)) == pytest.approx(
        (-62.0, -91.3)
    )


def test_target_delta_subtracts_dynamic_camera_origin_and_magnet_offset():
    transform = make_transform(magnet_home=(0.0, 10.0))

    assert transform.target_to_delta(
        (88.5, 60.0),
        camera_origin_yellow_mm=(-10.0, 120.0),
    ) == (-50.0, -70.0)


def test_plan_uses_one_frozen_camera_origin_for_pick_and_place():
    result = make_transform(magnet_home=(0.0, 10.0)).transform_plan(
        make_piece_plan(),
        camera_origin_yellow_mm=(-10.0, 120.0),
    )

    assert result.pick_delta_mm == (-78.5, -50.0)
    assert result.place_delta_mm == (81.5, -20.0)


def test_plan_exposes_pick_and_place_as_mechanism_home_deltas():
    result = make_transform().transform_plan(make_piece_plan())

    assert result.pick_delta_mm == (-88.5, -70.0)
    assert result.place_delta_mm == (71.5, -40.0)
    assert result.delta_theta_deg == -25.0
    assert result.instance_id == 1
    assert result.template_id == 1
    assert result.frame_id == "mechanism_home_delta_mm"


def test_transform_preserves_plan_order_and_returns_immutable_tuple():
    plans = [make_piece_plan(), replace(make_piece_plan(), instance_id=2)]

    result = make_transform().transform_plans(plans)

    assert isinstance(result, tuple)
    assert [plan.instance_id for plan in result] == [1, 2]
    with pytest.raises(FrozenInstanceError):
        result[0].instance_id = 3


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ((0.0, 0.0), (-148.5, -150.0)),
        ((297.0, 0.0), (148.5, -150.0)),
        ((297.0, 210.0), (148.5, 60.0)),
        ((0.0, 210.0), (-148.5, 60.0)),
    ],
)
def test_all_a4_corners_become_signed_mechanism_home_deltas(
    source,
    expected,
):
    assert make_transform().target_to_delta(source) == expected


@pytest.mark.parametrize(
    ("field", "point"),
    [
        ("pick_grip_mm", (-0.1, 10.0)),
        ("pick_grip_mm", (10.0, -0.1)),
        ("place_grip_mm", (297.1, 10.0)),
        ("place_grip_mm", (10.0, 210.1)),
    ],
)
def test_transform_rejects_source_points_outside_a4(field, point):
    with pytest.raises(ValueError, match=field):
        make_transform().transform_plan(make_piece_plan(**{field: point}))


@pytest.mark.parametrize("angle", [-180.1, 180.0, 270.0])
def test_transform_rejects_angle_outside_wire_interval(angle):
    with pytest.raises(ValueError, match="delta_theta_deg"):
        make_transform().transform_plan(
            make_piece_plan(delta_theta_deg=angle)
        )


@pytest.mark.parametrize("plans", [[], [object()], [make_piece_plan(), object()]])
def test_transform_rejects_empty_or_mixed_plan_sequences(plans):
    with pytest.raises(ValueError, match="plans"):
        make_transform().transform_plans(plans)


def test_transform_plan_rejects_wrong_source_type():
    with pytest.raises(ValueError, match="PiecePlacementPlan"):
        make_transform().transform_plan(object())


def test_motion_frame_rejects_invalid_magnet_home():
    with pytest.raises(ValueError, match="magnet_home_yellow_mm"):
        MotionFrame(magnet_home_yellow_mm=(0.0, float("nan")))


def test_motion_frame_accepts_signed_camera_to_magnet_offset_vector():
    frame = MotionFrame(magnet_home_yellow_mm=(-170.0, -25.0))

    assert frame.magnet_home_yellow_mm == (-170.0, -25.0)


def test_control_plan_accepts_signed_finite_deltas_beyond_a4_bounds():
    result = ControlMovePlan(
        instance_id=1,
        template_id=1,
        pick_delta_mm=(-200.0, -220.0),
        place_delta_mm=(200.0, 220.0),
        delta_theta_deg=0.0,
    )

    assert result.pick_delta_mm == (-200.0, -220.0)
    assert result.place_delta_mm == (200.0, 220.0)


def test_control_plan_rejects_nonfinite_delta_and_wrong_frame():
    with pytest.raises(ValueError, match="pick_delta_mm"):
        ControlMovePlan(
            instance_id=1,
            template_id=1,
            pick_delta_mm=(float("nan"), 0.0),
            place_delta_mm=(1.0, 1.0),
            delta_theta_deg=0.0,
        )
    with pytest.raises(ValueError, match="frame_id"):
        ControlMovePlan(
            instance_id=1,
            template_id=1,
            pick_delta_mm=(0.0, 0.0),
            place_delta_mm=(1.0, 1.0),
            delta_theta_deg=0.0,
            frame_id="a4_yellow_top_mm",
        )
