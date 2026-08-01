import threading

import numpy as np

from piece_vision.metric_types import PiecePlacementPlan
from piece_vision.runtime.board_frame import MotionFrame, MotionVectorTransform
from piece_vision.runtime.offline_case import StillImageSource
from piece_vision.runtime.planner_router import PlanningResult
from piece_vision.runtime.preview_controller import (
    PreviewController,
    PreviewPhase,
)
from piece_vision.runtime.protocol import PuzzleMode


def make_plan():
    return PiecePlacementPlan(
        instance_id=1,
        template_id=1,
        current_centroid_mm=(50.0, 40.0),
        current_theta_deg=0.0,
        target_centroid_mm=(200.0, 150.0),
        target_theta_deg=-20.0,
        delta_theta_deg=-20.0,
        pick_grip_mm=(50.0, 40.0),
        place_grip_mm=(200.0, 150.0),
        fit_rms_mm=0.1,
    )


class ModePlanner:
    def __init__(self):
        self.modes = []

    def plan(self, mode, frame):
        self.modes.append(mode)
        if mode is PuzzleMode.UNKNOWN_POKER:
            return PlanningResult.failure("mode_not_implemented")
        return PlanningResult(
            success=True,
            plans=(make_plan(),),
            failure_reason=None,
            annotated_frame=np.full((480, 640, 3), 20, dtype=np.uint8),
            solution_frame=np.full((630, 891, 3), 40, dtype=np.uint8),
            camera_origin_yellow_mm=(-10.0, 20.0),
        )


class BlockingPlanner(ModePlanner):
    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def plan(self, mode, frame):
        self.entered.set()
        assert self.release.wait(1.0)
        return super().plan(mode, frame)


class EmptyFrameSource:
    def latest(self, copy_frame=True):
        return None


class MissingCameraOriginPlanner:
    def plan(self, mode, frame):
        return PlanningResult(
            success=True,
            plans=(make_plan(),),
            failure_reason=None,
            annotated_frame=None,
            camera_origin_yellow_mm=None,
        )


def make_controller(planner=None, frame_source=None):
    return PreviewController(
        frame_source=frame_source
        or StillImageSource(np.zeros((480, 640, 3), dtype=np.uint8)),
        planner=planner or ModePlanner(),
        motion_transform=MotionVectorTransform(MotionFrame()),
    )


def test_success_exposes_images_and_mechanism_home_vectors():
    planner = ModePlanner()
    controller = make_controller(planner)

    controller.request_mode(PuzzleMode.FIXED_FOUR)
    assert controller.wait_until_settled(1.0)
    snapshot = controller.snapshot()

    assert planner.modes == [PuzzleMode.FIXED_FOUR]
    assert snapshot.phase is PreviewPhase.SUCCESS
    assert snapshot.mode is PuzzleMode.FIXED_FOUR
    assert snapshot.detection_frame.shape == (480, 640, 3)
    assert snapshot.solution_frame.shape == (630, 891, 3)
    assert len(snapshot.control_plans) == 1
    assert snapshot.control_plans[0].pick_delta_mm == (-88.5, 20.0)
    assert snapshot.control_plans[0].place_delta_mm == (61.5, 130.0)
    assert snapshot.control_plans[0].delta_theta_deg == -20.0
    controller.stop()


def test_idle_clears_a_completed_preview_without_replanning():
    planner = ModePlanner()
    controller = make_controller(planner)
    controller.request_mode(PuzzleMode.UNKNOWN_WHITE)
    assert controller.wait_until_settled(1.0)

    controller.request_mode(None)
    snapshot = controller.snapshot()

    assert planner.modes == [PuzzleMode.UNKNOWN_WHITE]
    assert snapshot.phase is PreviewPhase.IDLE
    assert snapshot.mode is None
    assert snapshot.detection_frame is None
    assert snapshot.solution_frame is None
    assert snapshot.control_plans == ()
    controller.stop()


def test_clear_during_analysis_cannot_be_overwritten_by_stale_worker():
    planner = BlockingPlanner()
    controller = make_controller(planner)
    controller.request_mode(PuzzleMode.FIXED_FOUR)
    assert planner.entered.wait(1.0)

    controller.request_mode(None)
    planner.release.set()
    assert controller.wait_until_settled(1.0)

    assert controller.snapshot().phase is PreviewPhase.IDLE
    assert controller.snapshot().control_plans == ()
    controller.stop()


def test_poker_reports_unimplemented_without_fabricating_output():
    controller = make_controller()

    controller.request_mode(PuzzleMode.UNKNOWN_POKER)
    assert controller.wait_until_settled(1.0)
    snapshot = controller.snapshot()

    assert snapshot.phase is PreviewPhase.UNIMPLEMENTED
    assert snapshot.mode is PuzzleMode.UNKNOWN_POKER
    assert snapshot.control_plans == ()
    assert snapshot.detection_frame is None
    assert snapshot.solution_frame is None
    controller.stop()


def test_missing_camera_frame_reports_not_ready():
    planner = ModePlanner()
    controller = make_controller(
        planner,
        frame_source=EmptyFrameSource(),
    )

    controller.request_mode(PuzzleMode.UNKNOWN_WHITE)
    assert controller.wait_until_settled(1.0)

    assert planner.modes == []
    assert controller.snapshot().phase is PreviewPhase.NOT_READY
    controller.stop()


def test_missing_dynamic_camera_origin_does_not_create_preview_plan():
    controller = make_controller(MissingCameraOriginPlanner())

    controller.request_mode(PuzzleMode.FIXED_FOUR)
    assert controller.wait_until_settled(1.0)

    snapshot = controller.snapshot()
    assert snapshot.phase is PreviewPhase.NOT_READY
    assert snapshot.control_plans == ()
    controller.stop()


def test_request_rejects_non_mode_values():
    controller = make_controller()

    try:
        controller.request_mode(0x01)
    except ValueError as error:
        assert str(error) == "mode_must_be_PuzzleMode_or_None"
    else:
        raise AssertionError("raw integer mode must be rejected")
    finally:
        controller.stop()
