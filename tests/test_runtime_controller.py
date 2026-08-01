import threading
import time
from dataclasses import replace

import numpy as np

from piece_vision.metric_types import MetricPieceObservation, PiecePlacementPlan
from piece_vision.runtime.action_localizer import ActionLocalizationResult
from piece_vision.runtime.board_registration import BoardRegistrationResult
from piece_vision.runtime.board_frame import MotionFrame, MotionVectorTransform
from piece_vision.runtime.camera_stream import FrameSnapshot
from piece_vision.runtime.mode_selection import ModeResolver
from piece_vision.runtime.landing_verifier import LandingVerificationResult
from piece_vision.runtime.official_task_monitor import OfficialTaskMonitor
from piece_vision.runtime.offline_case import StillImageSource
from piece_vision.runtime.planning_diagnostics import FixedPlanDiagnosticsStore
from piece_vision.runtime.planner_router import PlanningResult
from piece_vision.runtime.protocol import CommandCode, PuzzleMode
from piece_vision.runtime.puzzle_session import PuzzleSession, SessionPhase
from piece_vision.runtime.runtime_controller import RuntimeController


def make_plan(index):
    return PiecePlacementPlan(
        instance_id=index,
        template_id=index,
        current_centroid_mm=(50.0 + index, 40.0),
        current_theta_deg=0.0,
        target_centroid_mm=(200.0 + index, 150.0),
        target_theta_deg=-10.0 * index,
        delta_theta_deg=-10.0 * index,
        pick_grip_mm=(50.0 + index, 40.0),
        place_grip_mm=(200.0 + index, 150.0),
        fit_rms_mm=0.1,
    )


def success_result(
    count=4,
    *,
    active_calibration=None,
    observations=(),
):
    return PlanningResult(
        success=True,
        plans=tuple(make_plan(index) for index in range(1, count + 1)),
        failure_reason=None,
        annotated_frame=np.full((480, 640, 3), 50, dtype=np.uint8),
        solution_frame=np.full((420, 594, 3), 80, dtype=np.uint8),
        camera_origin_yellow_mm=(-10.0, 20.0),
        active_calibration=active_calibration,
        observations=tuple(observations),
    )


class ControlledPlanner:
    def __init__(self, result=None):
        self.result = result or success_result()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        self.modes = []

    def plan(self, mode, frame):
        self.calls += 1
        self.modes.append(mode)
        self.entered.set()
        if not self.release.wait(2.0):
            raise RuntimeError("test_planner_not_released")
        return self.result


class ImmediatePlanner:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def plan(self, mode, frame):
        self.calls += 1
        return self.result


class EmptyFrameSource:
    def latest(self, copy_frame=True):
        return None


class SequencedFrameSource:
    def __init__(self):
        self.frame_id = 0

    def latest(self, copy_frame=True):
        self.frame_id += 1
        return FrameSnapshot(
            frame=np.full(
                (480, 640, 3),
                self.frame_id,
                dtype=np.uint8,
            ),
            frame_id=self.frame_id,
            captured_monotonic_s=time.monotonic(),
        )


class DistinctThenRepeatedFrameSource:
    def __init__(self):
        self._frame_ids = iter((1, 2, 3, 3))
        self._last_frame_id = 3

    def latest(self, copy_frame=True):
        frame_id = next(self._frame_ids, self._last_frame_id)
        self._last_frame_id = frame_id
        return FrameSnapshot(
            frame=np.full((480, 640, 3), frame_id, dtype=np.uint8),
            frame_id=frame_id,
            captured_monotonic_s=time.monotonic(),
        )


class FrameScoringPlanner:
    def __init__(self):
        self.calls = []

    def plan(self, mode, frame):
        frame_value = int(frame[0, 0, 0])
        self.calls.append(frame_value)
        rms_by_frame = {1: 3.0, 2: 0.4, 3: 1.1}
        plans = tuple(
            replace(plan, fit_rms_mm=rms_by_frame[frame_value])
            for plan in success_result(active_calibration=object()).plans
        )
        return PlanningResult(
            success=True,
            plans=plans,
            failure_reason=None,
            annotated_frame=np.full((480, 640, 3), frame_value, dtype=np.uint8),
            solution_frame=np.full((420, 594, 3), frame_value, dtype=np.uint8),
            camera_origin_yellow_mm=(-10.0, 20.0),
            active_calibration=object(),
        )


class RegistrationBurstPlanner:
    def __init__(self):
        self.registration_calls = []
        self.plan_calls = []
        self._registrations = {
            1: BoardRegistrationResult.failure(
                "yellow_divider_not_found",
                {"confidence": 0.0},
            ),
            2: BoardRegistrationResult(
                success=True,
                failure_reason=None,
                raw_corners_px=None,
                yellow_line_px=None,
                left_region_mask=None,
                calibration="calibration-low",
                confidence=0.42,
                diagnostics={"confidence": 0.42, "frame": 2},
            ),
            3: BoardRegistrationResult(
                success=True,
                failure_reason=None,
                raw_corners_px=None,
                yellow_line_px=None,
                left_region_mask=None,
                calibration="calibration-high",
                confidence=0.88,
                diagnostics={"confidence": 0.88, "frame": 3},
            ),
        }

    def register_frame(self, frame):
        frame_value = int(frame[0, 0, 0])
        self.registration_calls.append(frame_value)
        return self._registrations[frame_value]

    def plan(self, mode, frame, *, registration=None):
        frame_value = int(frame[0, 0, 0])
        self.plan_calls.append((mode, frame_value, registration))
        return success_result(
            active_calibration=registration.calibration,
            observations=(MetricPieceObservation(
                instance_id=1,
                vertices_mm=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                centroid_mm=(0.3, 0.3),
                grip_point_mm=(0.3, 0.3),
            ),),
        )


class FakeActionLocalizer:
    def __init__(self, results):
        self.results = list(results)
        self.freeze_calls = []
        self.localize_calls = []

    def freeze(self, frame, calibration, yellow_origin_x_a4_mm):
        self.freeze_calls.append(
            (frame.copy(), calibration, yellow_origin_x_a4_mm)
        )
        return "frozen-action-reference"

    def localize(self, reference, frame, *, frame_id=None):
        self.localize_calls.append((reference, frame.copy(), frame_id))
        return self.results.pop(0)


class FakeLandingVerifier:
    def __init__(self):
        self.calls = []
        self.called = threading.Event()

    def verify(self, frame, **kwargs):
        self.calls.append((frame.copy(), kwargs))
        self.called.set()
        return LandingVerificationResult(
            success=False,
            failure_reason="landing_wrong_piece_count",
            pieces=(),
            total_overlap_area_mm2=0.0,
            expected_polygons_mm=(),
            actual_polygons_mm=(),
        )


def localization_success(camera_origin=(5.0, 7.0), frame_id=2):
    return ActionLocalizationResult(
        success=True,
        camera_origin_yellow_mm=camera_origin,
        translation_px=(3.0, -2.0),
        failure_reason=None,
        anchor_matches=(),
        frame_id=frame_id,
    )


def localization_failure(reason="insufficient_visible_anchors", frame_id=2):
    return ActionLocalizationResult(
        success=False,
        camera_origin_yellow_mm=None,
        translation_px=None,
        failure_reason=reason,
        anchor_matches=(),
        frame_id=frame_id,
    )


def make_controller(
    planner,
    packets,
    *,
    frame_source=None,
    official_monitor=None,
    action_localizer=None,
    landing_verifier=None,
    planning_diagnostics_store=None,
):
    return RuntimeController(
        frame_source=frame_source
        or StillImageSource(np.zeros((480, 640, 3), dtype=np.uint8)),
        planner=planner,
        motion_transform=MotionVectorTransform(MotionFrame()),
        session=PuzzleSession(),
        mode_resolver=ModeResolver(),
        send_packet=packets.append,
        official_monitor=official_monitor,
        action_localizer=action_localizer,
        landing_verifier=landing_verifier,
        planning_diagnostics_store=planning_diagnostics_store,
    )


def finish_planning(controller, planner):
    planner.release.set()
    assert controller.wait_until_settled(2.0)


def test_ack_is_sent_before_background_planner_finishes():
    packets = []
    planner = ControlledPlanner()
    controller = make_controller(planner, packets)

    controller.handle_command(CommandCode.FIXED_FOUR)

    assert packets == [bytes.fromhex("66 01 01 77")]
    assert planner.entered.wait(1.0)
    assert controller.snapshot().phase is SessionPhase.PLANNING
    assert controller.snapshot().planning_active is True

    finish_planning(controller, planner)

    assert packets[0] == bytes.fromhex("66 01 01 77")
    assert packets[1] == bytes.fromhex("66 99 04 9D 77")
    assert controller.snapshot().phase is SessionPhase.READY
    controller.stop()


def test_fixed_mode_chooses_lowest_rms_success_from_brief_distinct_frames():
    packets = []
    planner = FrameScoringPlanner()
    action_localizer = FakeActionLocalizer([])
    controller = make_controller(
        planner,
        packets,
        frame_source=DistinctThenRepeatedFrameSource(),
        action_localizer=action_localizer,
    )

    controller.handle_command(CommandCode.FIXED_FOUR)

    assert controller.wait_until_settled(2.0)
    assert planner.calls == [1, 2, 3]
    assert len(action_localizer.freeze_calls) == 1
    assert int(action_localizer.freeze_calls[0][0][0, 0, 0]) == 2
    assert packets[-1] == bytes.fromhex("66 99 04 9D 77")
    controller.stop()


def test_planning_chooses_highest_confidence_registration_from_burst():
    packets = []
    planner = RegistrationBurstPlanner()
    action_localizer = FakeActionLocalizer([])
    controller = make_controller(
        planner,
        packets,
        frame_source=DistinctThenRepeatedFrameSource(),
        action_localizer=action_localizer,
    )

    controller.handle_command(CommandCode.FIXED_FOUR)

    assert controller.wait_until_settled(2.0)
    assert planner.registration_calls == [1, 2, 3]
    assert len(planner.plan_calls) == 1
    mode, frame_value, registration = planner.plan_calls[0]
    assert mode is PuzzleMode.FIXED_FOUR
    assert frame_value == 3
    assert registration.confidence == 0.88
    assert action_localizer.freeze_calls[0][1] == "calibration-high"
    assert packets[-1] == bytes.fromhex("66 99 04 9D 77")
    controller.stop()


def test_successful_fixed_plan_appends_numeric_diagnostic(tmp_path):
    store = FixedPlanDiagnosticsStore(tmp_path / "fixed.jsonl")
    controller = make_controller(
        ImmediatePlanner(success_result()),
        [],
        planning_diagnostics_store=store,
    )

    controller.handle_command(CommandCode.FIXED_FOUR)

    assert controller.wait_until_settled(2.0)
    records = store.recent()
    assert len(records) == 1
    assert records[0]["camera_origin_yellow_mm"] == [-10.0, 20.0]
    assert records[0]["a4_corners_px"] is None
    assert records[0]["plans"][0] == {
        "slot": 1,
        "instance_id": 1,
        "template_id": 1,
        "current_centroid_mm": [51.0, 40.0],
        "pick_grip_mm": [51.0, 40.0],
        "place_grip_mm": [201.0, 150.0],
        "delta_theta_deg": -10.0,
        "fit_rms_mm": 0.1,
        "pick_delta_mm": [-87.5, 20.0],
        "place_delta_mm": [62.5, 130.0],
    }
    controller.stop()


def test_same_mode_reacks_without_replanning_and_different_mode_is_silent():
    packets = []
    planner = ControlledPlanner()
    controller = make_controller(planner, packets)
    controller.handle_command(CommandCode.FIXED_FOUR)
    assert planner.entered.wait(1.0)

    controller.handle_command(CommandCode.FIXED_FOUR)
    controller.handle_command(CommandCode.UNKNOWN_WHITE)

    assert packets == [
        bytes.fromhex("66 01 01 77"),
        bytes.fromhex("66 01 01 77"),
    ]
    assert planner.calls == 1

    finish_planning(controller, planner)
    controller.handle_command(CommandCode.FIXED_FOUR)

    assert planner.calls == 1
    assert packets[-1] == bytes.fromhex("66 01 01 77")
    assert sum(packet[1] == 0x99 for packet in packets) == 1
    controller.stop()


def test_pick_place_sequence_is_encoded_and_last_request_is_idempotent():
    packets = []
    planner = ImmediatePlanner(success_result())
    controller = make_controller(planner, packets)
    controller.handle_command(CommandCode.FIXED_FOUR)
    assert controller.wait_until_settled(2.0)

    before = len(packets)
    controller.handle_command(CommandCode.PLACE_1)
    assert len(packets) == before

    controller.handle_command(CommandCode.PICK_1)
    pick_packet = packets[-1]
    controller.handle_command(CommandCode.PICK_1)
    assert packets[-1] == pick_packet
    assert len(pick_packet) == 10
    assert int.from_bytes(pick_packet[6:8], "big", signed=True) == -100

    controller.handle_command(CommandCode.PLACE_1)
    place_packet = packets[-1]
    controller.handle_command(CommandCode.PLACE_1)
    assert packets[-1] == place_packet
    assert len(place_packet) == 8
    assert controller.snapshot().phase is SessionPhase.EXECUTING
    controller.stop()


def test_first_pick_is_nominal_then_place_uses_current_camera_origin():
    packets = []
    monitor = OfficialTaskMonitor()
    action_localizer = FakeActionLocalizer([localization_success()])
    controller = make_controller(
        ImmediatePlanner(
            success_result(active_calibration=object())
        ),
        packets,
        frame_source=SequencedFrameSource(),
        action_localizer=action_localizer,
        official_monitor=monitor,
    )
    controller.handle_command(CommandCode.FIXED_FOUR)
    assert controller.wait_until_settled(2.0)
    assert len(action_localizer.freeze_calls) == 1

    controller.handle_command(CommandCode.PICK_1)
    assert action_localizer.localize_calls == []
    controller.handle_command(CommandCode.PLACE_1)

    place_packet = packets[-1]
    assert len(action_localizer.localize_calls) == 1
    assert int.from_bytes(place_packet[2:4], "big", signed=True) == 475
    assert int.from_bytes(place_packet[4:6], "big", signed=True) == 1430
    diagnostic = monitor.snapshot().action_localization
    assert diagnostic.method == "dynamic"
    assert diagnostic.command is CommandCode.PLACE_1
    assert diagnostic.frame_id == 2
    assert diagnostic.translation_px == (3.0, -2.0)
    assert diagnostic.camera_origin_yellow_mm == (5.0, 7.0)
    assert diagnostic.sent_delta_mm == (47.5, 143.0)
    controller.stop()


def test_action_localization_retries_then_falls_back_to_nominal_vector():
    packets = []
    monitor = OfficialTaskMonitor()
    action_localizer = FakeActionLocalizer(
        [localization_failure(frame_id=index) for index in (2, 3, 4)]
    )
    controller = make_controller(
        ImmediatePlanner(
            success_result(active_calibration=object())
        ),
        packets,
        frame_source=SequencedFrameSource(),
        action_localizer=action_localizer,
        official_monitor=monitor,
    )
    controller.handle_command(CommandCode.FIXED_FOUR)
    assert controller.wait_until_settled(2.0)
    controller.handle_command(CommandCode.PICK_1)

    controller.handle_command(CommandCode.PLACE_1)

    place_packet = packets[-1]
    assert len(action_localizer.localize_calls) == 3
    assert int.from_bytes(place_packet[2:4], "big", signed=True) == 625
    assert int.from_bytes(place_packet[4:6], "big", signed=True) == 1300
    assert controller.snapshot().phase is SessionPhase.EXECUTING
    diagnostic = monitor.snapshot().action_localization
    assert diagnostic.method == "nominal_fallback"
    assert diagnostic.failure_reason == "insufficient_visible_anchors"
    assert diagnostic.sent_delta_mm == (62.5, 130.0)
    controller.stop()


def test_next_action_can_recover_dynamic_localization_after_fallback():
    packets = []
    action_localizer = FakeActionLocalizer(
        [
            localization_failure(frame_id=index)
            for index in (2, 3, 4)
        ]
        + [localization_success(camera_origin=(2.0, 3.0), frame_id=5)]
    )
    controller = make_controller(
        ImmediatePlanner(
            success_result(active_calibration=object())
        ),
        packets,
        frame_source=SequencedFrameSource(),
        action_localizer=action_localizer,
    )
    controller.handle_command(CommandCode.FIXED_FOUR)
    assert controller.wait_until_settled(2.0)
    controller.handle_command(CommandCode.PICK_1)
    controller.handle_command(CommandCode.PLACE_1)

    controller.handle_command(CommandCode.PICK_2)

    pick_packet = packets[-1]
    assert len(action_localizer.localize_calls) == 4
    assert int.from_bytes(pick_packet[2:4], "big", signed=True) == -985
    assert int.from_bytes(pick_packet[4:6], "big", signed=True) == 370
    controller.stop()


def test_repeated_dynamic_action_resends_exact_packet_without_relocalizing():
    packets = []
    action_localizer = FakeActionLocalizer([localization_success()])
    controller = make_controller(
        ImmediatePlanner(
            success_result(active_calibration=object())
        ),
        packets,
        frame_source=SequencedFrameSource(),
        action_localizer=action_localizer,
    )
    controller.handle_command(CommandCode.FIXED_FOUR)
    assert controller.wait_until_settled(2.0)
    controller.handle_command(CommandCode.PICK_1)
    controller.handle_command(CommandCode.PLACE_1)
    first_packet = packets[-1]

    controller.handle_command(CommandCode.PLACE_1)

    assert packets[-1] == first_packet
    assert len(action_localizer.localize_calls) == 1
    controller.stop()


def test_last_place_waits_for_idle_then_resets_session():
    packets = []
    planner = ImmediatePlanner(success_result())
    controller = make_controller(planner, packets)
    controller.handle_command(CommandCode.FIXED_FOUR)
    assert controller.wait_until_settled(2.0)

    for command in (
        CommandCode.PICK_1,
        CommandCode.PLACE_1,
        CommandCode.PICK_2,
        CommandCode.PLACE_2,
        CommandCode.PICK_3,
        CommandCode.PLACE_3,
        CommandCode.PICK_4,
        CommandCode.PLACE_4,
    ):
        controller.handle_command(command)

    assert controller.snapshot().phase is SessionPhase.DONE
    packet_count = len(packets)
    controller.handle_command(CommandCode.IDLE)

    snapshot = controller.snapshot()
    assert len(packets) == packet_count
    assert snapshot.phase is SessionPhase.IDLE
    assert snapshot.requested_mode is None
    assert snapshot.effective_mode is None
    assert snapshot.piece_count == 0
    controller.stop()


def test_idle_is_silent_and_does_not_cancel_active_task():
    packets = []
    planner = ControlledPlanner()
    controller = make_controller(planner, packets)

    controller.handle_command(CommandCode.IDLE)
    assert controller.snapshot().phase is SessionPhase.IDLE
    controller.handle_command(CommandCode.FIXED_FOUR)
    assert planner.entered.wait(1.0)
    controller.handle_command(CommandCode.IDLE)
    assert controller.snapshot().phase is SessionPhase.PLANNING

    finish_planning(controller, planner)
    controller.handle_command(CommandCode.IDLE)
    assert controller.snapshot().phase is SessionPhase.READY
    controller.handle_command(CommandCode.PICK_1)
    controller.handle_command(CommandCode.IDLE)
    assert controller.snapshot().phase is SessionPhase.EXECUTING
    controller.stop()


def test_idle_resets_failed_task_and_same_mode_starts_fresh_planning():
    failed_packets = []
    monitor = OfficialTaskMonitor()
    planner = ImmediatePlanner(
        PlanningResult.failure("mode_not_implemented")
    )
    failed = make_controller(
        planner,
        failed_packets,
        official_monitor=monitor,
    )
    failed.handle_command(CommandCode.UNKNOWN_POKER)
    assert failed.wait_until_settled(2.0)
    assert failed.snapshot().phase is SessionPhase.FAILED
    assert monitor.snapshot().phase is SessionPhase.FAILED

    packet_count = len(failed_packets)
    failed.handle_command(CommandCode.IDLE)

    assert failed.snapshot().phase is SessionPhase.IDLE
    assert failed.snapshot().failure_reason is None
    assert monitor.snapshot().phase is SessionPhase.IDLE
    assert len(failed_packets) == packet_count

    failed.handle_command(CommandCode.UNKNOWN_POKER)
    assert failed.wait_until_settled(2.0)

    assert planner.calls == 2
    assert failed.snapshot().phase is SessionPhase.FAILED
    assert failed_packets == [
        bytes.fromhex("66 03 03 77"),
        bytes.fromhex("66 03 03 77"),
    ]
    failed.stop()


def test_missing_frame_fails_without_ready():
    packets = []
    planner = ImmediatePlanner(success_result())
    controller = make_controller(
        planner,
        packets,
        frame_source=EmptyFrameSource(),
    )

    controller.handle_command(CommandCode.UNKNOWN_WHITE)

    assert controller.wait_until_settled(2.0)
    assert packets == [bytes.fromhex("66 02 02 77")]
    assert planner.calls == 0
    assert controller.snapshot().phase is SessionPhase.FAILED
    assert controller.snapshot().failure_reason == "frame_unavailable"
    controller.stop()


def test_missing_dynamic_camera_origin_fails_without_ready():
    packets = []
    result = success_result()
    result = PlanningResult(
        success=True,
        plans=result.plans,
        failure_reason=None,
        annotated_frame=result.annotated_frame,
        solution_frame=result.solution_frame,
        camera_origin_yellow_mm=None,
    )
    controller = make_controller(ImmediatePlanner(result), packets)

    controller.handle_command(CommandCode.FIXED_FOUR)
    assert controller.wait_until_settled(2.0)

    assert packets == [bytes.fromhex("66 01 01 77")]
    snapshot = controller.snapshot()
    assert snapshot.phase is SessionPhase.FAILED
    assert snapshot.failure_reason == "camera_origin_unavailable"
    controller.stop()


def test_stop_waits_for_the_single_planning_thread_to_finish():
    packets = []
    planner = ControlledPlanner()
    controller = make_controller(planner, packets)
    controller.handle_command(CommandCode.FIXED_FOUR)
    assert planner.entered.wait(1.0)

    planner.release.set()
    controller.stop()

    assert controller.snapshot().planning_active is False
    assert planner.calls == 1


def test_uart_plan_is_published_once_then_only_execution_marker_changes():
    packets = []
    planner = ImmediatePlanner(success_result())
    monitor = OfficialTaskMonitor()
    controller = make_controller(
        planner,
        packets,
        official_monitor=monitor,
    )

    controller.handle_command(CommandCode.FIXED_FOUR)
    assert controller.wait_until_settled(2.0)
    frozen = monitor.snapshot()
    assert frozen.phase is SessionPhase.READY
    assert frozen.requested_mode is PuzzleMode.FIXED_FOUR
    assert len(frozen.control_plans) == 4
    assert frozen.control_plans[0].pick_delta_mm == (-87.5, 20.0)
    assert frozen.control_plans[0].place_delta_mm == (62.5, 130.0)
    assert np.all(frozen.detection_frame == 50)
    assert np.all(frozen.solution_frame == 80)
    assert planner.calls == 1

    controller.handle_command(CommandCode.PICK_1)
    after_pick = monitor.snapshot()
    assert after_pick.active_slot == 1
    assert after_pick.active_action == "pick"
    assert after_pick.control_plans == frozen.control_plans
    assert after_pick.action_history[0].target_a4_mm == (51.0, 40.0)
    assert after_pick.action_history[0].camera_origin_yellow_mm == (
        -10.0,
        20.0,
    )
    assert after_pick.action_history[0].sent_delta_mm == (-87.5, 20.0)
    assert planner.calls == 1

    controller.handle_command(CommandCode.PLACE_1)
    after_place = monitor.snapshot()
    assert after_place.active_slot == 1
    assert after_place.active_action == "place"
    assert after_place.control_plans == frozen.control_plans
    assert after_place.action_history[1].target_a4_mm == (201.0, 150.0)
    assert planner.calls == 1
    controller.stop()


def test_uart_idle_releases_done_session_but_keeps_monitor_for_validation():
    packets = []
    planner = ImmediatePlanner(success_result(count=1))
    monitor = OfficialTaskMonitor()
    controller = make_controller(
        planner,
        packets,
        official_monitor=monitor,
    )
    controller.handle_command(CommandCode.UNKNOWN_WHITE)
    assert controller.wait_until_settled(2.0)
    controller.handle_command(CommandCode.PICK_1)
    controller.handle_command(CommandCode.PLACE_1)
    assert monitor.snapshot().phase is SessionPhase.DONE

    controller.handle_command(CommandCode.IDLE)

    assert controller.snapshot().phase is SessionPhase.IDLE
    retained = monitor.snapshot()
    assert retained.phase is SessionPhase.DONE
    assert len(retained.control_plans) == 1

    controller.handle_command(CommandCode.IDLE)
    assert monitor.snapshot().phase is SessionPhase.DONE

    controller.handle_command(CommandCode.UNKNOWN_WHITE)
    assert controller.wait_until_settled(2.0)
    assert monitor.snapshot().phase is SessionPhase.READY
    assert monitor.snapshot().action_history == ()
    controller.stop()


def test_done_task_can_verify_frozen_plan_on_latest_frame_without_replanning():
    observation = MetricPieceObservation(
        instance_id=1,
        vertices_mm=[[45.0, 35.0], [55.0, 35.0], [50.0, 50.0]],
        centroid_mm=(50.0, 40.0),
        grip_point_mm=(51.0, 40.0),
    )
    planner = ImmediatePlanner(
        success_result(
            count=1,
            active_calibration=object(),
            observations=(observation,),
        )
    )
    verifier = FakeLandingVerifier()
    monitor = OfficialTaskMonitor()
    source = SequencedFrameSource()
    controller = make_controller(
        planner,
        [],
        frame_source=source,
        official_monitor=monitor,
        landing_verifier=verifier,
    )
    controller.handle_command(CommandCode.UNKNOWN_WHITE)
    assert controller.wait_until_settled(2.0)
    controller.handle_command(CommandCode.PICK_1)
    controller.handle_command(CommandCode.PLACE_1)

    controller.handle_command(CommandCode.IDLE)
    assert controller.snapshot().phase is SessionPhase.IDLE
    assert monitor.snapshot().phase is SessionPhase.DONE

    assert controller.verify_landing() is True
    assert verifier.called.wait(1.0)

    assert planner.calls == 1
    _, kwargs = verifier.calls[0]
    assert kwargs["expected_observations"] == (observation,)
    assert kwargs["plans"] == (make_plan(1),)
    assert kwargs["mode"] is PuzzleMode.UNKNOWN_WHITE
    assert monitor.snapshot().landing_verification.failure_reason == (
        "landing_wrong_piece_count"
    )
    controller.stop()


def test_uart_idle_clears_monitor_without_cancelling_active_session():
    packets = []
    planner = ImmediatePlanner(success_result())
    monitor = OfficialTaskMonitor()
    controller = make_controller(
        planner,
        packets,
        official_monitor=monitor,
    )
    controller.handle_command(CommandCode.FIXED_FOUR)
    assert controller.wait_until_settled(2.0)
    controller.handle_command(CommandCode.PICK_1)
    assert controller.snapshot().phase is SessionPhase.EXECUTING

    controller.handle_command(CommandCode.IDLE)

    assert controller.snapshot().phase is SessionPhase.EXECUTING
    assert monitor.snapshot().phase is SessionPhase.IDLE
    assert monitor.snapshot().control_plans == ()
    controller.stop()


def test_failed_uart_plan_keeps_the_trigger_moment_detection_image():
    packets = []
    result = PlanningResult.failure(
        "wrong_piece_count",
        annotated_frame=np.full((480, 640, 3), 123, dtype=np.uint8),
    )
    monitor = OfficialTaskMonitor()
    controller = make_controller(
        ImmediatePlanner(result),
        packets,
        official_monitor=monitor,
    )

    controller.handle_command(CommandCode.UNKNOWN_WHITE)
    assert controller.wait_until_settled(2.0)

    snapshot = monitor.snapshot()
    assert snapshot.phase is SessionPhase.FAILED
    assert np.all(snapshot.detection_frame == 123)
    assert snapshot.solution_frame is None
    assert snapshot.control_plans == ()
    controller.stop()
