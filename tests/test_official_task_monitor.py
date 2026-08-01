import numpy as np

from piece_vision.runtime.board_frame import ControlMovePlan
from piece_vision.runtime.official_task_monitor import (
    ActionExecutionDiagnostic,
    OfficialTaskMonitor,
)
from piece_vision.runtime.landing_verifier import LandingVerificationResult
from piece_vision.runtime.protocol import CommandCode, PuzzleMode
from piece_vision.runtime.puzzle_session import PuzzleSession, SessionPhase


def make_control_plan() -> ControlMovePlan:
    return ControlMovePlan(
        instance_id=3,
        template_id=2,
        pick_delta_mm=(-54.0, 82.5),
        place_delta_mm=(63.0, 121.0),
        delta_theta_deg=-37.5,
    )


def test_published_plan_is_a_frozen_copy_of_the_uart_solution():
    monitor = OfficialTaskMonitor()
    detection = np.full((4, 5, 3), 40, dtype=np.uint8)
    solution = np.full((6, 7, 3), 90, dtype=np.uint8)

    monitor.begin(PuzzleMode.FIXED_FOUR, PuzzleMode.FIXED_FOUR)
    monitor.publish_plan(
        detection_frame=detection,
        solution_frame=solution,
        control_plans=(make_control_plan(),),
    )
    detection[:] = 0
    solution[:] = 0

    snapshot = monitor.snapshot()
    assert snapshot.generation == 1
    assert snapshot.phase is SessionPhase.READY
    assert snapshot.requested_mode is PuzzleMode.FIXED_FOUR
    assert snapshot.effective_mode is PuzzleMode.FIXED_FOUR
    assert snapshot.control_plans == (make_control_plan(),)
    assert np.all(snapshot.detection_frame == 40)
    assert np.all(snapshot.solution_frame == 90)

    snapshot.detection_frame[:] = 1
    assert np.all(monitor.snapshot().detection_frame == 40)


def test_session_updates_only_execution_marker_without_changing_plan():
    monitor = OfficialTaskMonitor()
    monitor.begin(PuzzleMode.UNKNOWN_WHITE, PuzzleMode.UNKNOWN_WHITE)
    monitor.publish_plan(
        detection_frame=np.full((2, 2, 3), 12, dtype=np.uint8),
        solution_frame=np.full((2, 2, 3), 34, dtype=np.uint8),
        control_plans=(make_control_plan(),),
    )
    session = PuzzleSession()
    request = session.request_mode(
        PuzzleMode.UNKNOWN_WHITE,
        PuzzleMode.UNKNOWN_WHITE,
    )
    assert request is not None
    session.install_plans((make_control_plan(),))

    session.handle_action(CommandCode.PICK_1)
    monitor.update_session(session.snapshot())
    after_pick = monitor.snapshot()
    assert after_pick.phase is SessionPhase.EXECUTING
    assert after_pick.active_slot == 1
    assert after_pick.active_action == "pick"
    assert after_pick.last_command is CommandCode.PICK_1

    session.handle_action(CommandCode.PLACE_1)
    monitor.update_session(session.snapshot())
    after_place = monitor.snapshot()
    assert after_place.phase is SessionPhase.DONE
    assert after_place.active_slot == 1
    assert after_place.active_action == "place"
    assert after_place.control_plans == (make_control_plan(),)
    assert np.all(after_place.detection_frame == 12)
    assert np.all(after_place.solution_frame == 34)


def test_idle_clears_the_official_task_and_advances_generation():
    monitor = OfficialTaskMonitor()
    monitor.begin(PuzzleMode.UNKNOWN_WHITE, PuzzleMode.UNKNOWN_WHITE)
    monitor.publish_failure()

    monitor.clear()

    snapshot = monitor.snapshot()
    assert snapshot.generation == 2
    assert snapshot.phase is SessionPhase.IDLE
    assert snapshot.requested_mode is None
    assert snapshot.effective_mode is None
    assert snapshot.control_plans == ()
    assert snapshot.detection_frame is None
    assert snapshot.solution_frame is None
    assert snapshot.active_slot is None
    assert snapshot.active_action is None
    assert snapshot.last_command is None
    assert snapshot.action_localization is None


def test_action_localization_diagnostic_is_frozen_and_replaced_per_action():
    monitor = OfficialTaskMonitor()
    monitor.begin(PuzzleMode.UNKNOWN_WHITE, PuzzleMode.UNKNOWN_WHITE)
    monitor.publish_plan(
        detection_frame=None,
        solution_frame=None,
        control_plans=(make_control_plan(),),
    )
    dynamic = ActionExecutionDiagnostic(
        method="dynamic",
        command=CommandCode.PLACE_1,
        frame_id=42,
        translation_px=(8.0, -3.0),
        camera_origin_yellow_mm=(-4.5, 101.0),
        sent_delta_mm=(62.0, 18.0),
        elapsed_ms=23.5,
        failure_reason=None,
    )

    monitor.publish_action_diagnostic(dynamic)

    assert monitor.snapshot().action_localization == dynamic
    assert monitor.snapshot().action_history == (dynamic,)


def test_failed_solution_can_keep_the_trigger_moment_detection_image():
    monitor = OfficialTaskMonitor()
    detection = np.full((3, 4, 3), 77, dtype=np.uint8)
    monitor.begin(PuzzleMode.UNKNOWN_WHITE, PuzzleMode.UNKNOWN_WHITE)

    monitor.publish_failure(detection_frame=detection)
    detection[:] = 0

    snapshot = monitor.snapshot()
    assert snapshot.phase is SessionPhase.FAILED
    assert np.all(snapshot.detection_frame == 77)
    assert snapshot.solution_frame is None
    assert snapshot.control_plans == ()


def test_landing_result_updates_done_snapshot_and_image_generation():
    monitor = OfficialTaskMonitor()
    monitor.begin(PuzzleMode.UNKNOWN_WHITE, PuzzleMode.UNKNOWN_WHITE)
    monitor.publish_plan(
        detection_frame=None,
        solution_frame=None,
        control_plans=(make_control_plan(),),
    )
    session = PuzzleSession()
    session.request_mode(PuzzleMode.UNKNOWN_WHITE, PuzzleMode.UNKNOWN_WHITE)
    session.install_plans((make_control_plan(),))
    session.handle_action(CommandCode.PICK_1)
    session.handle_action(CommandCode.PLACE_1)
    monitor.update_session(session.snapshot())
    result = LandingVerificationResult(
        success=False,
        failure_reason="landing_wrong_piece_count",
        pieces=(),
        total_overlap_area_mm2=0.0,
        expected_polygons_mm=(),
        actual_polygons_mm=(),
    )

    monitor.publish_landing_verification(result)

    snapshot = monitor.snapshot()
    assert snapshot.phase is SessionPhase.DONE
    assert snapshot.generation == 2
    assert snapshot.landing_verification is result
