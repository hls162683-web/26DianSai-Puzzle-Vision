import json
from pathlib import Path

import numpy as np

from piece_vision.metric_types import PiecePlacementPlan
from piece_vision.runtime.application import (
    LiveRuntimeApplication,
    RuntimeApplication,
    build_live_application,
    main,
    write_runtime_result,
)
from piece_vision.runtime.board_frame import MotionFrame, MotionVectorTransform
from piece_vision.runtime.mock_stm32 import MockStm32
from piece_vision.runtime.mode_selection import ModeResolver
from piece_vision.runtime.offline_case import StillImageSource
from piece_vision.runtime.planner_router import PlanningResult
from piece_vision.runtime.protocol import CommandStreamParser, PuzzleMode
from piece_vision.runtime.puzzle_session import PuzzleSession, SessionPhase
from piece_vision.runtime.runtime_controller import RuntimeController


ROOT = Path(__file__).resolve().parents[1]


class ImmediatePlanner:
    def plan(self, mode, frame):
        plan = PiecePlacementPlan(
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
        return PlanningResult(
            success=True,
            plans=(plan,),
            failure_reason=None,
            annotated_frame=None,
            camera_origin_yellow_mm=(0.0, 0.0),
        )


class ForwardSink:
    def __init__(self):
        self.target = None

    def send(self, packet):
        assert self.target is not None
        self.target(packet)


def make_application():
    sink = ForwardSink()
    controller = RuntimeController(
        frame_source=StillImageSource(
            np.zeros((480, 640, 3), dtype=np.uint8)
        ),
        planner=ImmediatePlanner(),
        motion_transform=MotionVectorTransform(MotionFrame()),
        session=PuzzleSession(),
        mode_resolver=ModeResolver(),
        send_packet=sink.send,
    )
    command_parser = CommandStreamParser()

    def deliver(packet):
        for command in command_parser.feed(packet):
            controller.handle_command(command)

    mock = MockStm32(
        deliver_command_bytes=deliver,
        ack_timeout_s=0.1,
        ready_timeout_s=1.0,
        action_timeout_s=0.1,
    )
    sink.target = mock.receive_visual_bytes
    return RuntimeApplication(
        controller=controller,
        mock_stm32=mock,
        image_path=Path("fixture.jpg"),
    )


def test_application_reports_complete_protocol_loop_and_final_idle():
    application = make_application()

    try:
        result = application.run_mock(PuzzleMode.UNKNOWN_WHITE)
    finally:
        application.stop()

    assert result.success is True
    assert result.mode is PuzzleMode.UNKNOWN_WHITE
    assert result.image_path == Path("fixture.jpg")
    assert result.ack_before_ready is True
    assert result.piece_count == 1
    assert len(result.pick_responses) == 1
    assert result.pick_responses[0].delta_theta_deg == -20.0
    assert len(result.place_responses) == 1
    assert result.place_responses[0].delta_theta_deg is None
    assert result.final_phase is SessionPhase.IDLE
    assert result.failure_reason is None


def test_result_writer_preserves_decoded_values_and_raw_trace(tmp_path):
    application = make_application()
    try:
        result = application.run_mock(PuzzleMode.UNKNOWN_WHITE)
    finally:
        application.stop()

    output_path = write_runtime_result(result, tmp_path)
    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert output_path.name == "fixture_mode_02_runtime.json"
    assert payload["success"] is True
    assert payload["mode"] == "0x02"
    assert payload["piece_count"] == 1
    assert payload["ack_before_ready"] is True
    assert payload["pick_responses"][0]["delta_theta_deg"] == -20.0
    assert payload["place_responses"][0]["delta_theta_deg"] is None
    assert payload["trace"][0]["direction"] == "STM32_TX"
    assert payload["trace"][0]["packet_hex"] == "66 02 02 77"
    assert payload["final_phase"] == "idle"


def test_cli_rejects_image_mode_without_mock_stm32(tmp_path, capsys):
    status = main(
        [
            "--image",
            str(ROOT / "黑底白纸3.jpg"),
            "--mode",
            "01",
            "--output-dir",
            str(tmp_path),
        ]
    )

    assert status == 2
    assert "image_mode_requires_mock_stm32" in capsys.readouterr().err


def test_cli_returns_input_error_for_missing_image(tmp_path, capsys):
    status = main(
        [
            "--image",
            str(tmp_path / "missing.jpg"),
            "--mode",
            "01",
            "--mock-stm32",
            "--config",
            str(ROOT / "config/runtime_v1.json"),
            "--a4-corners",
            str(ROOT / "tests/fixtures/real_a4_corners.json"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )

    assert status == 2
    assert "cannot_read_input_image" in capsys.readouterr().err


def test_live_application_can_be_built_before_installation_calibration_exists():
    application = build_live_application(
        ROOT / "config/runtime_v1.json",
    )

    assert isinstance(application, LiveRuntimeApplication)
    application.stop()
