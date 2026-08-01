"""Dependency composition and CLI for the modular puzzle runtime."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from piece_vision.calibration_io import load_coordinate_calibration
from piece_vision.coordinate_mapper import CoordinateMapper
from piece_vision.detector import PieceDetector
from piece_vision.fixed_puzzle_solver import FixedPuzzleSolver
from piece_vision.geometric_solver import GeometricPuzzleSolver
from piece_vision.poker_puzzle_solver import PokerPuzzleSolver
from piece_vision.runtime.board_frame import MotionVectorTransform
from piece_vision.runtime.board_registration import AutomaticA4Registrar
from piece_vision.runtime.action_localizer import ActionLocalizer
from piece_vision.runtime.landing_verifier import LandingVerifier
from piece_vision.runtime.camera_stream import LatestFrameCamera
from piece_vision.runtime.mock_stm32 import (
    MockRunResult,
    MockStm32,
    ProtocolTraceEntry,
    TraceDirection,
)
from piece_vision.runtime.mode_selection import ModeResolver
from piece_vision.runtime.official_task_monitor import OfficialTaskMonitor
from piece_vision.runtime.offline_case import OfflineCaseLoader
from piece_vision.runtime.planner_router import PlannerRouter
from piece_vision.runtime.preview_controller import PreviewController
from piece_vision.runtime.protocol import (
    CommandCode,
    CommandStreamParser,
    PuzzleMode,
    VisionMessageKind,
    VisionResponse,
)
from piece_vision.runtime.puzzle_session import PuzzleSession, SessionPhase
from piece_vision.runtime.runtime_config import load_runtime_settings
from piece_vision.runtime.runtime_controller import RuntimeController
from piece_vision.runtime.runtime_tuning import RuntimeTuningStore
from piece_vision.runtime.serial_transport import SerialTransport
from piece_vision.runtime.web_dashboard import WebDashboard


@dataclass(frozen=True)
class RuntimeRunResult:
    success: bool
    mode: PuzzleMode
    image_path: Path | None
    piece_count: int | None
    ack_before_ready: bool
    pick_responses: tuple[VisionResponse, ...]
    place_responses: tuple[VisionResponse, ...]
    trace: tuple[ProtocolTraceEntry, ...]
    final_phase: SessionPhase
    failure_reason: str | None
    elapsed_s: float


class RuntimeApplication:
    """Own one controller/mock pair and expose a single complete run."""

    def __init__(
        self,
        *,
        controller: RuntimeController,
        mock_stm32: MockStm32,
        image_path: Path | None,
    ) -> None:
        self._controller = controller
        self._mock_stm32 = mock_stm32
        self._image_path = image_path

    def run_mock(self, mode: PuzzleMode) -> RuntimeRunResult:
        mock_result = self._mock_stm32.run(mode)
        snapshot = self._controller.snapshot()
        pick_responses = tuple(
            response
            for response in mock_result.responses
            if response.kind is VisionMessageKind.PICK
        )
        place_responses = tuple(
            response
            for response in mock_result.responses
            if response.kind is VisionMessageKind.PLACE
        )
        ack_before_ready = self._ack_before_ready(mock_result)
        success = (
            mock_result.success
            and snapshot.phase is SessionPhase.IDLE
            and ack_before_ready
        )
        return RuntimeRunResult(
            success=success,
            mode=mode,
            image_path=self._image_path,
            piece_count=mock_result.piece_count,
            ack_before_ready=ack_before_ready,
            pick_responses=pick_responses,
            place_responses=place_responses,
            trace=mock_result.trace,
            final_phase=snapshot.phase,
            failure_reason=(
                None
                if success
                else snapshot.failure_reason or mock_result.failure_reason
            ),
            elapsed_s=mock_result.elapsed_s,
        )

    @staticmethod
    def _ack_before_ready(result: MockRunResult) -> bool:
        ack_sequence = next(
            (
                item.sequence
                for item in result.trace
                if item.direction is TraceDirection.VISION_TX
                and item.packet[1] == int(result.mode)
            ),
            None,
        )
        ready_sequence = next(
            (
                item.sequence
                for item in result.trace
                if item.direction is TraceDirection.VISION_TX
                and item.packet[1] == 0x99
            ),
            None,
        )
        return (
            ack_sequence is not None
            and ready_sequence is not None
            and ack_sequence < ready_sequence
        )

    def stop(self) -> None:
        self._controller.stop()


class LiveRuntimeApplication:
    """Own and sequence the real Raspberry Pi runtime services."""

    def __init__(
        self,
        *,
        camera,
        serial_transport,
        controller,
        preview,
        dashboard,
    ) -> None:
        self._camera = camera
        self._serial_transport = serial_transport
        self._controller = controller
        self._preview = preview
        self._dashboard = dashboard
        self._stop_event = threading.Event()
        self._lifecycle_lock = threading.Lock()
        self._started = False
        self._stopped = False

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._started:
                return
            if self._stopped:
                raise RuntimeError("live_runtime_already_stopped")
            self._started = True
        try:
            self._camera.start()
            self._serial_transport.start(
                self._controller.handle_command
            )
            self._dashboard.start()
        except Exception:
            self.stop()
            raise

    def run_forever(self) -> None:
        while not self._stop_event.wait(1.0):
            pass

    def request_stop(self) -> None:
        self._stop_event.set()

    def stop(self) -> None:
        with self._lifecycle_lock:
            if self._stopped:
                return
            self._stopped = True
            self._stop_event.set()
        self._dashboard.stop()
        self._serial_transport.stop()
        self._preview.stop()
        self._controller.stop()
        self._camera.stop()


class _SerializedPlanner:
    """Prevent simultaneous web and UART planning on the Raspberry Pi."""

    def __init__(self, planner: PlannerRouter) -> None:
        self._planner = planner
        self._lock = threading.Lock()

    def plan(self, mode: PuzzleMode, frame, *, registration=None):
        with self._lock:
            return self._planner.plan(
                mode,
                frame,
                registration=registration,
            )

    def register_frame(self, frame):
        with self._lock:
            return self._planner.register_frame(frame)

    def lock_registration(self, frame):
        with self._lock:
            return self._planner.lock_registration(frame)

    def lock_registration_corners(self, frame, corners_px, yellow_line_px=None):
        with self._lock:
            return self._planner.lock_registration_corners(
                frame,
                corners_px,
                yellow_line_px=yellow_line_px,
            )

    def unlock_registration(self):
        with self._lock:
            return self._planner.unlock_registration()

    def registration_lock_status(self):
        with self._lock:
            return self._planner.registration_lock_status()


class _VisualForwardSink:
    def __init__(self) -> None:
        self.target = None

    def send(self, packet: bytes) -> None:
        if self.target is None:
            raise RuntimeError("visual_sink_target_unavailable")
        self.target(packet)


def build_image_application(
    *,
    image_path: str | Path,
    corners_path: str | Path,
    config_path: str | Path,
) -> RuntimeApplication:
    settings = load_runtime_settings(config_path)
    offline_case = OfflineCaseLoader().load(image_path, corners_path)
    planner = PlannerRouter(
        detector=PieceDetector(),
        mapper=CoordinateMapper(),
        fixed_solver=FixedPuzzleSolver(),
        geometric_solver=GeometricPuzzleSolver(),
        poker_solver=PokerPuzzleSolver(),
        detection_params=settings.detection_params,
        calibration=offline_case.calibration,
        fixed_target=settings.target,
        fixed_match_params=settings.match_params,
        geometric_target=settings.geometric_target,
        geometric_params=settings.geometric_params,
        poker_target=settings.poker_target,
        poker_params=settings.poker_params,
        yellow_origin_x_a4_mm=(
            settings.motion_frame.yellow_origin_x_a4_mm
        ),
    )
    sink = _VisualForwardSink()
    controller = RuntimeController(
        frame_source=offline_case.source,
        planner=planner,
        motion_transform=MotionVectorTransform(settings.motion_frame),
        session=PuzzleSession(),
        mode_resolver=ModeResolver(),
        send_packet=sink.send,
    )
    command_parser = CommandStreamParser()

    def deliver_command_bytes(packet: bytes) -> None:
        for command in command_parser.feed(packet):
            controller.handle_command(command)

    mock = MockStm32(
        deliver_command_bytes=deliver_command_bytes,
        ack_timeout_s=1.0,
        ready_timeout_s=15.0,
        action_timeout_s=1.0,
    )
    sink.target = mock.receive_visual_bytes
    return RuntimeApplication(
        controller=controller,
        mock_stm32=mock,
        image_path=Path(image_path),
    )


def build_live_application(
    config_path: str | Path,
) -> LiveRuntimeApplication:
    settings = load_runtime_settings(config_path)
    try:
        calibration = load_coordinate_calibration(
            settings.intrinsics_path,
            settings.plane_mapping_path,
        )
    except ValueError:
        calibration = None

    camera = LatestFrameCamera(settings.camera)
    runtime_tuning_store = RuntimeTuningStore(
        config_path=config_path,
        initial_corrections=settings.fixed_template_pose_corrections,
    )
    planner = _SerializedPlanner(
        PlannerRouter(
            detector=PieceDetector(),
            mapper=CoordinateMapper(),
            fixed_solver=FixedPuzzleSolver(),
            geometric_solver=GeometricPuzzleSolver(),
            poker_solver=PokerPuzzleSolver(),
            detection_params=settings.detection_params,
            calibration=calibration,
            fixed_target=settings.target,
            fixed_match_params=settings.match_params,
            fixed_template_pose_corrections_provider=lambda: (
                runtime_tuning_store.snapshot().corrections
            ),
            geometric_target=settings.geometric_target,
            geometric_params=settings.geometric_params,
            poker_target=settings.poker_target,
            poker_params=settings.poker_params,
            registrar=AutomaticA4Registrar(),
            yellow_origin_x_a4_mm=(
                settings.motion_frame.yellow_origin_x_a4_mm
            ),
        )
    )
    motion_transform = MotionVectorTransform(settings.motion_frame)
    serial_transport = SerialTransport(settings.serial)
    official_monitor = OfficialTaskMonitor()
    controller = RuntimeController(
        frame_source=camera,
        planner=planner,
        motion_transform=motion_transform,
        session=PuzzleSession(),
        mode_resolver=ModeResolver(),
        send_packet=serial_transport.send,
        official_monitor=official_monitor,
        action_localizer=ActionLocalizer(),
        landing_verifier=LandingVerifier(
            detector=PieceDetector(),
            mapper=CoordinateMapper(),
            detection_params=settings.detection_params,
        ),
    )
    preview = PreviewController(
        frame_source=camera,
        planner=planner,
        motion_transform=motion_transform,
    )
    dashboard = WebDashboard(
        preview=preview,
        settings=settings.web,
        official_monitor=official_monitor,
        live_frame_source=camera,
        on_idle_requested=lambda: controller.handle_command(
            CommandCode.IDLE
        ),
        runtime_tuning_store=runtime_tuning_store,
    )
    return LiveRuntimeApplication(
        camera=camera,
        serial_transport=serial_transport,
        controller=controller,
        preview=preview,
        dashboard=dashboard,
    )


def _hex(packet: bytes) -> str:
    return packet.hex(" ").upper()


def _response_payload(response: VisionResponse) -> dict[str, object]:
    return {
        "kind": response.kind.value,
        "message_type": f"0x{response.message_type:02X}",
        "piece_count": response.piece_count,
        "delta_xy_mm": (
            list(response.delta_xy_mm)
            if response.delta_xy_mm is not None
            else None
        ),
        "delta_theta_deg": response.delta_theta_deg,
        "packet_hex": _hex(response.raw_packet),
    }


def _result_payload(result: RuntimeRunResult) -> dict[str, object]:
    return {
        "success": result.success,
        "mode": f"0x{int(result.mode):02X}",
        "image_path": (
            str(result.image_path) if result.image_path is not None else None
        ),
        "ack_before_ready": result.ack_before_ready,
        "piece_count": result.piece_count,
        "pick_responses": [
            _response_payload(response)
            for response in result.pick_responses
        ],
        "place_responses": [
            _response_payload(response)
            for response in result.place_responses
        ],
        "trace": [
            {
                "sequence": item.sequence,
                "direction": item.direction.value,
                "packet_hex": _hex(item.packet),
                "monotonic_s": item.monotonic_s,
            }
            for item in result.trace
        ],
        "final_phase": result.final_phase.value,
        "failure_reason": result.failure_reason,
        "elapsed_s": result.elapsed_s,
    }


def write_runtime_result(
    result: RuntimeRunResult,
    output_dir: str | Path,
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    stem = result.image_path.stem if result.image_path is not None else "camera"
    result_path = (
        output_path
        / f"{stem}_mode_{int(result.mode):02X}_runtime.json"
    )
    try:
        with result_path.open("w", encoding="utf-8") as stream:
            json.dump(
                _result_payload(result),
                stream,
                ensure_ascii=False,
                indent=2,
            )
            stream.write("\n")
    except OSError as error:
        raise ValueError(f"{result_path}:write_failed") from error
    return result_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the modular 2026 E-problem puzzle vision node."
    )
    source = parser.add_mutually_exclusive_group(required=False)
    source.add_argument("--image", type=Path)
    source.add_argument("--camera", action="store_true")
    parser.add_argument("--mode", choices=("01", "02", "03"))
    parser.add_argument("--mock-stm32", action="store_true")
    parser.add_argument(
        "--a4-corners",
        type=Path,
        default=Path("tests/fixtures/real_a4_corners.json"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/runtime_v1.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/runtime_sim"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.camera or args.image is None:
        try:
            application = build_live_application(args.config)
        except ValueError as error:
            print(f"runtime: {error}", file=sys.stderr)
            return 2
        previous_sigterm = signal.getsignal(signal.SIGTERM)

        def handle_sigterm(signum, frame):
            application.request_stop()

        try:
            signal.signal(signal.SIGTERM, handle_sigterm)
            application.start()
            print("runtime: monitor=http://10.206.116.221:5000")
            try:
                application.run_forever()
            except KeyboardInterrupt:
                pass
        except (RuntimeError, OSError) as error:
            print(f"runtime: {error}", file=sys.stderr)
            return 2
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm)
            application.stop()
        return 0

    if args.mode is None:
        print("runtime: image_mode_requires_mode", file=sys.stderr)
        return 2
    mode = PuzzleMode(int(args.mode, 16))
    if args.image is not None and not args.mock_stm32:
        print("runtime: image_mode_requires_mock_stm32", file=sys.stderr)
        return 2

    try:
        application = build_image_application(
            image_path=args.image,
            corners_path=args.a4_corners,
            config_path=args.config,
        )
    except ValueError as error:
        print(f"runtime: {error}", file=sys.stderr)
        return 2

    try:
        result = application.run_mock(mode)
    finally:
        application.stop()

    try:
        result_path = write_runtime_result(result, args.output_dir)
    except ValueError as error:
        print(f"runtime: {error}", file=sys.stderr)
        return 2

    for entry in result.trace:
        print(f"{entry.direction.value} {_hex(entry.packet)}")
    print(
        f"RESULT success={result.success} mode=0x{int(mode):02X} "
        f"pieces={result.piece_count} phase={result.final_phase.value} "
        f"failure={result.failure_reason} json={result_path}"
    )
    return 0 if result.success else 3
