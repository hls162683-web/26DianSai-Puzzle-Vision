from pathlib import Path

import pytest

from piece_vision.runtime import application as application_module
from piece_vision.runtime.board_registration import AutomaticA4Registrar
from piece_vision.runtime.action_localizer import ActionLocalizer
from piece_vision.runtime.application import (
    LiveRuntimeApplication,
    build_live_application,
    build_parser,
    main,
)
from piece_vision.runtime.protocol import PuzzleMode
from piece_vision.runtime.puzzle_session import SessionPhase
from piece_vision.runtime.runtime_tuning import RuntimeTuningStore


class FakeCamera:
    def __init__(self, events):
        self.events = events

    def start(self):
        self.events.append("camera.start")

    def stop(self):
        self.events.append("camera.stop")


class FakeSerial:
    def __init__(self, events, *, fail_start=False):
        self.events = events
        self.fail_start = fail_start
        self.callback = None

    def start(self, callback):
        self.events.append("serial.start")
        self.callback = callback
        if self.fail_start:
            raise RuntimeError("serial_start_failed")

    def stop(self):
        self.events.append("serial.stop")


class FakeController:
    def __init__(self, events):
        self.events = events
        self.commands = []

    def handle_command(self, command):
        self.commands.append(command)

    def stop(self):
        self.events.append("controller.stop")


class FakePreview:
    def __init__(self, events):
        self.events = events

    def stop(self):
        self.events.append("preview.stop")


class FakeDashboard:
    def __init__(self, events):
        self.events = events

    def start(self):
        self.events.append("dashboard.start")

    def stop(self):
        self.events.append("dashboard.stop")


def make_live_application(events, *, serial=None):
    controller = FakeController(events)
    serial = serial or FakeSerial(events)
    return LiveRuntimeApplication(
        camera=FakeCamera(events),
        serial_transport=serial,
        controller=controller,
        preview=FakePreview(events),
        dashboard=FakeDashboard(events),
    ), controller, serial


def test_live_runtime_starts_camera_before_serial_and_dashboard():
    events = []
    application, controller, serial = make_live_application(events)

    application.start()

    assert events == [
        "camera.start",
        "serial.start",
        "dashboard.start",
    ]
    assert serial.callback == controller.handle_command
    application.stop()


def test_live_runtime_stop_is_idempotent_and_reverses_services():
    events = []
    application, _, _ = make_live_application(events)
    application.start()

    application.stop()
    application.stop()

    assert events == [
        "camera.start",
        "serial.start",
        "dashboard.start",
        "dashboard.stop",
        "serial.stop",
        "preview.stop",
        "controller.stop",
        "camera.stop",
    ]


def test_partial_start_failure_stops_every_owned_service():
    events = []
    serial = FakeSerial(events, fail_start=True)
    application, _, _ = make_live_application(events, serial=serial)

    try:
        application.start()
    except RuntimeError as error:
        assert str(error) == "serial_start_failed"
    else:
        raise AssertionError("start failure must be propagated")

    assert events == [
        "camera.start",
        "serial.start",
        "dashboard.stop",
        "serial.stop",
        "preview.stop",
        "controller.stop",
        "camera.stop",
    ]


def test_camera_cli_does_not_require_offline_mode_argument():
    args = build_parser().parse_args(["--camera"])

    assert args.camera is True
    assert args.mode is None


def test_camera_cli_runs_live_application_until_keyboard_interrupt(
    monkeypatch,
    capsys,
):
    events = []

    class FakeLive:
        def start(self):
            events.append("start")

        def run_forever(self):
            events.append("run_forever")
            raise KeyboardInterrupt

        def stop(self):
            events.append("stop")

    def fake_builder(config_path):
        assert config_path == Path("config/runtime_v1.json")
        return FakeLive()

    monkeypatch.setattr(
        application_module,
        "build_live_application",
        fake_builder,
    )

    assert main(["--camera"]) == 0
    assert events == ["start", "run_forever", "stop"]
    assert "http://10.206.116.221:5000" in capsys.readouterr().out


def test_no_argument_cli_runs_camera_with_default_config(
    monkeypatch,
):
    events = []
    built_paths = []

    class FakeLive:
        def start(self):
            events.append("start")

        def run_forever(self):
            events.append("run_forever")
            raise KeyboardInterrupt

        def stop(self):
            events.append("stop")

    def fake_builder(config_path):
        built_paths.append(config_path)
        return FakeLive()

    monkeypatch.setattr(
        application_module,
        "build_live_application",
        fake_builder,
    )

    assert main([]) == 0
    assert built_paths == [Path("config/runtime_v1.json")]
    assert events == ["start", "run_forever", "stop"]


def test_request_stop_unblocks_run_forever_and_stop_remains_idempotent():
    events = []
    application, _, _ = make_live_application(events)
    application.start()

    application.request_stop()
    application.run_forever()
    application.stop()
    application.stop()

    assert events == [
        "camera.start",
        "serial.start",
        "dashboard.start",
        "dashboard.stop",
        "serial.stop",
        "preview.stop",
        "controller.stop",
        "camera.stop",
    ]


def test_sigterm_requests_normal_shutdown_and_restores_previous_handler(
    monkeypatch,
):
    events = []
    handlers = []
    previous_handler = object()
    active_handler = None

    class FakeLive:
        def start(self):
            events.append("start")

        def run_forever(self):
            events.append("run_forever")
            assert active_handler is not None
            active_handler(application_module.signal.SIGTERM, None)

        def request_stop(self):
            events.append("request_stop")

        def stop(self):
            events.append("stop")

    def fake_builder(config_path):
        return FakeLive()

    def fake_getsignal(signum):
        assert signum == application_module.signal.SIGTERM
        return previous_handler

    def fake_signal(signum, handler):
        nonlocal active_handler
        assert signum == application_module.signal.SIGTERM
        handlers.append(handler)
        active_handler = handler

    monkeypatch.setattr(
        application_module,
        "build_live_application",
        fake_builder,
    )
    monkeypatch.setattr(application_module.signal, "getsignal", fake_getsignal)
    monkeypatch.setattr(application_module.signal, "signal", fake_signal)

    assert main([]) == 0
    assert events == ["start", "run_forever", "request_stop", "stop"]
    assert len(handlers) == 2
    assert callable(handlers[0])
    assert handlers[1] is previous_handler


def test_sigterm_handler_is_restored_even_when_resource_stop_raises(
    monkeypatch,
):
    handlers = []
    previous_handler = object()

    class FakeLive:
        def start(self):
            pass

        def run_forever(self):
            raise KeyboardInterrupt

        def request_stop(self):
            pass

        def stop(self):
            raise RuntimeError("synthetic_stop_failure")

    monkeypatch.setattr(
        application_module,
        "build_live_application",
        lambda config_path: FakeLive(),
    )
    monkeypatch.setattr(
        application_module.signal,
        "getsignal",
        lambda signum: previous_handler,
    )
    monkeypatch.setattr(
        application_module.signal,
        "signal",
        lambda signum, handler: handlers.append(handler),
    )

    with pytest.raises(RuntimeError, match="synthetic_stop_failure"):
        main([])

    assert len(handlers) == 2
    assert callable(handlers[0])
    assert handlers[1] is previous_handler


def test_live_builder_shares_official_monitor_and_camera_with_dashboard(
    monkeypatch,
):
    captured = {}

    class RecordingDashboard:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def start(self):
            pass

        def stop(self):
            pass

    monkeypatch.setattr(
        application_module,
        "WebDashboard",
        RecordingDashboard,
    )

    application = build_live_application(
        Path("config/runtime_v1.json"),
    )

    assert captured["official_monitor"] is (
        application._controller._official_monitor
    )
    assert captured["live_frame_source"] is application._camera
    tuning_store = captured["runtime_tuning_store"]
    assert isinstance(tuning_store, RuntimeTuningStore)
    planner = application._controller._planner._planner
    assert tuple(
        planner._fixed_template_pose_corrections_provider()
    ) == tuning_store.snapshot().corrections
    session = application._controller._session
    session.request_mode(PuzzleMode.FIXED_FOUR, PuzzleMode.FIXED_FOUR)
    session.fail_planning("synthetic_failure")
    assert application._controller.snapshot().phase is SessionPhase.FAILED

    captured["on_idle_requested"]()

    assert application._controller.snapshot().phase is SessionPhase.IDLE
    assert isinstance(
        planner._registrar,
        AutomaticA4Registrar,
    )
    assert isinstance(
        application._controller._action_localizer,
        ActionLocalizer,
    )
    application.stop()
