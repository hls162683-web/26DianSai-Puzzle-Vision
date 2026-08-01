# Puzzle Runtime Protocol V1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build one modular Raspberry Pi B5 process that connects the real camera, web dashboard, real STM32 UART, and the existing fixed-four-piece vision pipeline using the approved request/response protocol.

**Architecture:** Keep byte encoding, board-frame translation, session state, planning, camera capture, UART transport, web presentation, and application orchestration in separate modules under `piece_vision/runtime/`. The official mode command freezes one latest high-position frame and runs `PieceDetector -> CoordinateMapper -> FixedPuzzleSolver -> BoardFrameTransform` once; later PICK and PLACE commands read the cached plans without re-detection.

**Tech Stack:** Python 3.10, NumPy, OpenCV 4, pytest, pyserial, Flask, V4L2/MJPG, Raspberry Pi `/dev/video0`, UART `/dev/ttyAMA10`.

## Global Constraints

- Execute this plan in an isolated worktree created with `superpowers:using-git-worktrees`.
- Preserve all existing `piece_vision` public APIs and make no geometry changes to `PieceDetector`, `CoordinateMapper`, `FixedTemplateMatcher`, or `FixedPuzzleSolver`.
- Camera defaults are `/dev/video0`, OpenCV V4L2, MJPG, `640 x 480`, requested `60 FPS`, and buffer size `1`.
- UART defaults are `/dev/ttyAMA10`, `115200`, `8N1`, read timeout `0.01 s`, nonblocking write timeout, and reconnect delay `0.5 s`.
- Web defaults are `0.0.0.0:5000`, MJPEG quality `60`, and approximately `30 ms` frame publication interval.
- Vision geometry uses `frame_id="a4_landscape_top_left_mm"`, X right, Y down, `297 x 210 mm`.
- Wire geometry uses `frame_id="a4_yellow_top_mm"` with origin at the yellow-line center intersecting the A4 top edge; X right and Y down.
- Wire X, Y, and angle are all signed big-endian two's-complement `int16`; coordinates use `0.1 mm` and angle uses `0.1 deg`.
- The vision angle is relative `delta_theta`, clockwise-positive, normalized to `[-180 deg, 180 deg)`.
- V1 implements real planning only for mode `0x01`; modes `0x02/0x03` remain silent and expose `mode_not_implemented` on the dashboard.
- There is no error response packet. Invalid frames, invalid command order, and all planning failures are silent on UART and visible in logs/dashboard.
- `0x00` clears the official session and does not receive an acknowledgement.
- STM32 may send a mode command only after the mechanism is at its repeatable
  center, XY encoders are zeroed, the camera is at the highest pose, and no
  piece is held.
- The vision process sends no periodic coordinate packets; one valid request produces at most one response.
- Formal tests use `/usr/bin/python3 -m pytest`.

---

## File Structure

Create these focused runtime modules:

```text
piece_vision/runtime/
├── __init__.py
├── protocol.py
├── board_frame.py
├── puzzle_session.py
├── planner_router.py
├── camera_stream.py
├── serial_transport.py
├── mode_selection.py
├── web_dashboard.py
├── runtime_config.py
└── application.py
```

Create these entry, configuration, dependency, test, and operator files:

```text
config/runtime_v1.json
requirements-rpi.txt
run_vision.py
tools/mock_stm32.py
docs/runtime_b5.md
tests/test_runtime_protocol.py
tests/test_board_frame.py
tests/test_puzzle_session.py
tests/test_planner_router.py
tests/test_camera_stream.py
tests/test_serial_transport.py
tests/test_mode_selection.py
tests/test_web_dashboard.py
tests/test_runtime_config.py
tests/test_runtime_application.py
tests/test_runtime_integration.py
```

Do not copy or import task logic from `qlf_TransPort/main.py` or the old laser protocol under `My_DianSai/test/`. Reuse only the proven V4L2/latest-frame and Flask/MJPEG implementation ideas.

---

### Task 1: Pure Wire Protocol Codec

**Files:**
- Create: `piece_vision/runtime/__init__.py`
- Create: `piece_vision/runtime/protocol.py`
- Create: `tests/test_runtime_protocol.py`

**Interfaces:**
- Consumes: `tuple[float, float]` yellow-top millimeter coordinates and float relative degrees.
- Produces:
  - `CommandCode(IntEnum)`
  - `PuzzleMode(IntEnum)`
  - `CommandStreamParser.feed(chunk: bytes) -> list[CommandCode]`
  - `pack_mode_ready(requested_mode: PuzzleMode) -> bytes`
  - `pack_pick(pick_xy_mm: tuple[float, float]) -> bytes`
  - `pack_place(place_xy_mm: tuple[float, float], delta_theta_deg: float) -> bytes`
  - `pack_all_done() -> bytes`

- [ ] **Step 1: Write failing protocol tests**

```python
from piece_vision.runtime.protocol import (
    CommandCode,
    CommandStreamParser,
    PuzzleMode,
    pack_all_done,
    pack_mode_ready,
    pack_pick,
    pack_place,
)


def test_parser_recovers_commands_from_noise_fragmentation_and_concatenation():
    parser = CommandStreamParser()
    assert parser.feed(b"\x00\x66\x01") == []
    assert parser.feed(b"\x01\x77\x66\x10\x10\x77") == [
        CommandCode.FIXED_FOUR,
        CommandCode.REQUEST_PICK,
    ]


def test_parser_silently_drops_bad_checksum_and_bad_tail():
    parser = CommandStreamParser()
    assert parser.feed(
        bytes.fromhex("66 01 02 77 66 10 10 00")
    ) == []


def test_pack_exact_approved_frames():
    assert pack_mode_ready(PuzzleMode.FIXED_FOUR) == bytes.fromhex(
        "66 01 01 77"
    )
    assert pack_pick((-80.0, 70.0)) == bytes.fromhex(
        "66 10 FC E0 02 BC AA 77"
    )
    assert pack_place((70.0, 120.0), 90.0) == bytes.fromhex(
        "66 11 02 BC 04 B0 03 84 0A 77"
    )
    assert pack_all_done() == bytes.fromhex("66 12 12 77")


def test_pack_place_encodes_negative_angle_as_signed_big_endian():
    packet = pack_place((50.0, 100.0), -35.2)
    assert packet[6:8] == bytes.fromhex("FE A0")
```

Add parametrized boundary tests for X `-148.5/+148.5 mm`, Y `0/+210 mm`,
`-180 deg`, the excluded `+180 deg`, NaN, infinity, out-of-board coordinates,
and wrong tuple lengths. Every invalid pack input must raise `ValueError`.

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```bash
/usr/bin/python3 -m pytest tests/test_runtime_protocol.py -q
```

Expected: collection fails because `piece_vision.runtime.protocol` does not
exist.

- [ ] **Step 3: Implement the minimal pure codec**

Use these exact enum values and checksum/quantization rules:

```python
from enum import IntEnum


class CommandCode(IntEnum):
    IDLE = 0x00
    FIXED_FOUR = 0x01
    UNKNOWN_WHITE = 0x02
    UNKNOWN_POKER = 0x03
    REQUEST_PICK = 0x10
    REQUEST_PLACE = 0x11


class PuzzleMode(IntEnum):
    FIXED_FOUR = 0x01
    UNKNOWN_WHITE = 0x02
    UNKNOWN_POKER = 0x03


def checksum(data: bytes) -> int:
    return sum(data) & 0xFF


def _i16_tenth_mm(value_mm: float, *, axis: str) -> int:
    value = float(value_mm)
    lower, upper = (
        (-148.5, 148.5) if axis == "x" else (0.0, 210.0)
    )
    if not lower <= value <= upper:
        raise ValueError(f"{axis}_mm_out_of_range")
    raw = int(round(value * 10.0))
    raw_lower, raw_upper = (
        (-1485, 1485) if axis == "x" else (0, 2100)
    )
    if not raw_lower <= raw <= raw_upper:
        raise ValueError(f"{axis}_mm_out_of_range")
    return raw


def _i16_tenth_deg(value_deg: float) -> int:
    value = float(value_deg)
    if not -180.0 <= value < 180.0:
        raise ValueError("delta_theta_deg_out_of_range")
    raw = int(round(value * 10.0))
    if not -1800 <= raw < 1800:
        raise ValueError("delta_theta_deg_out_of_range")
    return raw
```

`CommandStreamParser` keeps a private `bytearray`, searches for `0x66`, reads
exactly four bytes, validates tail/checksum/known command, emits a command, and
continues parsing concatenated frames. A bad candidate drops its first byte
before resynchronizing.

PICK and PLACE packers must validate finite values before converting and use
`int.to_bytes(2, "big", signed=True)` for X, Y, and angle. Build the checksum
from the message type plus payload only.

- [ ] **Step 4: Run focused tests and the existing suite**

Run:

```bash
/usr/bin/python3 -m pytest tests/test_runtime_protocol.py -q
/usr/bin/python3 -m pytest -q
```

Expected: all tests pass.

- [ ] **Step 5: Commit the protocol layer**

```bash
git add piece_vision/runtime/__init__.py \
  piece_vision/runtime/protocol.py \
  tests/test_runtime_protocol.py
git commit -m "feat: add puzzle wire protocol codec"
```

---

### Task 2: A4-to-Yellow-Top Board Frame Transform

**Files:**
- Create: `piece_vision/runtime/board_frame.py`
- Create: `tests/test_board_frame.py`

**Interfaces:**
- Consumes: existing `PiecePlacementPlan` in
  `a4_landscape_top_left_mm`.
- Produces:
  - `YellowTopFrame(yellow_origin_x_a4_mm: float = 148.5)`
  - `ControlMovePlan`
  - `BoardFrameTransform.transform_plan(plan: PiecePlacementPlan) -> ControlMovePlan`
  - `BoardFrameTransform.transform_plans(plans: Sequence[PiecePlacementPlan]) -> tuple[ControlMovePlan, ...]`

- [ ] **Step 1: Write failing board-frame tests**

```python
from dataclasses import replace

from piece_vision.metric_types import PiecePlacementPlan
from piece_vision.runtime.board_frame import (
    BoardFrameTransform,
    YellowTopFrame,
)


def make_piece_plan():
    return PiecePlacementPlan(
        instance_id=1,
        template_id=1,
        current_centroid_mm=(55.0, 75.0),
        current_theta_deg=25.0,
        target_centroid_mm=(215.0, 105.0),
        target_theta_deg=0.0,
        delta_theta_deg=-25.0,
        pick_grip_mm=(60.0, 80.0),
        place_grip_mm=(220.0, 110.0),
        fit_rms_mm=0.2,
    )


def test_transform_moves_origin_to_yellow_top_and_preserves_angle():
    transform = BoardFrameTransform(YellowTopFrame())

    result = transform.transform_plan(make_piece_plan())

    assert result.pick_xy_mm == (-88.5, 80.0)
    assert result.place_xy_mm == (71.5, 110.0)
    assert result.delta_theta_deg == -25.0
    assert result.instance_id == 1
    assert result.template_id == 1


def test_transform_preserves_plan_order_and_returns_immutable_tuple():
    transform = BoardFrameTransform(YellowTopFrame())
    plans = [make_piece_plan(), replace(make_piece_plan(), instance_id=2)]

    result = transform.transform_plans(plans)

    assert isinstance(result, tuple)
    assert [plan.instance_id for plan in result] == [1, 2]
```

Add tests for the four A4 corners:

```text
(0, 0)       -> (-148.5, 0)
(297, 0)     -> (+148.5, 0)
(297, 210)   -> (+148.5, 210)
(0, 210)     -> (-148.5, 210)
```

Reject a nonfinite origin, an origin not on the A4 top edge interval, source
pick/place points outside A4, output values outside the approved wire bounds,
angles outside `[-180, 180)`, and a mixed/non-`PiecePlacementPlan` sequence.

- [ ] **Step 2: Run the focused test and verify RED**

```bash
/usr/bin/python3 -m pytest tests/test_board_frame.py -q
```

Expected: import failure for `board_frame`.

- [ ] **Step 3: Implement the explicit transform**

Use:

```python
@dataclass(frozen=True)
class YellowTopFrame:
    yellow_origin_x_a4_mm: float = 148.5
    frame_id: str = "a4_yellow_top_mm"


@dataclass(frozen=True)
class ControlMovePlan:
    instance_id: int
    template_id: int
    pick_xy_mm: tuple[float, float]
    place_xy_mm: tuple[float, float]
    delta_theta_deg: float
    frame_id: str = "a4_yellow_top_mm"


class BoardFrameTransform:
    def __init__(self, target_frame: YellowTopFrame) -> None:
        self._target_frame = target_frame

    def transform_xy(
        self,
        point_a4_mm: tuple[float, float],
    ) -> tuple[float, float]:
        x_a4, y_a4 = point_a4_mm
        return (
            x_a4 - self._target_frame.yellow_origin_x_a4_mm,
            y_a4,
        )
```

`transform_plan()` copies identity fields, transforms only pick/place XY, and
copies `delta_theta_deg` unchanged. The module must not detect the yellow line,
access camera frames, quantize wire bytes, or change the existing solver plan.

- [ ] **Step 4: Run focused and full tests**

```bash
/usr/bin/python3 -m pytest tests/test_board_frame.py -q
/usr/bin/python3 -m pytest -q
```

Expected: all tests pass.

- [ ] **Step 5: Commit the board transform**

```bash
git add piece_vision/runtime/board_frame.py \
  tests/test_board_frame.py
git commit -m "feat: add yellow-top board frame transform"
```

---

### Task 3: Cached Puzzle Session State Machine

**Files:**
- Create: `piece_vision/runtime/puzzle_session.py`
- Create: `tests/test_puzzle_session.py`

**Interfaces:**
- Consumes:
  - `PuzzleMode`
  - `CommandCode.REQUEST_PICK/REQUEST_PLACE`
  - `Sequence[ControlMovePlan]`
- Produces:
  - `SessionPhase(Enum)`
  - `ResponseKind(Enum)`
  - `SessionResponse`
  - `PlanRequest`
  - `SessionSnapshot`
  - `PuzzleSession.request_mode(requested_mode: PuzzleMode, effective_mode: PuzzleMode) -> PlanRequest | SessionResponse | None`
  - `PuzzleSession.install_plans(plans: Sequence[ControlMovePlan]) -> SessionResponse`
  - `PuzzleSession.fail_planning(reason: str)`
  - `PuzzleSession.handle_action(command: CommandCode) -> SessionResponse | None`
  - `PuzzleSession.reset() -> None`
  - `PuzzleSession.snapshot() -> SessionSnapshot`

- [ ] **Step 1: Write failing session tests**

```python
from piece_vision.runtime.board_frame import ControlMovePlan
from piece_vision.runtime.protocol import CommandCode, PuzzleMode
from piece_vision.runtime.puzzle_session import (
    PuzzleSession,
    ResponseKind,
    SessionPhase,
)


def make_plan(index):
    return ControlMovePlan(
        instance_id=index,
        template_id=index,
        pick_xy_mm=(-80.0 + index, 31.0),
        place_xy_mm=(52.5, 91.0 + index),
        delta_theta_deg=-10.0,
    )


def test_session_runs_pick_place_for_all_plans_then_done():
    session = PuzzleSession()
    request = session.request_mode(
        PuzzleMode.FIXED_FOUR,
        PuzzleMode.FIXED_FOUR,
    )
    assert request.requested_mode is PuzzleMode.FIXED_FOUR
    ready = session.install_plans([make_plan(1), make_plan(2)])
    assert ready.kind is ResponseKind.MODE_READY

    first_pick = session.handle_action(CommandCode.REQUEST_PICK)
    first_place = session.handle_action(CommandCode.REQUEST_PLACE)
    second_pick = session.handle_action(CommandCode.REQUEST_PICK)
    second_place = session.handle_action(CommandCode.REQUEST_PLACE)
    done = session.handle_action(CommandCode.REQUEST_PICK)

    assert first_pick.pick_xy_mm == (-79.0, 31.0)
    assert first_place.place_xy_mm == (52.5, 92.0)
    assert second_pick.pick_xy_mm == (-78.0, 31.0)
    assert second_place.delta_theta_deg == -10.0
    assert done.kind is ResponseKind.ALL_DONE
    assert session.snapshot().phase is SessionPhase.DONE


def test_duplicate_pick_and_place_resend_without_advancing():
    session = PuzzleSession()
    session.request_mode(PuzzleMode.FIXED_FOUR, PuzzleMode.FIXED_FOUR)
    session.install_plans([make_plan(1), make_plan(2)])

    pick_1 = session.handle_action(CommandCode.REQUEST_PICK)
    pick_retry = session.handle_action(CommandCode.REQUEST_PICK)
    place_1 = session.handle_action(CommandCode.REQUEST_PLACE)
    place_retry = session.handle_action(CommandCode.REQUEST_PLACE)

    assert pick_retry == pick_1
    assert place_retry == place_1
    assert session.snapshot().current_index == 0
```

Add tests for:

- invalid `PLACE` before `PICK` returns `None`;
- `0x00` reset clears plans and returns to IDLE;
- a different mode is ignored until reset;
- the same active mode returns cached MODE_READY without re-planning;
- a duplicate mode while PLANNING is silent;
- `fail_planning("reason")` enters FAILED and remains silent until reset;
- empty and wrong-type plan lists are rejected without partial installation.

- [ ] **Step 2: Run the focused test and verify RED**

```bash
/usr/bin/python3 -m pytest tests/test_puzzle_session.py -q
```

Expected: import failure for `puzzle_session`.

- [ ] **Step 3: Implement the session with structured responses**

Use:

```python
class SessionPhase(Enum):
    IDLE = "idle"
    PLANNING = "planning"
    WAIT_PICK = "wait_pick"
    PICK_SENT = "pick_sent"
    PLACE_SENT = "place_sent"
    DONE = "done"
    FAILED = "failed"


class ResponseKind(Enum):
    MODE_READY = "mode_ready"
    PICK = "pick"
    PLACE = "place"
    ALL_DONE = "all_done"


@dataclass(frozen=True)
class SessionResponse:
    kind: ResponseKind
    requested_mode: PuzzleMode | None = None
    pick_xy_mm: tuple[float, float] | None = None
    place_xy_mm: tuple[float, float] | None = None
    delta_theta_deg: float | None = None
```

`request_mode()` is the only method that enters PLANNING. `install_plans()`
stores an immutable tuple and enters WAIT_PICK. `handle_action()` implements
the exact phase table from the approved spec. It must never call the detector,
mapper, solver, protocol packer, or serial transport.

- [ ] **Step 4: Run focused and full tests**

```bash
/usr/bin/python3 -m pytest tests/test_puzzle_session.py -q
/usr/bin/python3 -m pytest -q
```

Expected: all tests pass.

- [ ] **Step 5: Commit the state machine**

```bash
git add piece_vision/runtime/puzzle_session.py \
  tests/test_puzzle_session.py
git commit -m "feat: add cached puzzle session state machine"
```

---

### Task 4: Fixed-Mode Planner Router

**Files:**
- Create: `piece_vision/runtime/planner_router.py`
- Create: `tests/test_planner_router.py`

**Interfaces:**
- Consumes:
  - `PuzzleMode`
  - one copied BGR `np.ndarray`
  - existing `PieceDetector`, `CoordinateMapper`, `FixedPuzzleSolver`
  - explicit `DetectionParams`, `CoordinateCalibration`, `TargetPlacement`,
    `TemplateMatchParams`
- Produces:
  - `PlanningResult(success, plans, failure_reason, annotated_frame)`
  - `PlannerRouter.plan(mode: PuzzleMode, frame: np.ndarray) -> PlanningResult`

- [ ] **Step 1: Write failing planner-router tests**

Create small detector/mapper/solver fakes that record calls and return typed
existing results. The key tests are:

```python
def test_fixed_mode_calls_detector_mapper_solver_once_and_preserves_plan_order():
    router, detector, mapper, solver, plans = make_router_with_fakes()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    result = router.plan(PuzzleMode.FIXED_FOUR, frame)

    assert result.success is True
    assert result.plans == tuple(plans)
    assert detector.calls == 1
    assert mapper.calls == 1
    assert solver.calls == 1
    assert result.annotated_frame.shape == frame.shape


@pytest.mark.parametrize(
    "mode",
    [PuzzleMode.UNKNOWN_WHITE, PuzzleMode.UNKNOWN_POKER],
)
def test_unknown_modes_are_explicitly_unimplemented_and_do_not_run_detector(mode):
    router, detector, _, _, _ = make_router_with_fakes()

    result = router.plan(mode, np.zeros((480, 640, 3), dtype=np.uint8))

    assert result.success is False
    assert result.failure_reason == "mode_not_implemented"
    assert detector.calls == 0
```

Also test:

- a non-`640 x 480 x 3 uint8` frame returns `invalid_frame`;
- any count other than four returns `wrong_piece_count` before mapping;
- mapping failure is atomic and propagated;
- solver failure is propagated;
- success with anything other than four plans is rejected;
- annotated output is a copy and does not mutate the source frame.

- [ ] **Step 2: Run the focused test and verify RED**

```bash
/usr/bin/python3 -m pytest tests/test_planner_router.py -q
```

Expected: import failure for `planner_router`.

- [ ] **Step 3: Implement the fixed planning adapter**

Use this constructor boundary:

```python
class PlannerRouter:
    def __init__(
        self,
        *,
        detector: PieceDetector,
        mapper: CoordinateMapper,
        solver: FixedPuzzleSolver,
        detection_params: DetectionParams,
        calibration: CoordinateCalibration | None,
        target: TargetPlacement,
        match_params: TemplateMatchParams,
    ) -> None:
        self._detector = detector
        self._mapper = mapper
        self._solver = solver
        self._detection_params = detection_params
        self._calibration = calibration
        self._target = target
        self._match_params = match_params
```

The fixed branch must execute:

```python
if self._calibration is None:
    return PlanningResult.failure("calibration_unavailable")

detection = self._detector.detect(
    frame,
    params=self._detection_params,
    debug=True,
)
if len(detection.pieces) != 4:
    return PlanningResult.failure("wrong_piece_count", detection)

mapping = self._mapper.map_pieces(
    detection.pieces,
    image_size_px=(frame.shape[1], frame.shape[0]),
    calibration=self._calibration,
)
if not mapping.success:
    return PlanningResult.failure(mapping.failure_reason, detection)

solution = self._solver.solve(
    mapping.observations,
    templates=fixed_e_problem_templates(),
    target=self._target,
    params=self._match_params,
)
```

Use `draw_detection(frame, detection)` for the annotated snapshot. Normalize
unexpected exceptions to stable `planning_exception:<ExceptionClass>` text for
the dashboard while returning no plans.

Define the result boundary as:

```python
@dataclass(frozen=True)
class PlanningResult:
    success: bool
    plans: tuple[PiecePlacementPlan, ...]
    failure_reason: str | None
    annotated_frame: np.ndarray | None

    @classmethod
    def failure(
        cls,
        reason: str,
        annotated_frame: np.ndarray | None = None,
    ) -> "PlanningResult":
        return cls(
            success=False,
            plans=(),
            failure_reason=reason,
            annotated_frame=annotated_frame,
        )
```

When detection has already run, create the debug frame with
`draw_detection(frame, detection)` and pass it explicitly to `failure()`.

- [ ] **Step 4: Run focused and full tests**

```bash
/usr/bin/python3 -m pytest tests/test_planner_router.py -q
/usr/bin/python3 -m pytest -q
```

Expected: all tests pass.

- [ ] **Step 5: Commit the planning adapter**

```bash
git add piece_vision/runtime/planner_router.py \
  tests/test_planner_router.py
git commit -m "feat: route fixed puzzle planning"
```

---

### Task 5: Latest-Frame V4L2 Camera Service

**Files:**
- Create: `piece_vision/runtime/camera_stream.py`
- Create: `tests/test_camera_stream.py`

**Interfaces:**
- Produces:
  - `CameraSettings`
  - `FrameSnapshot(frame, frame_id, captured_monotonic_s)`
  - `CameraStatus`
  - `LatestFrameCamera.start()`
  - `LatestFrameCamera.latest(copy_frame: bool = True)`
  - `LatestFrameCamera.status()`
  - `LatestFrameCamera.stop()`

- [ ] **Step 1: Write failing camera tests using a fake capture**

```python
def test_start_configures_camera_and_publishes_first_frame():
    fake = FakeCapture([np.full((480, 640, 3), 7, np.uint8)])
    camera = LatestFrameCamera(
        CameraSettings(),
        capture_factory=lambda device, backend: fake,
    )

    camera.start()
    snapshot = camera.latest()

    assert snapshot.frame.shape == (480, 640, 3)
    assert snapshot.frame_id >= 1
    assert fake.set_values[cv2.CAP_PROP_FRAME_WIDTH] == 640
    assert fake.set_values[cv2.CAP_PROP_FRAME_HEIGHT] == 480
    assert fake.set_values[cv2.CAP_PROP_FPS] == 60
    assert fake.set_values[cv2.CAP_PROP_BUFFERSIZE] == 1
    camera.stop()
```

Add tests for open failure, first-frame failure, wrong first-frame resolution,
thread-safe copied frames, monotonic frame IDs, `grab/retrieve` refresh, FPS
status, and idempotent stop/release.

- [ ] **Step 2: Run the focused test and verify RED**

```bash
/usr/bin/python3 -m pytest tests/test_camera_stream.py -q
```

Expected: import failure for `camera_stream`.

- [ ] **Step 3: Implement the camera service**

Use immutable settings:

```python
@dataclass(frozen=True)
class CameraSettings:
    device_index: int = 0
    width: int = 640
    height: int = 480
    requested_fps: int = 60
    buffer_size: int = 1
    fourcc: str = "MJPG"
```

The default capture factory must call:

```python
cv2.VideoCapture(settings.device_index, cv2.CAP_V4L2)
```

Set FOURCC, width, height, FPS, and buffer before `read()` of the first frame.
Reject a frame whose shape is not exactly `(480, 640, 3)`. The daemon capture
loop uses `grab()` then `retrieve()`, publishes only the newest frame under one
lock, and computes observed FPS over one-second windows.

- [ ] **Step 4: Run focused and full tests**

```bash
/usr/bin/python3 -m pytest tests/test_camera_stream.py -q
/usr/bin/python3 -m pytest -q
```

Expected: all tests pass without a physical camera.

- [ ] **Step 5: Commit the camera service**

```bash
git add piece_vision/runtime/camera_stream.py \
  tests/test_camera_stream.py
git commit -m "feat: add latest-frame V4L2 camera service"
```

---

### Task 6: Reconnecting UART Transport

**Files:**
- Create: `piece_vision/runtime/serial_transport.py`
- Create: `tests/test_serial_transport.py`
- Create: `requirements-rpi.txt`

**Interfaces:**
- Consumes:
  - `CommandStreamParser`
  - callback `Callable[[CommandCode], None]`
  - complete response `bytes`
- Produces:
  - `SerialSettings`
  - `SerialStatus`
  - `SerialTransport.start(on_command)`
  - `SerialTransport.send(packet)`
  - `SerialTransport.status()`
  - `SerialTransport.stop()`

- [ ] **Step 1: Write failing serial tests using fake serial ports**

```python
def test_transport_decodes_commands_and_writes_complete_response():
    fake = FakeSerial(
        incoming=[bytes.fromhex("66 01 01 77 66 10 10 77")]
    )
    received = []
    transport = SerialTransport(
        SerialSettings(),
        serial_factory=lambda settings: fake,
    )

    transport.start(received.append)
    wait_until(lambda: received == [
        CommandCode.FIXED_FOUR,
        CommandCode.REQUEST_PICK,
    ])
    transport.send(bytes.fromhex("66 01 01 77"))

    assert fake.writes == [bytes.fromhex("66 01 01 77")]
    transport.stop()
```

Add deterministic tests for:

- `/dev/ttyAMA10`, `115200`, `8N1`, read timeout `0.01`, write timeout `0`;
- read exception closes the current port and opens the next fake after the
  reconnect interval;
- `send()` is serialized under one write lock;
- send while disconnected returns `False` and does not queue stale packets;
- stop closes the port and joins the thread;
- status records connected state, last RX hex, last TX hex, and last exception.

- [ ] **Step 2: Run the focused test and verify RED**

```bash
/usr/bin/python3 -m pytest tests/test_serial_transport.py -q
```

Expected: import failure for `serial_transport`.

- [ ] **Step 3: Implement transport with lazy pyserial import**

Use:

```python
@dataclass(frozen=True)
class SerialSettings:
    port: str = "/dev/ttyAMA10"
    baudrate: int = 115200
    read_timeout_s: float = 0.01
    write_timeout_s: float = 0.0
    reconnect_delay_s: float = 0.5
```

The default factory imports `serial` only when opening the real port and
constructs:

```python
serial.Serial(
    port=settings.port,
    baudrate=settings.baudrate,
    bytesize=serial.EIGHTBITS,
    parity=serial.PARITY_NONE,
    stopbits=serial.STOPBITS_ONE,
    timeout=settings.read_timeout_s,
    write_timeout=settings.write_timeout_s,
)
```

The receive thread feeds every read chunk into one persistent
`CommandStreamParser`. It invokes the callback once per parsed command. On
serial exceptions it closes the handle, records the failure, waits using the
stop event for `reconnect_delay_s`, and retries.

Create:

```text
Flask>=2.2,<4
pyserial>=3.5,<4
```

in `requirements-rpi.txt`. Do not add pip OpenCV; B5 continues using the
system-provided OpenCV/NumPy.

- [ ] **Step 4: Run focused and full tests**

```bash
/usr/bin/python3 -m pytest tests/test_serial_transport.py -q
/usr/bin/python3 -m pytest -q
```

Expected: all tests pass even when local pyserial is not installed because the
tests inject a serial factory.

- [ ] **Step 5: Commit the UART service**

```bash
git add piece_vision/runtime/serial_transport.py \
  tests/test_serial_transport.py \
  requirements-rpi.txt
git commit -m "feat: add reconnecting puzzle UART transport"
```

---

### Task 7: Runtime Configuration and Mode Selection

**Files:**
- Create: `piece_vision/runtime/runtime_config.py`
- Create: `piece_vision/runtime/mode_selection.py`
- Create: `config/runtime_v1.json`
- Create: `tests/test_runtime_config.py`
- Create: `tests/test_mode_selection.py`

**Interfaces:**
- Consumes: one explicit JSON configuration file and web override strings.
- Produces:
  - `RuntimeSettings`
  - `WebSettings`
  - `load_runtime_settings(path) -> RuntimeSettings`
  - `ModeResolver.set_stm32_mode(mode: PuzzleMode) -> None`
  - `ModeResolver.set_web_override(mode: PuzzleMode | None) -> None`
  - `ModeResolver.effective_mode(requested_mode) -> PuzzleMode`

- [ ] **Step 1: Write failing configuration and mode tests**

```python
def test_load_runtime_defaults_match_real_b5_contract(tmp_path):
    path = write_runtime_json(tmp_path)
    settings = load_runtime_settings(path)

    assert settings.camera.width == 640
    assert settings.camera.requested_fps == 60
    assert settings.serial.port == "/dev/ttyAMA10"
    assert settings.web.port == 5000
    assert settings.board_frame.yellow_origin_x_a4_mm == 148.5
    assert settings.target.origin_xy_mm == (175.0, 75.0)
    assert settings.target.rotation_deg == 0.0


def test_web_override_wins_and_follow_restores_stm32_mode():
    resolver = ModeResolver()
    resolver.set_stm32_mode(PuzzleMode.FIXED_FOUR)
    resolver.set_web_override(PuzzleMode.UNKNOWN_POKER)
    assert resolver.effective_mode(PuzzleMode.FIXED_FOUR) is (
        PuzzleMode.UNKNOWN_POKER
    )
    resolver.set_web_override(None)
    assert resolver.effective_mode(PuzzleMode.FIXED_FOUR) is (
        PuzzleMode.FIXED_FOUR
    )
```

Add tests that every detector threshold is explicit, missing keys identify the
field, invalid target placement is rejected, calibration paths resolve relative
to the configuration file, and mode resolver snapshots expose both serial and
override modes.

- [ ] **Step 2: Run the focused tests and verify RED**

```bash
/usr/bin/python3 -m pytest \
  tests/test_runtime_config.py \
  tests/test_mode_selection.py -q
```

Expected: import failures.

- [ ] **Step 3: Implement typed JSON loading and resolver**

`config/runtime_v1.json` must contain:

```json
{
  "camera": {
    "device_index": 0,
    "width": 640,
    "height": 480,
    "requested_fps": 60,
    "buffer_size": 1,
    "fourcc": "MJPG"
  },
  "serial": {
    "port": "/dev/ttyAMA10",
    "baudrate": 115200,
    "read_timeout_s": 0.01,
    "write_timeout_s": 0.0,
    "reconnect_delay_s": 0.5
  },
  "web": {
    "host": "0.0.0.0",
    "port": 5000,
    "jpeg_quality": 60,
    "publish_interval_s": 0.03
  },
  "calibration": {
    "intrinsics_path": "../calibration/configs/camera_intrinsics.yaml",
    "plane_mapping_path": "../calibration/configs/a4_highest_center.yaml"
  },
  "control_frame": {
    "yellow_origin_x_a4_mm": 148.5
  },
  "fixed_puzzle": {
    "target_origin_xy_mm": [175.0, 75.0],
    "target_rotation_deg": 0.0,
    "max_fit_rms_mm": 2.0
  },
  "detection": {
    "saturation_max": 100,
    "value_min": 150,
    "morph_kernel_size": 3,
    "morph_open_iterations": 1,
    "min_area_ratio": 0.005,
    "max_area_ratio": 0.1,
    "border_margin_px": 2,
    "epsilon_ratio": 0.01,
    "epsilon_min": 0.0025,
    "epsilon_max": 0.04,
    "epsilon_step": 0.005,
    "min_vertices": 3,
    "max_vertices": 5
  }
}
```

Build existing `DetectionParams`, `TargetPlacement`, and
`TemplateMatchParams` rather than duplicating their validation. Build
`YellowTopFrame` from `control_frame`.

Use this exact aggregate:

```python
@dataclass(frozen=True)
class WebSettings:
    host: str = "0.0.0.0"
    port: int = 5000
    jpeg_quality: int = 60
    publish_interval_s: float = 0.03


@dataclass(frozen=True)
class RuntimeSettings:
    camera: CameraSettings
    serial: SerialSettings
    web: WebSettings
    board_frame: YellowTopFrame
    intrinsics_path: Path
    plane_mapping_path: Path
    detection_params: DetectionParams
    target: TargetPlacement
    match_params: TemplateMatchParams
```

- [ ] **Step 4: Run focused and full tests**

```bash
/usr/bin/python3 -m pytest \
  tests/test_runtime_config.py \
  tests/test_mode_selection.py -q
/usr/bin/python3 -m pytest -q
```

Expected: all tests pass.

- [ ] **Step 5: Commit configuration and mode selection**

```bash
git add piece_vision/runtime/runtime_config.py \
  piece_vision/runtime/mode_selection.py \
  config/runtime_v1.json \
  tests/test_runtime_config.py \
  tests/test_mode_selection.py
git commit -m "feat: add explicit puzzle runtime configuration"
```

---

### Task 8: Read-Only Web Dashboard and Preview Requests

**Files:**
- Create: `piece_vision/runtime/web_dashboard.py`
- Create: `tests/test_web_dashboard.py`

**Interfaces:**
- Consumes: `WebSettings`, latest BGR frames, immutable runtime status, and
  operator mode choices.
- Produces:
  - `DashboardSnapshot`
  - `DashboardStore`
  - `WebDashboard.start()`
  - `WebDashboard.update_frame(frame)`
  - `WebDashboard.publish(snapshot)`
  - `WebDashboard.web_override() -> PuzzleMode | None`
  - `WebDashboard.consume_preview_request()`
  - `WebDashboard.stop()`

- [ ] **Step 1: Write failing dashboard tests**

```python
def test_dashboard_store_keeps_latest_frame_status_and_preview_request():
    store = DashboardStore()
    frame = np.full((480, 640, 3), 9, dtype=np.uint8)
    store.update_frame(frame)
    store.publish(
        DashboardSnapshot.idle(
            camera_status=make_camera_status(),
            serial_status=make_serial_status(),
        )
    )
    store.set_web_override(PuzzleMode.FIXED_FOUR)
    store.request_preview()

    assert store.latest_frame(copy_frame=True).shape == frame.shape
    assert store.web_override() is PuzzleMode.FIXED_FOUR
    assert store.consume_preview_request() is True
    assert store.consume_preview_request() is False


def test_status_payload_exposes_requested_and_effective_modes_separately():
    snapshot = make_dashboard_snapshot(
        requested_mode=PuzzleMode.FIXED_FOUR,
        effective_mode=PuzzleMode.UNKNOWN_POKER,
    )
    payload = snapshot.to_dict()
    assert payload["requested_mode"] == "fixed_four"
    assert payload["effective_mode"] == "unknown_poker"
```

When Flask is installed, add Flask test-client checks for:

- `GET /api/status`;
- `POST /api/mode` with `follow_stm32/fixed_four/unknown_white/unknown_poker`;
- `POST /api/preview`;
- `GET /video_feed` multipart content type;
- invalid mode returns HTTP 400 and does not alter the previous override.

- [ ] **Step 2: Run the focused test and verify RED**

```bash
/usr/bin/python3 -m pytest tests/test_web_dashboard.py -q
```

Expected: import failure for `web_dashboard`.

- [ ] **Step 3: Implement the dashboard**

Keep thread-safe state and JPEG encoding separate from Flask route functions.
The page must show:

```text
camera connected / observed FPS
serial connected / last RX / last TX
requested mode / effective mode
session phase / current piece / total pieces
last planning failure
pick/place/delta for every cached plan
live or last annotated frame
```

The dashboard may set a web override and request a preview, but it never calls
`PuzzleSession.install_plans()`, never advances `current_index`, and never
writes UART. Lazy-import Flask in `WebDashboard.start()` so pure state tests
remain runnable before dependencies are installed.

Use this status boundary:

```python
@dataclass(frozen=True)
class DashboardSnapshot:
    camera_status: CameraStatus
    serial_status: SerialStatus
    requested_mode: PuzzleMode | None
    effective_mode: PuzzleMode | None
    phase: SessionPhase
    current_index: int
    total_plans: int
    last_failure: str | None
    plans: tuple[ControlMovePlan, ...]
```

Provide `DashboardSnapshot.idle(camera_status, serial_status)` as the only
empty-state constructor used by callers. It sets both modes to `None`, phase
to `SessionPhase.IDLE`, indices to zero, failure to `None`, and plans to `()`.

Use `werkzeug.serving.make_server` inside the Flask adapter so `stop()` can
call `server.shutdown()` and join the web thread deterministically. Do not use
Flask's reloader.

- [ ] **Step 4: Run focused and full tests**

```bash
/usr/bin/python3 -m pytest tests/test_web_dashboard.py -q
/usr/bin/python3 -m pytest -q
```

Expected: pure tests pass; Flask route tests pass in the runtime environment
after installing `requirements-rpi.txt`.

- [ ] **Step 5: Commit the dashboard**

```bash
git add piece_vision/runtime/web_dashboard.py \
  tests/test_web_dashboard.py
git commit -m "feat: add puzzle runtime web dashboard"
```

---

### Task 9: Application Orchestrator and Exact Response Mapping

**Files:**
- Create: `piece_vision/runtime/application.py`
- Create: `tests/test_runtime_application.py`

**Interfaces:**
- Consumes all services from Tasks 1-8.
- Produces:
  - `RuntimeApplication(camera, planner, board_transform, session, serial_transport, mode_resolver, dashboard)`
  - `RuntimeApplication.start()`
  - `RuntimeApplication.enqueue_command(command)`
  - `RuntimeApplication.stop()`
  - official serial request/response behavior.

- [ ] **Step 1: Write failing application tests with all hardware replaced**

```python
def test_application_plans_once_then_serves_cached_pick_place_packets():
    app, camera, planner, serial, dashboard = make_application()
    app.start()

    app.enqueue_command(CommandCode.FIXED_FOUR)
    wait_until(lambda: serial.writes == [bytes.fromhex("66 01 01 77")])
    app.enqueue_command(CommandCode.REQUEST_PICK)
    app.enqueue_command(CommandCode.REQUEST_PLACE)
    wait_until(lambda: len(serial.writes) == 3)

    assert planner.calls == 1
    assert serial.writes[1][1] == 0x10
    assert serial.writes[2][1] == 0x11
    assert camera.latest_calls == 1
    app.stop()


def test_failed_planning_is_uart_silent_and_visible_on_dashboard():
    app, _, planner, serial, dashboard = make_application(
        planning_failure="wrong_piece_count"
    )
    app.start()
    app.enqueue_command(CommandCode.FIXED_FOUR)
    wait_until(lambda: dashboard.snapshot.last_failure is not None)

    assert serial.writes == []
    assert dashboard.snapshot.last_failure == "wrong_piece_count"
    app.stop()
```

Add end-to-end state tests for:

- `0x00` clearing the session without TX;
- duplicate mode, PICK, and PLACE idempotency;
- final next PICK returning `66 12 12 77`;
- `0x02/0x03` remaining silent;
- web override changing only effective planning mode while the ready response
  echoes the STM32 requested byte;
- preview running the planner on a copied frame but not changing formal plans,
  phase, index, or serial output;
- serial disconnection retaining formal plans;
- start/stop order and repeated stop safety.

- [ ] **Step 2: Run the focused test and verify RED**

```bash
/usr/bin/python3 -m pytest tests/test_runtime_application.py -q
```

Expected: import failure for `application`.

- [ ] **Step 3: Implement one official command worker**

Use a bounded `queue.Queue` and one worker so formal planning and session
transitions are serialized:

```python
class RuntimeApplication:
    def __init__(
        self,
        *,
        camera: LatestFrameCamera,
        planner: PlannerRouter,
        board_transform: BoardFrameTransform,
        session: PuzzleSession,
        serial_transport: SerialTransport,
        mode_resolver: ModeResolver,
        dashboard: WebDashboard,
    ) -> None:
        self._camera = camera
        self._planner = planner
        self._board_transform = board_transform
        self._session = session
        self._serial = serial_transport
        self._mode_resolver = mode_resolver
        self._dashboard = dashboard
        self._commands = queue.Queue(maxsize=16)
        self._running = threading.Event()
        self._worker = None


def _process_command(self, command: CommandCode) -> None:
    if command is CommandCode.IDLE:
        self._session.reset()
        self._publish_status()
        return

    mode = mode_from_command(command)
    if mode is not None:
        self._mode_resolver.set_web_override(
            self._dashboard.web_override()
        )
        self._mode_resolver.set_stm32_mode(mode)
        effective = self._mode_resolver.effective_mode(mode)
        request = self._session.request_mode(mode, effective)
        if isinstance(request, PlanRequest):
            self._run_official_plan(request)
        elif isinstance(request, SessionResponse):
            self._send_response(request)
        return

    response = self._session.handle_action(command)
    if response is not None:
        self._send_response(response)
```

`_send_response()` is the only mapping from structured session responses to
Task 1 packers. `_run_official_plan()` copies one camera snapshot, calls the
router once, converts successful `PiecePlacementPlan` values with
`self._board_transform.transform_plans(result.plans)`, installs all resulting
`ControlMovePlan` values atomically, and stays silent on failure.

Use this exact response mapping:

```python
if response.kind is ResponseKind.MODE_READY:
    packet = pack_mode_ready(response.requested_mode)
elif response.kind is ResponseKind.PICK:
    packet = pack_pick(response.pick_xy_mm)
elif response.kind is ResponseKind.PLACE:
    packet = pack_place(
        response.place_xy_mm,
        response.delta_theta_deg,
    )
elif response.kind is ResponseKind.ALL_DONE:
    packet = pack_all_done()
else:
    return
self._serial.send(packet)
```

A separate low-frequency publication loop sends the latest raw/annotated frame
and immutable status to the dashboard. Preview requests use a separate result
slot and never call session methods.

- [ ] **Step 4: Run focused and full tests**

```bash
/usr/bin/python3 -m pytest tests/test_runtime_application.py -q
/usr/bin/python3 -m pytest -q
```

Expected: all tests pass.

- [ ] **Step 5: Commit the orchestrator**

```bash
git add piece_vision/runtime/application.py \
  tests/test_runtime_application.py
git commit -m "feat: orchestrate puzzle camera planning and UART"
```

---

### Task 10: Raspberry Pi Entry Point and Full Integration Regression

**Files:**
- Create: `run_vision.py`
- Create: `tools/mock_stm32.py`
- Create: `docs/runtime_b5.md`
- Create: `tests/test_runtime_integration.py`
- Modify: `piece_vision/runtime/__init__.py`

**Interfaces:**
- Consumes: `config/runtime_v1.json` and the two real calibration files.
- Produces:
  - `build_application(settings: RuntimeSettings, calibration: CoordinateCalibration | None, startup_failure: str | None) -> RuntimeApplication`
  - one formal `run_vision.py --config config/runtime_v1.json` command;
  - one STM32 protocol simulator for safe desk testing;
  - one reproducible B5 bring-up checklist.

- [ ] **Step 1: Write the failing integration test**

Build a real `PlannerRouter` with:

- the real `PieceDetector`;
- a synthetic fixed-four image generated from transformed fixed templates;
- a valid synthetic `CoordinateCalibration`;
- the real `CoordinateMapper`;
- the real `FixedPuzzleSolver`;
- the real `BoardFrameTransform(YellowTopFrame(148.5))`;
- fake camera, serial, and dashboard adapters.

Then assert:

```python
def test_real_fixed_pipeline_drives_four_cached_uart_transactions():
    app, serial = build_synthetic_real_pipeline()
    app.start()
    app.enqueue_command(CommandCode.FIXED_FOUR)
    wait_for_tx(serial, 1)

    for _ in range(4):
        app.enqueue_command(CommandCode.REQUEST_PICK)
        app.enqueue_command(CommandCode.REQUEST_PLACE)
    app.enqueue_command(CommandCode.REQUEST_PICK)
    wait_for_tx(serial, 10)

    assert serial.writes[0] == bytes.fromhex("66 01 01 77")
    assert [packet[1] for packet in serial.writes[1:]] == [
        0x10, 0x11,
        0x10, 0x11,
        0x10, 0x11,
        0x10, 0x11,
        0x12,
    ]
    first_pick_x = int.from_bytes(
        serial.writes[1][2:4],
        "big",
        signed=True,
    )
    first_place_x = int.from_bytes(
        serial.writes[2][2:4],
        "big",
        signed=True,
    )
    assert first_pick_x < 0
    assert first_place_x > 0
    app.stop()
```

Generate the image deterministically in the test:

```python
placements = (
    (0.0, (10.0, 10.0)),
    (90.0, (135.0, 5.0)),
    (0.0, (5.0, 100.0)),
    (0.0, (20.0, 140.0)),
)

# A4 mm -> raw pixel:
# u = 2*x + 23, v = 2*y + 30
homography_px_to_mm = np.array(
    [
        [0.5, 0.0, -11.5],
        [0.0, 0.5, -15.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
```

For each fixed template, rotate its local vertices by the listed angle,
translate by the listed vector, convert millimeters to pixels with the inverse
mapping, round to `int32`, and fill it white on a `640 x 480` black image.
Create zero-distortion intrinsics and A4 raw corners
`(23,30), (617,30), (617,450), (23,450)` using the existing calibration data
types.

Also add a subprocess test that:

```bash
/usr/bin/python3 run_vision.py --help
```

returns zero without importing pyserial or Flask eagerly.

- [ ] **Step 2: Run integration tests and verify RED**

```bash
/usr/bin/python3 -m pytest tests/test_runtime_integration.py -q
```

Expected: failure because the formal entry point and assembly helpers do not
exist.

- [ ] **Step 3: Implement the formal entry point**

`run_vision.py` must:

```python
def main(argv=None) -> int:
    args = parse_args(argv)
    settings = load_runtime_settings(args.config)
    calibration = None
    calibration_failure = None
    try:
        calibration = load_coordinate_calibration(
            settings.intrinsics_path,
            settings.plane_mapping_path,
        )
    except ValueError as error:
        calibration_failure = str(error)

    application = build_application(
        settings,
        calibration=calibration,
        startup_failure=calibration_failure,
    )
    try:
        application.start()
    except RuntimeError:
        application.stop()
        return 2

    try:
        wait_for_sigint_or_sigterm()
    finally:
        application.stop()
    return 0
```

Define `wait_for_sigint_or_sigterm()` in the same file with a
`threading.Event`; install SIGINT/SIGTERM handlers that set the event and block
on `event.wait()`.

If calibration loading fails, keep camera/web diagnostic startup available and
mark formal planning unavailable; if the camera cannot open or produces the
wrong resolution, exit nonzero after releasing acquired resources.

Export only stable runtime types from `piece_vision/runtime/__init__.py`.

- [ ] **Step 4: Implement the mock STM32 and B5 runbook**

`tools/mock_stm32.py` must:

- open a user-specified serial port at 115200;
- accept `00/01/02/03/10/11` as command-line commands;
- pack only approved four-byte command frames;
- read visual frames by response type length;
- validate checksum/tail;
- decode X, Y, and angle as signed big-endian values and print them in
  millimeters/degrees;
- support a scripted fixed sequence `01,10,11,10,11,10,11,10,11,10`.

`docs/runtime_b5.md` must include these exact stages:

```bash
cd /home/pi/Desktop/Dian_sai/2026
/usr/bin/python3 -m pip install --user -r requirements-rpi.txt
/usr/bin/python3 -m pytest -q
ls -l /dev/video0 /dev/ttyAMA10
/usr/bin/python3 run_vision.py --config config/runtime_v1.json
```

Then document:

- open `http://10.206.116.221:5000`;
- verify camera reports `640 x 480`;
- first keep motor descent, magnet, and servo disabled;
- confirm the MCU has homed, zeroed its encoders, and loaded the measured
  `home_magnet_xy_mm` in the yellow-top frame;
- send `0x00`, then `0x01`;
- compare web plan values to received UART values;
- verify left-side PICK X is negative and right-side PLACE X is positive;
- request all four PICK/PLACE pairs and ALL_DONE without motion;
- only then enable XY travel;
- verify coordinate and angle signs;
- finally enable Z descent, magnet, release, and servo one subsystem at a time.

- [ ] **Step 5: Run all automated verification**

```bash
/usr/bin/python3 -m pytest -q
/usr/bin/python3 run_vision.py --help
/usr/bin/python3 demo_detect.py 黑底白纸1.jpg \
  --output-dir artifacts/runtime-regression/1 \
  --expected-count 4
/usr/bin/python3 demo_detect.py 黑底白纸2.jpg \
  --output-dir artifacts/runtime-regression/2 \
  --expected-count 4
/usr/bin/python3 demo_detect.py 黑底白纸3.jpg \
  --output-dir artifacts/runtime-regression/3 \
  --expected-count 4
/usr/bin/python3 demo_detect.py 黑底白纸4.jpg \
  --output-dir artifacts/runtime-regression/4 \
  --expected-count 4
/usr/bin/python3 demo_detect.py 黑底白纸5.jpg \
  --output-dir artifacts/runtime-regression/5 \
  --expected-count 4
```

Expected:

- full pytest suite passes;
- help exits zero;
- every real-image detector command exits zero and reports exactly four pieces.

- [ ] **Step 6: Commit the complete B5 runtime**

```bash
git add run_vision.py \
  tools/mock_stm32.py \
  docs/runtime_b5.md \
  tests/test_runtime_integration.py \
  piece_vision/runtime/__init__.py
git commit -m "feat: add Raspberry Pi puzzle runtime entrypoint"
```

---

## Final Review Gate

Before copying to B5:

```bash
git status --short
git log --oneline --decorate -12
/usr/bin/python3 -m pytest -q
```

Confirm that:

- only intended runtime, tests, configuration, dependency, and documentation
  files changed;
- the user's existing untracked reference images and directories remain
  untouched;
- no code contains the Raspberry Pi password;
- no mode `0x02/0x03` sends a false ready response;
- all wire examples still match the approved protocol;
- protocol X/Y/angle are all signed `int16`, with left PICK X negative and
  right PLACE X positive;
- there is no `0x7F` error response;
- formal execution never replans after a piece is lifted.

Then transfer the exact tested commit to:

```text
/home/pi/Desktop/Dian_sai/2026
```

Run the B5 checklist with motion disabled first, record real RX/TX hex and
dashboard screenshots, and only enable physical actions after byte units,
coordinate directions, and servo sign agree on both sides.
