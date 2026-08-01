# Modular Runtime Simulator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build one modular 2026 E-problem runtime that executes the real image-to-motion pipeline and proves the ACK/READY/PICK/PLACE protocol locally with a byte-driven mock STM32.

**Architecture:** `RuntimeController` owns the asynchronous planning and `PuzzleSession` state while accepting replaceable frame, planner, transport, and mode-selection dependencies. Image-mode composition uses a formal offline case loader and the real `PieceDetector → CoordinateMapper → solver → MotionVectorTransform` chain; `MockStm32` advances only by parsing actual visual response bytes.

**Tech Stack:** Python 3.11-compatible syntax, OpenCV, NumPy, dataclasses, threading, argparse, JSON, pytest.

## Global Constraints

- Work only in branch `feature/runtime-simulator-tdd` under `/home/qlf/DianSai/.worktrees/runtime-simulator-tdd/26DianSai`.
- Preserve UART framing as `0x66 + message + checksum + 0x77`.
- Encode `dx`, `dy`, and `delta_theta` as signed big-endian int16 values in `0.1 mm` and `0.1°`.
- Send a same-mode ACK before starting expensive planning; ACK does not authorize motion.
- Send READY as `0x99 + piece_count` only after all plans are transformed and atomically installed.
- PICK carries `dx`, `dy`, and `theta`; PLACE carries only `dx` and `dy`.
- Repeated same mode re-sends ACK without replanning; a different mode while busy is silent.
- Normal `0x00` resets only `DONE` or already-`IDLE`; it is silent during `PLANNING`, `READY`, `EXECUTING`, and `FAILED`.
- End-to-end acceptance must use the real algorithms on `黑底白纸3.jpg`, `黑底白纸4.jpg`, and `黑底白纸5.jpg` for modes `0x01` and `0x02`.
- Mode `0x03` must ACK and then fail planning without READY because the poker solver is outside this round.
- Do not add PTY, Flask/MJPEG integration, real serial deployment, emergency-stop semantics, or geometric-solver quality changes in this plan.
- Follow strict RED → GREEN → REFACTOR for every production behavior and commit each task only after its focused tests and the complete suite pass.

## File Structure

- `piece_vision/runtime/protocol.py`: command and response byte codecs plus typed response stream parsing.
- `piece_vision/runtime/offline_case.py`: `FrameSource`, `StillImageSource`, offline corner-fixture loading, and synthetic offline `CoordinateCalibration`.
- `piece_vision/runtime/runtime_controller.py`: thread-safe command/state orchestration and response encoding.
- `piece_vision/runtime/mock_stm32.py`: byte-only normal-flow STM32 simulator and trace records.
- `piece_vision/runtime/application.py`: dependency composition, image-mode execution, result serialization, and output writing.
- `main.py`: command-line parsing and exit-code mapping.
- `demo_fixed_solve.py`, `demo_geometric_solve.py`: reuse public offline-case helpers instead of private cross-demo imports.
- `tests/test_runtime_response_protocol.py`: visual response packet and stream-parser tests.
- `tests/test_offline_case.py`: still-frame and fixture/calibration tests.
- `tests/test_runtime_controller.py`: asynchronous controller state and ordering tests.
- `tests/test_mock_stm32.py`: protocol-driven mock tests.
- `tests/test_runtime_application.py`: application/CLI boundary tests.
- `tests/test_runtime_real_images.py`: six real-image end-to-end regressions.

---

### Task 1: Mode ACK and Typed Visual Response Parser

**Files:**
- Modify: `piece_vision/runtime/protocol.py`
- Create: `tests/test_runtime_response_protocol.py`
- Create: `docs/superpowers/plans/2026-07-30-runtime-simulator-tdd.md`

**Interfaces:**
- Consumes: existing `CommandCode`, `PuzzleMode`, `checksum`, `pack_ready`, `pack_pick`, and `pack_place`.
- Produces:

```python
class VisionMessageKind(Enum):
    MODE_ACK = "mode_ack"
    READY = "ready"
    PICK = "pick"
    PLACE = "place"

@dataclass(frozen=True)
class VisionResponse:
    kind: VisionMessageKind
    message_type: int
    piece_count: int | None = None
    delta_xy_mm: tuple[float, float] | None = None
    delta_theta_deg: float | None = None
    raw_packet: bytes = b""

def pack_mode_ack(mode: PuzzleMode) -> bytes

class VisionResponseStreamParser:
    def feed(self, chunk: bytes) -> list[VisionResponse]
```

- The parser derives frame length from the message byte: mode `0x01..0x03` is 4, READY is 5, PICK slots are 10, PLACE slots are 8.
- The parser scans by the known length and checksum instead of splitting on payload bytes, so signed payload bytes equal to `0x66` or `0x77` are valid.

- [ ] **Step 1: Write failing exact-packet tests**

```python
def test_mode_ack_is_exact_echo_frame():
    assert pack_mode_ack(PuzzleMode.FIXED_FOUR) == bytes.fromhex(
        "66 01 01 77"
    )

def test_parser_decodes_signed_pick_and_place_units():
    parser = VisionResponseStreamParser()
    responses = parser.feed(
        bytes.fromhex(
            "66 11 FD A8 FC 7C F9 C0 E7 77 "
            "66 12 02 BC FD 44 11 77"
        )
    )
    assert responses[0].delta_xy_mm == (-60.0, -90.0)
    assert responses[0].delta_theta_deg == -160.0
    assert responses[1].delta_xy_mm == (70.0, -70.0)
    assert responses[1].delta_theta_deg is None
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_runtime_response_protocol.py
```

Expected: collection fails because `pack_mode_ack`, `VisionResponse`, and `VisionResponseStreamParser` do not exist.

- [ ] **Step 3: Implement exact ACK packing and typed decoding**

Add the public enum/dataclass, a strict `pack_mode_ack()` type check, signed int16 decoding, checksum validation, and a resynchronizing byte buffer. Reject unknown message bytes and malformed candidates by discarding only the current head byte before scanning again.

- [ ] **Step 4: Add fragmentation, concatenation, noise, malformed-frame, READY, and payload-marker tests**

Use literal byte fixtures. Include a PICK whose encoded coordinate contains `0x66` and another containing `0x77`; feed each packet in two chunks and assert exactly one decoded response with the hand-derived signed value.

- [ ] **Step 5: Run focused and full regression tests**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_runtime_protocol.py tests/test_runtime_response_protocol.py
/usr/bin/python3 -m pytest -q
```

Expected: all tests pass with no warnings.

- [ ] **Step 6: Commit Task 1**

```bash
git add docs/superpowers/plans/2026-07-30-runtime-simulator-tdd.md piece_vision/runtime/protocol.py tests/test_runtime_response_protocol.py
git commit -m "feat: decode visual runtime responses"
```

---

### Task 2: Formal Offline Frame and Calibration Loader

**Files:**
- Create: `piece_vision/runtime/offline_case.py`
- Create: `tests/test_offline_case.py`
- Modify: `demo_fixed_solve.py`
- Modify: `demo_geometric_solve.py`

**Interfaces:**
- Consumes: `FrameSnapshot`, `CameraIntrinsics`, `A4PlaneMapping`, and `CoordinateCalibration`.
- Produces:

```python
class FrameSource(Protocol):
    def latest(self, copy_frame: bool = True) -> FrameSnapshot | None

class StillImageSource:
    def __init__(self, frame: np.ndarray) -> None
    def latest(self, copy_frame: bool = True) -> FrameSnapshot

@dataclass(frozen=True)
class OfflineCase:
    image_path: Path
    source: StillImageSource
    calibration: CoordinateCalibration
    native_image_size_px: tuple[int, int]
    runtime_image_size_px: tuple[int, int]
    native_corners_px: np.ndarray
    runtime_corners_px: np.ndarray

class OfflineCaseLoader:
    def load(
        self,
        image_path: str | Path,
        corners_path: str | Path,
    ) -> OfflineCase
```

- Runtime images are always `640×480 BGR uint8`.
- `StillImageSource.latest(copy_frame=True)` returns independent image memory; `False` may reuse the stable source buffer.
- Fixture lookup uses the image basename and validates native size, a finite `4×2` TL/TR/BR/BL corner array, and successful image decoding.

- [ ] **Step 1: Write failing frame-source tests**

```python
def test_still_image_source_returns_stable_640x480_snapshot_and_safe_copy():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    source = StillImageSource(frame)
    first = source.latest()
    first.frame[0, 0] = 255
    second = source.latest()
    assert second.frame_id == 1
    assert second.frame.shape == (480, 640, 3)
    assert second.frame[0, 0].tolist() == [0, 0, 0]
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_offline_case.py
```

Expected: collection fails because `piece_vision.runtime.offline_case` does not exist.

- [ ] **Step 3: Implement the still source and loader**

Move the runtime size, A4 board corners, fixture validation, resize scaling, and homography construction out of `demo_fixed_solve.py`. Build the same zero-distortion offline intrinsics and `a4_landscape_top_left_mm` plane mapping used by the proven demos.

- [ ] **Step 4: Add real fixture and invalid-input tests**

Load `黑底白纸3.jpg`, assert native size `(1706, 1279)`, runtime size `(640, 480)`, finite homography, and mapped TL/TR/BR/BL board corners within `0.05 mm` of `[(0,0), (297,0), (297,210), (0,210)]`. Test unreadable image, missing fixture entry, mismatched size, and non-finite corners.

- [ ] **Step 5: Refactor both demos onto public loader APIs**

Replace private imports between demos with `OfflineCaseLoader`. Preserve existing demo filenames, JSON fields, visual artifacts, and exit codes.

- [ ] **Step 6: Run focused, demo, and full regression tests**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_offline_case.py tests/test_fixed_real_images.py tests/test_geometric_real_images.py
/usr/bin/python3 demo_fixed_solve.py 黑底白纸3.jpg --output-dir artifacts/tdd_offline_fixed
/usr/bin/python3 demo_geometric_solve.py 黑底白纸3.jpg --output-dir artifacts/tdd_offline_geometric
/usr/bin/python3 -m pytest -q
```

Expected: tests pass and both demo commands return `0`.

- [ ] **Step 7: Commit Task 2**

```bash
git add piece_vision/runtime/offline_case.py tests/test_offline_case.py demo_fixed_solve.py demo_geometric_solve.py
git commit -m "refactor: formalize offline runtime cases"
```

---

### Task 3: Asynchronous Runtime Controller

**Files:**
- Create: `piece_vision/runtime/runtime_controller.py`
- Create: `tests/test_runtime_controller.py`

**Interfaces:**
- Consumes: `FrameSource`, `PlannerRouter.plan(PuzzleMode, np.ndarray) -> PlanningResult`, `MotionVectorTransform.transform_plans()`, `ModeResolver`, `PuzzleSession`, and protocol packers.
- Produces:

```python
@dataclass(frozen=True)
class RuntimeSnapshot:
    phase: SessionPhase
    requested_mode: PuzzleMode | None
    effective_mode: PuzzleMode | None
    piece_count: int
    planning_active: bool
    failure_reason: str | None

class RuntimeController:
    def __init__(
        self,
        *,
        frame_source: FrameSource,
        planner: PlannerRouter,
        motion_transform: MotionVectorTransform,
        session: PuzzleSession,
        mode_resolver: ModeResolver,
        send_packet: Callable[[bytes], None],
    ) -> None
    def handle_command(self, command: CommandCode) -> None
    def snapshot(self) -> RuntimeSnapshot
    def wait_until_settled(self, timeout_s: float) -> bool
    def stop(self) -> None
```

- `wait_until_settled()` returns when planning reaches READY, FAILED, DONE, or IDLE; it returns `False` on timeout.
- The controller owns at most one daemon planning thread and serializes all calls into `PuzzleSession`.
- `send_packet` is called outside the controller lock to avoid a sink callback deadlock.

- [ ] **Step 1: Write the failing ACK-order test**

Use a controlled planner whose `plan()` sets an `entered` event and waits on a `release` event. Send `FIXED_FOUR`, assert the first emitted bytes are `66 01 01 77` while the planner remains blocked, then release it and assert READY appears afterward.

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_runtime_controller.py::test_ack_is_sent_before_background_planner_finishes
```

Expected: collection fails because `RuntimeController` does not exist.

- [ ] **Step 3: Implement the minimal asynchronous success path**

On a new mode command, resolve the effective mode, call `session.request_mode()`, emit ACK, copy one frame, launch one planning thread, transform a successful result, atomically install plans, and emit READY. Convert no-frame, planner failure, transform exception, install exception, and pack exception into stable FAILED reasons without READY.

- [ ] **Step 4: Add state-machine behavior tests**

Cover these literal behaviors:

- same mode while planning produces a second identical ACK and planner call count stays `1`;
- different mode while planning produces no packet;
- PICK response contains theta and PLACE response omits theta;
- repeated last request returns byte-identical packet;
- out-of-order request is silent;
- last PLACE leaves DONE until `IDLE`;
- `IDLE` resets DONE to IDLE and is silent;
- `IDLE` during PLANNING/READY/EXECUTING/FAILED is silent and does not reset;
- mode `0x03` ACKs, then reaches FAILED with `mode_not_implemented` and no READY;
- `stop()` joins the planning thread after a controlled planner is released.

- [ ] **Step 5: Run focused and full regression tests**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_runtime_controller.py
/usr/bin/python3 -m pytest -q
```

Expected: all tests pass; emitted ACK is always earlier in the test trace than READY.

- [ ] **Step 6: Commit Task 3**

```bash
git add piece_vision/runtime/runtime_controller.py tests/test_runtime_controller.py
git commit -m "feat: orchestrate asynchronous puzzle runtime"
```

---

### Task 4: Byte-Driven Mock STM32

**Files:**
- Create: `piece_vision/runtime/mock_stm32.py`
- Create: `tests/test_mock_stm32.py`

**Interfaces:**
- Consumes: `CommandStreamParser`, `VisionResponseStreamParser`, and `RuntimeController.handle_command()`.
- Produces:

```python
class TraceDirection(Enum):
    STM32_TX = "STM32_TX"
    VISION_TX = "VISION_TX"

@dataclass(frozen=True)
class ProtocolTraceEntry:
    sequence: int
    direction: TraceDirection
    packet: bytes
    monotonic_s: float

@dataclass(frozen=True)
class MockRunResult:
    success: bool
    mode: PuzzleMode
    piece_count: int | None
    responses: tuple[VisionResponse, ...]
    trace: tuple[ProtocolTraceEntry, ...]
    failure_reason: str | None
    elapsed_s: float

class MockStm32:
    def __init__(
        self,
        *,
        deliver_command_bytes: Callable[[bytes], None],
        ack_timeout_s: float = 1.0,
        ready_timeout_s: float = 30.0,
        action_timeout_s: float = 1.0,
    ) -> None
    def receive_visual_bytes(self, packet: bytes) -> None
    def run(self, mode: PuzzleMode) -> MockRunResult
```

- `deliver_command_bytes` must receive exact four-byte command packets; the application adapter feeds them through the real `CommandStreamParser` before calling the controller.
- The mock never calls `controller.snapshot()`, `session.snapshot()`, or a planner to choose its next request.

- [ ] **Step 1: Write a failing normal-flow protocol test**

Drive `MockStm32` with a scripted byte responder that returns ACK, READY count `2`, and literal PICK/PLACE packets. Assert STM32 TX order is mode, `0x11`, `0x12`, `0x21`, `0x22`, `0x00`, and that it never sends `0x11` before parsing READY.

- [ ] **Step 2: Run the focused tests and verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_mock_stm32.py
```

Expected: collection fails because `MockStm32` does not exist.

- [ ] **Step 3: Implement thread-safe receive queue, waits, and normal flow**

Record every complete packet with a monotonically increasing sequence. Wait separately for same-mode ACK, READY, and each matching action response. Derive request slot codes from the parsed READY count; validate theta is present only on PICK; send IDLE only after the final PLACE response.

- [ ] **Step 4: Add failure and stream-behavior tests**

Test ACK timeout, READY timeout after a valid ACK, malformed visual bytes, unexpected message order, READY count `1..4`, fragmented visual responses, and concatenated visual responses. Assert each failure reports a stable reason and does not send later action requests.

- [ ] **Step 5: Run focused and full regression tests**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_mock_stm32.py tests/test_runtime_response_protocol.py
/usr/bin/python3 -m pytest -q
```

Expected: all tests pass.

- [ ] **Step 6: Commit Task 4**

```bash
git add piece_vision/runtime/mock_stm32.py tests/test_mock_stm32.py
git commit -m "feat: simulate stm32 puzzle requests"
```

---

### Task 5: Runtime Application Composition and CLI

**Files:**
- Create: `piece_vision/runtime/application.py`
- Create: `tests/test_runtime_application.py`
- Create: `main.py`

**Interfaces:**
- Consumes: `OfflineCaseLoader`, concrete detector/mapper/solvers, `RuntimeController`, `MockStm32`, and `load_runtime_settings`.
- Produces:

```python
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

def build_image_application(
    *,
    image_path: str | Path,
    corners_path: str | Path,
    config_path: str | Path,
) -> RuntimeApplication

class RuntimeApplication:
    def run_mock(self, mode: PuzzleMode) -> RuntimeRunResult
    def stop(self) -> None

def write_runtime_result(
    result: RuntimeRunResult,
    output_dir: str | Path,
) -> Path

def main(argv: Sequence[str] | None = None) -> int
```

- Image composition uses runtime settings for detection, fixed/geometric solver parameters, targets, and `MotionFrame`, replacing only the file-based installation calibration with the selected offline case calibration.
- The command parser accepts exactly one of `--image` or `--camera`; `--mock-stm32` is required for this round's image mode.
- `--mode` accepts `01`, `02`, or `03`; default corner fixture is `tests/fixtures/real_a4_corners.json`, default config is `config/runtime_v1.json`, and default output is `artifacts/runtime_sim`.

- [ ] **Step 1: Write failing application boundary tests**

Construct an application with injected real session/controller codecs and lightweight planner data. Assert `RuntimeRunResult` reports ACK before READY, the exact count of PICK/PLACE responses, and final IDLE after the mock's final `0x00`.

- [ ] **Step 2: Run focused tests and verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_runtime_application.py
```

Expected: collection fails because `RuntimeApplication` and `RuntimeRunResult` do not exist.

- [ ] **Step 3: Implement composition and JSON-safe result conversion**

Build concrete `PieceDetector`, `CoordinateMapper`, `FixedPuzzleSolver`, `GeometricPuzzleSolver`, `PlannerRouter`, `MotionVectorTransform`, controller, command parser, and mock sink. Avoid an initialization cycle by creating a thread-safe forwarding sink whose target is set before any command is delivered.

Write `<image-stem>_mode_<mode>_runtime.json` containing:

```json
{
  "success": true,
  "mode": "0x01",
  "image_path": "黑底白纸3.jpg",
  "ack_before_ready": true,
  "piece_count": 4,
  "pick_responses": [],
  "place_responses": [],
  "trace": [],
  "final_phase": "idle",
  "failure_reason": null,
  "elapsed_s": 0.0
}
```

Populate response arrays and trace entries with decoded values and uppercase space-separated hex packets.

- [ ] **Step 4: Implement CLI validation and exit codes**

Return `0` only for a complete mock run ending IDLE, `2` for argument/image/config/calibration input errors, and `3` for planning/protocol simulation failure. Camera mode must load its configured calibration or fail clearly; it must not fabricate offline calibration and does not start real serial/web acceptance in this round.

- [ ] **Step 5: Test CLI behavior**

Test valid image arguments, missing image, missing fixture, illegal mode, image mode without `--mock-stm32`, and camera mode with missing calibration. Assert output JSON is produced for successful and planning-failure simulations.

- [ ] **Step 6: Run focused and full regression tests**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_runtime_application.py
/usr/bin/python3 -m py_compile main.py piece_vision/runtime/application.py
/usr/bin/python3 -m pytest -q
```

Expected: all tests pass and compilation succeeds.

- [ ] **Step 7: Commit Task 5**

```bash
git add main.py piece_vision/runtime/application.py tests/test_runtime_application.py
git commit -m "feat: compose modular puzzle runtime"
```

---

### Task 6: Six Real-Image End-to-End Acceptance

**Files:**
- Create: `tests/test_runtime_real_images.py`
- Modify only if a failing real regression proves a runtime integration defect: `piece_vision/runtime/application.py`, `piece_vision/runtime/runtime_controller.py`, `piece_vision/runtime/offline_case.py`, or `piece_vision/runtime/mock_stm32.py`
- Generate but do not commit: `artifacts/runtime_sim/`

**Interfaces:**
- Consumes: public `build_image_application()` and `RuntimeApplication.run_mock()`.
- Produces: six reproducible JSON protocol traces and one pytest parameterization covering three images by two modes.

- [ ] **Step 1: Add the six-case integration acceptance test**

```python
@pytest.mark.parametrize(
    ("image_name", "mode"),
    [
        ("黑底白纸3.jpg", PuzzleMode.FIXED_FOUR),
        ("黑底白纸3.jpg", PuzzleMode.UNKNOWN_WHITE),
        ("黑底白纸4.jpg", PuzzleMode.FIXED_FOUR),
        ("黑底白纸4.jpg", PuzzleMode.UNKNOWN_WHITE),
        ("黑底白纸5.jpg", PuzzleMode.FIXED_FOUR),
        ("黑底白纸5.jpg", PuzzleMode.UNKNOWN_WHITE),
    ],
)
def test_real_image_completes_protocol_loop(image_name, mode):
    app = build_image_application(
        image_path=image_name,
        corners_path="tests/fixtures/real_a4_corners.json",
        config_path="config/runtime_v1.json",
    )
    try:
        result = app.run_mock(mode)
    finally:
        app.stop()
    assert result.success is True
    assert result.ack_before_ready is True
    assert result.piece_count == 4
    assert len(result.pick_responses) == 4
    assert len(result.place_responses) == 4
    assert all(item.delta_theta_deg is not None for item in result.pick_responses)
    assert all(item.delta_theta_deg is None for item in result.place_responses)
    assert result.final_phase is SessionPhase.IDLE
```

- [ ] **Step 2: Run the integration test against the completed runtime**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_runtime_real_images.py -x
```

Expected: all six cases pass. This task adds acceptance coverage but no new
production behavior; if a case fails, treat it as a discovered integration
bug and begin a new RED → GREEN cycle in the owning unit-test file.

- [ ] **Step 3: Fix only the demonstrated integration defect**

For every observed failure, add or narrow a focused regression in the owning unit-test file before changing production code. Do not tune the fixed or geometric solver merely to make runtime orchestration pass; solver quality remains covered by its existing real-image tests.

- [ ] **Step 4: Run all six CLI acceptance commands**

```bash
for image in 黑底白纸3.jpg 黑底白纸4.jpg 黑底白纸5.jpg; do
  /usr/bin/python3 main.py --image "$image" --mode 01 --mock-stm32 --a4-corners tests/fixtures/real_a4_corners.json --output-dir artifacts/runtime_sim
  /usr/bin/python3 main.py --image "$image" --mode 02 --mock-stm32 --a4-corners tests/fixtures/real_a4_corners.json --output-dir artifacts/runtime_sim
done
```

Expected: all six commands return `0`, each terminal trace places VISION mode ACK before VISION READY, and six JSON result files are written.

- [ ] **Step 5: Verify mode `0x03` acknowledged failure**

Run:

```bash
/usr/bin/python3 main.py --image 黑底白纸3.jpg --mode 03 --mock-stm32 --a4-corners tests/fixtures/real_a4_corners.json --output-dir artifacts/runtime_sim
```

Expected: exit code `3`; trace contains `STM32_TX 66 03 03 77` followed by `VISION_TX 66 03 03 77`, contains no `VISION_TX 66 99`, and JSON reports `mode_not_implemented`.

- [ ] **Step 6: Run final verification**

Run:

```bash
/usr/bin/python3 -m pytest -q
/usr/bin/python3 -m py_compile main.py piece_vision/runtime/*.py
git status --short
```

Expected: every test passes, compilation succeeds, and only intended source/test/plan files plus ignored artifacts differ.

- [ ] **Step 7: Commit Task 6**

```bash
git add tests/test_runtime_real_images.py piece_vision/runtime/application.py piece_vision/runtime/runtime_controller.py piece_vision/runtime/offline_case.py piece_vision/runtime/mock_stm32.py
git commit -m "test: prove image-to-uart runtime loop"
```

## Final Review Checklist

- [ ] Compare every completion criterion in `docs/superpowers/specs/2026-07-30-modular-runtime-simulator-design.md` to a passing test or acceptance command.
- [ ] Confirm no plan task introduced a second protocol, fake end-to-end plan, hidden pixel-coordinate fallback, or mid-task `0x00` reset.
- [ ] Confirm all public signatures and field names in this plan match their implementation and tests.
- [ ] Run `rg -n "TBD|TODO|implement later|fill in details|Similar to Task" docs/superpowers/plans/2026-07-30-runtime-simulator-tdd.md` and resolve every match.
- [ ] Use `superpowers:verification-before-completion`, then `superpowers:finishing-a-development-branch`.
