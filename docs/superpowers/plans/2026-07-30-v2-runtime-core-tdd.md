# V2 Runtime Core TDD Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the Raspberry Pi runtime core implement the approved V2 motion-vector and UART session contract before camera/main-loop integration.

**Architecture:** Keep geometry, wire encoding, and session progression as three pure modules. `MotionVectorTransform` converts A4 millimetre targets into signed mechanism-home deltas, `protocol.py` converts typed values to exact bytes, and `PuzzleSession` exposes cached responses for exact slot request codes without hardware dependencies.

**Tech Stack:** Python 3.10, frozen dataclasses, NumPy-backed upstream geometry, pytest 6.

## Global Constraints

- Work only in branch `feature/v2-runtime-tdd` under the isolated worktree.
- Preserve UART `/dev/ttyAMA10`, `115200`, `8N1`, frame head `0x66`, and frame tail `0x77`.
- Encode `dx`, `dy`, and `theta` as signed big-endian `int16` values in `0.1 mm` and `0.1°`.
- PICK slot responses carry `dx`, `dy`, and `theta`; PLACE slot responses carry only `dx` and `dy`.
- READY is `[66][99][piece_count][checksum][77]`; it does not repeat the puzzle mode.
- Repeated last requests resend the same response; out-of-order requests are silent.
- Do not add the camera loop, Flask server, or real serial orchestration in this change.

---

### Task 1: Mechanism-home motion vectors

**Files:**
- Modify: `piece_vision/runtime/board_frame.py`
- Modify: `piece_vision/runtime/runtime_config.py`
- Modify: `config/runtime_v1.json`
- Modify: `tests/test_board_frame.py`
- Modify: `tests/test_runtime_config.py`

**Interfaces:**
- Consumes: `PiecePlacementPlan.pick_grip_mm`, `place_grip_mm`, and `delta_theta_deg` in the A4 top-left millimetre frame.
- Produces: `MotionFrame`, `MotionVectorTransform`, and `ControlMovePlan.pick_delta_mm/place_delta_mm`.

- [ ] **Step 1: Write failing motion-vector tests**

```python
def test_target_delta_subtracts_yellow_origin_and_magnet_home():
    transform = MotionVectorTransform(
        MotionFrame(magnet_home_yellow_mm=(0.0, 150.0))
    )
    assert transform.target_to_delta((88.5, 60.0)) == (-60.0, -90.0)


def test_plan_exposes_pick_and_place_as_mechanism_home_deltas():
    result = MotionVectorTransform(
        MotionFrame(magnet_home_yellow_mm=(0.0, 150.0))
    ).transform_plan(make_piece_plan())
    assert result.pick_delta_mm == (-88.5, -70.0)
    assert result.place_delta_mm == (71.5, -40.0)
```

Add a runtime-config test requiring:

```json
"control_frame": {
  "yellow_origin_x_a4_mm": 148.5,
  "magnet_home_yellow_mm": [0.0, 150.0]
}
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_board_frame.py tests/test_runtime_config.py
```

Expected: FAIL because `MotionFrame`, `MotionVectorTransform`, and `magnet_home_yellow_mm` are not implemented.

- [ ] **Step 3: Implement the smallest transparent transform**

```python
MECHANISM_DELTA_FRAME_ID = "mechanism_home_delta_mm"


@dataclass(frozen=True)
class MotionFrame:
    yellow_origin_x_a4_mm: float = 148.5
    magnet_home_yellow_mm: tuple[float, float] = (0.0, 0.0)
    frame_id: str = MECHANISM_DELTA_FRAME_ID


class MotionVectorTransform:
    def target_to_delta(self, point_a4_mm):
        x_a4, y_a4 = validate_a4_point(point_a4_mm)
        target_yellow = (
            x_a4 - self._frame.yellow_origin_x_a4_mm,
            y_a4,
        )
        return (
            target_yellow[0] - self._frame.magnet_home_yellow_mm[0],
            target_yellow[1] - self._frame.magnet_home_yellow_mm[1],
        )
```

`ControlMovePlan` stores `pick_delta_mm` and `place_delta_mm`; both only require finite two-value coordinates because physical travel limits belong to STM32.

- [ ] **Step 4: Run focused and dependent tests and verify GREEN**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_board_frame.py \
  tests/test_runtime_config.py \
  tests/test_planner_router.py
```

Expected: all selected tests PASS.

- [ ] **Step 5: Commit Task 1**

```bash
git add piece_vision/runtime/board_frame.py \
  piece_vision/runtime/runtime_config.py \
  config/runtime_v1.json \
  tests/test_board_frame.py \
  tests/test_runtime_config.py \
  docs/superpowers/plans/2026-07-30-v2-runtime-core-tdd.md
git commit -m "feat: convert puzzle targets to motion vectors"
```

---

### Task 2: Exact V2 UART codec

**Files:**
- Modify: `piece_vision/runtime/protocol.py`
- Modify: `tests/test_runtime_protocol.py`
- Modify: `tests/test_serial_transport.py`
- Modify: `tests/test_mode_selection.py`

**Interfaces:**
- Consumes: exact four-byte STM32 commands and `ControlMovePlan` scalar values.
- Produces: `pack_ready(piece_count)`, `pack_pick(request_code, delta_xy_mm, delta_theta_deg)`, and `pack_place(request_code, delta_xy_mm)`.

- [ ] **Step 1: Write failing exact-byte tests**

```python
def test_pack_exact_v2_frames():
    assert pack_ready(4) == bytes.fromhex("66 99 04 9D 77")
    assert pack_pick(
        CommandCode.PICK_1, (-60.0, -90.0), -160.0
    ) == bytes.fromhex("66 11 FD A8 FC 7C F9 C0 E7 77")
    assert pack_place(
        CommandCode.PLACE_1, (70.0, -70.0)
    ) == bytes.fromhex("66 12 02 BC FD 44 11 77")
```

Add parser tests for all eight slot commands and signed-coordinate boundary tests for `-3276.8 mm` through `3276.7 mm`.

- [ ] **Step 2: Run protocol and transport tests and verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_runtime_protocol.py \
  tests/test_serial_transport.py \
  tests/test_mode_selection.py
```

Expected: FAIL because V2 slot enums and packers do not exist and the old codec puts theta in PLACE.

- [ ] **Step 3: Implement the minimal codec**

Define:

```python
class CommandCode(IntEnum):
    IDLE = 0x00
    FIXED_FOUR = 0x01
    UNKNOWN_WHITE = 0x02
    UNKNOWN_POKER = 0x03
    PICK_1 = 0x11
    PLACE_1 = 0x12
    PICK_2 = 0x21
    PLACE_2 = 0x22
    PICK_3 = 0x31
    PLACE_3 = 0x32
    PICK_4 = 0x41
    PLACE_4 = 0x42
```

Implement:

```python
def pack_ready(piece_count: int) -> bytes:
    if type(piece_count) is not int or not 1 <= piece_count <= 4:
        raise ValueError("piece_count_must_be_in_range_1_to_4")
    return _pack(0x99, bytes((piece_count,)))


def pack_pick(
    request_code: CommandCode,
    delta_xy_mm: tuple[float, float],
    delta_theta_deg: float,
) -> bytes:
    if request_code not in PICK_COMMANDS:
        raise ValueError("request_code_must_be_pick_slot")
    x_value, y_value = _xy_pair(delta_xy_mm)
    payload = (
        _i16_bytes(_i16_tenth_mm(x_value, axis="x"))
        + _i16_bytes(_i16_tenth_mm(y_value, axis="y"))
        + _i16_bytes(_i16_tenth_deg(delta_theta_deg))
    )
    return _pack(int(request_code), payload)


def pack_place(
    request_code: CommandCode,
    delta_xy_mm: tuple[float, float],
) -> bytes:
    if request_code not in PLACE_COMMANDS:
        raise ValueError("request_code_must_be_place_slot")
    x_value, y_value = _xy_pair(delta_xy_mm)
    payload = (
        _i16_bytes(_i16_tenth_mm(x_value, axis="x"))
        + _i16_bytes(_i16_tenth_mm(y_value, axis="y"))
    )
    return _pack(int(request_code), payload)
```

Reject the wrong request kind, invalid piece counts, non-finite values, and values that cannot be represented after rounding to signed `int16`.

- [ ] **Step 4: Run focused tests and verify GREEN**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_runtime_protocol.py \
  tests/test_serial_transport.py \
  tests/test_mode_selection.py
```

Expected: all selected tests PASS.

- [ ] **Step 5: Commit Task 2**

```bash
git add piece_vision/runtime/protocol.py \
  tests/test_runtime_protocol.py \
  tests/test_serial_transport.py \
  tests/test_mode_selection.py
git commit -m "feat: implement slot-based V2 UART codec"
```

---

### Task 3: Cached slot session

**Files:**
- Modify: `piece_vision/runtime/puzzle_session.py`
- Modify: `tests/test_puzzle_session.py`

**Interfaces:**
- Consumes: `PuzzleMode`, exact PICK/PLACE `CommandCode`, and one to four `ControlMovePlan` values.
- Produces: READY/PICK/PLACE `SessionResponse` values with `piece_count`, `request_code`, `move_delta_mm`, and PICK-only `delta_theta_deg`.

- [ ] **Step 1: Write failing sequence and retry tests**

```python
def test_session_follows_exact_slot_sequence_and_finishes_without_all_done():
    session = prepared_session(2)
    assert session.handle_action(CommandCode.PICK_1).delta_theta_deg == -10.0
    assert session.handle_action(CommandCode.PLACE_1).delta_theta_deg is None
    assert session.handle_action(CommandCode.PICK_2).request_code is CommandCode.PICK_2
    assert session.handle_action(CommandCode.PLACE_2).request_code is CommandCode.PLACE_2
    assert session.snapshot().phase is SessionPhase.DONE


def test_only_last_request_is_idempotent_and_out_of_order_is_silent():
    session = prepared_session(2)
    first = session.handle_action(CommandCode.PICK_1)
    assert session.handle_action(CommandCode.PICK_1) == first
    assert session.handle_action(CommandCode.PICK_2) is None
```

Add tests that READY carries `piece_count`, fixed mode requires exactly four plans, unknown modes accept one to four plans, and reset clears cached request/response state.

- [ ] **Step 2: Run session tests and verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_puzzle_session.py
```

Expected: FAIL because the old state machine uses generic PICK/PLACE commands, puts theta in PLACE, and emits `ALL_DONE`.

- [ ] **Step 3: Implement the minimal exact-request state machine**

Build the expected command sequence from `piece_count`:

```python
(
    CommandCode.PICK_1,
    CommandCode.PLACE_1,
    CommandCode.PICK_2,
    CommandCode.PLACE_2,
    CommandCode.PICK_3,
    CommandCode.PLACE_3,
    CommandCode.PICK_4,
    CommandCode.PLACE_4,
)
```

For `handle_action(command)`:

```python
if command == last_request:
    return last_response
if command != expected_request:
    return None
response = response_for_exact_slot(command)
cache_and_advance(response)
return response
```

After the last PLACE response, enter `DONE` and wait for runtime code to process `0x00`; do not generate an `ALL_DONE` packet.

- [ ] **Step 4: Run session and runtime-core regression and verify GREEN**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_puzzle_session.py \
  tests/test_runtime_protocol.py \
  tests/test_board_frame.py
```

Expected: all selected tests PASS.

- [ ] **Step 5: Commit Task 3**

```bash
git add piece_vision/runtime/puzzle_session.py tests/test_puzzle_session.py
git commit -m "feat: add idempotent V2 puzzle session"
```

---

### Task 4: Full regression and contract audit

**Files:**
- Verify only; modify a task-owned file only if a regression exposes a real V2 compatibility bug.

**Interfaces:**
- Consumes: all three completed runtime-core modules.
- Produces: a clean feature branch ready for review and later main-program integration.

- [ ] **Step 1: Run the complete test suite**

```bash
/usr/bin/python3 -m pytest -q
```

Expected: zero failures.

- [ ] **Step 2: Compile all edited runtime modules**

```bash
/usr/bin/python3 -m py_compile \
  piece_vision/runtime/board_frame.py \
  piece_vision/runtime/runtime_config.py \
  piece_vision/runtime/protocol.py \
  piece_vision/runtime/puzzle_session.py
```

Expected: exit status `0`.

- [ ] **Step 3: Audit the diff and stale protocol names**

```bash
git diff main..HEAD --check
! rg -n "REQUEST_PICK|REQUEST_PLACE|pack_all_done|pack_mode_ready" \
  piece_vision/runtime tests
git status --short
```

Expected: no whitespace errors, no stale V1 protocol names in runtime/tests, and no uncommitted task files.

- [ ] **Step 4: Review branch history**

```bash
git log --oneline --decorate main..HEAD
```

Expected: one independently testable commit per completed TDD task.
