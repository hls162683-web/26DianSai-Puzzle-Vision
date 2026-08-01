# Automatic A4 Registration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Automatically locate the current black A4 sheet and yellow divider on every live planning trigger, then use the resulting corners for both left-region detection and pixel-to-millimetre mapping.

**Architecture:** A new stateless registrar fits the yellow divider and three visible edges of the empty right half of the black sheet, validates the inferred full quadrilateral, and creates an immutable per-frame calibration. Live `PlannerRouter` instances use this result atomically; offline cases keep their explicit static calibration. `PieceDetector` receives the dynamic region mask and rejects contours clipped by its boundary.

**Tech Stack:** Python 3.10, OpenCV, NumPy, frozen dataclasses, pytest.

## Global Constraints

- Keep the V2 UART protocol unchanged.
- Keep camera intrinsics from YAML; dynamically replace only the plane mapping.
- Never fall back to stale static corners after live automatic registration fails.
- Run registration once per planning trigger and never during motion.
- Fixed mode requires exactly four pieces; unknown-white mode permits one through four.
- Do not implement poker mode or mechanical-home compensation.

---

### Task 1: Automatic board registrar

**Files:**
- Create: `piece_vision/runtime/board_registration.py`
- Create: `tests/test_board_registration.py`

**Interfaces:**
- Consumes: `np.ndarray` BGR frame and `CameraIntrinsics`.
- Produces: `BoardRegistrationParams`, `BoardRegistrationResult`, and `AutomaticA4Registrar.register(frame, intrinsics)`.

- [ ] **Step 1: Write failing synthetic-frame tests**

Create tests that draw a perspective black A4, a yellow midpoint line, four white polygons on the left, and a separate black mechanism below it. Assert literal expected corners within `4 px`, a non-empty left mask, and failure when the yellow divider is absent.

- [ ] **Step 2: Run tests and verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_board_registration.py
```

Expected: collection fails because `piece_vision.runtime.board_registration` does not exist.

- [ ] **Step 3: Implement yellow-line and paper-edge fitting**

Implement:

```python
@dataclass(frozen=True)
class BoardRegistrationParams:
    yellow_h_min: int = 15
    yellow_h_max: int = 45
    yellow_s_min: int = 70
    yellow_v_min: int = 70
    yellow_min_height_ratio: float = 0.35
    canny_low: int = 35
    canny_high: int = 100
    hough_threshold: int = 60
    hough_min_line_length_px: int = 110
    hough_max_line_gap_px: int = 30
    horizontal_slope_max: float = 0.25
    vertical_slope_max: float = 0.25
    right_edge_min_offset_px: int = 100
    right_edge_join_tolerance_px: int = 130
    min_board_area_ratio: float = 0.25
    max_board_area_ratio: float = 0.75
    min_board_aspect_ratio: float = 1.20
    max_board_aspect_ratio: float = 1.65
    min_inside_dark_fraction: float = 0.65
```

`AutomaticA4Registrar` must fit one yellow line, select the top/bottom/right paper edges from Hough segments, intersect them, infer left corners from yellow midpoints, and validate a TL/TR/BR/BL convex quadrilateral.

- [ ] **Step 4: Build dynamic calibration and mask**

Undistort detected raw corners with the supplied intrinsics, map them to literal board corners `[[0,0],[297,0],[297,210],[0,210]]`, construct `A4PlaneMapping` and `CoordinateCalibration`, and fill the TL/top-mid/bottom-mid/BL polygon as `left_region_mask`.

- [ ] **Step 5: Run registrar tests and verify GREEN**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_board_registration.py
```

Expected: all registrar tests pass.

### Task 2: Region-boundary rejection in the detector

**Files:**
- Modify: `piece_vision/types.py`
- Modify: `piece_vision/detector.py`
- Modify: `tests/test_detector.py`

**Interfaces:**
- Consumes: optional `region_mask: np.ndarray`.
- Produces: detection whose accepted contours are wholly inside an eroded copy of the region.

- [ ] **Step 1: Write failing boundary tests**

Add one white polygon wholly inside a mask and one white band clipped by the mask boundary. Assert that only the internal polygon is accepted and the clipped candidate contains `RejectReason.TOUCHES_REGION_BOUNDARY`.

- [ ] **Step 2: Run detector test and verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_detector.py
```

Expected: failure because `PieceDetector.detect()` has no `region_mask` argument.

- [ ] **Step 3: Implement explicit region masking**

Add `region_mask` validation, apply it to the raw white mask, keep area ratios based on the full image, and reject a contour when any contour point lies outside:

```python
cv2.erode(region_mask, np.ones((7, 7), np.uint8), iterations=1)
```

Use the new enum value `touches_region_boundary`.

- [ ] **Step 4: Run detector tests and verify GREEN**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_detector.py
```

Expected: all detector tests pass.

### Task 3: Atomic planner integration

**Files:**
- Modify: `piece_vision/runtime/planner_router.py`
- Modify: `piece_vision/runtime/application.py`
- Modify: `tests/test_planner_router.py`
- Modify: `tests/test_runtime_application.py`

**Interfaces:**
- Consumes: optional `registrar: AutomaticA4Registrar | None`.
- Produces: live plans using one registration result consistently for detection and coordinate mapping.

- [ ] **Step 1: Write failing integration tests**

Add a fake registrar returning a calibration and mask different from the constructor calibration. Assert the detector receives that exact mask and the mapper receives that exact dynamic calibration. Add a failure result and assert detector, mapper, and solvers are not called.

- [ ] **Step 2: Run planner tests and verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_planner_router.py tests/test_runtime_application.py
```

Expected: failures because `PlannerRouter` has no registrar dependency.

- [ ] **Step 3: Integrate one-shot registration**

When registrar is present, call it before detection. On success use its `left_region_mask` in `PieceDetector.detect()` and its `calibration` in `CoordinateMapper.map_pieces()`. On failure return `PlanningResult.failure("board_registration_failed")`. When registrar is absent, retain static offline behavior and build the existing left mask from static corners.

- [ ] **Step 4: Wire only live runtime to automatic registration**

`build_live_application()` constructs one `AutomaticA4Registrar` shared by the serialized planner. `build_image_application()` continues using static corner fixtures.

- [ ] **Step 5: Run integration tests and verify GREEN**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_planner_router.py tests/test_runtime_application.py
```

Expected: all selected tests pass.

### Task 4: Real-frame regression and Raspberry Pi validation

**Files:**
- Modify if tuning is required: `piece_vision/runtime/board_registration.py`
- Test: existing automatic-registration and planner tests

**Interfaces:**
- Consumes: current Raspberry Pi frame and prior successful live fixture.
- Produces: four accepted real pieces and current-frame dynamic corners.

- [ ] **Step 1: Run the registrar against both real frames**

Use the current captured frame at `/tmp/26diansai-roi-debug.BpIPpP/live.jpg` and the previous fixture at `/home/qlf/DianSai/.worktrees/live-left-roi/26DianSai/tests/fixtures/live_camera/mode01_left_four.jpg`. Print detected TL/TR/BR/BL, yellow line, accepted candidate count, and failure reason.

- [ ] **Step 2: Tune one registration variable at a time if required**

Only adjust a threshold when output identifies the rejected edge or validation check. Re-run synthetic and both real frames after each adjustment.

- [ ] **Step 3: Run fresh full local verification**

Run:

```bash
/usr/bin/python3 -m pytest -q
/usr/bin/python3 -m py_compile main.py piece_vision/runtime/*.py
git diff --check
```

Expected: zero failures and zero syntax/diff errors.

- [ ] **Step 4: Sync scoped files without overwriting calibration YAML**

Sync only changed source/tests/docs to `/home/pi/Desktop/Dian_sai/26DianSai`. Preserve `calibration/configs/` and the on-device runtime config.

- [ ] **Step 5: Restart and verify live mode**

Start:

```bash
cd /home/pi/Desktop/Dian_sai/26DianSai
python3 main.py --camera --config config/runtime_v1.json
```

Trigger local `0x01` on the current four-piece scene. Expected: four detected pieces, a solution image and four plans; the white strip above the paper is absent from accepted detections.

- [ ] **Step 6: Run full Raspberry Pi tests**

Run:

```bash
/usr/bin/python3 -m pytest -q
```

Expected: zero failures.

### Task 5: Engineering handoff

**Files:**
- Create: `docs/engineering-summaries/2026-07-30-automatic-a4-registration.md`
- Modify: `docs/engineering-summaries/LATEST.md`
- Modify: `docs/engineering-summaries/README.md`

- [ ] **Step 1: Record exact evidence**

Document detected current corners, real accepted piece count, local/Pi test counts, runtime PID, retained limitations, and that camera intrinsics remain static while plane mapping updates per trigger.

- [ ] **Step 2: Update latest-summary pointers**

Place the new summary first in `README.md` and point `LATEST.md` at it.

- [ ] **Step 3: Commit implementation and summary together**

Run:

```bash
git add piece_vision/runtime/board_registration.py piece_vision/runtime/planner_router.py piece_vision/runtime/application.py piece_vision/detector.py piece_vision/types.py tests/test_board_registration.py tests/test_planner_router.py tests/test_runtime_application.py tests/test_detector.py docs/engineering-summaries/2026-07-30-automatic-a4-registration.md docs/engineering-summaries/LATEST.md docs/engineering-summaries/README.md docs/superpowers/plans/2026-07-30-automatic-a4-registration.md
git commit -m "feat: auto-register a4 plane before planning"
```

Expected: one scoped implementation commit and a clean `26DianSai` worktree.
