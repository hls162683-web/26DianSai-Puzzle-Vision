# Optional Bottom And Camera Reference Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Allow A4 registration without a visible bottom edge and express motion vectors relative to the current camera principal-point projection plus a fixed magnet offset.

**Architecture:** `AutomaticA4Registrar` keeps direct four-edge registration as the preferred path and adds a constrained A4-aspect fallback when the bottom edge is absent. `PlannerRouter` publishes the per-trigger camera reference together with plans, and both runtime controllers pass that frozen reference into `MotionVectorTransform`.

**Tech Stack:** Python 3, NumPy, OpenCV, pytest, Flask monitor, existing V2 UART runtime.

## Global Constraints

- Top edge and yellow divider are mandatory.
- At least one side edge is mandatory.
- Bottom edge is optional and never permits stale-corner fallback.
- Motion is `Ptarget - (Pcamera + Pmagnet_offset)`.
- Camera X and Y references are mapped from the calibrated principal point on every trigger; only the fixed camera-to-magnet X offset is `0`.
- Existing `0x01`, `0x02`, `0x03`, frozen-plan, and protocol behavior must remain unchanged.

---

### Task 1: Optional bottom-edge registration

**Files:**
- Modify: `tests/test_board_registration.py`
- Modify: `piece_vision/runtime/board_registration.py`

**Interfaces:**
- Consumes: `AutomaticA4Registrar.register(frame, intrinsics)`
- Produces: the existing `BoardRegistrationResult`, with current-frame corners and no stale state

- [ ] **Step 1: Write failing tests**

Add real synthetic-frame tests that erase the bottom edge, retain top/yellow and
one or two side edges, and assert successful registration within a bounded
corner tolerance. Add the inverse case with both side edges erased and assert
`paper_edges_not_found`.

- [ ] **Step 2: Verify RED**

Run:

```bash
/usr/bin/python3 -m pytest tests/test_board_registration.py -q
```

Expected: the missing-bottom cases fail with `paper_edges_not_found`.

- [ ] **Step 3: Implement the minimum fallback**

Return an optional bottom line and optional left/right lines from edge
detection. Require top plus at least one side. When bottom is absent, estimate
the A4 image height from top width times `210/297`, advance along the downward
yellow direction, refine the distance with a visible yellow endpoint no farther
than 120% of the aspect prediction, create a predicted bottom line, and
intersect it with visible side lines. Infer only the missing side around the
yellow divider. Accept an observed bottom only when its yellow intersection is
within 30 px of the prediction. Reuse the existing contrast, convexity, area,
aspect, and image-margin validation.

- [ ] **Step 4: Verify GREEN**

Run:

```bash
/usr/bin/python3 -m pytest tests/test_board_registration.py -q
```

Expected: all board-registration tests pass.

### Task 2: Dynamic camera-reference motion vectors

**Files:**
- Modify: `tests/test_board_frame.py`
- Modify: `tests/test_planner_router.py`
- Modify: `tests/test_preview_controller.py`
- Modify: `tests/test_runtime_controller.py`
- Modify: `piece_vision/runtime/board_frame.py`
- Modify: `piece_vision/runtime/planner_router.py`
- Modify: `piece_vision/runtime/preview_controller.py`
- Modify: `piece_vision/runtime/runtime_controller.py`

**Interfaces:**
- Produces: `PlanningResult.camera_origin_yellow_mm: tuple[float, float] | None`
- Produces: `MotionVectorTransform.transform_plans(plans, *, camera_origin_yellow_mm)`

- [ ] **Step 1: Write failing transform and integration tests**

Use literal values to assert:

```text
target=(88.5, 60), camera=(0, 120), offset=(0, 10)
delta=(-60, -70)
```

Assert that a real calibrated planner maps `(cx, cy)` through its active
calibration, converts both mapped coordinates into the yellow frame, and
exposes them. Assert both controllers pass that same frozen reference into
their control plans.

- [ ] **Step 2: Verify RED**

Run:

```bash
/usr/bin/python3 -m pytest \
  tests/test_board_frame.py \
  tests/test_planner_router.py \
  tests/test_preview_controller.py \
  tests/test_runtime_controller.py -q
```

Expected: failures show the missing camera-reference result and transform
argument.

- [ ] **Step 3: Implement the frozen reference flow**

Validate the camera reference as a finite yellow-frame point. Add it to
successful `PlanningResult` values. In `PlannerRouter`, map the intrinsic
principal point with the same active calibration used for the pieces and emit
`(mapped_x - 148.5, mapped_y)`. Make `MotionVectorTransform` subtract both this
reference and the configured fixed magnet offset. Pass the result through both
preview and UART controllers before the plan is cached.

- [ ] **Step 4: Verify GREEN**

Run the focused command from Step 2 and expect all tests to pass.

### Task 3: Full verification, Pi deployment, and engineering handoff

**Files:**
- Create: `docs/engineering-summaries/2026-07-30-optional-bottom-camera-reference.md`
- Modify: `docs/engineering-summaries/LATEST.md`
- Modify: `docs/engineering-summaries/README.md`

**Interfaces:**
- Consumes: completed Task 1 and Task 2 behavior
- Produces: tested Raspberry Pi runtime and durable handoff state

- [ ] **Step 1: Run local verification**

```bash
/usr/bin/python3 -m pytest -q
/usr/bin/python3 -m compileall -q piece_vision main.py
git diff --check
```

- [ ] **Step 2: Deploy only tracked project changes**

Copy the changed source and tests to
`pi@10.206.116.221:/home/pi/Desktop/Dian_sai/26DianSai`, preserving the
Pi-only calibration YAML files.

- [ ] **Step 3: Verify and restart on Pi**

Run the full pytest and compile commands on the Pi, stop the old
`main.py --camera` process, start the same command with
`config/runtime_v1.json`, and probe `/api/status`.

- [ ] **Step 4: Exercise the real monitor**

Trigger `0x01` and `0x02` from the web monitor. Confirm valid frozen plans,
camera-relative Y values, and no change to the live-only observation behavior.

- [ ] **Step 5: Write the engineering summary and commit**

Record exact test counts, live evidence, coordinate formulas, process PID,
monitor URL, remaining magnet compensation, and known fallback limitations.
Update `LATEST.md` and `README.md`, then commit code, tests, design, plan, and
summary together.
