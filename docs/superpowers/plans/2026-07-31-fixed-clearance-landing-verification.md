# Fixed Clearance and Landing Verification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give fixed mode the shared 3 mm mechanical clearance and add a non-solving, right-board landing verification workflow.

**Architecture:** The fixed solver receives the existing geometric clearance value. A dedicated landing verifier consumes the frozen calibration, original metric observations and absolute plans; the runtime and monitor only orchestrate and publish its diagnostics.

**Tech Stack:** Python 3.10, NumPy, OpenCV, Flask, pytest.

## Global Constraints

- Never re-register A4 or invoke a puzzle solver during landing verification.
- Reuse `placement_clearance_mm`; add no external geometry tolerance.
- Do not modify the STM32 UART protocol.
- Verification failures are diagnostic and never block or change the completed task.

---

### Task 1: Fixed-mode mechanical clearance

**Files:**
- Modify: `piece_vision/fixed_puzzle_solver.py`
- Modify: `piece_vision/runtime/planner_router.py`
- Modify: `piece_vision/fixed_visualizer.py`
- Test: `tests/test_fixed_puzzle_solver.py`
- Test: `tests/test_planner_router.py`

- [x] Write a failing test proving each fixed target centroid moves 3 mm outward and the place grip moves by the same vector.
- [x] Add `placement_clearance_mm` to the fixed solver and validate it.
- [x] Pass the existing geometric clearance from `PlannerRouter`.
- [x] Render commanded spaced polygons while preserving the nominal 100 x 60 mm outline.
- [x] Run fixed solver and router tests.

### Task 2: Pure landing geometry and right-board H mapping

**Files:**
- Create: `piece_vision/runtime/landing_verifier.py`
- Test: `tests/test_landing_verifier.py`

- [x] Write failing tests for position, angle, corresponding vertices, overlap and count failures.
- [x] Build the right-half mask from the frozen A4 corners.
- [x] Detect only through that mask and map with the frozen calibration.
- [x] Enumerate at most four piece assignments and produce an A4 overlay.
- [x] Reject piece/vertex count mismatch with explicit reasons.

### Task 3: Runtime history and manual verification trigger

**Files:**
- Modify: `piece_vision/runtime/planner_router.py`
- Modify: `piece_vision/runtime/runtime_controller.py`
- Modify: `piece_vision/runtime/official_task_monitor.py`
- Test: `tests/test_runtime_controller.py`
- Test: `tests/test_official_task_monitor.py`

- [x] Freeze metric observations, calibration, mode and absolute plans.
- [x] Append absolute target, camera origin and sent X/Y per committed action.
- [x] Permit verification only in `DONE`, run it off the UART thread and publish the result.
- [x] Prove verification does not call the planner again.

### Task 4: Dashboard and application composition

**Files:**
- Modify: `piece_vision/runtime/application.py`
- Modify: `piece_vision/runtime/web_dashboard.py`
- Test: `tests/test_web_dashboard.py`

- [x] Add the action history table.
- [x] Add a DONE-only verification button, result image and per-piece metrics.
- [x] Add JSON and JPEG endpoints.
- [x] Wire the live runtime to a configured verifier.

### Task 5: Full verification and deployment

- [x] Run `/usr/bin/python3 -m pytest -q`.
- [x] Run `/usr/bin/python3 -m compileall -q piece_vision main.py`.
- [x] Run `git diff --check`.
- [x] Merge to `feature/robust-puzzle-enumeration`.
- [x] Deploy code without overwriting Raspberry Pi `config/runtime_v1.json`.
- [x] Run Pi-side focused tests and verify `/api/status`.
