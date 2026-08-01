# Live Algorithm Monitor Runtime Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `main.py --camera` run the real camera, V2 UART service, and an isolated browser monitor for modes `0x00` through `0x03`.

**Architecture:** Extend the existing pure planner to publish both detection and solution images, add an isolated preview controller and Flask dashboard, then compose them with `LatestFrameCamera`, `SerialTransport`, and `RuntimeController`. Web-triggered planning never enters the UART session or sends packets.

**Tech Stack:** Python 3.10+, OpenCV, NumPy, Flask/Werkzeug, pyserial, pytest

## Global Constraints

- UART remains STM32-master V2 with `0x66` head, `0x77` tail, and 4-byte commands.
- Web modes never send UART packets and never call `RuntimeController.handle_command`.
- Web `0x00` clears only the preview state.
- Mode `0x03` remains explicitly unimplemented and produces no fabricated plan.
- `magnet_home_yellow_mm` remains `[0.0, 0.0]`.
- Planning requires valid 640×480 camera intrinsics and A4 plane mapping.
- The browser omits raw UART frames, exception stacks, and internal failure strings.

---

### Task 1: Publish Recognition and Solution Images

**Files:**
- Modify: `piece_vision/runtime/planner_router.py`
- Modify: `tests/test_planner_router.py`

**Interfaces:**
- Consumes: existing `PlannerRouter.plan(mode: PuzzleMode, frame: np.ndarray)`.
- Produces: `PlanningResult.solution_frame: np.ndarray | None` while retaining `annotated_frame`.

- [ ] **Step 1: Write failing planner image tests**

```python
def test_fixed_success_contains_detection_and_solution_images():
    result = router.plan(PuzzleMode.FIXED_FOUR, frame)
    assert result.annotated_frame.shape == (480, 640, 3)
    assert result.solution_frame.ndim == 3

def test_unknown_success_contains_geometric_solution_image():
    result = router.plan(PuzzleMode.UNKNOWN_WHITE, frame)
    assert result.solution_frame.ndim == 3
```

- [ ] **Step 2: Run the focused tests and confirm failure**

Run: `/usr/bin/python3 -m pytest tests/test_planner_router.py -q`

Expected: failure because `PlanningResult` has no `solution_frame`.

- [ ] **Step 3: Generate the correct visualization inside the existing plan pass**

Import `draw_fixed_solution`, `draw_geometric_solution`, and
`fixed_e_problem_templates`. Add `solution_frame=None` as a compatible
dataclass default. On successful fixed and geometric results, render the
corresponding A4 visualization from the already computed observations and
solution object.

- [ ] **Step 4: Run planner tests**

Run: `/usr/bin/python3 -m pytest tests/test_planner_router.py tests/test_runtime_controller.py -q`

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add 26DianSai/piece_vision/runtime/planner_router.py \
  26DianSai/tests/test_planner_router.py
git commit -m "feat: publish runtime solution visualizations"
```

### Task 2: Isolated Web Preview Controller

**Files:**
- Create: `piece_vision/runtime/preview_controller.py`
- Create: `tests/test_preview_controller.py`

**Interfaces:**
- Consumes:
  - `FrameSource.latest(copy_frame=True) -> FrameSnapshot | None`
  - `PlannerRouter.plan(mode, frame) -> PlanningResult`
  - `MotionVectorTransform.transform_plans(plans) -> tuple[ControlMovePlan, ...]`
- Produces:
  - `PreviewPhase`
  - `PreviewSnapshot`
  - `PreviewController.request_mode(mode: PuzzleMode | None) -> None`
  - `PreviewController.snapshot() -> PreviewSnapshot`
  - `PreviewController.stop() -> None`

- [ ] **Step 1: Write failing state and isolation tests**

```python
def test_idle_clears_preview_without_planning():
    controller.request_mode(PuzzleMode.FIXED_FOUR)
    assert controller.wait_until_settled(1.0)
    controller.request_mode(None)
    assert controller.snapshot().phase is PreviewPhase.IDLE

def test_success_exposes_both_images_and_control_vectors():
    controller.request_mode(PuzzleMode.FIXED_FOUR)
    assert controller.wait_until_settled(1.0)
    snapshot = controller.snapshot()
    assert snapshot.phase is PreviewPhase.SUCCESS
    assert snapshot.control_plans[0].pick_delta_mm == expected_pick

def test_poker_reports_unimplemented_without_plans():
    controller.request_mode(PuzzleMode.UNKNOWN_POKER)
    assert controller.wait_until_settled(1.0)
    assert controller.snapshot().phase is PreviewPhase.UNIMPLEMENTED
```

- [ ] **Step 2: Run tests and confirm import failure**

Run: `/usr/bin/python3 -m pytest tests/test_preview_controller.py -q`

Expected: import failure for `piece_vision.runtime.preview_controller`.

- [ ] **Step 3: Implement one-worker preview state machine**

Use a condition-protected immutable snapshot. Copy input/output images at the
boundary. Use a generation counter so an obsolete worker cannot overwrite a
newer `0x00` clear or mode selection. Map internal failures to public phases
`IDLE`, `ANALYZING`, `SUCCESS`, `UNIMPLEMENTED`, and `NOT_READY`.

- [ ] **Step 4: Run preview tests**

Run: `/usr/bin/python3 -m pytest tests/test_preview_controller.py -q`

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add 26DianSai/piece_vision/runtime/preview_controller.py \
  26DianSai/tests/test_preview_controller.py
git commit -m "feat: add isolated algorithm preview controller"
```

### Task 3: Flask Algorithm Monitor

**Files:**
- Create: `piece_vision/runtime/web_dashboard.py`
- Create: `tests/test_web_dashboard.py`

**Interfaces:**
- Consumes:
  - `WebSettings`
  - `PreviewController.request_mode`
  - `PreviewController.snapshot`
- Produces:
  - `create_dashboard_app(preview, settings) -> Flask`
  - `WebDashboard.start() -> None`
  - `WebDashboard.stop() -> None`

- [ ] **Step 1: Write failing HTTP tests**

```python
def test_mode_endpoint_maps_00_to_clear_and_01_to_fixed():
    client.post("/api/mode", json={"mode": "01"})
    assert preview.requested[-1] is PuzzleMode.FIXED_FOUR
    client.post("/api/mode", json={"mode": "00"})
    assert preview.requested[-1] is None

def test_status_contains_only_monitor_fields():
    payload = client.get("/api/status").get_json()
    assert set(payload) == {"phase", "mode", "plans", "has_detection", "has_solution"}
    assert "failure_reason" not in payload

def test_images_are_jpeg_when_available():
    response = client.get("/image/detection.jpg")
    assert response.status_code == 200
    assert response.mimetype == "image/jpeg"
```

- [ ] **Step 2: Run tests and confirm import failure**

Run: `/usr/bin/python3 -m pytest tests/test_web_dashboard.py -q`

Expected: import failure for `piece_vision.runtime.web_dashboard`.

- [ ] **Step 3: Implement the monitor page and HTTP API**

Build a single responsive page with mode buttons, side-by-side result images,
and a motion-plan table. Poll `/api/status`; append a cache-busting query to
JPEG URLs when a new generation arrives. Reject non-JSON and unknown modes
with HTTP 400. Encode BGR images with the configured JPEG quality.

- [ ] **Step 4: Implement a stoppable Werkzeug server**

Use `werkzeug.serving.make_server(settings.host, settings.port, app,
threaded=True)`, start `serve_forever` in a daemon thread, and call
`shutdown()` plus `join()` in `stop()`.

- [ ] **Step 5: Run dashboard tests**

Run: `/usr/bin/python3 -m pytest tests/test_web_dashboard.py -q`

Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add 26DianSai/piece_vision/runtime/web_dashboard.py \
  26DianSai/tests/test_web_dashboard.py
git commit -m "feat: add puzzle algorithm monitor page"
```

### Task 4: Compose the Real Camera Runtime

**Files:**
- Modify: `piece_vision/runtime/application.py`
- Create: `tests/test_live_runtime_application.py`
- Modify: `config/runtime_v1.json`
- Modify: `tests/test_runtime_config.py`

**Interfaces:**
- Consumes: runtime settings, calibration loader, camera, planner, motion
  transform, UART controller, serial transport, preview controller, dashboard.
- Produces:
  - `LiveRuntimeApplication.start() -> None`
  - `LiveRuntimeApplication.run_forever() -> None`
  - `LiveRuntimeApplication.stop() -> None`
  - `build_live_application(config_path) -> LiveRuntimeApplication`

- [ ] **Step 1: Write failing composition and cleanup tests**

```python
def test_live_runtime_starts_camera_before_serial_and_dashboard():
    app.start()
    assert events == ["camera.start", "serial.start", "dashboard.start"]

def test_live_runtime_stop_is_idempotent_and_reverses_services():
    app.start()
    app.stop()
    app.stop()
    assert events[-4:] == [
        "dashboard.stop", "serial.stop", "controller.stop", "camera.stop"
    ]

def test_default_plane_mapping_uses_existing_filename():
    settings = load_runtime_settings(ROOT / "config/runtime_v1.json")
    assert settings.plane_mapping_path.name == "a4_plane_mapping.yaml"
```

- [ ] **Step 2: Run tests and confirm missing live composition**

Run: `/usr/bin/python3 -m pytest tests/test_live_runtime_application.py tests/test_runtime_config.py -q`

Expected: failure because `LiveRuntimeApplication` is absent and the configured
mapping name is `a4_highest_center.yaml`.

- [ ] **Step 3: Implement the live composition**

Load calibration once, create one `PlannerRouter`, protect its `plan` call with
a shared lock wrapper, and inject it into both controllers. Wire
`SerialTransport.start(controller.handle_command)` and use
`SerialTransport.send` as the UART sink. Start camera first, then serial and
dashboard. Stop in reverse order and make partial-start cleanup safe.

- [ ] **Step 4: Replace the camera CLI stub**

For `--camera`, do not require `--mode` or `--mock-stm32`. Build the live
application, print the monitor URL, run until `KeyboardInterrupt`, then stop and
return 0. Preserve the existing offline `--image --mode --mock-stm32` path.

- [ ] **Step 5: Correct the plane-mapping path**

Change `config/runtime_v1.json` to
`"plane_mapping_path": "../calibration/configs/a4_plane_mapping.yaml"` and
keep `"magnet_home_yellow_mm": [0.0, 0.0]`.

- [ ] **Step 6: Run live composition and CLI tests**

Run: `/usr/bin/python3 -m pytest tests/test_live_runtime_application.py tests/test_runtime_application.py tests/test_runtime_config.py -q`

Expected: all pass.

- [ ] **Step 7: Commit**

```bash
git add 26DianSai/piece_vision/runtime/application.py \
  26DianSai/tests/test_live_runtime_application.py \
  26DianSai/config/runtime_v1.json \
  26DianSai/tests/test_runtime_config.py
git commit -m "feat: compose real camera uart monitor runtime"
```

### Task 5: Full and Raspberry Pi Verification

**Files:**
- Modify only if a verification failure identifies an in-scope defect.

**Interfaces:**
- Verifies the complete public command:
  `python3 main.py --camera --config config/runtime_v1.json`.

- [ ] **Step 1: Run the complete local suite**

Run: `/usr/bin/python3 -m pytest -q`

Expected: all existing and new tests pass.

- [ ] **Step 2: Check source and configuration**

Run:

```bash
/usr/bin/python3 -m py_compile main.py piece_vision/runtime/*.py
git diff --check
```

Expected: both commands exit 0.

- [ ] **Step 3: Synchronize the committed source to the Raspberry Pi**

Use `rsync` over `pi@10.206.116.221`, excluding `.git`, `artifacts`,
`__pycache__`, and the Raspberry Pi's existing `calibration/configs/*.yaml`.
Do not overwrite the two installed calibration files.

- [ ] **Step 4: Validate Raspberry Pi prerequisites**

Run remotely:

```bash
cd ~/Desktop/Dian_sai/26DianSai
python3 -m pytest -q
python3 -m py_compile main.py piece_vision/runtime/*.py
test -r /dev/video0
test -r /dev/ttyAMA10
python3 -c "from piece_vision.calibration_io import load_coordinate_calibration; from piece_vision.runtime.runtime_config import load_runtime_settings; s=load_runtime_settings('config/runtime_v1.json'); load_coordinate_calibration(s.intrinsics_path, s.plane_mapping_path)"
```

Expected: tests and compile pass, devices are readable, calibration loads.

- [ ] **Step 5: Start the real program and probe the page**

Start `python3 main.py --camera --config config/runtime_v1.json` in a managed
remote session. Probe `http://127.0.0.1:5000/` and `/api/status`, then trigger
`0x01`, `0x02`, and `0x03` through `/api/mode`. Confirm `0x01/0x02` publish
images and plans when the board is visible, and `0x03` reports unimplemented.

- [ ] **Step 6: Record final evidence**

Report exact local/remote test counts, the monitor URL, device status,
calibration quality, and any physical scene condition that still needs the
user's intervention.
