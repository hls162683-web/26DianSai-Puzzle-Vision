# Intrinsics Web Calibration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone Flask page that captures only valid 7×7 circle-grid images and computes accepted camera intrinsics.

**Architecture:** Reuse `LatestFrameCamera` for `/dev/video0` and the existing calibration math. A stateful `IntrinsicsCaptureSession` owns one timestamped capture set, while a thin Flask app exposes preview, Capture, Finish, Reset, status, and the last successful overlay.

**Tech Stack:** Python 3.10, OpenCV, NumPy, Flask, pytest.

## Global Constraints

- Camera format is fixed at 640×480 MJPG, requested 60 FPS, one-frame buffer.
- Circle grid is symmetric 7×7 with 25.0 mm spacing.
- Circle detection runs only after Capture; failed captures are not saved.
- Finish requires at least 15 accepted views and preserves existing quality gates.
- Only an accepted result atomically replaces `calibration/configs/camera_intrinsics.yaml`.
- The program never opens the UART and is not an autostart service.

---

### Task 1: Capture-session state and valid-image persistence

**Files:**
- Create: `calibration/intrinsics_session.py`
- Test: `tests/test_intrinsics_session.py`

**Interfaces:**
- Consumes: `detect_circle_grid(frame) -> np.ndarray | None`.
- Produces: `IntrinsicsCaptureSession.capture(frame) -> CaptureResult` and `snapshot() -> SessionSnapshot`.

- [ ] Write tests proving a 49-point frame is saved as `capture_001.jpg`, a failed frame creates no file, accepted numbering is monotonic, and Reset creates a new timestamped directory without deleting the old one.
- [ ] Run `/usr/bin/python3 -m pytest -q tests/test_intrinsics_session.py` and verify failures are caused by the missing module.
- [ ] Implement immutable `CaptureResult`/`SessionSnapshot` data classes and a locked `IntrinsicsCaptureSession`. Save only accepted raw frames and keep the latest successful point overlay in memory.
- [ ] Re-run the test file and commit:

```bash
git add calibration/intrinsics_session.py tests/test_intrinsics_session.py
git commit -m "feat: add intrinsic capture session"
```

### Task 2: Calibration finalization and atomic output

**Files:**
- Modify: `calibration/intrinsics_session.py`
- Modify: `tests/test_intrinsics_session.py`

**Interfaces:**
- Consumes: all accepted frames in the current session plus `calibrate_intrinsics_from_observations()` and `intrinsics_meet_acceptance()`.
- Produces: `finish() -> CalibrationResult` containing success, message, valid image count, RMS, mean reprojection error, camera matrix, distortion coefficients, and output path.

- [ ] Add failing tests for fewer than 15 views, silent outlier rejection, quality-gate failure preserving an old output file, and successful temporary-save/load/`os.replace`.
- [ ] Run the focused tests and verify RED.
- [ ] Implement `finish()` with a calculating/frozen state. Use all accepted frames, existing quality gates, a sibling `.tmp` file, `load_camera_intrinsics()` verification, and atomic replace.
- [ ] Run the focused tests and commit:

```bash
git add calibration/intrinsics_session.py tests/test_intrinsics_session.py
git commit -m "feat: finalize intrinsic calibration atomically"
```

### Task 3: Standalone Flask calibration page

**Files:**
- Create: `calibration/intrinsics_web.py`
- Create: `calibration/templates/intrinsics.html`
- Create: `tests/test_intrinsics_web.py`

**Interfaces:**
- Consumes: `LatestFrameCamera`, `IntrinsicsCaptureSession`.
- Produces: `create_app(camera, session, jpeg_quality=60, preview_interval_s=0.05) -> Flask`.

- [ ] Add failing Flask-client tests for `/`, `/api/status`, `/api/capture`, `/api/finish`, `/api/reset`, `/video_feed`, and `/last_overlay.jpg`.
- [ ] Verify RED, then implement thin routes. Capture must use one copied latest frame; JSON must expose only accepted count, state, a short message, and final calibration values.
- [ ] Add a single-page template with raw MJPEG preview, accepted counter, last successful overlay, Capture, Finish & Calibrate, Reset, and final matrix/coefficients.
- [ ] Run the Flask tests and commit:

```bash
git add calibration/intrinsics_web.py calibration/templates/intrinsics.html tests/test_intrinsics_web.py
git commit -m "feat: add intrinsic calibration web page"
```

### Task 4: CLI lifecycle, regression, and Raspberry Pi smoke test

**Files:**
- Modify: `calibration/intrinsics_web.py`
- Modify: `calibration/README.md`
- Test: `tests/test_intrinsics_web.py`

**Interfaces:**
- Produces CLI:

```bash
/usr/bin/python3 -m calibration.intrinsics_web \
  --host 0.0.0.0 --port 5000 \
  --output calibration/configs/camera_intrinsics.yaml
```

- [ ] Add failing tests for CLI argument defaults, camera start failure, and guaranteed camera release on shutdown.
- [ ] Implement CLI composition with `CameraSettings()` and `LatestFrameCamera`; do not create a systemd unit.
- [ ] Document board movement, Capture/Finish behavior, output fields, and the exact launch command.
- [ ] Run `/usr/bin/python3 -m pytest -q`, verify all tests pass, and commit:

```bash
git add calibration/intrinsics_web.py calibration/README.md tests/test_intrinsics_web.py
git commit -m "docs: add web intrinsic calibration workflow"
```

- [ ] Deploy the merged branch to the Pi, verify `/dev/video0`, open `http://10.206.116.221:5000`, capture one valid frame, and confirm UART remains unused.

