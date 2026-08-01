# Mode 0x01 Real-Image Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the fixed four-template mode solve real images 3/4/5 and write a visual proof of the reconstructed `100 × 60 mm` rectangle.

**Architecture:** Keep `FixedTemplateMatcher` and `FixedPuzzleSolver` unchanged because they already enumerate cyclic vertices and the global 4! template assignment without scale or reflection. Adjust only explicit runtime acceptance parameters, then add a fixed-mode offline runner and a dedicated metric visualizer around the existing detector, mapper, templates, and solver.

**Tech Stack:** Python 3.10, OpenCV, NumPy, pytest, JSON-compatible configuration.

## Global Constraints

- Mode `0x01` calls only `FixedPuzzleSolver`; modes `0x02` and `0x03` do not change.
- Exact template geometry is immutable; scaling and reflection remain forbidden.
- `polygon.epsilon_ratio` is exactly `0.0125`.
- `max_fit_rms_mm` is exactly `2.5` and never grows after failure.
- Fixed target is `origin_xy_mm=(252.75, 55.0)`, `rotation_deg=90.0`.
- The real-image A4 corners are test-only and never become production calibration.
- Use `/usr/bin/python3` for all verification.

---

### Task 1: Explicit fixed-mode runtime parameters

**Files:**
- Modify: `config/runtime_v1.json`
- Modify: `tests/test_runtime_config.py`
- Test: `tests/test_detector.py`

**Interfaces:**
- Consumes: `load_runtime_settings(path) -> RuntimeSettings`.
- Produces: runtime `DetectionParams.polygon.epsilon_ratio == 0.0125` and `TemplateMatchParams.max_fit_rms_mm == 2.5`.

- [ ] **Step 1: Write the failing configuration expectations**

Update the repository and temporary-payload assertions:

```python
assert settings.detection_params.polygon.epsilon_ratio == pytest.approx(
    0.0125
)
assert settings.match_params.max_fit_rms_mm == pytest.approx(2.5)
```

Keep the existing real detector requirement:

```python
assert sorted(len(piece.vertices_px) for piece in result.pieces) == [
    3, 4, 4, 4
]
```

- [ ] **Step 2: Run the focused tests and verify the old configuration fails**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_runtime_config.py \
  tests/test_detector.py
```

Expected: FAIL because the repository fixed threshold is still `2.0` and/or
the polygon epsilon is still `0.01`.

- [ ] **Step 3: Update the explicit repository configuration**

Use:

```json
"fixed_puzzle": {
  "target_origin_xy_mm": [252.75, 55.0],
  "target_rotation_deg": 90.0,
  "max_fit_rms_mm": 2.5
}
```

and:

```json
"epsilon_ratio": 0.0125
```

Update the test payload to the same values.

- [ ] **Step 4: Run focused tests**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_runtime_config.py \
  tests/test_detector.py
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add config/runtime_v1.json tests/test_runtime_config.py
git commit -m "fix: tune fixed puzzle real image acceptance"
```

---

### Task 2: Fixed-mode still-image solver and metric proof image

**Files:**
- Create: `piece_vision/fixed_visualizer.py`
- Create: `demo_fixed_solve.py`
- Create: `tests/fixtures/real_a4_corners.json`
- Create: `tests/test_fixed_real_images.py`
- Modify: `calibration/README.md`

**Interfaces:**
- Consumes:
  - `PieceDetector.detect(frame, params, debug=True)`.
  - `CoordinateMapper.map_pieces(...)`.
  - `FixedPuzzleSolver.solve(observations, templates, target, params)`.
- Produces:

```python
solve_fixed_still_image(
    image_path: str | Path,
    corners_path: str | Path,
    output_dir: str | Path,
) -> dict[str, object]
```

and:

```python
draw_fixed_solution(
    observations: Sequence[MetricPieceObservation],
    result: FixedPuzzleResult,
    templates: Sequence[PieceTemplate],
    target: TargetPlacement,
    scale_px_per_mm: int = 3,
) -> np.ndarray
```

- [ ] **Step 1: Write the failing three-image end-to-end test**

```python
@pytest.mark.parametrize(
    "image_name",
    ["黑底白纸3.jpg", "黑底白纸4.jpg", "黑底白纸5.jpg"],
)
def test_fixed_real_image_produces_known_rectangle(tmp_path, image_name):
    result = solve_fixed_still_image(
        image_path=image_name,
        corners_path="tests/fixtures/real_a4_corners.json",
        output_dir=tmp_path,
    )
    assert result["detected_count"] == 4
    assert sorted(result["vertex_counts_px"]) == [3, 4, 4, 4]
    assert result["success"] is True
    assert [plan["template_id"] for plan in result["plans"]] == [1, 2, 3, 4]
    assert max(plan["fit_rms_mm"] for plan in result["plans"]) <= 2.5
    stem = Path(image_name).stem
    assert (tmp_path / f"{stem}_fixed_detected.jpg").is_file()
    assert (tmp_path / f"{stem}_fixed_solution.png").is_file()
    assert (tmp_path / f"{stem}_fixed_result.json").is_file()
```

- [ ] **Step 2: Run the test and verify the missing fixed demo failure**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_fixed_real_images.py
```

Expected: collection error because `demo_fixed_solve` does not exist.

- [ ] **Step 3: Implement the test-only still-image calibration**

`solve_fixed_still_image()` must:

1. load the native image and its exact fixture entry;
2. verify native size;
3. resize to `640 × 480`;
4. scale the four fixture corners;
5. create zero-distortion test intrinsics;
6. compute the corner-to-A4 homography;
7. detect with `epsilon_ratio=0.0125`;
8. map to A4 millimeters;
9. solve with fixed templates, the approved target, and `2.5 mm`.

The fixture content is:

```json
{
  "黑底白纸3.jpg": {
    "image_size_px": [1706, 1279],
    "corners_px_tl_tr_br_bl": [[0, 38], [1705, 0], [1705, 1278], [0, 1278]]
  },
  "黑底白纸4.jpg": {
    "image_size_px": [1706, 1279],
    "corners_px_tl_tr_br_bl": [[0, 160], [1628, 54], [1705, 1264], [43, 1278]]
  },
  "黑底白纸5.jpg": {
    "image_size_px": [1706, 1279],
    "corners_px_tl_tr_br_bl": [[0, 104], [1672, 11], [1705, 1278], [0, 1278]]
  }
}
```

- [ ] **Step 4: Implement the fixed metric visualizer**

Draw an `891 × 630` BGR A4 canvas. For each plan:

```python
target_vertices = (
    target_rotation @ template.vertices_local_mm.T
).T + np.asarray(target.origin_xy_mm)
```

Draw current observations on the left, exact target templates on the right,
the yellow divider, target rectangle outline, pick/place points,
`instance_id → template_id`, execution order, and `delta_theta`.

- [ ] **Step 5: Implement JSON and CLI artifacts**

CLI:

```bash
/usr/bin/python3 demo_fixed_solve.py 黑底白纸3.jpg \
  --a4-corners tests/fixtures/real_a4_corners.json \
  --output-dir artifacts/fixed_solver
```

Return `0` on success, `2` on unreadable input/fixture, and `3` on
detection/mapping/solver failure.

- [ ] **Step 6: Run the three-image test**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_fixed_real_images.py
```

Expected: PASS.

- [ ] **Step 7: Document the fixture boundary**

State in `calibration/README.md` that
`tests/fixtures/real_a4_corners.json` is only for the three legacy still
images and cannot replace final Raspberry Pi calibration.

- [ ] **Step 8: Commit**

```bash
git add \
  piece_vision/fixed_visualizer.py \
  demo_fixed_solve.py \
  tests/fixtures/real_a4_corners.json \
  tests/test_fixed_real_images.py \
  calibration/README.md
git commit -m "feat: prove fixed puzzle plans on real images"
```

---

### Task 3: Generate evidence and run regression

**Files:**
- Create through the demo only: `artifacts/fixed_solver/*`
- Modify production or tests only if a regression exposes an in-scope defect.

**Interfaces:**
- Consumes: complete fixed still-image pipeline.
- Produces: three detected images, three fixed solution images, three JSON
  snapshots, passing full test evidence.

- [ ] **Step 1: Run all three CLIs**

```bash
for image in 黑底白纸3.jpg 黑底白纸4.jpg 黑底白纸5.jpg; do
  /usr/bin/python3 demo_fixed_solve.py "$image" \
    --a4-corners tests/fixtures/real_a4_corners.json \
    --output-dir artifacts/fixed_solver
done
```

Expected: all exit `0`.

- [ ] **Step 2: Inspect all three solution images**

Verify visually:

- all four exact template polygons form one rectangle;
- the rectangle is fully in the A4 right half;
- the long side follows A4 Y;
- labels, pick/place points, and angles are legible.

- [ ] **Step 3: Run fixed and runtime regression**

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_template_matcher.py \
  tests/test_fixed_templates.py \
  tests/test_fixed_puzzle_solver.py \
  tests/test_fixed_real_images.py \
  tests/test_runtime_config.py \
  tests/test_planner_router.py
```

Expected: PASS.

- [ ] **Step 4: Run the complete suite**

```bash
/usr/bin/python3 -m pytest -q
```

Expected: PASS.

- [ ] **Step 5: Check repository cleanliness and commit any test-driven fix**

```bash
git diff --check
git status --short
```

Do not stage the unrelated
`../My_DianSai/test/__pycache__/uart_loopback_test...pyc`.
