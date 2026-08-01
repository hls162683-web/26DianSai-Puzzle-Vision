# Fixed Four-Piece Puzzle Geometry V1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a camera-independent fixed-puzzle solver that identifies the
four known E-problem pieces in A4 millimeter coordinates and returns each
magnet pick point, final place point, and signed rotation.

**Architecture:** Preserve `PieceDetector` as the pixel-space boundary. Add
immutable metric-domain types, an exact four-template library, a rigid
Kabsch matcher with global one-to-one assignment, and a target-pose solver.
The V1 solver receives `MetricPieceObservation` values and has no dependency
on camera calibration, OpenCV images, UART, or actuator control.

**Tech Stack:** Python 3.10, NumPy, dataclasses, itertools, pytest 6.2;
OpenCV remains limited to the existing detector and its regression tests.

## Global Constraints

- Work only under `/home/qlf/DianSai/26DianSai`.
- Use `/usr/bin/python3` for every Python and pytest command.
- Preserve unrelated files and stage only the paths named by each task.
- Do not create a worktree for this round; the confirmed detector baseline
  and real-image fixtures already live in the current working tree.
- Use `frame_id="a4_landscape_top_left_mm"`, origin at the landscape A4
  top-left, X right, Y down, and millimeters.
- Public angles use degrees; positive rotation is clockwise in the camera/A4
  view; `delta_theta_deg` is normalized to `[-180.0, 180.0)`.
- Rigid fitting permits rotation and translation only: never reflection or
  scale fitting.
- Fixed mode requires exactly four observations, with exact three- or
  four-vertex polygons.
- `TemplateMatchParams.max_fit_rms_mm` is the only V1 match acceptance
  threshold and defaults to `2.0`.
- A runtime match failure returns no partial matches or placement plans.
- Keep all existing `PieceDetector` parameters and pixel-output semantics
  unchanged.
- Do not add calibration, `solvePnP`, unknown edge assembly, collision
  planning, UART, servo mapping, or actuator state logic.
- Design contract:
  `docs/superpowers/specs/2026-07-29-fixed-puzzle-v1-design.md`.

---

## File Map

### New production files

- `piece_vision/metric_types.py`: validated immutable values crossing the
  pixel-to-metric and matcher-to-planner boundaries.
- `piece_vision/fixed_templates.py`: exact four-piece target geometry and
  polygon-centroid calculation.
- `piece_vision/template_matcher.py`: cyclic vertex correspondence, rigid
  Kabsch fitting, and global four-way identity assignment.
- `piece_vision/fixed_puzzle_solver.py`: target centroids, angle deltas, and
  magnet grip-point mapping.

### New tests

- `tests/test_metric_types.py`
- `tests/test_fixed_templates.py`
- `tests/test_template_matcher.py`
- `tests/test_fixed_puzzle_solver.py`

### Modified files

- `piece_vision/__init__.py`: export the fixed-puzzle public API while
  preserving all existing detector exports.
- `tests/test_detector.py`: extend the explicit real-image regression from
  samples 1–2 to samples 1–5.

---

### Task 1: Metric-domain types and validation

**Files:**

- Create: `piece_vision/metric_types.py`
- Create: `tests/test_metric_types.py`

**Interfaces:**

- Consumes: NumPy arrays, scalar values, and XY tuples.
- Produces: `MetricPieceObservation`, `PieceTemplate`, `TargetPlacement`,
  `TemplateMatchParams`, `TemplateMatch`, `TemplateMatchingResult`,
  `PiecePlacementPlan`, and `FixedPuzzleResult`.

- [ ] **Step 1: Write failing tests for normalized immutable inputs**

Create tests that establish the exact public field names and defaults:

```python
from dataclasses import asdict

import numpy as np
import pytest

from piece_vision.metric_types import (
    MetricPieceObservation,
    PieceTemplate,
    TargetPlacement,
    TemplateMatchParams,
)


def test_metric_observation_copies_points_as_read_only_float64():
    source = np.array([[0, 0], [10, 0], [0, 10]], dtype=np.int32)
    observation = MetricPieceObservation(
        instance_id=7,
        vertices_mm=source,
        centroid_mm=(10 / 3, 10 / 3),
        grip_point_mm=(2, 2),
    )
    source[0] = (99, 99)

    assert observation.vertices_mm.dtype == np.float64
    assert observation.vertices_mm[0].tolist() == [0.0, 0.0]
    assert not observation.vertices_mm.flags.writeable
    assert observation.centroid_mm == pytest.approx((10 / 3, 10 / 3))
    assert observation.grip_point_mm == (2.0, 2.0)
    assert observation.frame_id == "a4_landscape_top_left_mm"


def test_target_and_match_params_are_transparent_dataclasses():
    assert asdict(TargetPlacement(origin_xy_mm=(175, 75))) == {
        "origin_xy_mm": (175.0, 75.0),
        "rotation_deg": 0.0,
        "frame_id": "a4_landscape_top_left_mm",
    }
    assert asdict(TemplateMatchParams()) == {"max_fit_rms_mm": 2.0}
```

Also parameterize rejection tests for:

- `instance_id <= 0`;
- `template_id <= 0`;
- point arrays not shaped `(N, 2)` with `N >= 3`;
- non-finite vertices, XY values, angles, and RMS values;
- empty `frame_id`;
- `max_fit_rms_mm <= 0`.

- [ ] **Step 2: Run the new type tests and verify the missing-module failure**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_metric_types.py
```

Expected: collection fails because `piece_vision.metric_types` does not yet
exist.

- [ ] **Step 3: Implement validation helpers and the public dataclasses**

Implement these exact public shapes:

```python
XY = tuple[float, float]


@dataclass(frozen=True)
class MetricPieceObservation:
    instance_id: int
    vertices_mm: np.ndarray
    centroid_mm: XY
    grip_point_mm: XY
    frame_id: str = "a4_landscape_top_left_mm"


@dataclass(frozen=True)
class PieceTemplate:
    template_id: int
    vertices_local_mm: np.ndarray


@dataclass(frozen=True)
class TargetPlacement:
    origin_xy_mm: XY
    rotation_deg: float = 0.0
    frame_id: str = "a4_landscape_top_left_mm"


@dataclass(frozen=True)
class TemplateMatchParams:
    max_fit_rms_mm: float = 2.0


@dataclass(frozen=True)
class TemplateMatch:
    instance_id: int
    template_id: int
    current_centroid_mm: XY
    current_theta_deg: float
    fit_rms_mm: float


@dataclass(frozen=True)
class TemplateMatchingResult:
    success: bool
    matches: list[TemplateMatch]
    failure_reason: str | None


@dataclass(frozen=True)
class PiecePlacementPlan:
    instance_id: int
    template_id: int
    current_centroid_mm: XY
    current_theta_deg: float
    target_centroid_mm: XY
    target_theta_deg: float
    delta_theta_deg: float
    pick_grip_mm: XY
    place_grip_mm: XY
    fit_rms_mm: float


@dataclass(frozen=True)
class FixedPuzzleResult:
    success: bool
    plans: list[PiecePlacementPlan]
    failure_reason: str | None
```

Array fields must be copied, converted to `float64`, and marked read-only.
XY fields must become two-element float tuples. Every public numeric value
must be finite.

- [ ] **Step 4: Run the focused tests**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_metric_types.py
```

Expected: all metric-type tests pass.

- [ ] **Step 5: Commit the metric boundary**

```bash
git add piece_vision/metric_types.py tests/test_metric_types.py
git commit -m "feat: add metric puzzle data types"
```

---

### Task 2: Exact four-piece template library

**Files:**

- Create: `piece_vision/fixed_templates.py`
- Create: `tests/test_fixed_templates.py`

**Interfaces:**

- Consumes: `PieceTemplate` from Task 1.
- Produces:
  `fixed_e_problem_templates() -> tuple[PieceTemplate, ...]` and internal
  helper `polygon_centroid_mm(vertices_mm) -> tuple[float, float]`.

- [ ] **Step 1: Write failing template geometry tests**

Assert the exact local target geometry:

```python
EXPECTED = {
    1: [[0, 0], [20, 0], [36, 12], [0, 20]],
    2: [[20, 0], [100, 0], [100, 60]],
    3: [[0, 20], [36, 12], [76, 42], [0, 30]],
    4: [[0, 30], [76, 42], [100, 60], [0, 60]],
}
```

Test these invariants:

- template IDs are exactly `[1, 2, 3, 4]`;
- vertex counts are `[4, 3, 4, 4]`;
- signed areas in the Y-down clockwise convention are
  `[480, 2400, 1080, 2040] mm²`;
- total area is exactly `6000 mm²`, matching `100 × 60`;
- polygon centroids are:

```python
{
    1: (13.666666666666666, 9.0),
    2: (73.33333333333333, 20.0),
    3: (33.111111111111114, 26.77777777777778),
    4: (40.03921568627451, 48.411764705882355),
}
```

- returned template arrays cannot be mutated;
- a zero-area polygon passed to `polygon_centroid_mm` raises `ValueError`.

- [ ] **Step 2: Run the focused test and verify it fails**

```bash
/usr/bin/python3 -m pytest -q tests/test_fixed_templates.py
```

Expected: collection fails because `piece_vision.fixed_templates` is
missing.

- [ ] **Step 3: Implement the immutable template library**

Define named points `A` through `Q` exactly as specified in the design.
Construct the four templates in target-rectangle coordinates and return
them sorted by `template_id`.

Implement the polygon centroid with the shoelace formula:

```text
cross_i = x_i*y_(i+1) - x_(i+1)*y_i
area2 = sum(cross_i)
cx = sum((x_i+x_(i+1))*cross_i) / (3*area2)
cy = sum((y_i+y_(i+1))*cross_i) / (3*area2)
```

Reject `area2 == 0`; do not add a configurable geometry tolerance.

- [ ] **Step 4: Run the focused tests**

```bash
/usr/bin/python3 -m pytest -q tests/test_fixed_templates.py
```

Expected: all template tests pass.

- [ ] **Step 5: Commit the fixed geometry**

```bash
git add piece_vision/fixed_templates.py tests/test_fixed_templates.py
git commit -m "feat: add exact four-piece templates"
```

---

### Task 3: Rigid template matching and global identity assignment

**Files:**

- Create: `piece_vision/template_matcher.py`
- Create: `tests/test_template_matcher.py`

**Interfaces:**

- Consumes: `Sequence[MetricPieceObservation]`,
  `Sequence[PieceTemplate]`, and optional `TemplateMatchParams`.
- Produces:

```python
class FixedTemplateMatcher:
    def match(
        self,
        observations: Sequence[MetricPieceObservation],
        *,
        templates: Sequence[PieceTemplate],
        params: TemplateMatchParams | None = None,
    ) -> TemplateMatchingResult:
        ...
```

`params=None` is exactly equivalent to `TemplateMatchParams()`. The matcher
stores no mutable configuration.

- [ ] **Step 1: Add reusable synthetic-observation helpers in the test**

The test helper must transform each template independently using:

```python
def rotation_matrix_deg(theta_deg):
    theta = np.deg2rad(theta_deg)
    return np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)],
    ])


def transform_points(points, theta_deg, translation):
    rotation = rotation_matrix_deg(theta_deg)
    return (rotation @ np.asarray(points).T).T + np.asarray(translation)
```

Use transformed polygon centroids as `centroid_mm`; set a finite interior
test grip point relative to each centroid.

- [ ] **Step 2: Write failing success-path matcher tests**

Cover:

- the templates in their original pose;
- independent known angles such as `25°, -70°, 135°, -179°`;
- independent translations;
- shuffled observation order;
- a different cyclic start vertex for every observation;
- result ordering by `template_id`;
- angle recovery within `1e-6°` for exact synthetic data;
- no scaling of either templates or observations.

- [ ] **Step 3: Write failing input and runtime-failure tests**

Programming errors must raise `ValueError`:

- duplicate observation `instance_id`;
- mixed observation `frame_id`;
- templates not exactly four;
- duplicate template IDs;
- `params` of the wrong type.

Runtime recognition failures must return empty matches:

```python
TemplateMatchingResult(
    success=False,
    matches=[],
    failure_reason="<reason>",
)
```

Exercise all four exact reasons:

- `wrong_piece_count`: fewer or more than four observations;
- `unmatchable_vertex_count`: at least one 5-vertex observation;
- `no_complete_assignment`: two triangle observations compete for the only
  triangle template;
- `fit_rms_exceeded`: the best complete assignment contains a piece whose
  RMS exceeds `max_fit_rms_mm`.

Mirror one asymmetric polygon and use a tight threshold to prove it cannot
be accepted as an ordinary rotation. Add bounded vertex noise under the
threshold and verify a successful result.

- [ ] **Step 4: Run the matcher tests and verify the missing-module failure**

```bash
/usr/bin/python3 -m pytest -q tests/test_template_matcher.py
```

Expected: collection fails because `piece_vision.template_matcher` does not
exist.

- [ ] **Step 5: Implement cyclic rigid fitting**

For every observation-template pair with the same vertex count:

1. enumerate all cyclic shifts of the observation vertices;
2. center the template and shifted observation;
3. compute `H = X_centered.T @ Y_centered`;
4. compute `U, _, Vt = np.linalg.svd(H)`;
5. compute `R = Vt.T @ U.T`;
6. if `det(R) < 0`, flip the final row of `Vt` before recomputing `R`;
7. compute translation, fitted vertices, and RMS;
8. retain the cyclic shift with minimum RMS.

Use:

```python
current_theta_deg = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
```

This matrix convention makes positive angles clockwise in the X-right,
Y-down A4 frame. Never reverse vertex order, estimate scale, or accept a
reflection matrix.

- [ ] **Step 6: Implement the four-way global assignment**

Sort templates by ID for deterministic ties. Build all compatible pair
fits, enumerate the 24 template permutations, and choose the finite
assignment with the smallest total RMS.

Return `no_complete_assignment` if no permutation is finite. After choosing
the best complete assignment, return `fit_rms_exceeded` if any assigned
piece exceeds the configured threshold. Otherwise produce one
`TemplateMatch` per piece, using the observation's measured centroid and
the fitted angle/RMS, sorted by `template_id`.

- [ ] **Step 7: Run focused and cumulative tests**

```bash
/usr/bin/python3 -m pytest -q tests/test_template_matcher.py
/usr/bin/python3 -m pytest -q \
  tests/test_metric_types.py \
  tests/test_fixed_templates.py \
  tests/test_template_matcher.py
```

Expected: both commands pass.

- [ ] **Step 8: Commit the matcher**

```bash
git add piece_vision/template_matcher.py tests/test_template_matcher.py
git commit -m "feat: match fixed pieces by rigid geometry"
```

---

### Task 4: Target poses and magnet grip-point planning

**Files:**

- Create: `piece_vision/fixed_puzzle_solver.py`
- Create: `tests/test_fixed_puzzle_solver.py`

**Interfaces:**

- Consumes: metric observations, fixed templates, explicit target placement,
  and optional match parameters.
- Produces:

```python
class FixedPuzzleSolver:
    def solve(
        self,
        observations: Sequence[MetricPieceObservation],
        *,
        templates: Sequence[PieceTemplate],
        target: TargetPlacement,
        params: TemplateMatchParams | None = None,
    ) -> FixedPuzzleResult:
        ...
```

- [ ] **Step 1: Write failing target-pose tests**

For `TargetPlacement(origin_xy_mm=(175, 75), rotation_deg=0)`, assert:

- target centroids equal each template centroid plus `(175, 75)`;
- all `target_theta_deg` values equal `0`;
- plans are sorted by template ID;
- each plan keeps the correct input `instance_id`, current centroid, pick
  point, current angle, and fit RMS.

For a nonzero target rotation, independently calculate:

```text
target_centroid =
    target_origin + R(target_rotation) * template_local_centroid
```

and assert every planned target centroid matches it.

- [ ] **Step 2: Write failing rotation and grip mapping tests**

Verify the exact public equations:

```text
delta_theta =
    wrap_to_minus_180_180(target_theta - current_theta)

current_grip_offset =
    pick_grip - current_centroid

place_grip =
    target_centroid + R(delta_theta) * current_grip_offset
```

Include:

- an off-centroid grip point;
- both positive and negative rotations;
- the `180°` boundary mapping to `-180°`;
- an identity case where current and target pose match;
- shuffled `instance_id` values proving identity order does not change the
  geometry.

The centroid form is the rigid transform `T_target * inverse(T_current)`
expressed around the measured current and target centroids. It preserves
the physical purple grip point relative to the paper.

- [ ] **Step 3: Write failing solver failure-propagation tests**

Assert:

- every matcher runtime failure becomes
  `FixedPuzzleResult(False, [], same_reason)`;
- no partial plans are returned;
- a target `frame_id` different from the observations raises `ValueError`;
- a non-`TargetPlacement` target raises `ValueError`.

- [ ] **Step 4: Run the solver tests and verify the missing-module failure**

```bash
/usr/bin/python3 -m pytest -q tests/test_fixed_puzzle_solver.py
```

Expected: collection fails because `piece_vision.fixed_puzzle_solver` does
not exist.

- [ ] **Step 5: Implement the fixed-puzzle solver**

The solver must:

1. call `FixedTemplateMatcher.match`;
2. return immediately on matching failure;
3. index observations by `instance_id` and templates by `template_id`;
4. calculate each local polygon centroid with
   `polygon_centroid_mm`;
5. rotate the local centroid about the explicit target origin;
6. normalize only `delta_theta_deg` to `[-180, 180)`;
7. rotate the current grip offset by `delta_theta_deg`;
8. produce four `PiecePlacementPlan` values sorted by template ID.

Keep `target_theta_deg` equal to the caller's finite
`TargetPlacement.rotation_deg`; do not silently choose a target location or
servo angle.

- [ ] **Step 6: Run focused and cumulative geometry tests**

```bash
/usr/bin/python3 -m pytest -q tests/test_fixed_puzzle_solver.py
/usr/bin/python3 -m pytest -q \
  tests/test_metric_types.py \
  tests/test_fixed_templates.py \
  tests/test_template_matcher.py \
  tests/test_fixed_puzzle_solver.py
```

Expected: all commands pass.

- [ ] **Step 7: Commit the solver**

```bash
git add piece_vision/fixed_puzzle_solver.py tests/test_fixed_puzzle_solver.py
git commit -m "feat: plan fixed puzzle target poses"
```

---

### Task 5: Public API and complete regression

**Files:**

- Modify: `piece_vision/__init__.py`
- Modify: `tests/test_detector.py`
- Modify: `tests/test_fixed_puzzle_solver.py`
- Test: all tests under `tests/`

**Interfaces:**

- Preserves all existing detector imports.
- Adds public imports for the metric types, `fixed_e_problem_templates`,
  `FixedTemplateMatcher`, and `FixedPuzzleSolver`.

- [ ] **Step 1: Write a failing public-API smoke test**

Add a focused test that imports these names directly from `piece_vision`:

```python
from piece_vision import (
    FixedPuzzleResult,
    FixedPuzzleSolver,
    FixedTemplateMatcher,
    MetricPieceObservation,
    PiecePlacementPlan,
    PieceTemplate,
    TargetPlacement,
    TemplateMatch,
    TemplateMatchParams,
    TemplateMatchingResult,
    fixed_e_problem_templates,
)
```

Construct four exact observations, call:

```python
result = FixedPuzzleSolver().solve(
    observations,
    templates=fixed_e_problem_templates(),
    target=TargetPlacement(origin_xy_mm=(175.0, 75.0)),
    params=TemplateMatchParams(max_fit_rms_mm=2.0),
)
```

Assert success, four plans, template IDs `[1, 2, 3, 4]`, and no failure
reason.

- [ ] **Step 2: Export the intended fixed-puzzle API**

Update `piece_vision.__all__` without removing or renaming any existing
detector symbol. Do not export private Kabsch, assignment, rotation, or
centroid helpers.

- [ ] **Step 3: Extend real-image detector regression to samples 1–5**

Parameterize the existing real-sample test over all five tracked images.
Use an explicit fixture profile:

```python
params = DetectionParams(
    polygon=PolygonParams(epsilon_ratio=0.0125),
)
result = PieceDetector().detect(frame, params=params, debug=True)
```

For every sample assert:

- exactly four accepted pieces;
- sorted vertex counts equal `[3, 4, 4, 4]`;
- exactly four debug candidates are accepted;
- the effective epsilon remains `0.0125`.

Do not change `PolygonParams.epsilon_ratio`'s production default of `0.01`.
The explicit `0.0125` profile records the current five-image baseline
without introducing a hidden detector threshold.

- [ ] **Step 4: Run the complete regression suite**

```bash
/usr/bin/python3 -m pytest -q
```

Expected: every old detector test and every new fixed-puzzle test passes.

- [ ] **Step 5: Run standalone syntax and import checks**

```bash
/usr/bin/python3 -m py_compile demo_detect.py piece_vision/*.py
/usr/bin/python3 -c \
  "from piece_vision import FixedPuzzleSolver, fixed_e_problem_templates"
```

Expected: both commands exit with status `0`.

- [ ] **Step 6: Inspect the final diff against the V1 boundary**

Run:

```bash
git diff --check
git status --short
```

Confirm that no calibration, UART, STM32, web preview, camera capture, or
actuator file changed.

- [ ] **Step 7: Commit the public integration**

```bash
git add piece_vision/__init__.py \
  tests/test_detector.py \
  tests/test_fixed_puzzle_solver.py
git commit -m "test: integrate fixed puzzle geometry API"
```

---

## V1 Completion Gate

Before declaring the round complete, run:

```bash
/usr/bin/python3 -m pytest -q
/usr/bin/python3 -m py_compile demo_detect.py piece_vision/*.py
git status --short
git log -6 --oneline
```

V1 is complete only when:

1. exact synthetic observations recover all four template identities and
   current angles;
2. all four target centroids, signed rotations, and purple grip-point
   destinations are correct;
3. invalid or unreliable inputs return no executable plans;
4. all five real images still yield four pieces using the explicit fixture
   epsilon;
5. existing detector behavior remains unchanged;
6. only the V1 geometry modules, their tests, and public exports were added.

After this gate, start a separate design/plan cycle for
`CoordinateMapper`: camera intrinsics, distortion correction, highest-pose
image-to-A4 homography, and construction of real
`MetricPieceObservation` values.
