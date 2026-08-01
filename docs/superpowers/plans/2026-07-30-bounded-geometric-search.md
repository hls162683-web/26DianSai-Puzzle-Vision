# Mode 0x02 Bounded Geometric Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete mode `0x02` by assembling one to four unknown convex white pieces with bounded complete/partial edge enumeration and producing direct `pick_x, pick_y, place_x, place_y, delta_theta` plans.

**Architecture:** Keep `PieceDetector`, `CoordinateMapper`, `GeometricPuzzleSolver.solve()`, `PiecePlacementPlan`, mode routing, and UART contracts unchanged. Replace only the geometric solver internals with cached edge-contact relations, a deterministic width-24 beam over at most three connections, rasterized polygon-union validation, and the existing target/grip planner.

**Tech Stack:** Python 3.10, NumPy, OpenCV, pytest, dataclasses.

## Global Constraints

- Work only in `/home/qlf/DianSai/.worktrees/puzzle-runtime-v1/26DianSai` on `feature/puzzle-runtime-v1`.
- Support only one to four convex pieces with three to five vertices; concave/T pieces remain out of scope.
- Mode `0x01` continues to use `FixedPuzzleSolver`; mode `0x03` remains `mode_not_implemented`.
- Search at most 40000 expanded states and use an explicit adjustable deadline; offline development defaults to 10000 milliseconds and Raspberry Pi timing is tuned only after correctness is proven.
- Use only explicit `GeometricSolverParams`; do not add hidden acceptance thresholds.
- Preserve the landscape-A4 top-left millimeter frame and long-target-edge-along-Y convention.
- Use `polygon.epsilon_ratio=0.0125` for the three offline real-image fixtures.
- Follow red-green-refactor for every production behavior and commit after every task.

---

### Task 1: Explicit partial-search parameters

**Files:**
- Modify: `piece_vision/geometric_solver/types.py`
- Modify: `tests/test_geometric_types.py`

**Interfaces:**
- Consumes: existing `GeometricSolverParams`.
- Produces: validated fields `partial_edge_min_ratio`, `partial_edge_max_ratio`, `beam_width`, `max_solver_time_ms`, `max_hole_area_mm2`, and `union_raster_scale_px_per_mm`.

- [ ] **Step 1: Extend the serialization test before production code**

Add literal defaults to `test_geometric_defaults_are_explicit_and_serializable`:

```python
"partial_edge_min_ratio": 0.22,
"partial_edge_max_ratio": 1.0,
"beam_width": 24,
"max_solver_time_ms": 10000,
"max_hole_area_mm2": 150.0,
"union_raster_scale_px_per_mm": 2.0,
```

Add invalid cases for ratios outside `(0, 1)`, min greater than max, non-positive beam/time/scale, and negative hole area.

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_types.py
```

Expected: defaults/constructor tests fail because the new fields do not exist.

- [ ] **Step 3: Implement and validate the new dataclass fields**

Add the six fields to `GeometricSolverParams`; normalize float values with `_finite_float`; reject booleans for integer fields; and name the exact invalid field in every `ValueError`.

- [ ] **Step 4: Run focused and existing geometric tests**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_types.py tests/test_geometric_solver.py
```

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add piece_vision/geometric_solver/types.py tests/test_geometric_types.py
git commit -m "feat: configure bounded geometric search"
```

---

### Task 2: Complete and partial edge-contact relations

**Files:**
- Create: `piece_vision/geometric_solver/contacts.py`
- Modify: `piece_vision/geometric_solver/transforms.py`
- Create: `tests/test_geometric_contacts.py`

**Interfaces:**
- Consumes: `PuzzleEdge`, `GeometricSolverParams`, and row-vector rigid transforms.
- Produces:

```python
class ContactKind(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"

class AlignmentMode(str, Enum):
    COMPLETE = "complete"
    START = "start"
    MIDPOINT = "midpoint"
    END = "end"

@dataclass(frozen=True)
class EdgeContact:
    target_piece: int
    target_edge: int
    source_piece: int
    source_edge: int
    kind: ContactKind
    mode: AlignmentMode
    target_interval: tuple[float, float]
    source_interval: tuple[float, float]
    overlap_ratio: float
    normalized_length_error: float

def build_edge_contacts(
    target_edges: Sequence[PuzzleEdge],
    source_edges: Sequence[PuzzleEdge],
    params: GeometricSolverParams,
) -> tuple[EdgeContact, ...]

def align_reversed_intervals(
    source: PuzzleEdge,
    source_interval: tuple[float, float],
    target: PuzzleEdge,
    target_interval: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, float]
```

- [ ] **Step 1: Write failing relation tests**

Use literal 100 mm and 30 mm edges. Assert:

```python
[(c.mode, c.target_interval, c.source_interval) for c in contacts] == [
    (AlignmentMode.START, (0.0, 0.3), (0.0, 1.0)),
    (AlignmentMode.MIDPOINT, (0.35, 0.65), (0.0, 1.0)),
    (AlignmentMode.END, (0.7, 1.0), (0.0, 1.0)),
]
```

Also assert equal-length edges yield one `COMPLETE` relation, ratios below `0.22` yield none, ordering is deterministic, and inputs remain unchanged.

- [ ] **Step 2: Verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_contacts.py
```

Expected: import failure for the missing contact module.

- [ ] **Step 3: Implement immutable contacts and interval alignment**

Generate a single full relation when existing complete-edge tolerances pass. Otherwise generate `START`, `MIDPOINT`, and `END` relations when the shorter/longer ratio is within the explicit partial range. Align interval midpoints with reversed direction without scale or reflection.

- [ ] **Step 4: Verify contact geometry**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_contacts.py tests/test_geometric_edges.py
```

Expected: all pass; transformed short-segment endpoints coincide with the selected long-edge segment.

- [ ] **Step 5: Commit**

```bash
git add piece_vision/geometric_solver/contacts.py piece_vision/geometric_solver/transforms.py tests/test_geometric_contacts.py
git commit -m "feat: enumerate complete and partial edge contacts"
```

---

### Task 3: Polygon union, connectivity, holes, and rectangle validation

**Files:**
- Modify: `piece_vision/geometric_solver/validation.py`
- Modify: `tests/test_geometric_validation.py`

**Interfaces:**
- Consumes: one to four convex polygons and `union_raster_scale_px_per_mm`.
- Produces added `LayoutMetrics` values:

```python
union_area_mm2: float
hole_area_mm2: float
component_count: int
```

`measure_layout(polygons, *, raster_scale_px_per_mm=2.0)` keeps all existing fields and meanings.

- [ ] **Step 1: Write failing union tests**

Cover these hand-derived layouts:

- two `50×60` halves: one component, zero holes, fill approximately one;
- two separated `40×60` strips: two components and fill approximately `0.8`;
- four strips forming a rectangular ring: one enclosed hole with positive area;
- overlapping rectangles: union area does not double-count the overlap.

Use raster tolerance no tighter than one pixel converted back to square millimeters.

- [ ] **Step 2: Verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_validation.py
```

Expected: missing metric fields/signature behavior.

- [ ] **Step 3: Implement candidate-frame raster union**

Rotate points into the minimum-area-rectangle frame, add a two-pixel padding, rasterize each polygon into one union mask, and use connected components plus exterior flood fill to measure components and enclosed holes. Continue using exact convex intersection for pair-overlap limits.

- [ ] **Step 4: Enforce final validity**

Update `layout_is_allowed` to require:

```python
metrics.component_count == 1
metrics.hole_area_mm2 <= params.max_hole_area_mm2
metrics.fill_ratio >= params.min_rectangle_fill_ratio
```

The other dimension and overlap checks remain unchanged.

- [ ] **Step 5: Run validation and solver regressions**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_validation.py tests/test_geometric_solver.py
```

Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add piece_vision/geometric_solver/validation.py tests/test_geometric_validation.py
git commit -m "feat: validate geometric polygon unions"
```

---

### Task 4: Deterministic bounded three-connection beam search

**Files:**
- Replace: `piece_vision/geometric_solver/search.py`
- Modify: `tests/geometric_fixtures.py`
- Modify: `tests/test_geometric_search.py`

**Interfaces:**
- Consumes: cached ordered-pair `EdgeContact` tuples, local polygons, `GeometricSolverParams`.
- Preserves: `search_assemblies(...) -> list[AssemblyCandidate]`, `RigidPlacement`, `MatchedEdge`, and `AssemblyCandidate`.
- Extends `MatchedEdge` internally with contact kind, mode, and source/target intervals so target safety checks can compare the actual matched subsegments.

- [ ] **Step 1: Add a synthetic partial-edge fixture and failing test**

Add the known four-piece target partition:

```python
PARTIAL_DIAGONAL_PIECES = (
    np.array([[0, 0], [20, 0], [36, 12], [0, 20]], float),
    np.array([[20, 0], [100, 0], [100, 60]], float),
    np.array([[0, 20], [36, 12], [76, 42], [0, 30]], float),
    np.array([[0, 30], [76, 42], [100, 60], [0, 60]], float),
)
```

Scatter them with independent rigid transforms. Assert search returns a connected four-plan `100×60` candidate with fill at least `0.98` and three matches, including at least one partial relation.

- [ ] **Step 2: Verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_search.py::test_search_solves_split_diagonal_with_partial_contact
```

Expected: no solution from the complete-only search.

- [ ] **Step 3: Implement cached relation expansion**

Normalize each piece once, extract at most 20 total edges, prebuild ordered-pair contacts once, fix piece `0` at identity, and expand one unplaced piece through one contact to any placed piece. Compose relative transforms into the root frame and reject pair overlap immediately.

- [ ] **Step 4: Implement beam pruning and bounds**

After every depth:

- compute minimum-rectangle compact fill;
- compute boundary support in that rectangle frame;
- deduplicate by piece IDs, centers quantized to `2.5 mm`, and angles quantized to `3°`;
- sort deterministically by compact fill, boundary support, overlap, partial count, contact error, and signature;
- retain `params.beam_width`;
- stop at `max_search_states` or `max_solver_time_ms`.

Do not return a partial layout after either limit.

- [ ] **Step 5: Validate completed candidates**

For all fully placed states call `measure_layout(..., raster_scale_px_per_mm=params.union_raster_scale_px_per_mm)` and `layout_is_allowed`. Sort accepted candidates by final fill, overlap, holes, partial count, contact error, and signature.

- [ ] **Step 6: Run focused and legacy search tests**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_search.py tests/test_geometric_validation.py
```

Expected: the new partial fixture and all one-to-four/full-edge/state-bound tests pass.

- [ ] **Step 7: Commit**

```bash
git add piece_vision/geometric_solver/search.py tests/geometric_fixtures.py tests/test_geometric_search.py
git commit -m "feat: search bounded unknown puzzle assemblies"
```

---

### Task 5: Integrate partial contacts with target/grip planning

**Files:**
- Modify: `piece_vision/geometric_solver/solver.py`
- Modify: `tests/test_geometric_solver.py`
- Modify: `tests/test_planner_router.py`

**Interfaces:**
- Consumes: winning `AssemblyCandidate` with interval-aware `MatchedEdge`.
- Produces unchanged public `GeometricPuzzleResult` and `PiecePlacementPlan`.

- [ ] **Step 1: Write a failing end-to-end partial-plan test**

Solve scattered `PARTIAL_DIAGONAL_PIECES`; reconstruct target vertices from the plans; assert:

- four plans are returned;
- inferred size is approximately `100×60`;
- target long side lies along A4 Y;
- every `place_grip_mm` equals the rotated current grip offset plus target centroid;
- all `delta_theta_deg` values lie in `[-180, 180)`.

- [ ] **Step 2: Verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_solver.py::test_solver_plans_partial_diagonal_partition
```

Expected: no solution or an interval endpoint safety failure.

- [ ] **Step 3: Update safety checks**

Pass the explicit raster scale to exact-layout measurements. In `_target_layout_is_safe`, transform and compare only each match's stored source/target subsegment endpoints; do not compare the unused endpoints of a longer partial edge.

- [ ] **Step 4: Prove mode isolation**

Keep/add router assertions that mode `0x01` calls only `FixedPuzzleSolver`, mode `0x02` calls only `GeometricPuzzleSolver`, and mode `0x03` remains unimplemented.

- [ ] **Step 5: Run planner and solver tests**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_solver.py tests/test_planner_router.py
```

Expected: all pass with unchanged public output types.

- [ ] **Step 6: Commit**

```bash
git add piece_vision/geometric_solver/solver.py tests/test_geometric_solver.py tests/test_planner_router.py
git commit -m "feat: plan partial-edge puzzle placements"
```

---

### Task 6: Real-image demo, artifacts, timing, and full regression

**Files:**
- Create: `piece_vision/geometric_visualizer.py`
- Create: `demo_geometric_solve.py`
- Create: `tests/test_geometric_real_images.py`

**Interfaces:**
- Consumes: still image path, `tests/fixtures/real_a4_corners.json`, explicit detection/geometric params.
- Produces:

```text
<stem>_geometric_detected.jpg
<stem>_geometric_solution.png
<stem>_geometric_result.json
```

- [ ] **Step 1: Write the failing real-image acceptance test**

Parametrize images `黑底白纸3.jpg`, `黑底白纸4.jpg`, and `黑底白纸5.jpg`. Require:

```python
detected_count == 4
sorted(vertex_counts_px) == [3, 4, 4, 4]
success is True
len(plans) == 4
92.0 <= inferred_long_side_mm <= 108.0
52.0 <= inferred_short_side_mm <= 68.0
elapsed_solver_ms > 0.0
```

Also assert all three artifacts exist and that the serialized parameter
snapshot records the adjustable search deadline.

- [ ] **Step 2: Verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_real_images.py
```

Expected: import failure because the demo does not exist.

- [ ] **Step 3: Implement the offline demo and metric visualizer**

Reuse the existing corner-fixture/calibration helpers, call `PieceDetector` with explicit epsilon `0.0125`, map to millimeters, solve once, reconstruct target polygons from each plan, and draw the divider, current/target polygons, grip points, order, and delta angle. The JSON records all effective parameters and final plans.

- [ ] **Step 4: Tune only explicit geometric parameters if necessary**

Any changed threshold must be made in `GeometricSolverParams`, serialized in the JSON, covered by a parameter test, and rerun against all three images plus synthetic invalid layouts. Do not add image-name-specific behavior.

- [ ] **Step 5: Run the three CLI proofs**

Run:

```bash
/usr/bin/python3 demo_geometric_solve.py 黑底白纸3.jpg --output-dir artifacts/geometric_solver
/usr/bin/python3 demo_geometric_solve.py 黑底白纸4.jpg --output-dir artifacts/geometric_solver
/usr/bin/python3 demo_geometric_solve.py 黑底白纸5.jpg --output-dir artifacts/geometric_solver
```

Expected: exit `0` three times and three complete artifact sets.

- [ ] **Step 6: Run the complete verification suite**

Run:

```bash
/usr/bin/python3 -m pytest -q
git status --short
```

Expected: all tests pass; only intentional plan/code/artifact changes and the known unrelated parent `My_DianSai/test/__pycache__` file appear.

- [ ] **Step 7: Commit**

```bash
git add piece_vision/geometric_visualizer.py demo_geometric_solve.py tests/test_geometric_real_images.py artifacts/geometric_solver
git commit -m "feat: prove unknown puzzle plans on real images"
```
