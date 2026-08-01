# GeometricPuzzleSolver V1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a transparent millimeter-domain solver for mode `0x02` that assembles 1–4 unknown white convex pieces by complete-edge matching and returns direct pick/place/rotation plans.

**Architecture:** Keep `PieceDetector` and `CoordinateMapper` unchanged. Add a small `piece_vision.geometric_solver` package that extracts edges, performs bounded deterministic backtracking, validates rectangular layouts, rotates the winning assembly so its long side follows A4 Y, and converts the result into existing `PiecePlacementPlan` records. Route only `UNKNOWN_WHITE` to the new solver; `FIXED_FOUR` remains template-based and `UNKNOWN_POKER` remains unimplemented.

**Tech Stack:** Python 3.10+, NumPy, OpenCV, dataclasses, pytest; no new runtime dependency.

## Global Constraints

- Work only in `/home/qlf/DianSai/.worktrees/puzzle-runtime-v1/26DianSai` on branch `feature/puzzle-runtime-v1`.
- Use test-driven development: red test, minimal implementation, green test, then commit.
- Solver input frame is exactly `a4_landscape_top_left_mm`: X right over `0～297 mm`, Y down over `0～210 mm`.
- Mode `0x02` accepts 1–4 convex pieces, each with 3–5 vertices, and only complete-edge matches.
- Target center is `(222.75, 105.0) mm`; target rectangle long side is parallel to A4 Y.
- Target long side must infer to `90～120 mm`; short side to `50～90 mm`, with explicit `5 mm` detection tolerance.
- Default edge tolerance is `max(2.5 mm, 0.055 * shorter_edge_length)`.
- Search is deterministic and stops at `40000` states.
- Default maximum pair overlap is `80 mm²`; minimum rectangle fill ratio is `0.90`.
- Default placement clearance is `3 mm`, attempted once only.
- Solver failures return only `failure_reason="no_solution"`; invalid API parameters raise a field-specific `ValueError`.
- Do not implement concave pieces, T-junctions, partial-edge matching, texture matching, pose-graph optimization, re-recognition, or recovery retries.
- Reuse `PiecePlacementPlan`; for mode `0x02`, set `template_id=instance_id`, `current_theta_deg=0`, and `target_theta_deg=delta_theta_deg`.
- Do not change UART packet formats.
- Do not copy source code from either reference repository. Implement against this repository's existing types.
- Do not add SciPy, Shapely, or another geometry dependency.

## File Structure

Create:

```text
piece_vision/geometric_solver/
├── __init__.py          public exports only
├── types.py             public configuration and result dataclasses
├── edges.py             convex normalization and edge candidates
├── transforms.py        2D rigid transforms and angle helpers
├── validation.py        overlap and rectangle measurements
├── search.py            bounded deterministic assembly search
└── solver.py            target placement and PiecePlacementPlan creation

piece_vision/geometric_visualizer.py
demo_geometric_solve.py
tests/geometric_fixtures.py
tests/test_geometric_types.py
tests/test_geometric_edges.py
tests/test_geometric_validation.py
tests/test_geometric_search.py
tests/test_geometric_solver.py
tests/test_geometric_real_images.py
tests/fixtures/real_a4_corners.json
```

Modify:

```text
piece_vision/runtime/planner_router.py
piece_vision/runtime/runtime_config.py
config/runtime_v1.json
tests/test_planner_router.py
tests/test_runtime_config.py
calibration/README.md
```

---

### Task 1: Public geometric solver types

**Files:**
- Create: `piece_vision/geometric_solver/__init__.py`
- Create: `piece_vision/geometric_solver/types.py`
- Create: `tests/test_geometric_types.py`

**Interfaces:**
- Consumes: `piece_vision.metric_types.PiecePlacementPlan`.
- Produces: `TargetAxis`, `GeometricTarget`, `GeometricSolverParams`, and `GeometricPuzzleResult`.

- [ ] **Step 1: Write failing tests for defaults and serialization**

```python
from dataclasses import asdict

from piece_vision.geometric_solver import (
    GeometricSolverParams,
    GeometricTarget,
    TargetAxis,
)


def test_geometric_defaults_are_explicit_and_serializable():
    assert asdict(GeometricTarget()) == {
        "center_xy_mm": (222.75, 105.0),
        "long_axis": TargetAxis.Y,
        "frame_id": "a4_landscape_top_left_mm",
    }
    assert asdict(GeometricSolverParams()) == {
        "edge_length_abs_tolerance_mm": 2.5,
        "edge_length_relative_tolerance": 0.055,
        "max_search_states": 40000,
        "max_pair_overlap_mm2": 80.0,
        "min_rectangle_fill_ratio": 0.90,
        "dimension_tolerance_mm": 5.0,
        "placement_clearance_mm": 3.0,
    }
```

- [ ] **Step 2: Write failing validation tests**

```python
import pytest

from piece_vision.geometric_solver import GeometricSolverParams, GeometricTarget


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("edge_length_abs_tolerance_mm", 0.0),
        ("edge_length_relative_tolerance", 0.0),
        ("edge_length_relative_tolerance", 1.1),
        ("max_search_states", 0),
        ("max_pair_overlap_mm2", -1.0),
        ("min_rectangle_fill_ratio", 0.0),
        ("min_rectangle_fill_ratio", 1.1),
        ("dimension_tolerance_mm", -1.0),
        ("placement_clearance_mm", -0.1),
        ("placement_clearance_mm", 5.1),
    ],
)
def test_invalid_geometric_parameter_names_field(field, value):
    with pytest.raises(ValueError, match=field):
        GeometricSolverParams(**{field: value})


def test_target_rejects_non_a4_frame():
    with pytest.raises(ValueError, match="frame_id"):
        GeometricTarget(frame_id="camera")
```

- [ ] **Step 3: Run the tests and verify the missing package failure**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_types.py
```

Expected: FAIL with `ModuleNotFoundError: piece_vision.geometric_solver`.

- [ ] **Step 4: Implement the public dataclasses**

```python
# piece_vision/geometric_solver/types.py
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

from piece_vision.metric_types import PiecePlacementPlan


class TargetAxis(str, Enum):
    Y = "y"


@dataclass(frozen=True)
class GeometricTarget:
    center_xy_mm: tuple[float, float] = (222.75, 105.0)
    long_axis: TargetAxis = TargetAxis.Y
    frame_id: str = "a4_landscape_top_left_mm"

    def __post_init__(self) -> None:
        point = np.asarray(self.center_xy_mm, dtype=np.float64)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError("center_xy_mm must contain two finite values")
        if not isinstance(self.long_axis, TargetAxis):
            raise ValueError("long_axis must be a TargetAxis")
        if self.frame_id != "a4_landscape_top_left_mm":
            raise ValueError("frame_id must be a4_landscape_top_left_mm")
        object.__setattr__(self, "center_xy_mm", (float(point[0]), float(point[1])))


@dataclass(frozen=True)
class GeometricSolverParams:
    edge_length_abs_tolerance_mm: float = 2.5
    edge_length_relative_tolerance: float = 0.055
    max_search_states: int = 40000
    max_pair_overlap_mm2: float = 80.0
    min_rectangle_fill_ratio: float = 0.90
    dimension_tolerance_mm: float = 5.0
    placement_clearance_mm: float = 3.0

    def __post_init__(self) -> None:
        float_fields = (
            "edge_length_abs_tolerance_mm",
            "edge_length_relative_tolerance",
            "max_pair_overlap_mm2",
            "min_rectangle_fill_ratio",
            "dimension_tolerance_mm",
            "placement_clearance_mm",
        )
        for field_name in float_fields:
            value = float(getattr(self, field_name))
            if not np.isfinite(value):
                raise ValueError(f"{field_name} must be finite")
            object.__setattr__(self, field_name, value)
        if self.edge_length_abs_tolerance_mm <= 0:
            raise ValueError("edge_length_abs_tolerance_mm must be positive")
        if not 0 < self.edge_length_relative_tolerance <= 1:
            raise ValueError(
                "edge_length_relative_tolerance must be in (0, 1]"
            )
        if type(self.max_search_states) is not int or self.max_search_states <= 0:
            raise ValueError("max_search_states must be a positive integer")
        if self.max_pair_overlap_mm2 < 0:
            raise ValueError("max_pair_overlap_mm2 must be non-negative")
        if not 0 < self.min_rectangle_fill_ratio <= 1:
            raise ValueError("min_rectangle_fill_ratio must be in (0, 1]")
        if self.dimension_tolerance_mm < 0:
            raise ValueError("dimension_tolerance_mm must be non-negative")
        if not 0 <= self.placement_clearance_mm <= 5:
            raise ValueError("placement_clearance_mm must be in [0, 5]")


@dataclass
class GeometricPuzzleResult:
    success: bool
    plans: list[PiecePlacementPlan]
    inferred_size_mm: Optional[tuple[float, float]]
    failure_reason: Optional[str]
```

Export all four names from `piece_vision/geometric_solver/__init__.py`.

- [ ] **Step 5: Run the focused tests**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_types.py
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add piece_vision/geometric_solver/__init__.py \
  piece_vision/geometric_solver/types.py \
  tests/test_geometric_types.py
git commit -m "feat: add geometric solver public types"
```

---

### Task 2: Convex edges and rigid transforms

**Files:**
- Create: `piece_vision/geometric_solver/edges.py`
- Create: `piece_vision/geometric_solver/transforms.py`
- Create: `tests/test_geometric_edges.py`

**Interfaces:**
- Consumes: `GeometricSolverParams`.
- Produces:
  - `PuzzleEdge(piece_index, edge_index, start_mm, end_mm, length_mm)`.
  - `normalize_convex_polygon(vertices_mm) -> np.ndarray`.
  - `extract_edges(piece_index, polygon_mm) -> tuple[PuzzleEdge, ...]` where the variadic tuple contains one entry per polygon edge.
  - `edge_lengths_match(edge_a, edge_b, params) -> bool`.
  - `rotation_matrix_deg(theta_deg) -> np.ndarray`.
  - `wrap_angle_deg(theta_deg) -> float`.
  - `apply_rigid(points, rotation, translation) -> np.ndarray`.
  - `align_reversed_edge(source, target) -> tuple[np.ndarray, np.ndarray, float]`.

- [ ] **Step 1: Write failing edge extraction tests**

```python
import numpy as np
import pytest

from piece_vision.geometric_solver.edges import (
    edge_lengths_match,
    extract_edges,
    normalize_convex_polygon,
)
from piece_vision.geometric_solver.types import GeometricSolverParams


def test_normalize_convex_polygon_preserves_shape_and_winding():
    source = np.array([[0, 0], [0, 60], [100, 60], [100, 0]], dtype=float)
    normalized = normalize_convex_polygon(source)
    assert normalized.shape == (4, 2)
    assert normalized.flags.writeable is False
    assert np.sign(np.cross(normalized[1] - normalized[0],
                            normalized[2] - normalized[1])) != 0


def test_extract_edges_keeps_polygon_connection_order():
    edges = extract_edges(
        3,
        np.array([[0, 0], [100, 0], [100, 60], [0, 60]], dtype=float),
    )
    assert [(edge.piece_index, edge.edge_index) for edge in edges] == [
        (3, 0), (3, 1), (3, 2), (3, 3)
    ]
    assert edges[0].length_mm == pytest.approx(100.0)
    np.testing.assert_allclose(edges[-1].end_mm, [0.0, 0.0])


def test_edge_length_tolerance_uses_absolute_or_relative_limit():
    params = GeometricSolverParams()
    short = extract_edges(0, np.array([[0, 0], [30, 0], [0, 20]], float))[0]
    short_ok = extract_edges(1, np.array([[0, 0], [32.4, 0], [0, 20]], float))[0]
    long = extract_edges(0, np.array([[0, 0], [100, 0], [0, 20]], float))[0]
    long_ok = extract_edges(1, np.array([[0, 0], [105.4, 0], [0, 20]], float))[0]
    assert edge_lengths_match(short, short_ok, params)
    assert edge_lengths_match(long, long_ok, params)
```

- [ ] **Step 2: Write failing transform tests**

```python
from piece_vision.geometric_solver.transforms import (
    align_reversed_edge,
    apply_rigid,
    wrap_angle_deg,
)


def test_align_reversed_edge_matches_midpoint_and_opposite_direction():
    source = extract_edges(
        1, np.array([[0, 0], [40, 0], [0, 20]], dtype=float)
    )[0]
    target = extract_edges(
        0, np.array([[100, 80], [100, 120], [80, 80]], dtype=float)
    )[0]
    rotation, translation, residual = align_reversed_edge(source, target)
    transformed = apply_rigid(
        np.vstack((source.start_mm, source.end_mm)), rotation, translation
    )
    np.testing.assert_allclose(transformed[0], target.end_mm, atol=1e-9)
    np.testing.assert_allclose(transformed[1], target.start_mm, atol=1e-9)
    assert residual == pytest.approx(0.0)


def test_wrap_angle_uses_signed_half_open_interval():
    assert wrap_angle_deg(180.0) == -180.0
    assert wrap_angle_deg(270.0) == -90.0
```

- [ ] **Step 3: Run tests and verify imports fail**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_edges.py
```

Expected: FAIL because `edges.py` and `transforms.py` do not exist.

- [ ] **Step 4: Implement the minimal edge and transform helpers**

Use a frozen `PuzzleEdge` dataclass. `normalize_convex_polygon()` must:

```python
points = np.asarray(vertices_mm, dtype=np.float64)
if points.ndim != 2 or points.shape[1] != 2 or not 3 <= len(points) <= 5:
    raise ValueError("vertices_mm must have shape (3..5, 2)")
if not np.isfinite(points).all():
    raise ValueError("vertices_mm must contain finite values")
if not cv2.isContourConvex(points.astype(np.float32)):
    raise ValueError("vertices_mm must describe a convex polygon")
if cv2.contourArea(points.astype(np.float32), oriented=True) < 0:
    points = points[::-1]
```

`align_reversed_edge()` must rotate the source vector onto the negative target vector, align edge midpoints, and return the RMS distance between transformed source endpoints and reversed target endpoints. It must never scale.

- [ ] **Step 5: Run focused tests**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_geometric_types.py \
  tests/test_geometric_edges.py
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add piece_vision/geometric_solver/edges.py \
  piece_vision/geometric_solver/transforms.py \
  tests/test_geometric_edges.py
git commit -m "feat: add geometric edge alignment"
```

---

### Task 3: Layout overlap and rectangle validation

**Files:**
- Create: `piece_vision/geometric_solver/validation.py`
- Create: `tests/test_geometric_validation.py`

**Interfaces:**
- Consumes: transformed convex polygons and `GeometricSolverParams`.
- Produces:
  - `LayoutMetrics(long_side_mm, short_side_mm, rectangle_area_mm2, overlap_area_mm2, max_pair_overlap_mm2, fill_ratio, center_mm, long_axis_unit)`.
  - `intersection_area(poly_a, poly_b) -> float`.
  - `measure_layout(polygons) -> LayoutMetrics`.
  - `layout_is_allowed(metrics, params) -> bool`.

- [ ] **Step 1: Write failing metric tests**

```python
import numpy as np
import pytest

from piece_vision.geometric_solver.types import GeometricSolverParams
from piece_vision.geometric_solver.validation import (
    intersection_area,
    layout_is_allowed,
    measure_layout,
)


def test_exact_partition_has_full_rectangle_fill():
    polygons = [
        np.array([[0, 0], [50, 0], [50, 60], [0, 60]], float),
        np.array([[50, 0], [100, 0], [100, 60], [50, 60]], float),
    ]
    metrics = measure_layout(polygons)
    assert metrics.long_side_mm == pytest.approx(100.0)
    assert metrics.short_side_mm == pytest.approx(60.0)
    assert metrics.overlap_area_mm2 == pytest.approx(0.0, abs=1e-5)
    assert metrics.fill_ratio == pytest.approx(1.0, abs=1e-5)
    assert layout_is_allowed(metrics, GeometricSolverParams())


def test_overlap_is_measured_in_square_millimeters():
    a = np.array([[0, 0], [60, 0], [60, 60], [0, 60]], float)
    b = np.array([[50, 0], [100, 0], [100, 60], [50, 60]], float)
    assert intersection_area(a, b) == pytest.approx(600.0)


def test_missing_middle_area_fails_fill_ratio():
    polygons = [
        np.array([[0, 0], [40, 0], [40, 60], [0, 60]], float),
        np.array([[60, 0], [100, 0], [100, 60], [60, 60]], float),
    ]
    assert not layout_is_allowed(
        measure_layout(polygons), GeometricSolverParams()
    )
```

- [ ] **Step 2: Run the focused test and verify failure**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_validation.py
```

Expected: FAIL because `validation.py` does not exist.

- [ ] **Step 3: Implement OpenCV-based measurements**

Use:

```python
area, _ = cv2.intersectConvexConvex(
    np.asarray(poly_a, np.float32),
    np.asarray(poly_b, np.float32),
)

all_points = np.vstack(polygons).astype(np.float32)
center, sides, angle = cv2.minAreaRect(all_points)
long_side, short_side = sorted(map(float, sides), reverse=True)
rectangle_area = max(long_side * short_side, 1e-9)
piece_area = sum(abs(cv2.contourArea(poly.astype(np.float32)))
                 for poly in polygons)
effective_area = piece_area - pairwise_overlap
fill_ratio = effective_area / rectangle_area
```

Record both the sum of all pair intersections and the largest single pair intersection. Derive `long_axis_unit` from the longest edge of `cv2.boxPoints(rect)`. `layout_is_allowed()` checks the official dimensions plus `dimension_tolerance_mm`, `metrics.max_pair_overlap_mm2 <= params.max_pair_overlap_mm2`, and `fill_ratio >= min_rectangle_fill_ratio`.

- [ ] **Step 4: Run focused tests**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_validation.py
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add piece_vision/geometric_solver/validation.py \
  tests/test_geometric_validation.py
git commit -m "feat: validate rectangular puzzle layouts"
```

---

### Task 4: Bounded complete-edge assembly search

**Files:**
- Create: `tests/geometric_fixtures.py`
- Create: `piece_vision/geometric_solver/search.py`
- Create: `tests/test_geometric_search.py`

**Interfaces:**
- Consumes: `Sequence[MetricPieceObservation]` and `GeometricSolverParams`.
- Produces:
  - `RigidPlacement(piece_index, rotation, translation)`.
  - `MatchedEdge(placed_piece, placed_edge, new_piece, new_edge, residual_mm)`.
  - `AssemblyCandidate(placements, matches, metrics, search_signature)`.
  - `search_assemblies(observations, params) -> list[AssemblyCandidate]`.

- [ ] **Step 1: Add deterministic synthetic puzzle fixtures**

```python
# tests/geometric_fixtures.py
import cv2
import numpy as np

from piece_vision.metric_types import MetricPieceObservation


FOUR_FAN_PIECES = (
    np.array([[0, 0], [100, 0], [50, 30]], float),
    np.array([[100, 0], [100, 60], [50, 30]], float),
    np.array([[100, 60], [0, 60], [50, 30]], float),
    np.array([[0, 60], [0, 0], [50, 30]], float),
)


def observations_from_target_polygons(polygons, poses):
    observations = []
    for instance_id, (target_polygon, (theta_deg, translation)) in enumerate(
        zip(polygons, poses), start=1
    ):
        theta = np.deg2rad(theta_deg)
        rotation = np.array(
            [[np.cos(theta), -np.sin(theta)],
             [np.sin(theta), np.cos(theta)]],
            dtype=np.float64,
        )
        # Produce a scattered observation by applying the requested rigid pose.
        observed = target_polygon @ rotation.T + np.asarray(translation)
        moments = cv2.moments(observed.astype(np.float32))
        centroid = np.array(
            [moments["m10"] / moments["m00"],
             moments["m01"] / moments["m00"]]
        )
        observations.append(
            MetricPieceObservation(
                instance_id=instance_id,
                vertices_mm=observed,
                centroid_mm=tuple(centroid),
                grip_point_mm=tuple(centroid),
            )
        )
    return observations
```

Define the other fixture sets explicitly:

```python
ONE_RECTANGLE = (
    np.array([[0, 0], [100, 0], [100, 60], [0, 60]], float),
)

TWO_DIAGONAL_PIECES = (
    np.array([[0, 0], [100, 0], [100, 60]], float),
    np.array([[0, 0], [100, 60], [0, 60]], float),
)

THREE_VERTICAL_STRIPS = (
    np.array([[0, 0], [35, 0], [35, 60], [0, 60]], float),
    np.array([[35, 0], [70, 0], [70, 60], [35, 60]], float),
    np.array([[70, 0], [100, 0], [100, 60], [70, 60]], float),
)
```

- [ ] **Step 2: Write failing search tests**

```python
import pytest

from piece_vision.geometric_solver.search import search_assemblies
from piece_vision.geometric_solver.types import GeometricSolverParams
from tests.geometric_fixtures import (
    FOUR_FAN_PIECES,
    observations_from_target_polygons,
)


def test_search_recovers_four_scattered_convex_pieces():
    observations = observations_from_target_polygons(
        FOUR_FAN_PIECES,
        [(18, (20, 20)), (-42, (90, 15)), (73, (80, 120)), (-95, (15, 125))],
    )
    candidates = search_assemblies(observations, GeometricSolverParams())
    assert candidates
    assert candidates[0].metrics.long_side_mm == pytest.approx(100.0, abs=1e-6)
    assert candidates[0].metrics.short_side_mm == pytest.approx(60.0, abs=1e-6)
    assert candidates[0].metrics.fill_ratio == pytest.approx(1.0, abs=1e-6)
    assert len(candidates[0].placements) == 4
    assert len(candidates[0].matches) == 3


def test_search_is_deterministic():
    observations = observations_from_target_polygons(
        FOUR_FAN_PIECES,
        [(18, (20, 20)), (-42, (90, 15)), (73, (80, 120)), (-95, (15, 125))],
    )
    first = search_assemblies(observations, GeometricSolverParams())
    second = search_assemblies(observations, GeometricSolverParams())
    assert first[0].search_signature == second[0].search_signature


def test_search_returns_empty_for_non_rectangular_set():
    observations = observations_from_target_polygons(
        [np.array([[0, 0], [40, 0], [0, 30]], float),
         np.array([[0, 0], [37, 0], [0, 22]], float)],
        [(0, (20, 20)), (0, (100, 20))],
    )
    assert search_assemblies(observations, GeometricSolverParams()) == []


def test_search_honors_explicit_state_limit():
    observations = observations_from_target_polygons(
        FOUR_FAN_PIECES,
        [(18, (20, 20)), (-42, (90, 15)), (73, (80, 120)), (-95, (15, 125))],
    )
    assert search_assemblies(
        observations,
        GeometricSolverParams(max_search_states=1),
    ) == []
```

Add the complete count test:

```python
@pytest.mark.parametrize(
    "polygons",
    [
        ONE_RECTANGLE,
        TWO_DIAGONAL_PIECES,
        THREE_VERTICAL_STRIPS,
        FOUR_FAN_PIECES,
    ],
)
def test_search_supports_one_to_four_pieces(polygons):
    poses = [
        (17.0 + index * 23.0, (20.0 + index * 45.0, 20.0 + index * 31.0))
        for index in range(len(polygons))
    ]
    candidates = search_assemblies(
        observations_from_target_polygons(polygons, poses),
        GeometricSolverParams(),
    )
    assert candidates
    assert len(candidates[0].placements) == len(polygons)
```

- [ ] **Step 3: Run the search tests and verify failure**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_search.py
```

Expected: FAIL because `search.py` does not exist.

- [ ] **Step 4: Implement deterministic depth-first backtracking**

Normalize each observed polygon to `vertices_mm - centroid_mm`. Fix piece index `0` at identity. The recursive core must follow this exact order:

```python
placed_indices = sorted(placements)
unplaced_indices = [
    index for index in range(len(observations))
    if index not in placements
]
for new_index in unplaced_indices:
    for placed_index in placed_indices:
        for placed_edge in transformed_edges_in_index_order:
            if (placed_index, placed_edge.edge_index) in used_edges:
                continue
            for new_edge in local_edges_in_index_order:
                if (new_index, new_edge.edge_index) in used_edges:
                    continue
                if not edge_lengths_match(placed_edge, new_edge, params):
                    continue
                rotation, translation, residual = align_reversed_edge(
                    new_edge, placed_edge
                )
                # Reject pair overlaps above params.max_pair_overlap_mm2.
                # Add placement and two used-edge keys, recurse, then undo.
```

At a complete state:

1. call `measure_layout()`;
2. keep only `layout_is_allowed()`;
3. record the exact match tuple as `search_signature`.

Stop expanding as soon as the state counter equals `params.max_search_states`.

Sort candidates by:

```python
(
    -candidate.metrics.fill_ratio,
    candidate.metrics.overlap_area_mm2,
    sum(match.residual_mm for match in candidate.matches),
    candidate.search_signature,
)
```

- [ ] **Step 5: Run all geometric core tests**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_geometric_types.py \
  tests/test_geometric_edges.py \
  tests/test_geometric_validation.py \
  tests/test_geometric_search.py
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add tests/geometric_fixtures.py \
  piece_vision/geometric_solver/search.py \
  tests/test_geometric_search.py
git commit -m "feat: search complete-edge puzzle assemblies"
```

---

### Task 5: Target pose, clearance, and magnet plan generation

**Files:**
- Create: `piece_vision/geometric_solver/solver.py`
- Modify: `piece_vision/geometric_solver/__init__.py`
- Create: `tests/test_geometric_solver.py`

**Interfaces:**
- Consumes: observations, `GeometricTarget`, `GeometricSolverParams`, and `search_assemblies()`.
- Produces:

```python
GeometricPuzzleSolver.solve(
    observations: Sequence[MetricPieceObservation],
    *,
    target: GeometricTarget,
    params: GeometricSolverParams | None = None,
) -> GeometricPuzzleResult
```

- [ ] **Step 1: Write failing successful-plan tests**

```python
import cv2
import numpy as np
import pytest

from piece_vision.geometric_solver import (
    GeometricPuzzleSolver,
    GeometricSolverParams,
    GeometricTarget,
)
from tests.geometric_fixtures import (
    FOUR_FAN_PIECES,
    observations_from_target_polygons,
)


def test_solver_places_long_side_on_y_at_right_half_center():
    observations = observations_from_target_polygons(
        FOUR_FAN_PIECES,
        [(18, (20, 20)), (-42, (90, 15)), (73, (80, 120)), (-95, (15, 125))],
    )
    result = GeometricPuzzleSolver().solve(
        observations,
        target=GeometricTarget(),
        params=GeometricSolverParams(placement_clearance_mm=0.0),
    )
    assert result.success
    assert len(result.plans) == 4
    assert result.inferred_size_mm == pytest.approx((100.0, 60.0))
    centers = np.asarray([plan.target_centroid_mm for plan in result.plans])
    assert centers[:, 0].min() > 148.5
    assert all(-180.0 <= plan.delta_theta_deg < 180.0 for plan in result.plans)
    target_vertices = []
    by_id = {observation.instance_id: observation for observation in observations}
    for plan in result.plans:
        observation = by_id[plan.instance_id]
        theta = np.deg2rad(plan.delta_theta_deg)
        rotation = np.array(
            [[np.cos(theta), -np.sin(theta)],
             [np.sin(theta), np.cos(theta)]],
        )
        target_vertices.append(
            (observation.vertices_mm - observation.centroid_mm)
            @ rotation.T
            + plan.target_centroid_mm
        )
    points = np.vstack(target_vertices).astype(np.float32)
    rect_center, sides, _ = cv2.minAreaRect(points)
    assert rect_center == pytest.approx((222.75, 105.0), abs=1e-5)
    assert max(sides) == pytest.approx(100.0, abs=1e-5)
    assert min(sides) == pytest.approx(60.0, abs=1e-5)
    assert points[:, 1].max() - points[:, 1].min() == pytest.approx(
        100.0, abs=1e-5
    )


def test_solver_rotates_grip_offset_into_place_point():
    observations = observations_from_target_polygons(
        [np.array([[0, 0], [100, 0], [100, 60], [0, 60]], float)],
        [(30, (20, 20))],
    )
    observation = observations[0]
    observation = type(observation)(
        instance_id=observation.instance_id,
        vertices_mm=observation.vertices_mm,
        centroid_mm=observation.centroid_mm,
        grip_point_mm=(
            observation.centroid_mm[0] + 5.0,
            observation.centroid_mm[1],
        ),
    )
    result = GeometricPuzzleSolver().solve(
        [observation],
        target=GeometricTarget(),
        params=GeometricSolverParams(placement_clearance_mm=0.0),
    )
    plan = result.plans[0]
    theta = np.deg2rad(plan.delta_theta_deg)
    expected = np.asarray(plan.target_centroid_mm) + np.array(
        [5.0 * np.cos(theta), 5.0 * np.sin(theta)]
    )
    assert plan.place_grip_mm == pytest.approx(tuple(expected))
```

- [ ] **Step 2: Write failing clearance and failure tests**

```python
def test_clearance_is_applied_once_and_keeps_plans_on_a4():
    observations = observations_from_target_polygons(
        FOUR_FAN_PIECES,
        [(0, (10, 10)), (0, (110, 10)), (0, (110, 100)), (0, (10, 100))],
    )
    exact = GeometricPuzzleSolver().solve(
        observations,
        target=GeometricTarget(),
        params=GeometricSolverParams(placement_clearance_mm=0.0),
    )
    cleared = GeometricPuzzleSolver().solve(
        observations,
        target=GeometricTarget(),
        params=GeometricSolverParams(placement_clearance_mm=3.0),
    )
    assert exact.success and cleared.success
    assert [p.target_centroid_mm for p in exact.plans] != [
        p.target_centroid_mm for p in cleared.plans
    ]
    for plan in cleared.plans:
        assert 148.5 <= plan.target_centroid_mm[0] <= 297.0
        assert 0.0 <= plan.target_centroid_mm[1] <= 210.0


def test_solver_uses_one_public_failure_reason():
    bad = observations_from_target_polygons(
        [np.array([[0, 0], [40, 0], [0, 30]], float),
         np.array([[0, 0], [37, 0], [0, 22]], float)],
        [(0, (20, 20)), (0, (100, 20))],
    )
    result = GeometricPuzzleSolver().solve(bad, target=GeometricTarget())
    assert result.success is False
    assert result.plans == []
    assert result.inferred_size_mm is None
    assert result.failure_reason == "no_solution"
```

- [ ] **Step 3: Run tests and verify failure**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_solver.py
```

Expected: FAIL because `GeometricPuzzleSolver` is not exported.

- [ ] **Step 4: Implement target canonicalization**

For each best assembly candidate:

1. compute the angle from `candidate.metrics.long_axis_unit`;
2. build two global rotations that map it to `(0, 1)` and `(0, -1)`;
3. compose each global rotation with every candidate piece rotation;
4. select the option with lower `sum(abs(wrap_angle_deg(piece_angle)))`;
5. rotate all candidate polygons;
6. translate their `minAreaRect` center to `target.center_xy_mm`.

Use this exact plan angle:

```python
delta_theta = wrap_angle_deg(
    np.degrees(np.arctan2(final_rotation[1, 0], final_rotation[0, 0]))
)
```

- [ ] **Step 5: Implement one-pass radial clearance and final validation**

For each exact target centroid:

```python
direction = centroid - np.asarray(target.center_xy_mm)
if np.linalg.norm(direction) > 1e-9:
    offset = params.placement_clearance_mm * direction / np.linalg.norm(direction)
else:
    offset = np.zeros(2)
```

Apply offsets to whole piece polygons. Recompute the combined `minAreaRect` center and subtract its difference from `target.center_xy_mm` from every piece. Reject with `no_solution` if:

- any target vertex has `x < 148.5`, `x > 297`, `y < 0`, or `y > 210`;
- any pair overlap exceeds `max_pair_overlap_mm2`;
- any originally matched edge endpoint pair separates by more than `20 mm`.

Do not retry a smaller clearance.

- [ ] **Step 6: Implement `PiecePlacementPlan` output**

For each observation:

```python
grip_offset = (
    np.asarray(observation.grip_point_mm)
    - np.asarray(observation.centroid_mm)
)
place_grip = target_centroid + final_rotation @ grip_offset
```

Set:

```python
PiecePlacementPlan(
    instance_id=observation.instance_id,
    template_id=observation.instance_id,
    current_centroid_mm=observation.centroid_mm,
    current_theta_deg=0.0,
    target_centroid_mm=tuple(target_centroid),
    target_theta_deg=delta_theta,
    delta_theta_deg=delta_theta,
    pick_grip_mm=observation.grip_point_mm,
    place_grip_mm=tuple(place_grip),
    fit_rms_mm=mean_match_residual_or_zero,
)
```

Sort plans by `(target_centroid_y, target_centroid_x, instance_id)`. Export the solver from `__init__.py`.

- [ ] **Step 7: Run solver and existing fixed-solver tests**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_geometric_solver.py \
  tests/test_fixed_puzzle_solver.py
```

Expected: PASS.

- [ ] **Step 8: Commit**

```bash
git add piece_vision/geometric_solver/solver.py \
  piece_vision/geometric_solver/__init__.py \
  tests/test_geometric_solver.py
git commit -m "feat: plan unknown white puzzle placements"
```

---

### Task 6: Runtime configuration and PlannerRouter mode `0x02`

**Files:**
- Modify: `piece_vision/runtime/runtime_config.py`
- Modify: `piece_vision/runtime/planner_router.py`
- Modify: `config/runtime_v1.json`
- Modify: `tests/test_runtime_config.py`
- Modify: `tests/test_planner_router.py`

**Interfaces:**
- Consumes: the new public geometric types and solver.
- Produces:
  - `RuntimeSettings.geometric_target`.
  - `RuntimeSettings.geometric_params`.
  - `PlannerRouter` routing `UNKNOWN_WHITE` to `GeometricPuzzleSolver`.

- [ ] **Step 1: Extend failing runtime configuration tests**

Add this group to `runtime_payload()`:

```python
"geometric_puzzle": {
    "target_center_xy_mm": [222.75, 105.0],
    "long_axis": "y",
    "edge_length_abs_tolerance_mm": 2.5,
    "edge_length_relative_tolerance": 0.055,
    "max_search_states": 40000,
    "max_pair_overlap_mm2": 80.0,
    "min_rectangle_fill_ratio": 0.90,
    "dimension_tolerance_mm": 5.0,
    "placement_clearance_mm": 3.0,
},
```

Change the fixed target expectation to the approved vertical target:

```python
assert settings.target.origin_xy_mm == (252.75, 55.0)
assert settings.target.rotation_deg == 90.0
assert settings.geometric_target.center_xy_mm == (222.75, 105.0)
assert asdict(settings.geometric_params)["max_search_states"] == 40000
```

Add a parametrized test deleting each geometric key and expecting the full field name in the `ValueError`.

- [ ] **Step 2: Write failing router tests for modes `0x02` and `0x03`**

Define a fake solver with the real geometric signature:

```python
class FakeGeometricSolver:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def solve(self, observations, *, target, params):
        self.calls += 1
        self.observations = observations
        self.target = target
        self.params = params
        return self.result
```

Add:

```python
def test_unknown_white_runs_detector_mapper_and_geometric_solver_once():
    result = GeometricPuzzleResult(
        success=True,
        plans=[make_plan(i) for i in range(1, 5)],
        inferred_size_mm=(100.0, 60.0),
        failure_reason=None,
    )
    router, detector, mapper, fixed, geometric = make_router_with_fakes(
        geometric_solver=FakeGeometricSolver(result)
    )
    planned = router.plan(
        PuzzleMode.UNKNOWN_WHITE,
        np.zeros((480, 640, 3), np.uint8),
    )
    assert planned.success
    assert geometric.calls == 1
    assert fixed.calls == 0


def test_unknown_poker_remains_unimplemented_without_detection():
    router, detector, *_ = make_router_with_fakes()
    result = router.plan(
        PuzzleMode.UNKNOWN_POKER,
        np.zeros((480, 640, 3), np.uint8),
    )
    assert result.failure_reason == "mode_not_implemented"
    assert detector.calls == 0
```

Also test mode `0x02` accepts 1–4 pieces and rejects 0 or more than 4 before mapping.

- [ ] **Step 3: Run focused tests and verify failures**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_runtime_config.py \
  tests/test_planner_router.py
```

Expected: FAIL because geometric configuration and routing are absent.

- [ ] **Step 4: Load explicit geometric configuration**

Add `geometric_target` and `geometric_params` to `RuntimeSettings`. Parse every key through `_require()` and construct the public dataclasses through `_build()`.

Update `config/runtime_v1.json`:

```json
"fixed_puzzle": {
  "target_origin_xy_mm": [252.75, 55.0],
  "target_rotation_deg": 90.0,
  "max_fit_rms_mm": 2.0
},
"geometric_puzzle": {
  "target_center_xy_mm": [222.75, 105.0],
  "long_axis": "y",
  "edge_length_abs_tolerance_mm": 2.5,
  "edge_length_relative_tolerance": 0.055,
  "max_search_states": 40000,
  "max_pair_overlap_mm2": 80.0,
  "min_rectangle_fill_ratio": 0.9,
  "dimension_tolerance_mm": 5.0,
  "placement_clearance_mm": 3.0
}
```

Convert `"y"` using `TargetAxis(value)` before constructing `GeometricTarget`.

- [ ] **Step 5: Route mode `0x02` without changing common detection/mapping**

Make the constructor explicit:

```python
def __init__(
    self,
    *,
    detector: PieceDetector,
    mapper: CoordinateMapper,
    fixed_solver: FixedPuzzleSolver,
    geometric_solver: GeometricPuzzleSolver,
    detection_params: DetectionParams,
    calibration: CoordinateCalibration | None,
    fixed_target: TargetPlacement,
    fixed_match_params: TemplateMatchParams,
    geometric_target: GeometricTarget,
    geometric_params: GeometricSolverParams,
) -> None:
```

Routing:

```python
if mode is PuzzleMode.UNKNOWN_POKER:
    return PlanningResult.failure("mode_not_implemented")

if mode is PuzzleMode.FIXED_FOUR and len(detection.pieces) != 4:
    return PlanningResult.failure("wrong_piece_count", annotated)
if mode is PuzzleMode.UNKNOWN_WHITE and not 1 <= len(detection.pieces) <= 4:
    return PlanningResult.failure("wrong_piece_count", annotated)

if mode is PuzzleMode.FIXED_FOUR:
    solution = self._fixed_solver.solve(
        mapping.observations,
        templates=fixed_e_problem_templates(),
        target=self._fixed_target,
        params=self._fixed_match_params,
    )
else:
    solution = self._geometric_solver.solve(
        mapping.observations,
        target=self._geometric_target,
        params=self._geometric_params,
    )
```

Do not change `PlanningResult` or UART data.

- [ ] **Step 6: Run runtime-focused tests**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_runtime_config.py \
  tests/test_planner_router.py \
  tests/test_protocol.py \
  tests/test_puzzle_session.py
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add piece_vision/runtime/runtime_config.py \
  piece_vision/runtime/planner_router.py \
  config/runtime_v1.json \
  tests/test_runtime_config.py \
  tests/test_planner_router.py
git commit -m "feat: route unknown white puzzle mode"
```

---

### Task 7: Offline real-image Demo and visual validation

**Files:**
- Create: `piece_vision/geometric_visualizer.py`
- Create: `demo_geometric_solve.py`
- Create: `tests/fixtures/real_a4_corners.json`
- Create: `tests/test_geometric_real_images.py`
- Modify: `calibration/README.md`

**Interfaces:**
- Consumes: one still image, four A4 pixel corners, detector parameters, mapper, and geometric solver.
- Produces:
  - `<stem>_detected.jpg`.
  - `<stem>_metric_solution.png`.
  - `<stem>_result.json`.

- [ ] **Step 1: Add explicit test-only A4 corner fixtures**

Create:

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

These are initial offline annotations. They are intentionally separate from `calibration/configs/` and must never be loaded by the Raspberry Pi runtime.

- [ ] **Step 2: Write a failing real-image pipeline test**

```python
import pytest

from demo_geometric_solve import solve_still_image


@pytest.mark.parametrize(
    "image_name",
    ["黑底白纸3.jpg", "黑底白纸4.jpg", "黑底白纸5.jpg"],
)
def test_real_black_a4_images_produce_four_piece_plans(tmp_path, image_name):
    result = solve_still_image(
        image_path=image_name,
        corners_path="tests/fixtures/real_a4_corners.json",
        output_dir=tmp_path,
    )
    assert result["detected_count"] == 4
    assert result["success"] is True
    assert len(result["plans"]) == 4
    assert result["inferred_size_mm"][0] == pytest.approx(100.0, abs=8.0)
    assert result["inferred_size_mm"][1] == pytest.approx(60.0, abs=8.0)
    assert (tmp_path / f"{image_name[:-4]}_detected.jpg").is_file()
    assert (tmp_path / f"{image_name[:-4]}_metric_solution.png").is_file()
    assert (tmp_path / f"{image_name[:-4]}_result.json").is_file()
```

- [ ] **Step 3: Run the test and verify the missing Demo failure**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_real_images.py
```

Expected: FAIL with `ModuleNotFoundError: demo_geometric_solve`.

- [ ] **Step 4: Implement a test-only 640×480 calibration builder**

`solve_still_image()` must:

1. read the native `1706 × 1279` image;
2. verify the fixture size;
3. resize it to `640 × 480`;
4. scale the four fixture corners by `(640/1706, 480/1279)`;
5. create a zero-distortion `CameraIntrinsics` with image size `(640, 480)`;
6. compute:

```python
board_corners = np.array(
    [[0, 0], [297, 0], [297, 210], [0, 210]],
    dtype=np.float32,
)
homography = cv2.getPerspectiveTransform(
    resized_corners.astype(np.float32),
    board_corners,
)
```

7. create `A4PlaneMapping` and `CoordinateCalibration`;
8. call `PieceDetector.detect(resized_frame, params=DetectionParams(), debug=True)`;
9. call `CoordinateMapper.map_pieces(detection.pieces, image_size_px=(640, 480), calibration=calibration)`;
10. call `GeometricPuzzleSolver.solve(mapping.observations, target=GeometricTarget(), params=GeometricSolverParams())`.

Use identity-style intrinsics:

```python
camera_matrix = np.array(
    [[1000.0, 0.0, 320.0],
     [0.0, 1000.0, 240.0],
     [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
dist_coeffs = np.zeros(5)
```

This is not production camera calibration.

- [ ] **Step 5: Implement the metric solution visualizer**

`draw_geometric_solution(observations, result, scale_px_per_mm=3)` returns an A4-sized BGR image:

```python
canvas = np.full((630, 891, 3), 32, dtype=np.uint8)
```

For each plan:

1. find its observation by `instance_id`;
2. draw current vertices in the left half;
3. compute target vertices with:

```python
target_vertices = (
    (observation.vertices_mm - observation.centroid_mm)
    @ rotation_matrix_deg(plan.delta_theta_deg).T
    + plan.target_centroid_mm
)
```

4. draw target vertices in the right half;
5. draw `pick_grip_mm`, `place_grip_mm`, sequence, and angle;
6. draw the yellow divider at `x=148.5 mm`.

- [ ] **Step 6: Implement CLI artifacts**

CLI:

```bash
/usr/bin/python3 demo_geometric_solve.py 黑底白纸3.jpg \
  --a4-corners tests/fixtures/real_a4_corners.json \
  --output-dir artifacts/geometric_solver
```

`result.json` stores:

- image path and sizes;
- corner fixture used;
- detector parameters;
- geometric parameters;
- detected count;
- success;
- inferred dimensions;
- elapsed solver milliseconds measured with `time.perf_counter()`;
- all plan fields.

Return `0` on success, `2` if the image or corner fixture cannot be read, and `3` on detection/mapping/solver failure.

- [ ] **Step 7: Run all three real images**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_geometric_real_images.py
/usr/bin/python3 demo_geometric_solve.py 黑底白纸3.jpg \
  --a4-corners tests/fixtures/real_a4_corners.json \
  --output-dir artifacts/geometric_solver
/usr/bin/python3 demo_geometric_solve.py 黑底白纸4.jpg \
  --a4-corners tests/fixtures/real_a4_corners.json \
  --output-dir artifacts/geometric_solver
/usr/bin/python3 demo_geometric_solve.py 黑底白纸5.jpg \
  --a4-corners tests/fixtures/real_a4_corners.json \
  --output-dir artifacts/geometric_solver
```

Expected: every command exits `0`, detects four pieces, and writes three artifacts.

- [ ] **Step 8: Document the offline-only calibration boundary**

Append to `calibration/README.md`:

```text
tests/fixtures/real_a4_corners.json only rectifies the three legacy
1706×1279 still images after resizing to 640×480. It is not camera
intrinsics and must not be installed as calibration/configs/a4_highest_center.yaml.
The Raspberry Pi requires a new calibration at the final highest camera pose.
```

- [ ] **Step 9: Commit**

```bash
git add piece_vision/geometric_visualizer.py \
  demo_geometric_solve.py \
  tests/fixtures/real_a4_corners.json \
  tests/test_geometric_real_images.py \
  calibration/README.md
git commit -m "feat: validate geometric solver on real still images"
```

---

### Task 8: Full regression and implementation evidence

**Files:**
- Modify only if a failing regression reveals an in-scope defect.
- Do not modify algorithm thresholds merely to silence an unrelated test.

**Interfaces:**
- Consumes: the complete mode `0x02` implementation.
- Produces: verified branch state ready for code review and later runtime continuation.

- [ ] **Step 1: Run all geometric tests**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_geometric_types.py \
  tests/test_geometric_edges.py \
  tests/test_geometric_validation.py \
  tests/test_geometric_search.py \
  tests/test_geometric_solver.py \
  tests/test_geometric_real_images.py
```

Expected: PASS.

- [ ] **Step 2: Run all upstream pipeline tests**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_detector.py \
  tests/test_coordinate_mapper.py \
  tests/test_fixed_puzzle_solver.py \
  tests/test_planner_router.py \
  tests/test_runtime_config.py \
  tests/test_protocol.py \
  tests/test_puzzle_session.py
```

Expected: PASS.

- [ ] **Step 3: Run the entire 26DianSai test suite**

Run:

```bash
/usr/bin/python3 -m pytest -q
```

Expected: all tests pass with no new warning caused by this feature.

- [ ] **Step 4: Re-run the three visible artifacts**

Run:

```bash
for image in 黑底白纸3.jpg 黑底白纸4.jpg 黑底白纸5.jpg; do
  /usr/bin/python3 demo_geometric_solve.py "$image" \
    --a4-corners tests/fixtures/real_a4_corners.json \
    --output-dir artifacts/geometric_solver
done
```

Expected:

```text
artifacts/geometric_solver/黑底白纸3_detected.jpg
artifacts/geometric_solver/黑底白纸3_metric_solution.png
artifacts/geometric_solver/黑底白纸3_result.json
artifacts/geometric_solver/黑底白纸4_detected.jpg
artifacts/geometric_solver/黑底白纸4_metric_solution.png
artifacts/geometric_solver/黑底白纸4_result.json
artifacts/geometric_solver/黑底白纸5_detected.jpg
artifacts/geometric_solver/黑底白纸5_metric_solution.png
artifacts/geometric_solver/黑底白纸5_result.json
```

- [ ] **Step 5: Inspect repository scope**

Run:

```bash
git status --short
git diff --check
git log --oneline --decorate -12
```

Expected:

- only intended source, tests, documentation, and generated artifacts are present;
- no whitespace errors;
- the unrelated `../My_DianSai/test/__pycache__/uart_loopback_test.cpython-310-pytest-6.2.5.pyc` is not staged or committed.

If a regression exposes an in-scope defect, return to the task that owns that file, add a focused failing test, implement the correction, rerun that task's verification command, and commit only the exact files named by that task. Do not create an empty final commit.

## Execution Result Expected

At completion:

```text
mode 0x01 -> fixed templates -> direct plans
mode 0x02 -> complete-edge geometric search -> direct plans
mode 0x03 -> explicit mode_not_implemented
```

The next project phase may connect the already planned Raspberry Pi camera, web dashboard, serial loop, and `PuzzleSession` around this router. That runtime work is outside this solver plan except for the mode-routing and explicit configuration changes in Task 6.
