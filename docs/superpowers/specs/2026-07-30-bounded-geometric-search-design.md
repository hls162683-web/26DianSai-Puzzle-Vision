# Mode 0x02 Bounded Geometric Search Design

## 1. Goal and scope

Replace only the internal search used by `GeometricPuzzleSolver` so mode
`0x02` can recover an unknown 1–4 piece convex puzzle when the correct
rectangle requires either complete-edge or partial-edge contacts.

The following boundaries remain unchanged:

- `PieceDetector` still produces pixel-space contours and vertices.
- `CoordinateMapper` still produces millimeter observations in
  `a4_landscape_top_left_mm`.
- `GeometricPuzzleSolver.solve()` keeps its current public signature and
  returns `GeometricPuzzleResult`.
- `PiecePlacementPlan` and the UART/session protocol do not change.
- Mode `0x01` continues to use `FixedPuzzleSolver` and the four exact
  templates. It never falls back to geometric enumeration.
- Mode `0x03` remains unimplemented.
- Concave pieces and texture matching are outside this change.

The real-image acceptance set is `黑底白纸3.jpg`, `黑底白纸4.jpg`, and
`黑底白纸5.jpg`.

## 2. Detection input correction

The three real images showed that `polygon.epsilon_ratio=0.0100` can retain
one contour fluctuation as two adjacent vertices. The runtime and offline
demo use the existing explicit parameter value `0.0125`.

This produces one triangle and three quadrilaterals on each real image:

```text
sorted(vertex_counts) == [3, 4, 4, 4]
```

No hidden vertex-merging threshold is introduced. All other detector
behavior remains unchanged.

## 3. Candidate contacts

The solver extracts at most five directed edges from each normalized convex
piece.

### 3.1 Complete-edge contact

Two edges form a complete candidate when their length error is within the
existing absolute/relative tolerance. The relation aligns the complete
segments in reverse direction so the two polygon interiors lie on opposite
sides of the shared edge.

Complete contacts have priority over partial contacts.

### 3.2 Partial-edge contact

When one edge is shorter than the other, the shorter complete edge may match
the start, midpoint, or end segment of the longer edge. The midpoint mode is
required by the fixed sample geometry: the triangle's approximately 100 mm
diagonal is divided into approximately 20 mm, 50 mm, and 30 mm contacts by
the other pieces. The length ratio must be in the explicit interval:

```text
0.22 <= short_length / long_length <= 1.00
```

Each partial relation records normalized intervals on both edges, for
example:

```text
long edge start: [0.0, ratio]
long edge middle:[0.5 - ratio / 2, 0.5 + ratio / 2]
long edge end:   [1.0 - ratio, 1.0]
short edge:      [0.0, 1.0]
```

The search only needs a three-contact spanning tree for four pieces; it does
not need to record every physical seam. Reuse of a long edge is therefore
not rejected solely from interval overlap. Actual polygon overlap, connected
union, holes, dimensions, and rectangle fill determine whether the completed
assembly is valid.

## 4. Bounded enumeration and pruning

The solver does not enumerate arbitrary continuous `x`, `y`, and `theta`.
Each candidate contact uniquely determines the relative rigid transform of
two pieces.

Search proceeds as follows:

1. Build complete and partial contact candidates for every pair of pieces.
2. Sort complete contacts first, then by normalized edge error and stable
   piece/edge/segment identifiers.
3. Fix piece index `0` at identity and expand one new piece per round.
4. Keep the best 24 distinct partial assemblies after each round. Four
   pieces therefore require at most three expansion rounds and a
   three-contact spanning tree.
5. Reject a partial assembly immediately when:
   - it cannot connect all pieces;
   - a newly placed polygon exceeds the pair-overlap limit;
   - its bounding rectangle is too sparse to become a valid final layout;
   - the search state limit is reached.
6. Stop when either 40000 states or the configurable search deadline is
   reached. Offline development defaults to 10000 milliseconds so correctness
   is established before Raspberry Pi timing is tuned.

These limits are per one-shot planning call. Successful plans are cached by
the existing puzzle session and are not recomputed for every camera frame or
pick/place command.

Beam ordering uses rotation-invariant partial geometry: higher compact fill,
more polygon boundary supported by the current minimum-area rectangle, lower
overlap, fewer partial contacts, lower contact error, and a stable state
signature. It does not depend on the camera orientation.

## 5. Assembly validation and selection

For each connected contact set:

1. fix piece index `0` at identity;
2. propagate the recorded rigid transforms through the adjacency tree;
3. rasterize the polygons in the candidate rectangle frame to measure their
   union, connected components, and enclosed holes;
4. measure pair overlap and the minimum-area bounding rectangle;
5. reject layouts outside the contest rectangle range, including the existing
   dimension tolerance;
6. reject layouts above the overlap or hole limit, with disconnected union,
   or below the rectangle fill limit.

Accepted layouts use deterministic lexicographic ordering:

```text
highest rectangle fill
lowest total overlap
fewest partial contacts
lowest total normalized contact error
stable contact signature
```

This avoids a large set of opaque scoring weights. A partial contact is used
only when it produces a better valid rectangle than all complete-only
solutions.

The winning assembly then enters the existing target-centering, long-axis-Y,
clearance, grip-offset rotation, and `PiecePlacementPlan` generation logic.

## 6. Configuration

`GeometricSolverParams` remains the only behavior-affecting configuration
entry. It adds:

```text
partial_edge_min_ratio = 0.22
partial_edge_max_ratio = 1.00
beam_width = 24
max_solver_time_ms = 10000
max_hole_area_mm2 = 150
union_raster_scale_px_per_mm = 2
```

Existing fields continue to control complete-edge tolerance, state count,
overlap, rectangle fill, dimensions, and placement clearance. The complete
runtime snapshot is written to the offline result JSON.

## 7. Visualization and artifacts

`demo_geometric_solve.py` runs:

```text
still image
→ PieceDetector
→ test-only A4 homography
→ CoordinateMapper
→ GeometricPuzzleSolver
→ metric visualization
```

For each of the three real images it writes:

```text
<stem>_detected.jpg
<stem>_metric_solution.png
<stem>_result.json
```

The metric image shows:

- original detected pieces in the A4 left half;
- the yellow divider;
- the four reconstructed target polygons in the right half;
- pick and place grip points;
- execution order and `delta_theta`.

The JSON includes vertex counts, inferred rectangle size, solver time,
and all final placement plans. Contact kinds remain an internal search
detail rather than expanding the public result type.

## 8. Tests and acceptance

Unit tests cover:

- full-edge candidates still behave as before;
- one shorter edge can match the start or end of a longer edge;
- two non-overlapping partial intervals can reuse one long edge;
- overlapping edge intervals are rejected;
- connected combination enumeration is deterministic and bounded;
- synthetic full-edge fixtures still solve;
- a synthetic partial-edge/T fixture solves;
- invalid non-rectangular layouts remain `no_solution`;
- mode `0x01` still calls only `FixedPuzzleSolver`;
- mode `0x02` still calls only `GeometricPuzzleSolver`.

Real-image acceptance requires all of the following for images 3, 4, and 5:

```text
detected_count == 4
sorted(vertex_counts) == [3, 4, 4, 4]
success == true
plan_count == 4
inferred long side == 100 mm ± 8 mm
inferred short side == 60 mm ± 8 mm
all three artifacts exist
CLI exit status == 0
```

Offline acceptance records solver time but does not reject a geometrically
correct result merely for exceeding 2000 milliseconds. The final Raspberry
Pi deadline will be selected after hardware benchmarking.
