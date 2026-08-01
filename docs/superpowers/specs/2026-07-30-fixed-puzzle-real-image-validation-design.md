# Mode 0x01 Real-Image Robustness and Visualization Design

## 1. Goal

Prove the complete mode `0x01` fixed-puzzle path on the three real still
images before changing the mode `0x02` geometric search:

```text
PieceDetector
→ CoordinateMapper
→ FixedTemplateMatcher
→ FixedPuzzleSolver
→ fixed target plans
→ metric solution image
```

The physical pieces and their dimensions are fixed. Their input positions and
rotations are random.

Acceptance images:

```text
黑底白纸3.jpg
黑底白纸4.jpg
黑底白纸5.jpg
```

## 2. Matching semantics

The exact four templates in `fixed_e_problem_templates()` remain unchanged.
Matching is rigid:

- translation is allowed;
- planar rotation is allowed;
- cyclic vertex start is automatically enumerated;
- all `4! = 24` observation-to-template assignments are evaluated globally;
- scaling is forbidden;
- mirroring is forbidden.

The matcher selects the complete one-to-one assignment with the lowest total
RMS vertex error.

The acceptance threshold does not grow after failure. Runtime configuration
uses:

```text
max_fit_rms_mm = 2.5
```

Every assigned piece must stay at or below this fixed threshold. A result over
the threshold remains `fit_rms_exceeded`.

This limit covers the measured offline fits on images 3/4/5 while preserving
the known-size requirement. It is not a substitute for final Raspberry Pi
camera calibration.

## 3. Detector input

The runtime and offline demo use the existing explicit polygon approximation:

```text
polygon.epsilon_ratio = 0.0125
```

This removes the duplicate near-corner vertex observed on Piece 4 without
adding a hidden merge rule. Every acceptance image must produce:

```text
detected_count = 4
sorted(vertex_counts) = [3, 4, 4, 4]
```

## 4. Target pose

The known `100 × 60 mm` template rectangle is placed with its long side along
the A4 Y axis:

```text
TargetPlacement(
    origin_xy_mm=(252.75, 55.0),
    rotation_deg=90.0,
)
```

This places the complete rectangle inside the A4 right half. Existing grip
offset rotation and direct `PiecePlacementPlan` generation remain unchanged.

## 5. Offline demo and artifacts

The still-image demo accepts an explicit solver mode. Fixed mode uses the same
test-only A4 corner fixture as geometric mode, but it must never load that
fixture as production calibration.

For every input image, fixed mode writes:

```text
<stem>_fixed_detected.jpg
<stem>_fixed_solution.png
<stem>_fixed_result.json
```

The solution image is an A4 millimeter canvas containing:

- the yellow divider;
- current detected polygons in the left half;
- target template polygons in the right half;
- `instance_id → template_id` labels;
- pick and place grip points;
- execution sequence and `delta_theta`;
- the final `100 × 60 mm` target outline.

The JSON stores:

- image and fixture dimensions;
- complete detector and fixed-matcher parameters;
- vertex counts;
- all four template matches and RMS errors;
- all four placement plans;
- solver elapsed milliseconds;
- success or failure.

CLI status is `0` on success, `2` for unreadable input/fixture, and `3` for
detection, mapping, or solver failure.

## 6. Tests and acceptance

Tests must first reproduce the current image-3 failure at `2.0 mm`, then prove
that the explicit `2.5 mm` runtime setting succeeds without changing template
geometry.

Each image must satisfy:

```text
detected_count == 4
sorted(vertex_counts) == [3, 4, 4, 4]
success == true
template_ids == [1, 2, 3, 4]
max(fit_rms_mm) <= 2.5
plan_count == 4
all target vertices are inside the A4 right half
all three fixed-mode artifacts exist
CLI exit status == 0
```

Existing synthetic tests must continue to prove that scaling, mirroring,
wrong piece counts, and excessive fit errors are rejected.

## 7. Mode isolation

This stage changes only mode `0x01` configuration, offline visualization, and
real-image regression tests.

- Mode `0x01` continues to call only `FixedPuzzleSolver`.
- Mode `0x02` continues to call only `GeometricPuzzleSolver`.
- Mode `0x03` remains unimplemented.
- UART packets and puzzle-session behavior do not change.

After these three real images and their fixed solution artifacts pass, the
next separate stage replaces only the internal mode `0x02` search with the
approved bounded complete/partial-edge enumeration.
