# CoordinateMapper V1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert pixel-space piece observations at the fixed highest camera
pose into validated landscape-A4 millimeter observations, and provide offline
tools that generate and verify the required camera and plane calibration.

**Architecture:** Keep `PieceDetector` unchanged as the pixel-space boundary.
Add immutable calibration values and dependency-free config I/O, then implement
one stateless `CoordinateMapper` whose pipeline is raw pixel → undistorted pixel
→ A4 millimeter. Keep image acquisition and interactive calibration in three
offline scripts; no live camera, actuator, UART, or puzzle behavior enters the
mapper.

**Tech Stack:** Python 3.10, NumPy, OpenCV, dataclasses, stdlib `json`,
`argparse`, pytest 6.2.

## Global Constraints

- Work only under `/home/qlf/DianSai/26DianSai`.
- Use `/usr/bin/python3` for every Python and pytest command.
- Preserve unrelated untracked files and stage only the paths named by the
  current task.
- Follow test-driven development for every task: first observe the specified
  failing test, then write the minimum implementation, then rerun focused and
  regression tests.
- Design contract:
  `docs/superpowers/specs/2026-07-29-coordinate-mapper-design.md`.
- Fixed V1 image size is `(640, 480)` in `(width, height)` order.
- Fixed V1 circle grid is symmetric `(7, 7)` with `25.0 mm` center spacing.
- Fixed board frame is `frame_id="a4_landscape_top_left_mm"`: landscape A4
  top-left origin, X right, Y down, size `(297.0, 210.0)` mm.
- A homography always means
  `undistorted_pixel -> a4_landscape_top_left_mm`.
- `CoordinateMapper` is stateless; all behavior-changing calibration is passed
  explicitly to each call.
- Never auto-scale, crop, clip, reorder, flip, or guess an image orientation.
- A piece mapping call is atomic: one invalid piece produces zero metric
  observations.
- Do not map `centroid_px` directly. Recompute `centroid_mm` from the mapped
  polygon using `polygon_centroid_mm`.
- Do not add `solvePnP`, hand-eye calibration, template matching changes,
  unknown-puzzle edge search, motion control, serial communication, or a live
  camera loop.
- The accepted YAML files contain real measured calibration only. Tests use
  temporary files and must not commit fabricated production calibration.

---

## File Map

### New production files

- `piece_vision/coordinate_types.py`: immutable camera, plane, combined
  calibration, and atomic mapping-result values.
- `piece_vision/calibration_io.py`: versioned save/load functions for the two
  calibration files.
- `piece_vision/coordinate_mapper.py`: stateless pixel-to-A4 conversion.
- `calibration/__init__.py`: make offline tools importable and runnable with
  `python -m`.
- `calibration/calibrate_intrinsics.py`: offline 7×7 circle-grid calibration.
- `calibration/manual_points.py`: reusable, thin OpenCV click collector.
- `calibration/calibrate_a4_homography.py`: offline highest-pose A4 corner
  calibration.
- `calibration/validate_mapping.py`: independent measured-point error report.
- `calibration/captures/.gitignore`: ignore bulk raw captures by default.

### New tests

- `tests/test_coordinate_types.py`
- `tests/test_calibration_io.py`
- `tests/test_coordinate_mapper.py`
- `tests/test_intrinsics_calibration.py`
- `tests/test_a4_homography_calibration.py`
- `tests/test_mapping_validation.py`
- `tests/fixtures/coordinate_mapping/README.md`: documents synthetic fixtures;
  no fake accepted calibration is stored.

### Modified files

- `piece_vision/__init__.py`: export the mapper boundary and combined loader.
- `calibration/README.md`: document capture, calibration, validation, and
  invalidation workflow.

---

## Task 1: Immutable calibration and mapping-result types

**Files:**

- Create: `piece_vision/coordinate_types.py`
- Create: `tests/test_coordinate_types.py`

**Interfaces:**

```python
@dataclass(frozen=True)
class CameraIntrinsics:
    image_size_px: tuple[int, int]
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    pattern_size: tuple[int, int]
    spacing_mm: float
    rms_px: float
    mean_reprojection_error_px: float
    per_image_errors_px: np.ndarray
    valid_image_count: int


@dataclass(frozen=True)
class A4PlaneMapping:
    image_size_px: tuple[int, int]
    board_size_mm: tuple[float, float]
    homography: np.ndarray
    raw_image_corners_px: np.ndarray
    undistorted_image_corners_px: np.ndarray
    board_corners_mm: np.ndarray
    camera_pose_name: str
    source_point_domain: str
    frame_id: str


@dataclass(frozen=True)
class CoordinateCalibration:
    intrinsics: CameraIntrinsics
    plane_mapping: A4PlaneMapping


@dataclass(frozen=True)
class CoordinateMappingResult:
    success: bool
    observations: list[MetricPieceObservation]
    failure_reason: str | None
```

- [ ] **Step 1: Write failing normalization and immutability tests**

Create shared valid factories inside the test module and assert:

```python
def test_camera_intrinsics_copy_arrays_as_read_only_float64():
    source = np.eye(3, dtype=np.float32)
    intrinsics = make_intrinsics(camera_matrix=source)
    source[0, 0] = 99

    assert intrinsics.camera_matrix.dtype == np.float64
    assert intrinsics.camera_matrix[0, 0] == 1.0
    assert not intrinsics.camera_matrix.flags.writeable
    assert intrinsics.dist_coeffs.shape == (5,)
    assert not intrinsics.per_image_errors_px.flags.writeable


def test_coordinate_calibration_accepts_matching_fixed_v1_domains():
    calibration = CoordinateCalibration(
        intrinsics=make_intrinsics(),
        plane_mapping=make_plane_mapping(),
    )
    assert calibration.intrinsics.image_size_px == (640, 480)
    assert calibration.plane_mapping.frame_id == (
        "a4_landscape_top_left_mm"
    )
```

Verify that caller mutations cannot change:

- `camera_matrix`;
- `dist_coeffs`;
- `per_image_errors_px`;
- `homography`;
- all three A4 corner arrays.

- [ ] **Step 2: Write failing validation tests with exact error tokens**

Parameterize invalid construction and require these message substrings:

| Invalid input | Required message |
|---|---|
| camera matrix not finite or not `(3, 3)` | `invalid_camera_matrix` |
| distortion not 1-D/singleton-2-D with 4, 5, 8, 12, or 14 values | `invalid_dist_coeffs` |
| homography not finite, not `(3, 3)`, or singular | `invalid_homography` |
| empty or non-A4 frame | `invalid_frame_id` |
| intrinsics and plane resolutions differ | `calibration_resolution_mismatch` |

Also reject:

- image size other than `(640, 480)`;
- pattern size other than `(7, 7)`;
- spacing other than `25.0`;
- A4 board size other than `(297.0, 210.0)`;
- negative/non-finite RMS and reprojection errors;
- `len(per_image_errors_px) != valid_image_count`;
- raw, undistorted, or board corners not shaped `(4, 2)`;
- `camera_pose_name != "highest_center"`;
- `source_point_domain != "undistorted_pixel"`.

Use field-specific messages for these additional failures; do not reuse a
generic `"invalid calibration"` message.

- [ ] **Step 3: Write failing result-invariant tests**

Require:

```python
CoordinateMappingResult(True, [observation], None)
CoordinateMappingResult(False, [], "wrong_image_size")
```

and reject:

- success with a failure reason;
- success with non-`MetricPieceObservation` entries;
- failure with observations;
- failure without a non-empty reason.

- [ ] **Step 4: Run the new test module and observe RED**

```bash
/usr/bin/python3 -m pytest -q tests/test_coordinate_types.py
```

Expected: collection fails because `piece_vision.coordinate_types` is absent.

- [ ] **Step 5: Implement the minimum validated dataclasses**

Implementation rules:

- convert numeric arrays with `np.asarray(..., dtype=np.float64).copy()`;
- flatten accepted distortion vectors to `(N,)`;
- mark all stored arrays `writeable=False`;
- use `np.isfinite`;
- test homography invertibility with full matrix rank and `np.linalg.inv`;
  do not reject a valid homography merely because its arbitrary projective
  scale makes the raw determinant numerically small;
- copy the observations list in `CoordinateMappingResult` so later caller
  append/remove operations do not alter the stored result;
- keep quality acceptance thresholds out of these structural types so a
  failed calibration can still be measured and reported before saving.

- [ ] **Step 6: Run focused and baseline regression tests**

```bash
/usr/bin/python3 -m pytest -q tests/test_coordinate_types.py
/usr/bin/python3 -m pytest -q tests/test_metric_types.py tests/test_detector.py
```

Expected: all pass.

- [ ] **Step 7: Commit Task 1**

```bash
git add piece_vision/coordinate_types.py tests/test_coordinate_types.py
git commit -m "feat: add coordinate calibration types"
```

---

## Task 2: Versioned calibration config I/O

**Files:**

- Create: `piece_vision/calibration_io.py`
- Create: `tests/test_calibration_io.py`

**Public functions:**

```python
def save_camera_intrinsics(
    path: str | Path,
    intrinsics: CameraIntrinsics,
) -> None: ...

def load_camera_intrinsics(path: str | Path) -> CameraIntrinsics: ...

def save_a4_plane_mapping(
    path: str | Path,
    mapping: A4PlaneMapping,
) -> None: ...

def load_a4_plane_mapping(path: str | Path) -> A4PlaneMapping: ...

def load_coordinate_calibration(
    intrinsics_path: str | Path,
    plane_mapping_path: str | Path,
) -> CoordinateCalibration: ...
```

The `.yaml` files use the JSON-compatible subset of YAML and are read/written
with stdlib `json`. This keeps files human-readable and avoids adding PyYAML
to the Raspberry Pi deployment.

- [ ] **Step 1: Write failing round-trip tests**

Use `tmp_path` and assert exact numerical round trips for every field. Also
open the saved file with `json.load` and assert these top-level schemas:

```python
{
    "schema_version": 1,
    "kind": "camera_intrinsics",
    "image_size_px": [640, 480],
    "circle_grid": {
        "type": "symmetric",
        "pattern_size": [7, 7],
        "spacing_mm": 25.0,
    },
    "camera_matrix": [[...], [...], [...]],
    "dist_coeffs": [...],
    "quality": {
        "valid_image_count": ...,
        "rms_px": ...,
        "mean_reprojection_error_px": ...,
        "per_image_errors_px": [...],
    },
}
```

```python
{
    "schema_version": 1,
    "kind": "a4_plane_mapping",
    "camera_pose_name": "highest_center",
    "frame_id": "a4_landscape_top_left_mm",
    "source_point_domain": "undistorted_pixel",
    "image_size_px": [640, 480],
    "board_size_mm": [297.0, 210.0],
    "corner_order": ["top_left", "top_right", "bottom_right", "bottom_left"],
    "raw_image_corners_px": [[...], ...],
    "undistorted_image_corners_px": [[...], ...],
    "board_corners_mm": [[...], ...],
    "homography": [[...], [...], [...]],
}
```

- [ ] **Step 2: Write failing malformed-file tests**

Cover:

- file not found;
- invalid JSON/YAML-subset syntax;
- non-object root;
- unknown `schema_version`;
- wrong `kind`;
- missing nested field;
- wrong corner order;
- values rejected by Task 1 types;
- two individually valid files with mismatched resolution.

Errors must identify the file and failing field. Do not silently insert
calibration defaults when loading.

- [ ] **Step 3: Run config tests and observe RED**

```bash
/usr/bin/python3 -m pytest -q tests/test_calibration_io.py
```

Expected: collection fails because `piece_vision.calibration_io` is absent.

- [ ] **Step 4: Implement explicit serializers and strict loaders**

Do not serialize with `dataclasses.asdict()` because NumPy arrays are not
portable JSON values. Build the dictionaries explicitly and use:

```python
json.dump(payload, stream, ensure_ascii=False, indent=2)
stream.write("\n")
```

Loader rules:

- read only fields declared by schema version 1;
- reject unknown schema/kind but tolerate unrelated extra metadata keys;
- pass all numeric values through Task 1 dataclasses;
- `load_coordinate_calibration` constructs `CoordinateCalibration`, making
  resolution consistency one authoritative check.

- [ ] **Step 5: Run focused and type tests**

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_calibration_io.py \
  tests/test_coordinate_types.py
```

Expected: all pass.

- [ ] **Step 6: Commit Task 2**

```bash
git add piece_vision/calibration_io.py tests/test_calibration_io.py
git commit -m "feat: add coordinate calibration config io"
```

---

## Task 3: Stateless pixel-to-A4 mapper

**Files:**

- Create: `piece_vision/coordinate_mapper.py`
- Create: `tests/test_coordinate_mapper.py`

**Public interface:**

```python
class CoordinateMapper:
    def map_points(
        self,
        points_px: np.ndarray,
        *,
        calibration: CoordinateCalibration,
    ) -> np.ndarray: ...

    def map_pieces(
        self,
        pieces: Sequence[PieceObservation],
        *,
        image_size_px: tuple[int, int],
        calibration: CoordinateCalibration,
    ) -> CoordinateMappingResult: ...
```

- [ ] **Step 1: Write failing point-mapping tests**

Build deterministic synthetic calibrations and establish:

```python
def test_map_points_applies_undistortion_before_homography():
    # A nonzero distortion calibration must match the explicit OpenCV
    # reference pipeline, not direct perspectiveTransform(raw_points, H).
    expected_undistorted = cv2.undistortPoints(
        raw.reshape(-1, 1, 2),
        calibration.intrinsics.camera_matrix,
        calibration.intrinsics.dist_coeffs,
        P=calibration.intrinsics.camera_matrix,
    )
    expected_mm = cv2.perspectiveTransform(
        expected_undistorted,
        calibration.plane_mapping.homography,
    ).reshape(-1, 2)

    assert mapper.map_points(
        raw, calibration=calibration
    ) == pytest.approx(expected_mm)
```

Also test:

- identity intrinsics plus known affine/projective homography;
- `(N, 2)` shape, order, and `float64` output;
- empty `(0, 2)` input returns empty `(0, 2)`;
- caller input is not mutated;
- invalid point shape or non-finite values raises
  `ValueError("point_mapping_failed")`;
- OpenCV/non-finite transform failure raises
  `ValueError("point_mapping_failed")`.

`map_points` performs mathematical conversion only; it does not reject
out-of-A4 points because the validation tool needs to inspect arbitrary test
points.

- [ ] **Step 2: Write failing piece-mapping semantic tests**

Construct `PieceObservation` values without invoking the detector. Assert:

- `vertices_px` are mapped;
- `grip_point_px` is mapped;
- `centroid_mm == polygon_centroid_mm(mapped_vertices)`;
- a deliberately wrong `centroid_px` does not affect `centroid_mm`;
- `instance_id` is preserved;
- output frame is `"a4_landscape_top_left_mm"`;
- input observation and arrays remain unchanged;
- input sequence order is preserved.

- [ ] **Step 3: Write failing atomic runtime-failure tests**

Require these exact outcomes:

| Condition | `failure_reason` |
|---|---|
| actual image size not `(640, 480)` | `wrong_image_size` |
| OpenCV transformation fails | `point_mapping_failed` |
| any mapped vertex/grip point outside inclusive A4 bounds | `mapped_point_outside_a4` |
| mapped grip is outside its mapped polygon | `mapped_grip_outside_piece` |

Every failure must satisfy:

```python
assert result.success is False
assert result.observations == []
```

Use `cv2.pointPolygonTest(..., measureDist=False) >= 0` so a grip point on the
paper-piece boundary is considered geometrically inside. Do not add an
unstated pixel or millimeter margin.

- [ ] **Step 4: Run mapper tests and observe RED**

```bash
/usr/bin/python3 -m pytest -q tests/test_coordinate_mapper.py
```

Expected: collection fails because `piece_vision.coordinate_mapper` is absent.

- [ ] **Step 5: Implement the minimum mapper**

The implementation order is fixed:

```text
validate points
→ cv2.undistortPoints(..., P=camera_matrix)
→ cv2.perspectiveTransform(..., homography)
→ validate finite output
```

For each piece:

```text
map vertices
→ map grip
→ check A4 bounds
→ check grip in polygon
→ polygon_centroid_mm(mapped vertices)
→ MetricPieceObservation
```

Catch only errors that represent runtime point conversion inside
`map_pieces`. Let invalid `CoordinateCalibration` construction remain a
configuration `ValueError`; do not turn it into a frame failure.

- [ ] **Step 6: Run focused and upstream regression tests**

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_coordinate_mapper.py \
  tests/test_coordinate_types.py \
  tests/test_metric_types.py \
  tests/test_fixed_puzzle_solver.py
```

Expected: all pass, demonstrating that mapped observations feed the existing
fixed puzzle solver without changing its API.

- [ ] **Step 7: Commit Task 3**

```bash
git add piece_vision/coordinate_mapper.py tests/test_coordinate_mapper.py
git commit -m "feat: map pixel pieces into A4 coordinates"
```

---

## Task 4: Offline 7×7 circle-grid intrinsic calibration

**Files:**

- Create: `calibration/__init__.py`
- Create: `calibration/calibrate_intrinsics.py`
- Create: `tests/test_intrinsics_calibration.py`

**Testable core functions:**

```python
def build_circle_object_points(
    pattern_size: tuple[int, int] = (7, 7),
    spacing_mm: float = 25.0,
) -> np.ndarray: ...

def detect_circle_grid(
    image_bgr: np.ndarray,
    pattern_size: tuple[int, int] = (7, 7),
) -> np.ndarray | None: ...

def single_point_rms_px(
    observed_px: np.ndarray,
    projected_px: np.ndarray,
) -> float: ...

def calibrate_intrinsics_from_observations(
    image_points: Sequence[np.ndarray],
    *,
    image_size_px: tuple[int, int],
    image_names: Sequence[str],
) -> tuple[CameraIntrinsics, tuple[str, ...]]: ...
```

The returned names are images removed because their per-image single-point RMS
exceeded `1.0 px`.

- [ ] **Step 1: Write failing geometry and real-board detection tests**

Assert object points:

- shape `(49, 3)`;
- Z is zero;
- first point `(0, 0, 0)`;
- adjacent X/Y spacing is exactly `25.0`;
- ordering agrees with OpenCV `(columns, rows)` circle-grid ordering.

Load tracked `calibration/标定板.jpg` and assert:

```python
centers = detect_circle_grid(image)
assert centers is not None
assert centers.shape == (49, 2)
```

This reference image verifies detection only; it is not a valid multi-pose
640×480 calibration set.

- [ ] **Step 2: Write failing rejection and error-formula tests**

Use tiny synthetic arrays to prove:

```python
sqrt(mean(dx**2 + dy**2))
```

is used for one image. Cover:

- unreadable/empty image;
- incomplete grid returns `None`;
- input capture size other than `(640, 480)` is rejected by collection;
- mixed capture sizes are rejected;
- fewer than 15 valid observations cannot produce an accepted config;
- images with per-image RMS over `1.0 px` are removed and calibration repeats
  until no new outlier remains or fewer than 15 images remain.

Mock only `cv2.calibrateCamera` and `cv2.projectPoints` where needed to test
the iterative policy deterministically. Do not mock `detect_circle_grid` in
the tracked real-board test.

- [ ] **Step 3: Write failing quality-gate and CLI tests**

The output file is written only when all conditions hold:

```text
valid_image_count >= 15
rms_px <= 1.0
mean_reprojection_error_px <= 0.5
```

CLI:

```bash
/usr/bin/python3 -m calibration.calibrate_intrinsics \
  --images-dir calibration/captures/intrinsics \
  --output calibration/configs/camera_intrinsics.yaml
```

Exit behavior:

- `0`: accepted and saved;
- `2`: path/read/dimension/detection input failure;
- `3`: enough inputs reached calibration, but quality acceptance failed.

Test CLI parsing and save/no-save behavior through `main(argv)` and `tmp_path`;
do not require a camera.

- [ ] **Step 4: Run intrinsic tests and observe RED**

```bash
/usr/bin/python3 -m pytest -q tests/test_intrinsics_calibration.py
```

Expected: collection fails because the script does not exist.

- [ ] **Step 5: Implement fixed, visible calibration behavior**

Implementation requirements:

- use `cv2.findCirclesGrid` with
  `cv2.CALIB_CB_SYMMETRIC_GRID | cv2.CALIB_CB_CLUSTERING`;
- accept common image suffixes in deterministic sorted path order;
- report every rejected filename and reason;
- call `cv2.calibrateCamera`;
- calculate per-image errors using `cv2.projectPoints`;
- remove `> 1.0 px` outliers and recalibrate;
- construct `CameraIntrinsics`;
- call `save_camera_intrinsics` only after all acceptance gates pass;
- print overall RMS, mean single-point RMS, each per-image RMS, retained count,
  and removed filenames.

Do not capture images, modify exposure/focus, or invent calibration values.

- [ ] **Step 6: Run focused and I/O tests**

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_intrinsics_calibration.py \
  tests/test_calibration_io.py
```

Expected: all pass.

- [ ] **Step 7: Commit Task 4**

```bash
git add \
  calibration/__init__.py \
  calibration/calibrate_intrinsics.py \
  tests/test_intrinsics_calibration.py
git commit -m "feat: add offline circle-grid calibration"
```

---

## Task 5: Highest-pose A4 homography calibration

**Files:**

- Create: `calibration/manual_points.py`
- Create: `calibration/calibrate_a4_homography.py`
- Create: `tests/test_a4_homography_calibration.py`

**Testable core functions:**

```python
A4_CORNERS_MM = np.array(
    [[0.0, 0.0], [297.0, 0.0], [297.0, 210.0], [0.0, 210.0]],
    dtype=np.float64,
)

def validate_clicked_corner_order(corners_px: np.ndarray) -> None: ...

def compute_a4_plane_mapping(
    raw_corners_px: np.ndarray,
    *,
    intrinsics: CameraIntrinsics,
) -> A4PlaneMapping: ...
```

- [ ] **Step 1: Write failing known-homography tests**

With zero distortion and synthetic raw corners, assert:

- exact corner order is TL, TR, BR, BL;
- the stored raw corners equal clicks;
- stored undistorted corners equal the explicit `cv2.undistortPoints`
  reference;
- `cv2.perspectiveTransform(undistorted_corners, H)` equals
  `A4_CORNERS_MM`;
- `camera_pose_name`, domain, frame, size, and board dimensions are exact;
- mapping saved by `save_a4_plane_mapping` is loadable by the common loader.

- [ ] **Step 2: Write failing click-order validation tests**

Reject:

- fewer/more than four points;
- duplicate or non-finite points;
- zero-area corners;
- self-crossing order;
- reversed TL,TR,BR,BL winding;
- a corner sequence that is not a convex quadrilateral.

The tool validates the user-supplied order but does not sort or relabel it.

- [ ] **Step 3: Write failing thin-UI and CLI tests**

`manual_points.py` exposes:

```python
def collect_points(
    image_bgr: np.ndarray,
    *,
    labels: Sequence[str],
    window_name: str,
) -> np.ndarray | None: ...
```

UI semantics:

- left click appends and draws the next numbered label;
- `r` clears all points;
- Enter accepts only when all labels have points;
- Escape cancels and returns `None`;
- it never writes files.

Homography CLI:

```bash
/usr/bin/python3 -m calibration.calibrate_a4_homography \
  --image calibration/captures/a4_highest_center.jpg \
  --intrinsics calibration/configs/camera_intrinsics.yaml \
  --output calibration/configs/a4_highest_center.yaml
```

Exit behavior:

- `0`: four confirmed corners validated and config saved;
- `2`: file/read/config error;
- `3`: cancelled or invalid corner geometry.

Unit-test `main(argv, point_collector=fake_collector)` so tests never open a
GUI.

- [ ] **Step 4: Run homography tests and observe RED**

```bash
/usr/bin/python3 -m pytest -q tests/test_a4_homography_calibration.py
```

Expected: collection fails because the modules do not exist.

- [ ] **Step 5: Implement pure geometry first, then the UI adapter**

Use:

```python
undistorted = cv2.undistortPoints(
    raw_corners.reshape(-1, 1, 2),
    intrinsics.camera_matrix,
    intrinsics.dist_coeffs,
    P=intrinsics.camera_matrix,
).reshape(-1, 2)

homography = cv2.getPerspectiveTransform(
    undistorted.astype(np.float32),
    A4_CORNERS_MM.astype(np.float32),
)
```

Then construct `A4PlaneMapping`, save only after user confirmation, and never
derive homography from the circle-board outer border.

- [ ] **Step 6: Run focused and mapper integration tests**

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_a4_homography_calibration.py \
  tests/test_coordinate_mapper.py \
  tests/test_calibration_io.py
```

Expected: all pass.

- [ ] **Step 7: Commit Task 5**

```bash
git add \
  calibration/manual_points.py \
  calibration/calibrate_a4_homography.py \
  tests/test_a4_homography_calibration.py
git commit -m "feat: calibrate highest-pose A4 homography"
```

---

## Task 6: Independent mapping validation, public API, and full regression

**Files:**

- Create: `calibration/validate_mapping.py`
- Create: `tests/test_mapping_validation.py`
- Create: `tests/fixtures/coordinate_mapping/README.md`
- Create: `calibration/captures/.gitignore`
- Modify: `piece_vision/__init__.py`
- Modify: `calibration/README.md`

**Validation data and functions:**

```python
@dataclass(frozen=True)
class MappingValidationReport:
    expected_points_mm: np.ndarray
    mapped_points_mm: np.ndarray
    errors_xy_mm: np.ndarray
    distance_errors_mm: np.ndarray
    mean_distance_error_mm: float
    max_distance_error_mm: float
    passed: bool


def evaluate_mapping(
    raw_points_px: np.ndarray,
    expected_points_mm: np.ndarray,
    *,
    calibration: CoordinateCalibration,
) -> MappingValidationReport: ...
```

- [ ] **Step 1: Write failing error-statistics tests**

Use known mapped and expected points to prove:

```text
errors_xy_mm = mapped - expected
distance_errors_mm = sqrt(dx² + dy²)
mean_distance_error_mm = mean(distance_errors_mm)
max_distance_error_mm = max(distance_errors_mm)
passed = mean <= 1.0 and max <= 2.0
```

Reject fewer than five points, count mismatch, invalid shapes, and non-finite
inputs. Test exact threshold inclusivity.

- [ ] **Step 2: Write failing validator CLI tests**

Known-point file is JSON-compatible YAML:

```json
{
  "frame_id": "a4_landscape_top_left_mm",
  "points_mm": [
    [30.0, 30.0],
    [267.0, 30.0],
    [148.5, 105.0],
    [30.0, 180.0],
    [267.0, 180.0]
  ]
}
```

CLI:

```bash
/usr/bin/python3 -m calibration.validate_mapping \
  --image calibration/captures/a4_validation.jpg \
  --intrinsics calibration/configs/camera_intrinsics.yaml \
  --plane-mapping calibration/configs/a4_highest_center.yaml \
  --known-points calibration/configs/validation_points.yaml \
  --output calibration/artifacts/mapping_validation.json
```

The user clicks raw image points in the same order as `points_mm`.

Exit behavior:

- `0`: validation meets both thresholds;
- `2`: file/read/config/point-count error;
- `3`: valid report produced but threshold failed or clicking was cancelled.

Even on exit `3`, write the requested report so errors remain inspectable.
Inject a fake point collector in unit tests; never open a GUI in pytest.

- [ ] **Step 3: Write failing public API tests**

Require these imports:

```python
from piece_vision import (
    A4PlaneMapping,
    CameraIntrinsics,
    CoordinateCalibration,
    CoordinateMapper,
    CoordinateMappingResult,
    load_coordinate_calibration,
)
```

Do not export calibration CLI functions from `piece_vision`.

- [ ] **Step 4: Run new tests and observe RED**

```bash
/usr/bin/python3 -m pytest -q tests/test_mapping_validation.py
```

Expected: collection or import test fails because the validator/public exports
are absent.

- [ ] **Step 5: Implement report, CLI, exports, and operational docs**

`calibration/README.md` must give the operator this exact order:

```text
1. Lock camera, lens focus, 640×480 mode, highest center pose, and A4 position.
2. Capture at least 15 diverse circle-grid poses.
3. Run calibrate_intrinsics.py and keep output only if accepted.
4. Remove the oversized circle board.
5. Place the landscape A4 work surface and capture the highest-center image.
6. Click A4 TL,TR,BR,BL and run the homography tool.
7. Measure and click at least five independent interior A4 points.
8. Accept mapping only if mean <= 1.0 mm and max <= 2.0 mm.
```

Also document:

- both coordinate axes;
- why the oversized circle board is not an A4 origin reference;
- every condition that invalidates intrinsics or homography;
- that production YAML and one highest-pose reference image are committed only
  after physical acceptance;
- no real YAML exists until the Raspberry Pi camera is calibrated.

`calibration/captures/.gitignore`:

```gitignore
*
!.gitignore
```

- [ ] **Step 6: Run the complete verification suite**

```bash
/usr/bin/python3 -m pytest -q
/usr/bin/python3 -m py_compile \
  piece_vision/coordinate_types.py \
  piece_vision/calibration_io.py \
  piece_vision/coordinate_mapper.py \
  calibration/calibrate_intrinsics.py \
  calibration/manual_points.py \
  calibration/calibrate_a4_homography.py \
  calibration/validate_mapping.py
```

Expected:

- all existing detector and puzzle tests remain green;
- all CoordinateMapper and calibration tests pass;
- the tracked circle-board photo detects exactly 49 centers;
- no production YAML is fabricated;
- unrelated untracked files remain untouched.

- [ ] **Step 7: Inspect the public diff**

```bash
git status --short
git diff --check
git diff --stat HEAD
```

Confirm that no PDF, `references/`, unrelated repository, or ad-hoc capture has
been staged.

- [ ] **Step 8: Commit Task 6**

```bash
git add \
  piece_vision/__init__.py \
  calibration/README.md \
  calibration/captures/.gitignore \
  calibration/validate_mapping.py \
  tests/test_mapping_validation.py \
  tests/fixtures/coordinate_mapping/README.md
git commit -m "test: integrate coordinate mapping workflow"
```

---

## Post-Implementation Physical Acceptance

These steps are intentionally not automated by this plan because they require
the final Raspberry Pi camera installation:

- [ ] Lock the camera at 640×480 and its final focus.
- [ ] Capture at least 15 accepted 7×7 grid views at varied tilt and position.
- [ ] Generate and review `camera_intrinsics.yaml`.
- [ ] Return the vehicle to the encoded highest-center pose.
- [ ] Capture and commit the highest-pose landscape-A4 reference image.
- [ ] Generate and review `a4_highest_center.yaml`.
- [ ] Validate at least five independently measured interior points.
- [ ] Commit the two YAML files only when mean error is at most `1.0 mm` and
  maximum error is at most `2.0 mm`.
- [ ] Pull the same commit on Raspberry Pi and run a live, read-only mapping
  smoke test before connecting motion control.
