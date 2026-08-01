from types import SimpleNamespace

import numpy as np
import pytest

from piece_vision.config import DetectionParams
from piece_vision.coordinate_mapper import CoordinateMapper
from piece_vision.coordinate_types import (
    A4PlaneMapping,
    CameraIntrinsics,
    CoordinateCalibration,
    CoordinateMappingResult,
)
from piece_vision.geometric_solver import (
    GeometricPuzzleResult,
    GeometricSolverParams,
    GeometricTarget,
)
from piece_vision.metric_types import (
    FixedTemplatePoseCorrection,
    FixedPuzzleResult,
    MetricPieceObservation,
    PiecePlacementPlan,
    TargetPlacement,
    TemplateMatchParams,
)
from piece_vision.poker_types import PokerPuzzleResult, PokerSolverParams, PokerTarget
from piece_vision.runtime.planner_router import PlannerRouter
from piece_vision.runtime.board_registration import BoardRegistrationResult
from piece_vision.runtime.protocol import PuzzleMode
from piece_vision.types import DetectionResult, PieceObservation


def make_pixel_piece(index):
    x = 20 + index * 30
    contour = np.array(
        [[[x, 20]], [[x + 20, 20]], [[x + 20, 40]], [[x, 40]]],
        dtype=np.int32,
    )
    return PieceObservation(
        instance_id=index,
        contour=contour,
        vertices_px=contour[:, 0, :].copy(),
        centroid_px=(x + 10.0, 30.0),
        grip_point_px=(x + 10.0, 30.0),
        grip_clearance_px=10.0,
        area_px2=400.0,
        perimeter_px=80.0,
    )


def make_metric_piece(index):
    x = float(index * 10)
    return MetricPieceObservation(
        instance_id=index,
        vertices_mm=[[x, 10], [x + 5, 10], [x, 15]],
        centroid_mm=(x + 5 / 3, 10 + 5 / 3),
        grip_point_mm=(x + 1, 11),
    )


def make_plan(index):
    return PiecePlacementPlan(
        instance_id=index,
        template_id=index,
        current_centroid_mm=(20.0 + index, 30.0),
        current_theta_deg=0.0,
        target_centroid_mm=(180.0 + index, 90.0),
        target_theta_deg=0.0,
        delta_theta_deg=0.0,
        pick_grip_mm=(20.0 + index, 30.0),
        place_grip_mm=(180.0 + index, 90.0),
        fit_rms_mm=0.1,
    )


def make_identity_calibration(
    *,
    homography: np.ndarray | None = None,
) -> CoordinateCalibration:
    intrinsics = CameraIntrinsics(
        image_size_px=(640, 480),
        camera_matrix=np.array(
            [[500.0, 0.0, 160.0], [0.0, 500.0, 120.0], [0.0, 0.0, 1.0]]
        ),
        dist_coeffs=np.zeros(5),
        pattern_size=(7, 7),
        spacing_mm=25.0,
        rms_px=0.1,
        mean_reprojection_error_px=0.1,
        per_image_errors_px=np.array([0.1]),
        valid_image_count=1,
    )
    corners = np.array(
        [[0.0, 0.0], [297.0, 0.0], [297.0, 210.0], [0.0, 210.0]]
    )
    mapping = A4PlaneMapping(
        image_size_px=(640, 480),
        board_size_mm=(297.0, 210.0),
        homography=np.eye(3) if homography is None else homography,
        raw_image_corners_px=corners,
        undistorted_image_corners_px=corners,
        board_corners_mm=corners,
        camera_pose_name="highest_center",
        source_point_domain="undistorted_pixel",
        frame_id="a4_landscape_top_left_mm",
    )
    return CoordinateCalibration(
        intrinsics=intrinsics,
        plane_mapping=mapping,
    )


class FakeDetector:
    def __init__(self, pieces=None, error=None, split_pieces=None):
        self.pieces = (
            [make_pixel_piece(i) for i in range(1, 5)]
            if pieces is None
            else pieces
        )
        self.split_pieces = split_pieces
        self.error = error
        self.calls = 0
        self.last_debug = None
        self.last_params = None
        self.last_region_mask = None
        self.last_boundary_reject_mask = None
        self.last_split_internal_edges = None

    def detect(
        self,
        frame,
        params=None,
        *,
        region_mask=None,
        boundary_reject_mask=None,
        split_internal_edges=False,
        print_material_recovery=True,
        debug=False,
    ):
        self.calls += 1
        self.last_frame = frame.copy()
        self.last_debug = debug
        self.last_params = params
        self.last_region_mask = region_mask
        self.last_boundary_reject_mask = boundary_reject_mask
        self.last_split_internal_edges = split_internal_edges
        self.last_print_material_recovery = print_material_recovery
        if self.error:
            raise self.error
        pieces = (
            self.split_pieces
            if split_internal_edges and self.split_pieces is not None
            else self.pieces
        )
        return DetectionResult(
            pieces=list(pieces),
            params=params,
            debug=None,
        )


class FakeMapper:
    def __init__(self, result=None):
        self.calls = 0
        self.result = result or CoordinateMappingResult(
            success=True,
            observations=[make_metric_piece(i) for i in range(1, 5)],
            failure_reason=None,
        )

    def map_pieces(self, pieces, *, image_size_px, calibration):
        self.calls += 1
        self.image_size_px = image_size_px
        self.calibration = calibration
        return self.result

    def map_points(self, points, *, calibration):
        self.point_calibration = calibration
        return np.asarray(points, dtype=np.float64)


class FakeSolver:
    def __init__(self, plans=None, failure_reason=None):
        self.calls = 0
        self.plans = plans or [make_plan(i) for i in range(1, 5)]
        self.failure_reason = failure_reason

    def solve(
        self,
        observations,
        *,
        templates,
        target,
        params,
        placement_clearance_mm=0.0,
        pose_corrections=(),
    ):
        self.calls += 1
        self.template_ids = [template.template_id for template in templates]
        self.placement_clearance_mm = placement_clearance_mm
        self.pose_corrections = tuple(pose_corrections)
        if self.failure_reason:
            return FixedPuzzleResult(
                success=False,
                plans=[],
                failure_reason=self.failure_reason,
            )
        return FixedPuzzleResult(
            success=True,
            plans=list(self.plans),
            failure_reason=None,
        )


class FakeGeometricSolver:
    def __init__(self, plans=None, failure_reason=None):
        self.calls = 0
        self.plans = plans or [make_plan(i) for i in range(1, 5)]
        self.failure_reason = failure_reason

    def solve(self, observations, *, target, params):
        self.calls += 1
        self.observations = observations
        self.target = target
        self.params = params
        if self.failure_reason:
            return GeometricPuzzleResult(
                success=False,
                plans=[],
                inferred_size_mm=None,
                failure_reason=self.failure_reason,
                diagnostics=None,
            )
        return GeometricPuzzleResult(
            success=True,
            plans=list(self.plans),
            inferred_size_mm=(100.0, 60.0),
            failure_reason=None,
            diagnostics=None,
        )


class FakePokerSolver:
    def __init__(self, plans=None, failure_reason=None):
        self.calls = 0
        self.plans = plans or [make_plan(i) for i in range(1, 5)]
        self.failure_reason = failure_reason

    def solve(
        self,
        observations,
        *,
        frame_bgr,
        piece_contours_px,
        piece_masks_px,
        piece_vertices_px=None,
        target,
        params,
    ):
        self.calls += 1
        self.observations = observations
        self.frame_bgr = frame_bgr
        self.piece_contours_px = tuple(piece_contours_px)
        self.piece_masks_px = tuple(piece_masks_px)
        self.piece_vertices_px = (
            None if piece_vertices_px is None else tuple(piece_vertices_px)
        )
        self.target = target
        self.params = params
        if self.failure_reason:
            return PokerPuzzleResult(
                success=False,
                plans=[],
                inferred_size_mm=None,
                failure_reason=self.failure_reason,
            )
        return PokerPuzzleResult(
            success=True,
            plans=list(self.plans),
            inferred_size_mm=(60.0, 84.0),
            failure_reason=None,
        )


class FakeRegistrar:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def register(self, frame, intrinsics):
        self.calls += 1
        self.frame = frame
        self.intrinsics = intrinsics
        return self.result


def make_router_with_fakes(
    *,
    detector=None,
    mapper=None,
    fixed_solver=None,
    geometric_solver=None,
    poker_solver=None,
    poker_target=None,
    poker_params=None,
    calibration=object(),
    registrar=None,
    yellow_origin_x_a4_mm=148.5,
    fixed_template_pose_corrections_provider=None,
):
    detector = detector or FakeDetector()
    mapper = mapper or FakeMapper()
    fixed_solver = fixed_solver or FakeSolver()
    geometric_solver = geometric_solver or FakeGeometricSolver()
    router = PlannerRouter(
        detector=detector,
        mapper=mapper,
        fixed_solver=fixed_solver,
        geometric_solver=geometric_solver,
        detection_params=DetectionParams(),
        calibration=calibration,
        fixed_target=TargetPlacement(
            origin_xy_mm=(252.75, 55.0),
            rotation_deg=90.0,
        ),
        fixed_match_params=TemplateMatchParams(),
        geometric_target=GeometricTarget(),
        geometric_params=GeometricSolverParams(),
        poker_solver=poker_solver,
        poker_target=poker_target or PokerTarget(),
        poker_params=poker_params or PokerSolverParams(),
        registrar=registrar,
        yellow_origin_x_a4_mm=yellow_origin_x_a4_mm,
        fixed_template_pose_corrections_provider=(
            fixed_template_pose_corrections_provider
        ),
    )
    return router, detector, mapper, fixed_solver, geometric_solver


def test_fixed_mode_reads_one_latest_pose_correction_snapshot_per_plan():
    versions = [
        (
            FixedTemplatePoseCorrection(1),
            FixedTemplatePoseCorrection(2, (-2.0, -2.0), 0.0),
            FixedTemplatePoseCorrection(3, (-2.0, 0.0), 0.0),
            FixedTemplatePoseCorrection(4, (0.0, 0.0), -2.0),
        )
    ]
    provider_calls = []

    def provider():
        provider_calls.append(len(provider_calls) + 1)
        return versions[-1]

    router, _, _, fixed_solver, _ = make_router_with_fakes(
        fixed_template_pose_corrections_provider=provider,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    first = router.plan(PuzzleMode.FIXED_FOUR, frame)
    versions.append(
        (
            FixedTemplatePoseCorrection(1),
            FixedTemplatePoseCorrection(2, (-2.0, 1.0), 0.0),
            FixedTemplatePoseCorrection(3, (-2.0, 0.0), 0.0),
            FixedTemplatePoseCorrection(4, (-1.0, 0.0), -2.0),
        )
    )
    second = router.plan(PuzzleMode.FIXED_FOUR, frame)

    assert first.success
    assert second.success
    assert provider_calls == [1, 2]
    assert fixed_solver.pose_corrections == versions[-1]


def test_fixed_mode_freezes_pose_corrections_before_detection_starts():
    initial = (
        FixedTemplatePoseCorrection(1),
        FixedTemplatePoseCorrection(2, (-2.0, -2.0), 0.0),
        FixedTemplatePoseCorrection(3, (-2.0, 0.0), 0.0),
        FixedTemplatePoseCorrection(4, (0.0, 0.0), -2.0),
    )
    changed = (
        FixedTemplatePoseCorrection(1),
        FixedTemplatePoseCorrection(2, (-2.0, 1.0), 0.0),
        FixedTemplatePoseCorrection(3, (-2.0, 0.0), 0.0),
        FixedTemplatePoseCorrection(4, (-1.0, 0.0), -2.0),
    )
    versions = [initial]

    class UpdatingDetector(FakeDetector):
        def detect(self, *args, **kwargs):
            versions.append(changed)
            return super().detect(*args, **kwargs)

    router, _, _, fixed_solver, _ = make_router_with_fakes(
        detector=UpdatingDetector(),
        fixed_template_pose_corrections_provider=lambda: versions[-1],
    )

    result = router.plan(
        PuzzleMode.FIXED_FOUR,
        np.zeros((480, 640, 3), dtype=np.uint8),
    )

    assert result.success
    assert fixed_solver.pose_corrections == initial


def test_fixed_mode_calls_detector_mapper_solver_once_and_preserves_plan_order():
    plans = [make_plan(i) for i in (4, 2, 1, 3)]
    router, detector, mapper, fixed_solver, geometric_solver = (
        make_router_with_fakes(
            fixed_solver=FakeSolver(plans=plans)
        )
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    result = router.plan(PuzzleMode.FIXED_FOUR, frame)

    assert result.success is True
    assert result.plans == tuple(plans)
    assert detector.calls == 1
    assert mapper.calls == 1
    assert fixed_solver.calls == 1
    assert geometric_solver.calls == 0
    assert detector.last_debug is True
    assert result.annotated_frame.shape == frame.shape
    assert result.solution_frame is not None
    assert result.solution_frame.ndim == 3
    assert fixed_solver.placement_clearance_mm == pytest.approx(3.0)
    assert result.observations == tuple(mapper.result.observations)


def test_success_maps_camera_principal_point_into_current_yellow_frame():
    calibration = make_identity_calibration()
    router, _, _, _, _ = make_router_with_fakes(
        mapper=CoordinateMapper(),
        calibration=calibration,
    )

    result = router.plan(
        PuzzleMode.FIXED_FOUR,
        np.zeros((480, 640, 3), dtype=np.uint8),
    )

    assert result.success
    assert result.camera_origin_yellow_mm == (11.5, 120.0)


def test_camera_origin_uses_configured_yellow_origin():
    calibration = make_identity_calibration()
    router, _, _, _, _ = make_router_with_fakes(
        mapper=CoordinateMapper(),
        calibration=calibration,
        yellow_origin_x_a4_mm=140.0,
    )

    result = router.plan(
        PuzzleMode.FIXED_FOUR,
        np.zeros((480, 640, 3), dtype=np.uint8),
    )

    assert result.success
    assert result.camera_origin_yellow_mm == (20.0, 120.0)


def test_live_registration_uses_dynamic_mapping_for_camera_origin():
    base_calibration = make_identity_calibration()
    dynamic_calibration = make_identity_calibration(
        homography=np.array(
            [[1.0, 0.0, 20.0], [0.0, 1.0, 20.0], [0.0, 0.0, 1.0]]
        )
    )
    dynamic_mask = np.zeros((480, 640), dtype=np.uint8)
    dynamic_mask[:210, :149] = 255
    registrar = FakeRegistrar(
        BoardRegistrationResult(
            success=True,
            failure_reason=None,
            raw_corners_px=np.array(
                [[0.0, 0.0], [297.0, 0.0], [297.0, 210.0], [0.0, 210.0]]
            ),
            yellow_line_px=np.array([[148.5, 0.0], [148.5, 210.0]]),
            left_region_mask=dynamic_mask,
            calibration=dynamic_calibration,
        )
    )
    router, _, _, _, _ = make_router_with_fakes(
        mapper=CoordinateMapper(),
        calibration=base_calibration,
        registrar=registrar,
    )

    result = router.plan(
        PuzzleMode.FIXED_FOUR,
        np.zeros((480, 640, 3), dtype=np.uint8),
    )

    assert result.success
    assert result.camera_origin_yellow_mm == (31.5, 140.0)


@pytest.mark.parametrize(
    "piece_count",
    [1, 2, 3, 4],
)
def test_unknown_white_runs_detector_mapper_and_geometric_solver(piece_count):
    detector = FakeDetector(
        pieces=[make_pixel_piece(i) for i in range(1, piece_count + 1)]
    )
    mapper = FakeMapper(
        CoordinateMappingResult(
            success=True,
            observations=[
                make_metric_piece(i) for i in range(1, piece_count + 1)
            ],
            failure_reason=None,
        )
    )
    plans = [make_plan(i) for i in range(1, piece_count + 1)]
    router, _, _, fixed_solver, geometric_solver = make_router_with_fakes(
        detector=detector,
        mapper=mapper,
        geometric_solver=FakeGeometricSolver(plans=plans),
    )

    result = router.plan(
        PuzzleMode.UNKNOWN_WHITE,
        np.zeros((480, 640, 3), dtype=np.uint8),
    )

    assert result.success
    assert len(result.plans) == piece_count
    assert fixed_solver.calls == 0
    assert geometric_solver.calls == 1
    assert geometric_solver.target == GeometricTarget()
    assert geometric_solver.params == GeometricSolverParams()
    assert result.annotated_frame is not None
    assert result.annotated_frame.shape == (480, 640, 3)
    assert result.solution_frame is not None
    assert result.solution_frame.ndim == 3


def test_unknown_poker_requires_configured_solver_and_does_not_run_detector():
    router, detector, _, fixed_solver, geometric_solver = (
        make_router_with_fakes()
    )

    result = router.plan(
        PuzzleMode.UNKNOWN_POKER,
        np.zeros((480, 640, 3), dtype=np.uint8),
    )

    assert result.success is False
    assert result.failure_reason == "poker_solver_unavailable"
    assert result.solution_frame is None
    assert detector.calls == 0
    assert fixed_solver.calls == 0
    assert geometric_solver.calls == 0


def test_unknown_poker_runs_poker_solver_with_masks_and_target():
    poker_solver = FakePokerSolver()
    router, detector, mapper, fixed_solver, geometric_solver = (
        make_router_with_fakes(poker_solver=poker_solver)
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    result = router.plan(PuzzleMode.UNKNOWN_POKER, frame)

    assert result.success
    assert detector.calls == 1
    assert mapper.calls == 1
    assert fixed_solver.calls == 0
    assert geometric_solver.calls == 0
    assert poker_solver.calls == 1
    assert poker_solver.target == PokerTarget()
    assert poker_solver.params == PokerSolverParams()
    assert len(poker_solver.piece_contours_px) == 4
    assert len(poker_solver.piece_masks_px) == 4
    assert poker_solver.piece_vertices_px is not None
    assert len(poker_solver.piece_vertices_px) == 4
    assert result.solution_frame is not None


def test_fixed_mode_caps_polygons_at_four_vertices_but_unknown_allows_five():
    router, detector, _, _, _ = make_router_with_fakes()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    router.plan(PuzzleMode.FIXED_FOUR, frame)
    fixed_max_vertices = detector.last_params.polygon.max_vertices
    router.plan(PuzzleMode.UNKNOWN_WHITE, frame)
    unknown_max_vertices = detector.last_params.polygon.max_vertices

    assert fixed_max_vertices == 4
    assert unknown_max_vertices == 5


def test_plain_modes_disable_print_material_recovery_but_poker_enables_it():
    poker_solver = FakePokerSolver()
    router, detector, _, _, _ = make_router_with_fakes(
        poker_solver=poker_solver,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    router.plan(PuzzleMode.UNKNOWN_WHITE, frame)
    unknown_white_flag = detector.last_print_material_recovery
    router.plan(PuzzleMode.FIXED_FOUR, frame)
    fixed_flag = detector.last_print_material_recovery
    router.plan(PuzzleMode.UNKNOWN_POKER, frame)
    poker_flag = detector.last_print_material_recovery

    assert unknown_white_flag is False
    assert fixed_flag is False
    assert poker_flag is True


def test_detector_searches_only_left_of_the_calibrated_a4_divider():
    calibration = SimpleNamespace(
        plane_mapping=SimpleNamespace(
            raw_image_corners_px=np.array(
                [
                    [100.0, 100.0],
                    [540.0, 100.0],
                    [540.0, 380.0],
                    [100.0, 380.0],
                ],
                dtype=np.float64,
            )
        )
    )
    router, detector, _, _, _ = make_router_with_fakes(
        calibration=calibration,
    )
    frame = np.full((480, 640, 3), 200, dtype=np.uint8)

    result = router.plan(PuzzleMode.FIXED_FOUR, frame)

    assert result.success is True
    assert detector.last_frame[0, 0].tolist() == [200, 200, 200]
    assert detector.last_region_mask[0, 0] == 0
    assert detector.last_region_mask[240, 200] == 255
    assert detector.last_region_mask[240, 400] == 0


def test_live_registration_protects_only_the_yellow_divider_boundary():
    base_intrinsics = object()
    base_calibration = SimpleNamespace(intrinsics=base_intrinsics)
    dynamic_calibration = SimpleNamespace(
        plane_mapping=SimpleNamespace(
            raw_image_corners_px=np.array(
                [[70.0, 50.0], [550.0, 40.0], [560.0, 400.0], [60.0, 410.0]]
            )
        )
    )
    dynamic_mask = np.zeros((480, 640), dtype=np.uint8)
    dynamic_mask[50:410, 60:315] = 255
    registrar = FakeRegistrar(
        BoardRegistrationResult(
            success=True,
            failure_reason=None,
            raw_corners_px=np.array(
                [[70.0, 50.0], [550.0, 40.0], [560.0, 400.0], [60.0, 410.0]]
            ),
            yellow_line_px=np.array([[310.0, 45.0], [310.0, 405.0]]),
            left_region_mask=dynamic_mask,
            calibration=dynamic_calibration,
        )
    )
    router, detector, _, _, _ = make_router_with_fakes(
        calibration=base_calibration,
        registrar=registrar,
    )

    result = router.plan(
        PuzzleMode.FIXED_FOUR,
        np.zeros((480, 640, 3), dtype=np.uint8),
    )

    assert result.success
    assert detector.last_boundary_reject_mask is not None
    assert detector.last_boundary_reject_mask[220, 310] == 255
    assert detector.last_boundary_reject_mask[220, 70] == 0


class FallbackDetector:
    def __init__(self):
        self.calls = []

    def detect(
        self,
        frame,
        params=None,
        *,
        region_mask=None,
        boundary_reject_mask=None,
        split_internal_edges=False,
        print_material_recovery=True,
        debug=False,
    ):
        self.calls.append(split_internal_edges)
        self.last_print_material_recovery = print_material_recovery
        count = 4 if split_internal_edges else 3
        return DetectionResult(
            pieces=[make_pixel_piece(i) for i in range(1, count + 1)],
            params=params,
            debug=None,
        )


def test_fixed_mode_retries_internal_edge_split_only_after_missing_piece():
    detector = FallbackDetector()
    router, _, mapper, fixed_solver, _ = make_router_with_fakes(
        detector=detector
    )

    result = router.plan(
        PuzzleMode.FIXED_FOUR,
        np.zeros((480, 640, 3), dtype=np.uint8),
    )

    assert result.success
    assert detector.calls == [False, True]
    assert mapper.calls == 1
    assert fixed_solver.calls == 1


class PieceCountingMapper:
    def __init__(self):
        self.calls = 0

    def map_pieces(self, pieces, *, image_size_px, calibration):
        self.calls += 1
        return CoordinateMappingResult(
            success=True,
            observations=[make_metric_piece(i) for i in range(1, len(pieces) + 1)],
            failure_reason=None,
        )


class CountSensitivePokerSolver:
    def __init__(self):
        self.calls = []

    def solve(
        self,
        observations,
        *,
        frame_bgr,
        piece_contours_px,
        piece_masks_px,
        piece_vertices_px=None,
        target,
        params,
    ):
        count = len(observations)
        self.calls.append(count)
        if count == 3:
            return PokerPuzzleResult(
                success=False,
                plans=[],
                inferred_size_mm=None,
                failure_reason="corner_pair_not_found",
            )
        return PokerPuzzleResult(
            success=True,
            plans=[make_plan(i) for i in range(1, count + 1)],
            inferred_size_mm=(60.0, 84.0),
            failure_reason=None,
        )


def test_unknown_poker_valid_three_piece_detection_is_not_split_after_solver_failure():
    detector = FakeDetector(
        pieces=[make_pixel_piece(i) for i in range(1, 4)],
        split_pieces=[make_pixel_piece(i) for i in range(1, 3)],
    )
    mapper = PieceCountingMapper()
    poker_solver = CountSensitivePokerSolver()
    router, _, _, _, _ = make_router_with_fakes(
        detector=detector,
        mapper=mapper,
        poker_solver=poker_solver,
    )

    result = router.plan(
        PuzzleMode.UNKNOWN_POKER,
        np.zeros((480, 640, 3), dtype=np.uint8),
    )

    assert not result.success
    assert result.failure_reason == "corner_pair_not_found"
    assert detector.calls == 1
    assert poker_solver.calls == [3]


def test_live_registration_supplies_one_mask_and_calibration_atomically():
    base_intrinsics = object()
    base_calibration = SimpleNamespace(intrinsics=base_intrinsics)
    dynamic_calibration = object()
    dynamic_mask = np.zeros((480, 640), dtype=np.uint8)
    dynamic_mask[50:400, 70:310] = 255
    registrar = FakeRegistrar(
        BoardRegistrationResult(
            success=True,
            failure_reason=None,
            raw_corners_px=np.array(
                [[70.0, 50.0], [550.0, 40.0], [560.0, 400.0], [60.0, 410.0]]
            ),
            yellow_line_px=np.array([[310.0, 45.0], [310.0, 405.0]]),
            left_region_mask=dynamic_mask,
            calibration=dynamic_calibration,
        )
    )
    router, detector, mapper, _, _ = make_router_with_fakes(
        calibration=base_calibration,
        registrar=registrar,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    result = router.plan(PuzzleMode.FIXED_FOUR, frame)

    assert result.success
    assert registrar.calls == 1
    assert registrar.frame is frame
    assert registrar.intrinsics is base_intrinsics
    assert detector.last_region_mask is dynamic_mask
    assert mapper.calibration is dynamic_calibration
    assert result.active_calibration is dynamic_calibration


def test_frozen_registration_is_reused_without_reregistering_frame():
    base_calibration = SimpleNamespace(intrinsics=object())
    frozen_calibration = object()
    frozen_mask = np.zeros((480, 640), dtype=np.uint8)
    frozen_mask[40:400, 50:300] = 255
    frozen_registration = BoardRegistrationResult(
        success=True,
        failure_reason=None,
        raw_corners_px=np.array(
            [[70.0, 50.0], [550.0, 40.0], [560.0, 400.0], [60.0, 410.0]]
        ),
        yellow_line_px=np.array([[310.0, 45.0], [310.0, 405.0]]),
        left_region_mask=frozen_mask,
        calibration=frozen_calibration,
        confidence=0.91,
        diagnostics={"confidence": 0.91, "source": "burst"},
    )
    live_registrar = FakeRegistrar(
        BoardRegistrationResult.failure("yellow_divider_not_found")
    )
    router, detector, mapper, _, _ = make_router_with_fakes(
        calibration=base_calibration,
        registrar=live_registrar,
    )

    result = router.plan(
        PuzzleMode.FIXED_FOUR,
        np.zeros((480, 640, 3), dtype=np.uint8),
        registration=frozen_registration,
    )

    assert result.success
    assert live_registrar.calls == 0
    assert detector.last_region_mask is frozen_mask
    assert mapper.calibration is frozen_calibration
    assert result.active_calibration is frozen_calibration
    assert result.registration_diagnostics == {"confidence": 0.91, "source": "burst"}


def test_locked_registration_reuses_h_when_live_registration_would_fail():
    calibration = make_identity_calibration()
    locked_registration = BoardRegistrationResult(
        success=True,
        failure_reason=None,
        raw_corners_px=np.array(
            [[10.0, 10.0], [600.0, 10.0], [600.0, 430.0], [10.0, 430.0]]
        ),
        yellow_line_px=np.array([[320.0, 20.0], [320.0, 420.0]]),
        left_region_mask=np.full((480, 640), 255, dtype=np.uint8),
        calibration=calibration,
        confidence=0.93,
        diagnostics={"confidence": 0.93},
    )
    registrar = FakeRegistrar(locked_registration)
    router, detector, mapper, _, _ = make_router_with_fakes(
        calibration=calibration,
        registrar=registrar,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    lock = router.lock_registration(frame)
    registrar.result = BoardRegistrationResult.failure("paper_edges_not_found")
    result = router.plan(PuzzleMode.UNKNOWN_WHITE, frame)

    assert lock.success
    assert result.success
    assert registrar.calls == 1
    assert detector.calls == 1
    assert mapper.calibration is calibration
    assert result.registration_diagnostics["registration_source"] == "locked_h"
    assert result.registration_diagnostics["locked_h"] is True
    assert router.registration_lock_status()["locked"] is True


def test_last_good_registration_bridges_a_transient_registration_failure():
    calibration = make_identity_calibration()
    good_registration = BoardRegistrationResult(
        success=True,
        failure_reason=None,
        raw_corners_px=np.array(
            [[10.0, 10.0], [600.0, 10.0], [600.0, 430.0], [10.0, 430.0]]
        ),
        yellow_line_px=np.array([[320.0, 20.0], [320.0, 420.0]]),
        left_region_mask=np.full((480, 640), 255, dtype=np.uint8),
        calibration=calibration,
        confidence=0.90,
        diagnostics={"confidence": 0.90},
    )
    registrar = FakeRegistrar(good_registration)
    router, detector, _, _, _ = make_router_with_fakes(
        calibration=calibration,
        registrar=registrar,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    first = router.plan(PuzzleMode.UNKNOWN_WHITE, frame)
    registrar.result = BoardRegistrationResult.failure("paper_edges_not_found")
    second = router.plan(PuzzleMode.UNKNOWN_WHITE, frame)

    assert first.success
    assert second.success
    assert registrar.calls == 2
    assert detector.calls == 2
    assert second.registration_diagnostics["registration_source"] == "last_good_h"
    assert second.registration_diagnostics["auto_failure_reason"] == (
        "paper_edges_not_found"
    )


def test_registration_failure_stops_before_detection_mapping_and_solver():
    registrar = FakeRegistrar(
        BoardRegistrationResult.failure(
            "yellow_divider_not_found",
            {"yellow_candidate_count": 0},
        )
    )
    calibration = SimpleNamespace(intrinsics=object())
    router, detector, mapper, fixed_solver, geometric_solver = (
        make_router_with_fakes(
            calibration=calibration,
            registrar=registrar,
        )
    )

    result = router.plan(
        PuzzleMode.FIXED_FOUR,
        np.zeros((480, 640, 3), dtype=np.uint8),
    )

    assert result.failure_reason == "board_registration_failed"
    assert result.registration_diagnostics == {
        "yellow_candidate_count": 0,
        "failure_reason": "yellow_divider_not_found",
    }
    assert registrar.calls == 1
    assert detector.calls == 0
    assert mapper.calls == 0
    assert fixed_solver.calls == 0
    assert geometric_solver.calls == 0


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros((479, 640, 3), dtype=np.uint8),
        np.zeros((480, 640), dtype=np.uint8),
        np.zeros((480, 640, 3), dtype=np.float32),
        object(),
    ],
)
def test_invalid_runtime_frame_is_rejected_before_detection(frame):
    router, detector, _, _, _ = make_router_with_fakes()

    result = router.plan(PuzzleMode.FIXED_FOUR, frame)

    assert result.failure_reason == "invalid_frame"
    assert detector.calls == 0


def test_wrong_piece_count_stops_before_mapping_and_keeps_annotation():
    detector = FakeDetector(pieces=[make_pixel_piece(i) for i in range(1, 4)])
    router, _, mapper, fixed_solver, _ = make_router_with_fakes(
        detector=detector
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    result = router.plan(PuzzleMode.FIXED_FOUR, frame)

    assert result.failure_reason == "wrong_piece_count"
    assert result.annotated_frame is not None
    assert mapper.calls == 0
    assert fixed_solver.calls == 0


@pytest.mark.parametrize("piece_count", [0, 5])
def test_unknown_white_rejects_count_outside_one_to_four(piece_count):
    detector = FakeDetector(
        pieces=[make_pixel_piece(i) for i in range(1, piece_count + 1)]
    )
    router, _, mapper, _, geometric_solver = make_router_with_fakes(
        detector=detector
    )

    result = router.plan(
        PuzzleMode.UNKNOWN_WHITE,
        np.zeros((480, 640, 3), dtype=np.uint8),
    )

    assert result.failure_reason == "wrong_piece_count"
    assert mapper.calls == 0
    assert geometric_solver.calls == 0


def test_missing_calibration_is_atomic_and_does_not_detect():
    router, detector, _, _, _ = make_router_with_fakes(calibration=None)

    result = router.plan(
        PuzzleMode.FIXED_FOUR,
        np.zeros((480, 640, 3), dtype=np.uint8),
    )

    assert result.failure_reason == "calibration_unavailable"
    assert detector.calls == 0


def test_mapping_failure_is_propagated_and_stops_solver():
    mapper = FakeMapper(
        CoordinateMappingResult(
            success=False,
            observations=[],
            failure_reason="mapped_point_outside_a4",
        )
    )
    router, _, _, fixed_solver, _ = make_router_with_fakes(mapper=mapper)

    result = router.plan(
        PuzzleMode.FIXED_FOUR,
        np.zeros((480, 640, 3), dtype=np.uint8),
    )

    assert result.failure_reason == "mapped_point_outside_a4"
    assert fixed_solver.calls == 0


def test_solver_failure_is_propagated():
    router, _, _, _, _ = make_router_with_fakes(
        fixed_solver=FakeSolver(failure_reason="template_fit_failed")
    )

    result = router.plan(
        PuzzleMode.FIXED_FOUR,
        np.zeros((480, 640, 3), dtype=np.uint8),
    )

    assert result.failure_reason == "template_fit_failed"
    assert result.plans == ()


def test_geometric_solver_failure_is_propagated():
    router, _, _, _, _ = make_router_with_fakes(
        geometric_solver=FakeGeometricSolver(failure_reason="no_solution")
    )

    result = router.plan(
        PuzzleMode.UNKNOWN_WHITE,
        np.zeros((480, 640, 3), dtype=np.uint8),
    )

    assert result.failure_reason == "no_solution"
    assert result.plans == ()
    assert result.annotated_frame is not None
    assert result.solution_frame is not None


def test_solver_success_with_non_four_plan_count_is_rejected():
    router, _, _, _, _ = make_router_with_fakes(
        fixed_solver=FakeSolver(plans=[make_plan(i) for i in range(1, 4)])
    )

    result = router.plan(
        PuzzleMode.FIXED_FOUR,
        np.zeros((480, 640, 3), dtype=np.uint8),
    )

    assert result.failure_reason == "wrong_plan_count"


def test_geometric_success_with_wrong_plan_count_is_rejected():
    detector = FakeDetector(
        pieces=[make_pixel_piece(i) for i in range(1, 4)]
    )
    mapper = FakeMapper(
        CoordinateMappingResult(
            success=True,
            observations=[make_metric_piece(i) for i in range(1, 4)],
            failure_reason=None,
        )
    )
    router, _, _, _, _ = make_router_with_fakes(
        detector=detector,
        mapper=mapper,
        geometric_solver=FakeGeometricSolver(
            plans=[make_plan(i) for i in range(1, 3)]
        ),
    )

    result = router.plan(
        PuzzleMode.UNKNOWN_WHITE,
        np.zeros((480, 640, 3), dtype=np.uint8),
    )

    assert result.failure_reason == "wrong_plan_count"


def test_annotation_is_independent_copy_and_input_frame_is_unchanged():
    router, _, _, _, _ = make_router_with_fakes()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    source_before = frame.copy()

    result = router.plan(PuzzleMode.FIXED_FOUR, frame)

    assert np.array_equal(frame, source_before)
    assert result.annotated_frame is not frame
    assert np.any(result.annotated_frame != frame)


def test_unexpected_pipeline_exception_becomes_stable_failure():
    router, _, _, _, _ = make_router_with_fakes(
        detector=FakeDetector(error=RuntimeError("camera details"))
    )

    result = router.plan(
        PuzzleMode.FIXED_FOUR,
        np.zeros((480, 640, 3), dtype=np.uint8),
    )

    assert result.failure_reason == "planning_exception:RuntimeError"
