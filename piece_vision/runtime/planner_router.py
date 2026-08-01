"""Mode routing around the existing pure puzzle-planning pipeline."""

from __future__ import annotations

from dataclasses import dataclass, replace
import threading
from typing import Callable, Sequence

import cv2
import numpy as np

from piece_vision.config import DetectionParams
from piece_vision.coordinate_mapper import CoordinateMapper
from piece_vision.coordinate_types import CoordinateCalibration
from piece_vision.detector import PieceDetector
from piece_vision.fixed_puzzle_solver import FixedPuzzleSolver
from piece_vision.fixed_templates import fixed_e_problem_templates
from piece_vision.fixed_visualizer import draw_fixed_solution
from piece_vision.geometric_solver import (
    GeometricPuzzleResult,
    GeometricPuzzleSolver,
    GeometricSolverParams,
    GeometricTarget,
    TargetAxis,
)
from piece_vision.geometric_visualizer import (
    draw_geometric_diagnostic,
    draw_geometric_solution,
)
from piece_vision.metric_types import (
    FixedTemplatePoseCorrection,
    MetricPieceObservation,
    PiecePlacementPlan,
    TargetPlacement,
    TemplateMatchParams,
)
from piece_vision.poker_puzzle_solver import PokerPuzzleSolver
from piece_vision.poker_types import PokerSolverParams, PokerTarget
from piece_vision.poker_visualizer import draw_poker_solution
from piece_vision.runtime.board_registration import (
    AutomaticA4Registrar,
    BoardRegistrationResult,
)
from piece_vision.runtime.protocol import PuzzleMode
from piece_vision.visualizer import draw_detection


@dataclass(frozen=True)
class PlanningResult:
    success: bool
    plans: tuple[PiecePlacementPlan, ...]
    failure_reason: str | None
    annotated_frame: np.ndarray | None
    solution_frame: np.ndarray | None = None
    camera_origin_yellow_mm: tuple[float, float] | None = None
    active_calibration: CoordinateCalibration | None = None
    observations: tuple[MetricPieceObservation, ...] = ()
    registration_diagnostics: dict[str, object] | None = None
    solver_diagnostics: object | None = None

    @classmethod
    def failure(
        cls,
        reason: str,
        annotated_frame: np.ndarray | None = None,
        *,
        solution_frame: np.ndarray | None = None,
        registration_diagnostics: dict[str, object] | None = None,
        solver_diagnostics: object | None = None,
    ) -> "PlanningResult":
        return cls(
            success=False,
            plans=(),
            failure_reason=reason,
            annotated_frame=annotated_frame,
            solution_frame=solution_frame,
            registration_diagnostics=registration_diagnostics,
            solver_diagnostics=solver_diagnostics,
        )


def _build_piece_search_mask(
    image_shape: tuple[int, int],
    calibration: object,
) -> np.ndarray | None:
    try:
        corners = calibration.plane_mapping.raw_image_corners_px
    except AttributeError:
        return None
    board = np.asarray(corners, dtype=np.float64)
    if board.shape != (4, 2):
        return None
    top_left, top_right, bottom_right, bottom_left = board
    top_divider = 0.5 * (top_left + top_right)
    bottom_divider = 0.5 * (bottom_left + bottom_right)
    polygon = np.rint(
        np.vstack(
            (
                top_left,
                top_divider,
                bottom_divider,
                bottom_left,
            )
        )
    ).astype(np.int32)
    mask = np.zeros(image_shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, polygon, 255, cv2.LINE_8)
    return mask


def _build_divider_reject_mask(
    image_shape: tuple[int, int],
    calibration: object,
    yellow_line_px: object | None = None,
) -> np.ndarray | None:
    """Return a narrow exclusion strip at the yellow divider only.

    The detector search region still confines pieces to the left A4 half.
    Unlike eroding that whole region, this leaves the three real A4 outer
    edges legal while preventing a clipped piece from crossing the divider.
    """
    if yellow_line_px is not None:
        divider = np.asarray(yellow_line_px, dtype=np.float64)
        if divider.shape == (2, 2) and np.isfinite(divider).all():
            top_divider, bottom_divider = divider
        else:
            return None
    else:
        try:
            corners = calibration.plane_mapping.raw_image_corners_px
        except AttributeError:
            return None
        board = np.asarray(corners, dtype=np.float64)
        if board.shape != (4, 2) or not np.isfinite(board).all():
            return None
        top_left, top_right, bottom_right, bottom_left = board
        top_divider = 0.5 * (top_left + top_right)
        bottom_divider = 0.5 * (bottom_left + bottom_right)
    mask = np.zeros(image_shape, dtype=np.uint8)
    cv2.line(
        mask,
        tuple(np.rint(top_divider).astype(int)),
        tuple(np.rint(bottom_divider).astype(int)),
        255,
        thickness=9,
        lineType=cv2.LINE_8,
    )
    return mask


class PlannerRouter:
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
        fixed_template_pose_corrections: tuple[
            FixedTemplatePoseCorrection, ...
        ] = (),
        fixed_template_pose_corrections_provider: Callable[
            [], Sequence[FixedTemplatePoseCorrection]
        ]
        | None = None,
        geometric_target: GeometricTarget,
        geometric_params: GeometricSolverParams,
        poker_solver: PokerPuzzleSolver | None = None,
        poker_target: PokerTarget | None = None,
        poker_params: PokerSolverParams | None = None,
        registrar: AutomaticA4Registrar | None = None,
        yellow_origin_x_a4_mm: float = 148.5,
    ) -> None:
        try:
            yellow_origin = float(yellow_origin_x_a4_mm)
        except (TypeError, ValueError) as error:
            raise ValueError("yellow_origin_x_a4_mm_invalid") from error
        if not np.isfinite(yellow_origin) or not 0.0 <= yellow_origin <= 297.0:
            raise ValueError("yellow_origin_x_a4_mm_out_of_range")
        self._detector = detector
        self._mapper = mapper
        self._fixed_solver = fixed_solver
        self._geometric_solver = geometric_solver
        self._detection_params = detection_params
        self._calibration = calibration
        self._fixed_target = fixed_target
        self._fixed_match_params = fixed_match_params
        self._fixed_template_pose_corrections = (
            fixed_template_pose_corrections
        )
        self._fixed_template_pose_corrections_provider = (
            fixed_template_pose_corrections_provider
        )
        self._geometric_target = geometric_target
        self._geometric_params = geometric_params
        self._poker_solver = poker_solver
        self._poker_target = poker_target
        self._poker_params = poker_params
        self._registrar = registrar
        self._yellow_origin_x_a4_mm = yellow_origin
        self._registration_lock = threading.RLock()
        self._locked_registration: BoardRegistrationResult | None = None
        self._last_good_registration: BoardRegistrationResult | None = None

    def plan(
        self,
        mode: PuzzleMode,
        frame: np.ndarray,
        *,
        registration: BoardRegistrationResult | None = None,
    ) -> PlanningResult:
        if (
            not isinstance(frame, np.ndarray)
            or frame.shape != (480, 640, 3)
            or frame.dtype != np.uint8
        ):
            return PlanningResult.failure("invalid_frame")
        if not isinstance(mode, PuzzleMode):
            return PlanningResult.failure("invalid_mode")
        pose_corrections = self._fixed_template_pose_corrections
        if (
            mode is PuzzleMode.FIXED_FOUR
            and self._fixed_template_pose_corrections_provider is not None
        ):
            pose_corrections = tuple(
                self._fixed_template_pose_corrections_provider()
            )
        if mode is PuzzleMode.UNKNOWN_POKER and self._poker_solver is None:
            return PlanningResult.failure("poker_solver_unavailable")
        if self._calibration is None:
            return PlanningResult.failure("calibration_unavailable")

        annotated: np.ndarray | None = None
        registration_diagnostics = None
        try:
            active_calibration = self._calibration
            region_mask = _build_piece_search_mask(
                frame.shape[:2],
                active_calibration,
            )
            if registration is not None:
                if not registration.success:
                    return PlanningResult.failure(
                        "board_registration_failed",
                        registration_diagnostics=registration.diagnostics,
                    )
                self._remember_registration(registration)
                active_calibration = registration.calibration
                region_mask = registration.left_region_mask
                registration_diagnostics = registration.diagnostics
            else:
                locked_registration = self._locked_registration_copy(
                    reason="plan_reuse",
                )
                if locked_registration is not None:
                    registration = locked_registration
                    active_calibration = registration.calibration
                    region_mask = registration.left_region_mask
                    registration_diagnostics = registration.diagnostics
            if registration is None and self._registrar is not None:
                registration = self._registrar.register(
                    frame,
                    self._calibration.intrinsics,
                )
                if not registration.success:
                    last_good = self._last_good_registration_copy(
                        reason="auto_registration_failed",
                        auto_failure=registration,
                    )
                    if last_good is not None:
                        registration = last_good
                        active_calibration = registration.calibration
                        region_mask = registration.left_region_mask
                        registration_diagnostics = registration.diagnostics
                    else:
                        return PlanningResult.failure(
                            "board_registration_failed",
                            registration_diagnostics=registration.diagnostics,
                        )
                else:
                    self._remember_registration(registration)
                    active_calibration = registration.calibration
                    region_mask = registration.left_region_mask
                    registration_diagnostics = registration.diagnostics
            if (
                registration is not None
                and registration.success
                and registration_diagnostics is None
            ):
                active_calibration = registration.calibration
                region_mask = registration.left_region_mask
                registration_diagnostics = registration.diagnostics
            if registration is not None and not registration.success:
                    return PlanningResult.failure(
                        "board_registration_failed",
                        registration_diagnostics=registration.diagnostics,
                    )
            boundary_reject_mask = _build_divider_reject_mask(
                frame.shape[:2],
                active_calibration,
                registration.yellow_line_px if registration is not None else None,
            )
            detection_params = self._detection_params
            if mode is PuzzleMode.FIXED_FOUR:
                detection_params = replace(
                    detection_params,
                    polygon=replace(
                        detection_params.polygon,
                        max_vertices=4,
                    ),
                )
            detection = self._detector.detect(
                frame,
                params=detection_params,
                region_mask=region_mask,
                boundary_reject_mask=boundary_reject_mask,
                debug=True,
                print_material_recovery=(
                    mode is PuzzleMode.UNKNOWN_POKER
                ),
            )
            result = self._plan_detection(
                mode=mode,
                frame=frame,
                detection=detection,
                calibration=active_calibration,
                pose_corrections=pose_corrections,
                registration_diagnostics=registration_diagnostics,
            )
            if result.success or not self._should_retry_internal_split(
                mode,
                len(detection.pieces),
                result.failure_reason,
            ):
                return result
            fallback_detection = self._detector.detect(
                frame,
                params=detection_params,
                region_mask=region_mask,
                boundary_reject_mask=boundary_reject_mask,
                split_internal_edges=True,
                debug=True,
                print_material_recovery=(
                    mode is PuzzleMode.UNKNOWN_POKER
                ),
            )
            if len(fallback_detection.pieces) < len(detection.pieces):
                return result
            return self._plan_detection(
                mode=mode,
                frame=frame,
                detection=fallback_detection,
                calibration=active_calibration,
                pose_corrections=pose_corrections,
                registration_diagnostics=registration_diagnostics,
            )
        except Exception as error:
            return PlanningResult.failure(
                f"planning_exception:{type(error).__name__}",
                annotated,
                registration_diagnostics=registration_diagnostics,
            )

    def register_frame(
        self,
        frame: np.ndarray,
    ) -> BoardRegistrationResult | None:
        locked = self._locked_registration_copy(reason="register_frame")
        if locked is not None:
            return locked
        if self._registrar is None or self._calibration is None:
            return None
        registration = self._registrar.register(
            frame,
            self._calibration.intrinsics,
        )
        if registration.success:
            self._remember_registration(registration)
            return registration
        last_good = self._last_good_registration_copy(
            reason="register_frame_auto_failed",
            auto_failure=registration,
        )
        return last_good or registration

    def lock_registration(
        self,
        frame: np.ndarray,
    ) -> BoardRegistrationResult:
        if self._registrar is None or self._calibration is None:
            return BoardRegistrationResult.failure("registrar_unavailable")
        registration = self._registrar.register(
            frame,
            self._calibration.intrinsics,
        )
        if not registration.success:
            last_good = self._last_good_registration_copy(
                reason="manual_lock_auto_failed",
                auto_failure=registration,
            )
            if last_good is None:
                return registration
            registration = last_good
        diagnostics = dict(registration.diagnostics or {})
        diagnostics.update(
            {
                "registration_source": "manual_lock",
                "locked_h": True,
            }
        )
        locked = replace(
            registration,
            diagnostics=diagnostics,
        )
        with self._registration_lock:
            self._locked_registration = locked
            self._last_good_registration = locked
        return self._locked_registration_copy(reason="manual_lock") or locked

    def lock_registration_corners(
        self,
        frame: np.ndarray,
        corners_px: object,
        yellow_line_px: object | None = None,
    ) -> BoardRegistrationResult:
        if self._registrar is None or self._calibration is None:
            return BoardRegistrationResult.failure("registrar_unavailable")
        manual_register = getattr(self._registrar, "register_manual_corners", None)
        if not callable(manual_register):
            return BoardRegistrationResult.failure(
                "manual_registration_unavailable"
            )
        registration = manual_register(
            frame,
            self._calibration.intrinsics,
            corners_px,
            yellow_line_px=yellow_line_px,
        )
        if not registration.success:
            return registration
        diagnostics = dict(registration.diagnostics or {})
        diagnostics.update(
            {
                "registration_source": "manual_corners_lock",
                "locked_h": True,
            }
        )
        locked = replace(registration, diagnostics=diagnostics)
        with self._registration_lock:
            self._locked_registration = locked
            self._last_good_registration = locked
        return (
            self._locked_registration_copy(reason="manual_corners_lock")
            or locked
        )

    def unlock_registration(self) -> None:
        with self._registration_lock:
            self._locked_registration = None

    def registration_lock_status(self) -> dict[str, object]:
        with self._registration_lock:
            locked = self._locked_registration
        if locked is None:
            return {"locked": False}
        corners = (
            locked.raw_corners_px.tolist()
            if locked.raw_corners_px is not None
            else None
        )
        yellow_line = (
            locked.yellow_line_px.tolist()
            if locked.yellow_line_px is not None
            else None
        )
        diagnostics = dict(locked.diagnostics or {})
        return {
            "locked": True,
            "confidence": float(locked.confidence),
            "raw_corners_px": corners,
            "yellow_line_px": yellow_line,
            "diagnostics": diagnostics,
        }

    def _remember_registration(
        self,
        registration: BoardRegistrationResult,
    ) -> None:
        if not registration.success:
            return
        diagnostics = dict(registration.diagnostics or {})
        diagnostics.setdefault("registration_source", "auto")
        remembered = replace(registration, diagnostics=diagnostics)
        with self._registration_lock:
            self._last_good_registration = remembered

    def _locked_registration_copy(
        self,
        *,
        reason: str,
    ) -> BoardRegistrationResult | None:
        with self._registration_lock:
            locked = self._locked_registration
        if locked is None:
            return None
        diagnostics = dict(locked.diagnostics or {})
        diagnostics.update(
            {
                "registration_source": "locked_h",
                "locked_h": True,
                "locked_reuse_reason": reason,
            }
        )
        return replace(locked, diagnostics=diagnostics)

    def _last_good_registration_copy(
        self,
        *,
        reason: str,
        auto_failure: BoardRegistrationResult | None = None,
    ) -> BoardRegistrationResult | None:
        with self._registration_lock:
            last_good = self._last_good_registration
        if last_good is None:
            return None
        diagnostics = dict(last_good.diagnostics or {})
        diagnostics.update(
            {
                "registration_source": "last_good_h",
                "last_good_reuse_reason": reason,
                "last_good_h": True,
            }
        )
        if auto_failure is not None:
            diagnostics["auto_failure_reason"] = auto_failure.failure_reason
            diagnostics["auto_failure_diagnostics"] = dict(
                auto_failure.diagnostics or {}
            )
        return replace(last_good, diagnostics=diagnostics)

    @staticmethod
    def _valid_piece_count(mode: PuzzleMode, piece_count: int) -> bool:
        if mode is PuzzleMode.FIXED_FOUR:
            return piece_count == 4
        if mode is PuzzleMode.UNKNOWN_POKER:
            return 2 <= piece_count <= 4
        return 1 <= piece_count <= 4

    @staticmethod
    def _should_retry_internal_split(
        mode: PuzzleMode,
        piece_count: int,
        failure_reason: str | None,
    ) -> bool:
        if PlannerRouter._valid_piece_count(mode, piece_count):
            return False
        if mode is PuzzleMode.FIXED_FOUR:
            return 0 < piece_count < 4
        return (
            1 <= piece_count < 4
            and failure_reason not in {"wrong_plan_count"}
        )

    def _plan_detection(
        self,
        *,
        mode: PuzzleMode,
        frame: np.ndarray,
        detection: object,
        calibration: object,
        pose_corrections: Sequence[FixedTemplatePoseCorrection],
        registration_diagnostics: dict[str, object] | None = None,
    ) -> PlanningResult:
        annotated = draw_detection(frame, detection)
        piece_count = len(detection.pieces)
        if not self._valid_piece_count(mode, piece_count):
            return PlanningResult.failure(
                "wrong_piece_count",
                annotated,
                registration_diagnostics=registration_diagnostics,
            )

        mapping = self._mapper.map_pieces(
            detection.pieces,
            image_size_px=(frame.shape[1], frame.shape[0]),
            calibration=calibration,
        )
        if not mapping.success:
            return PlanningResult.failure(
                mapping.failure_reason or "mapping_failed",
                annotated,
                registration_diagnostics=registration_diagnostics,
            )
        camera_origin_yellow_mm = self._camera_origin_yellow_mm(calibration)

        if mode is PuzzleMode.FIXED_FOUR:
            templates = fixed_e_problem_templates()
            fixed_solver_kwargs = dict(
                observations=mapping.observations,
                templates=templates,
                target=self._fixed_target,
                params=self._fixed_match_params,
                placement_clearance_mm=(
                    self._geometric_params.placement_clearance_mm
                ),
            )
            if pose_corrections:
                fixed_solver_kwargs["pose_corrections"] = (
                    pose_corrections
                )
            solution = self._fixed_solver.solve(
                **fixed_solver_kwargs,
            )
        elif mode is PuzzleMode.UNKNOWN_POKER:
            templates = None
            height, width = frame.shape[:2]
            piece_contours_px = [
                piece.contour for piece in detection.pieces
            ]
            piece_vertices_px = [
                piece.vertices_px for piece in detection.pieces
            ]
            piece_masks_px = []
            for contour in piece_contours_px:
                mask = np.zeros((height, width), dtype=np.uint8)
                cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
                piece_masks_px.append(mask)
            solution = self._poker_solver.solve(
                mapping.observations,
                frame_bgr=frame,
                piece_contours_px=piece_contours_px,
                piece_masks_px=piece_masks_px,
                piece_vertices_px=piece_vertices_px,
                target=self._poker_target,
                params=self._poker_params,
            )
        else:
            templates = None
            solution = self._geometric_solver.solve(
                mapping.observations,
                target=self._geometric_target,
                params=self._geometric_params,
            )
        if not solution.success:
            solution_frame = None
            if mode is PuzzleMode.UNKNOWN_WHITE:
                inferred_size = (
                    solution.diagnostics.inferred_size_mm
                    if solution.diagnostics is not None
                    else None
                )
                solution_frame = draw_geometric_diagnostic(
                    mapping.observations,
                    inferred_size_mm=inferred_size,
                    target=self._geometric_target,
                    failure_reason=(
                        solution.failure_reason or "solver_failed"
                    ),
                )
            return PlanningResult.failure(
                solution.failure_reason or "solver_failed",
                annotated,
                solution_frame=solution_frame,
                registration_diagnostics=registration_diagnostics,
                solver_diagnostics=solution.diagnostics,
            )
        plans = tuple(solution.plans)
        if len(plans) != piece_count or not all(
            isinstance(plan, PiecePlacementPlan) for plan in plans
        ):
            return PlanningResult.failure(
                "wrong_plan_count",
                annotated,
                registration_diagnostics=registration_diagnostics,
                solver_diagnostics=solution.diagnostics,
            )
        if mode is PuzzleMode.FIXED_FOUR:
            solution_frame = draw_fixed_solution(
                mapping.observations,
                solution,
                templates,
                self._fixed_target,
            )
        elif mode is PuzzleMode.UNKNOWN_POKER:
            solution_frame = draw_poker_solution(
                frame,
                detection.pieces,
                mapping.observations,
                solution,
            )
        else:
            solution_frame = draw_geometric_solution(
                mapping.observations,
                solution,
                self._geometric_target,
            )
        return PlanningResult(
            success=True,
            plans=plans,
            failure_reason=None,
            annotated_frame=annotated,
            solution_frame=solution_frame,
            camera_origin_yellow_mm=camera_origin_yellow_mm,
            active_calibration=calibration,
            observations=tuple(mapping.observations),
            registration_diagnostics=registration_diagnostics,
            solver_diagnostics=solution.diagnostics,
        )

    def _camera_origin_yellow_mm(
        self,
        calibration: object,
    ) -> tuple[float, float] | None:
        if not isinstance(calibration, CoordinateCalibration):
            return None
        camera_matrix = calibration.intrinsics.camera_matrix
        principal_point = np.array(
            [[camera_matrix[0, 2], camera_matrix[1, 2]]],
            dtype=np.float64,
        )
        mapped = self._mapper.map_points(
            principal_point,
            calibration=calibration,
        )
        if mapped.shape != (1, 2) or not np.isfinite(mapped).all():
            raise ValueError("camera_origin_mapping_failed")
        return (
            float(mapped[0, 0] - self._yellow_origin_x_a4_mm),
            float(mapped[0, 1]),
        )
