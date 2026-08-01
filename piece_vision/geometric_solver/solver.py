"""Direct target-pose and magnet planning for unknown convex pieces."""

import math
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from piece_vision.fixed_templates import polygon_centroid_mm
from piece_vision.metric_types import (
    MetricPieceObservation,
    PiecePlacementPlan,
    SolverDiagnostics,
)
from piece_vision.rectangle_frame_solver import (
    RectangleFrameParams,
    RectangleFrameValidation,
    infer_rectangle_frame_from_polygons,
    validate_rectangle_frame_layout,
)

from .edges import normalize_convex_polygon
from .search import AssemblyCandidate, search_best_assembly
from .transforms import apply_rigid, rotation_matrix_deg, wrap_angle_deg
from .types import (
    GeometricPuzzleResult,
    GeometricSolverParams,
    GeometricTarget,
)
from .validation import measure_layout


class GeometricPuzzleSolver:
    """Assemble complete edges and create one direct plan per piece."""

    def solve(
        self,
        observations: Sequence[MetricPieceObservation],
        *,
        target: GeometricTarget,
        params: Optional[GeometricSolverParams] = None,
    ) -> GeometricPuzzleResult:
        if not isinstance(target, GeometricTarget):
            raise ValueError("target must be a GeometricTarget")
        effective_params = params or GeometricSolverParams()
        if not isinstance(effective_params, GeometricSolverParams):
            raise ValueError("params must be GeometricSolverParams")
        try:
            observation_list = list(observations)
        except TypeError:
            return self._failure("invalid_observations")

        try:
            search_result = search_best_assembly(
                observation_list,
                effective_params,
            )
        except ValueError:
            return self._failure("invalid_piece_geometry")
        if search_result.best_candidate is None:
            return self._failure(
                search_result.failure_reason
                or "no_complete_connected_candidate",
                search_result.diagnostics,
            )

        candidate = search_result.best_candidate
        frame_validation = self._validate_rectangle_frame(
            observation_list,
            candidate,
        )
        soft_frame_warning = None
        if not frame_validation.success:
            if not self._can_accept_soft_frame_failure(
                frame_validation,
                piece_count=len(observation_list),
            ):
                return self._failure(
                    "rectangle_frame_invalid",
                    replace(
                        search_result.diagnostics,
                        stage="rectangle_frame_rejected",
                        warning=frame_validation.failure_reason,
                    ),
                )
            soft_frame_warning = frame_validation.failure_reason
        diagnostics = replace(
            search_result.diagnostics,
            strategy=(
                "rectangle_frame_ranked_edge_search"
                if soft_frame_warning is None
                else "rectangle_frame_ranked_edge_search_soft_frame"
            ),
            warning=soft_frame_warning,
            rectangle_quality=(
                float(frame_validation.score)
                if frame_validation.success
                else None
            ),
            confidence=(
                1.0
                if frame_validation.success
                else self._soft_frame_confidence(frame_validation)
            ),
        )
        invalid_reason = (
            self._best_effort_invalid_reason(candidate)
            if soft_frame_warning is not None
            else None
        )
        if invalid_reason is not None:
            return GeometricPuzzleResult(
                success=False,
                plans=[],
                inferred_size_mm=diagnostics.inferred_size_mm,
                failure_reason="best_effort_invalid",
                diagnostics=replace(
                    diagnostics,
                    stage="best_effort_invalid",
                    warning=invalid_reason,
                    confidence=min(
                        float(diagnostics.confidence or 0.25),
                        0.25,
                    ),
                ),
            )
        try:
            return self._build_result(
                observation_list,
                candidate,
                target,
                effective_params,
                diagnostics,
            )
        except ValueError as error:
            return self._failure(
                str(error) or "motion_plan_invalid",
                search_result.diagnostics,
            )

    @staticmethod
    def _best_effort_invalid_reason(
        candidate: AssemblyCandidate,
    ) -> str | None:
        metrics = candidate.metrics
        frame_area = max(float(metrics.rectangle_area_mm2), 1e-9)
        gap_ratio = float(metrics.gap_area_mm2) / frame_area
        area_error = abs(
            float(metrics.rectangle_area_mm2)
            - float(metrics.piece_area_sum_mm2)
        ) / frame_area
        if candidate.connected_component_count > 1:
            return "verified_seams_disconnected"
        if candidate.unmatched_internal_boundary_ratio > 0.25:
            return "unmatched_internal_boundary_high"
        if gap_ratio > 0.22:
            return "gap_ratio_high"
        if area_error > 0.22:
            return "area_error_high"
        return None

    @staticmethod
    def _can_accept_soft_frame_failure(
        frame_validation: RectangleFrameValidation,
        *,
        piece_count: int = 4,
    ) -> bool:
        reason = frame_validation.failure_reason
        frame_area = (
            frame_validation.frame.width_mm
            * frame_validation.frame.height_mm
        )
        gap_ratio = frame_validation.gap_area_mm2 / max(frame_area, 1e-9)
        hole_ratio = frame_validation.hole_area_mm2 / max(frame_area, 1e-9)
        piece_area = float(
            dict(frame_validation.diagnostics or {}).get(
                "piece_area_sum_mm2",
                frame_area,
            )
        )
        overlap_ratio = frame_validation.overlap_area_mm2 / max(piece_area, 1e-9)
        area_error = frame_validation.area_error_ratio
        diagnostics = dict(frame_validation.diagnostics or {})
        angle_error = float(
            diagnostics.get(
                "angle_error_deg",
                frame_validation.angle_error_deg,
            )
        )

        if reason == "area_mismatch":
            if piece_count < 3:
                return (
                    area_error <= 0.12
                    and gap_ratio <= 0.08
                    and overlap_ratio <= 0.03
                )
            return area_error <= 0.35 and overlap_ratio <= 0.08
        if reason == "rectangle_has_gap":
            return gap_ratio <= 0.30 and area_error <= 0.35
        if reason == "piece_missing_outer_edge":
            return gap_ratio <= 0.25 and area_error <= 0.35
        if reason == "corner_angle_closure_invalid":
            return angle_error <= 32.0 and gap_ratio <= 0.12
        if reason == "layout_has_hole":
            return hole_ratio <= 0.025 and gap_ratio <= 0.12
        return False

    @staticmethod
    def _soft_frame_confidence(
        frame_validation: RectangleFrameValidation,
    ) -> float:
        frame_area = (
            frame_validation.frame.width_mm
            * frame_validation.frame.height_mm
        )
        gap_ratio = frame_validation.gap_area_mm2 / max(frame_area, 1e-9)
        hole_ratio = frame_validation.hole_area_mm2 / max(frame_area, 1e-9)
        penalty = (
            frame_validation.area_error_ratio * 1.7
            + gap_ratio * 2.2
            + hole_ratio * 3.0
        )
        return float(max(0.12, min(0.82, 0.82 - penalty)))

    @staticmethod
    def _validate_rectangle_frame(
        observations: List[MetricPieceObservation],
        candidate: AssemblyCandidate,
    ) -> RectangleFrameValidation:
        if candidate.rectangle_frame is not None:
            return candidate.rectangle_frame
        local_polygons = [
            normalize_convex_polygon(
                observation.vertices_mm
                - np.asarray(observation.centroid_mm, dtype=np.float64)
            )
            for observation in observations
        ]
        polygons = {
            piece_index: placement.transform(local_polygons[piece_index])
            for piece_index, placement in candidate.placements.items()
        }
        frame = infer_rectangle_frame_from_polygons(polygons)
        return validate_rectangle_frame_layout(
            polygons,
            frame,
            RectangleFrameParams(
                boundary_tolerance_mm=2.5,
                angle_tolerance_deg=16.0,
                max_overlap_area_mm2=5.0,
                max_gap_ratio=0.055,
                max_hole_area_mm2=14.0,
                max_area_error_ratio=0.055,
                min_outer_contribution_mm=4.0,
                raster_scale_px_per_mm=2.0,
            ),
        )

    def _build_result(
        self,
        observations: List[MetricPieceObservation],
        candidate: AssemblyCandidate,
        target: GeometricTarget,
        params: GeometricSolverParams,
        diagnostics: SolverDiagnostics,
    ) -> GeometricPuzzleResult:
        local_polygons = [
            normalize_convex_polygon(
                observation.vertices_mm
                - np.asarray(observation.centroid_mm, dtype=np.float64)
            )
            for observation in observations
        ]
        global_rotation = self._choose_global_rotation(candidate)
        final_rotations = {
            piece_index: global_rotation @ placement.rotation
            for piece_index, placement in candidate.placements.items()
        }
        final_translations = {
            piece_index: global_rotation @ placement.translation
            for piece_index, placement in candidate.placements.items()
        }
        exact_polygons = {
            piece_index: apply_rigid(
                local_polygons[piece_index],
                final_rotations[piece_index],
                final_translations[piece_index],
            )
            for piece_index in sorted(candidate.placements)
        }

        target_center = np.asarray(target.center_xy_mm, dtype=np.float64)
        exact_center = np.asarray(
            measure_layout(
                list(exact_polygons.values()),
                measure_topology=False,
            ).center_mm,
            dtype=np.float64,
        )
        exact_offset = target_center - exact_center
        for piece_index in final_translations:
            final_translations[piece_index] = (
                final_translations[piece_index] + exact_offset
            )

        target_polygons = {
            piece_index: apply_rigid(
                local_polygons[piece_index],
                final_rotations[piece_index],
                final_translations[piece_index],
            )
            for piece_index in sorted(candidate.placements)
        }
        self._apply_clearance(
            target_polygons,
            final_translations,
            target_center,
            params.placement_clearance_mm,
        )

        residuals_by_piece: Dict[int, List[float]] = {
            index: [] for index in range(len(observations))
        }
        for match in candidate.matches:
            residuals_by_piece[match.placed_piece].append(match.residual_mm)
            residuals_by_piece[match.new_piece].append(match.residual_mm)

        plans = []
        for piece_index, observation in enumerate(observations):
            final_rotation = final_rotations[piece_index]
            target_centroid = np.asarray(
                polygon_centroid_mm(target_polygons[piece_index]),
                dtype=np.float64,
            )
            delta_theta = wrap_angle_deg(
                math.degrees(
                    math.atan2(
                        float(final_rotation[1, 0]),
                        float(final_rotation[0, 0]),
                    )
                )
            )
            current_grip_offset = (
                np.asarray(observation.grip_point_mm, dtype=np.float64)
                - np.asarray(observation.centroid_mm, dtype=np.float64)
            )
            place_grip = (
                target_centroid + final_rotation @ current_grip_offset
            )
            residuals = residuals_by_piece[piece_index]
            plans.append(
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
                    fit_rms_mm=(
                        float(np.mean(residuals)) if residuals else 0.0
                    ),
                )
            )

        plans.sort(
            key=lambda plan: (
                plan.target_centroid_mm[1],
                plan.target_centroid_mm[0],
                plan.instance_id,
            )
        )
        return GeometricPuzzleResult(
            success=True,
            plans=plans,
            inferred_size_mm=(
                candidate.metrics.long_side_mm,
                candidate.metrics.short_side_mm,
            ),
            failure_reason=None,
            diagnostics=diagnostics,
        )

    @staticmethod
    def _choose_global_rotation(
        candidate: AssemblyCandidate,
    ) -> np.ndarray:
        source_axis = candidate.metrics.long_axis_unit
        source_angle = math.atan2(
            float(source_axis[1]),
            float(source_axis[0]),
        )
        options = []
        for option_index, target_axis in enumerate(
            (np.array([0.0, 1.0]), np.array([0.0, -1.0]))
        ):
            target_angle = math.atan2(
                float(target_axis[1]),
                float(target_axis[0]),
            )
            global_rotation = rotation_matrix_deg(
                math.degrees(target_angle - source_angle)
            )
            total_rotation = 0.0
            for placement in candidate.placements.values():
                final_rotation = global_rotation @ placement.rotation
                angle = math.degrees(
                    math.atan2(
                        float(final_rotation[1, 0]),
                        float(final_rotation[0, 0]),
                    )
                )
                total_rotation += abs(wrap_angle_deg(angle))
            options.append(
                (total_rotation, option_index, global_rotation)
            )
        return min(options, key=lambda option: (option[0], option[1]))[2]

    @staticmethod
    def _apply_clearance(
        polygons: Dict[int, np.ndarray],
        translations: Dict[int, np.ndarray],
        target_center: np.ndarray,
        clearance_mm: float,
    ) -> None:
        for piece_index in sorted(polygons):
            centroid = np.asarray(
                polygon_centroid_mm(polygons[piece_index]),
                dtype=np.float64,
            )
            direction = centroid - target_center
            length = float(np.linalg.norm(direction))
            offset = (
                clearance_mm * direction / length
                if length > 1e-9
                else np.zeros(2, dtype=np.float64)
            )
            polygons[piece_index] = polygons[piece_index] + offset
            translations[piece_index] = translations[piece_index] + offset

        layout_center = np.asarray(
            measure_layout(
                list(polygons.values()),
                measure_topology=False,
            ).center_mm,
            dtype=np.float64,
        )
        correction = target_center - layout_center
        for piece_index in polygons:
            polygons[piece_index] = polygons[piece_index] + correction
            translations[piece_index] = (
                translations[piece_index] + correction
            )

    @staticmethod
    def _failure(
        reason: str,
        diagnostics: Optional[SolverDiagnostics] = None,
    ) -> GeometricPuzzleResult:
        return GeometricPuzzleResult(
            success=False,
            plans=[],
            inferred_size_mm=None,
            failure_reason=reason,
            diagnostics=diagnostics,
        )
