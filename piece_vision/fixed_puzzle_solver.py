"""Target-pose and magnet grip-point planning for the fixed puzzle."""

from typing import List, Mapping, Optional, Sequence

import numpy as np

from .fixed_templates import polygon_centroid_mm
from .metric_types import (
    FixedPuzzleResult,
    FixedTemplatePoseCorrection,
    MetricPieceObservation,
    PiecePlacementPlan,
    PieceTemplate,
    TargetPlacement,
    TemplateMatchParams,
)
from .template_matcher import FixedTemplateMatcher


class FixedPuzzleSolver:
    """Create four direct-placement plans from metric piece observations."""

    def solve(
        self,
        observations: Sequence[MetricPieceObservation],
        *,
        templates: Sequence[PieceTemplate],
        target: TargetPlacement,
        params: Optional[TemplateMatchParams] = None,
        placement_clearance_mm: float = 0.0,
        pose_corrections: Sequence[FixedTemplatePoseCorrection] = (),
    ) -> FixedPuzzleResult:
        if not isinstance(target, TargetPlacement):
            raise ValueError("target must be a TargetPlacement instance")
        try:
            clearance_mm = float(placement_clearance_mm)
        except (TypeError, ValueError) as error:
            raise ValueError("placement_clearance_mm_must_be_nonnegative") from error
        if not np.isfinite(clearance_mm) or clearance_mm < 0.0:
            raise ValueError("placement_clearance_mm_must_be_nonnegative")

        correction_by_template = self._corrections_by_template(
            pose_corrections
        )

        try:
            observation_list = list(observations)
        except TypeError as error:
            raise ValueError("observations must be a sequence") from error
        try:
            template_list = list(templates)
        except TypeError as error:
            raise ValueError("templates must be a sequence") from error

        match_result = FixedTemplateMatcher().match(
            observation_list,
            templates=template_list,
            params=params,
            enforce_rms_limit=False,
        )
        if not match_result.success:
            return FixedPuzzleResult(
                success=False,
                plans=[],
                failure_reason=match_result.failure_reason,
            )

        observation_by_id = {
            observation.instance_id: observation
            for observation in observation_list
        }
        template_by_id = {
            template.template_id: template for template in template_list
        }
        observation_frame = observation_list[0].frame_id
        if target.frame_id != observation_frame:
            raise ValueError(
                "target frame_id must match the observation frame_id"
            )

        target_origin = np.asarray(target.origin_xy_mm, dtype=np.float64)
        target_rotation = self._rotation_matrix_deg(target.rotation_deg)
        plans: List[PiecePlacementPlan] = []

        for match in match_result.matches:
            observation = observation_by_id[match.instance_id]
            template = template_by_id[match.template_id]
            local_centroid = np.asarray(
                polygon_centroid_mm(template.vertices_local_mm),
                dtype=np.float64,
            )
            correction = correction_by_template.get(template.template_id)
            translation = (
                np.zeros(2, dtype=np.float64)
                if correction is None
                else np.asarray(
                    correction.translation_xy_mm,
                    dtype=np.float64,
                )
            )
            theta_correction = (
                0.0 if correction is None else correction.theta_deg
            )
            pick_translation = (
                np.zeros(2, dtype=np.float64)
                if correction is None
                else np.asarray(
                    correction.pick_translation_xy_mm,
                    dtype=np.float64,
                )
            )
            target_centroid = (
                target_origin + target_rotation @ local_centroid + translation
            )
            target_theta = target.rotation_deg + theta_correction
            delta_theta = self._wrap_angle_deg(
                target_theta - match.current_theta_deg
            )
            current_grip_offset = (
                np.asarray(observation.grip_point_mm, dtype=np.float64)
                - np.asarray(observation.centroid_mm, dtype=np.float64)
            )
            place_grip = (
                target_centroid
                + self._rotation_matrix_deg(delta_theta)
                @ current_grip_offset
            )
            pick_grip = (
                np.asarray(observation.grip_point_mm, dtype=np.float64)
                + pick_translation
            )
            plans.append(
                PiecePlacementPlan(
                    instance_id=match.instance_id,
                    template_id=match.template_id,
                    current_centroid_mm=match.current_centroid_mm,
                    current_theta_deg=match.current_theta_deg,
                    target_centroid_mm=tuple(target_centroid),
                    target_theta_deg=target_theta,
                    delta_theta_deg=delta_theta,
                    pick_grip_mm=tuple(pick_grip),
                    place_grip_mm=tuple(place_grip),
                    fit_rms_mm=match.fit_rms_mm,
                )
            )

        plans.sort(key=lambda plan: plan.template_id)
        return FixedPuzzleResult(
            success=True,
            plans=plans,
            failure_reason=None,
        )

    @staticmethod
    def _rotation_matrix_deg(theta_deg: float) -> np.ndarray:
        theta = np.deg2rad(theta_deg)
        return np.array(
            [
                [np.cos(theta), -np.sin(theta)],
                [np.sin(theta), np.cos(theta)],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _corrections_by_template(
        corrections: Sequence[FixedTemplatePoseCorrection],
    ) -> Mapping[int, FixedTemplatePoseCorrection]:
        try:
            correction_list = tuple(corrections)
        except TypeError as error:
            raise ValueError("pose_corrections_must_be_a_sequence") from error
        by_template: dict[int, FixedTemplatePoseCorrection] = {}
        for correction in correction_list:
            if not isinstance(correction, FixedTemplatePoseCorrection):
                raise ValueError("pose_corrections_must_contain_corrections")
            if correction.template_id in by_template:
                raise ValueError("pose_corrections_duplicate_template_id")
            by_template[correction.template_id] = correction
        return by_template

    @staticmethod
    def _wrap_angle_deg(theta_deg: float) -> float:
        return float((theta_deg + 180.0) % 360.0 - 180.0)
