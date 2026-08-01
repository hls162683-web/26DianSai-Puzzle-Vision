"""Rigid matching for the fixed four-piece puzzle."""

from dataclasses import dataclass
from itertools import permutations
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .metric_types import (
    MetricPieceObservation,
    PieceTemplate,
    TemplateMatch,
    TemplateMatchingResult,
    TemplateMatchParams,
)


@dataclass(frozen=True)
class _RigidFit:
    theta_deg: float
    rms_mm: float


class FixedTemplateMatcher:
    """Assign four observations to four exact templates by rigid geometry."""

    def match(
        self,
        observations: Sequence[MetricPieceObservation],
        *,
        templates: Sequence[PieceTemplate],
        params: Optional[TemplateMatchParams] = None,
        enforce_rms_limit: bool = True,
    ) -> TemplateMatchingResult:
        effective_params = (
            TemplateMatchParams() if params is None else params
        )
        if not isinstance(effective_params, TemplateMatchParams):
            raise ValueError(
                "params must be a TemplateMatchParams instance or None"
            )
        if type(enforce_rms_limit) is not bool:
            raise ValueError("enforce_rms_limit must be bool")

        observation_list = self._as_observations(observations)
        template_list = self._as_templates(templates)

        if len(observation_list) != 4:
            return self._failure("wrong_piece_count")

        self._validate_observation_identity_and_frame(observation_list)
        template_vertex_counts = {
            len(template.vertices_local_mm) for template in template_list
        }
        if any(
            len(observation.vertices_mm) not in template_vertex_counts
            for observation in observation_list
        ):
            return self._failure("unmatchable_vertex_count")

        fits = self._build_pair_fits(observation_list, template_list)
        assignment = self._best_assignment(fits)
        if assignment is None:
            return self._failure("no_complete_assignment")

        assigned_fits = [
            fits[observation_index][template_index]
            for observation_index, template_index in enumerate(assignment)
        ]
        if enforce_rms_limit and any(
            fit is None
            or fit.rms_mm > effective_params.max_fit_rms_mm
            for fit in assigned_fits
        ):
            return self._failure("fit_rms_exceeded")

        matches = []
        for observation_index, template_index in enumerate(assignment):
            observation = observation_list[observation_index]
            template = template_list[template_index]
            fit = fits[observation_index][template_index]
            if fit is None:
                raise RuntimeError("complete assignment contains no fit")
            matches.append(
                TemplateMatch(
                    instance_id=observation.instance_id,
                    template_id=template.template_id,
                    current_centroid_mm=observation.centroid_mm,
                    current_theta_deg=fit.theta_deg,
                    fit_rms_mm=fit.rms_mm,
                )
            )
        matches.sort(key=lambda match: match.template_id)
        return TemplateMatchingResult(
            success=True,
            matches=matches,
            failure_reason=None,
        )

    @staticmethod
    def _as_observations(
        observations: Sequence[MetricPieceObservation],
    ) -> List[MetricPieceObservation]:
        try:
            values = list(observations)
        except TypeError as error:
            raise ValueError("observations must be a sequence") from error
        if any(
            not isinstance(observation, MetricPieceObservation)
            for observation in values
        ):
            raise ValueError(
                "observations must contain MetricPieceObservation values"
            )
        return values

    @staticmethod
    def _as_templates(
        templates: Sequence[PieceTemplate],
    ) -> List[PieceTemplate]:
        try:
            values = list(templates)
        except TypeError as error:
            raise ValueError("templates must be a sequence") from error
        if len(values) != 4:
            raise ValueError("templates must contain exactly four items")
        if any(not isinstance(template, PieceTemplate) for template in values):
            raise ValueError("templates must contain PieceTemplate values")
        template_ids = [template.template_id for template in values]
        if len(set(template_ids)) != len(template_ids):
            raise ValueError("template_id values must be unique")
        return sorted(values, key=lambda template: template.template_id)

    @staticmethod
    def _validate_observation_identity_and_frame(
        observations: Sequence[MetricPieceObservation],
    ) -> None:
        instance_ids = [
            observation.instance_id for observation in observations
        ]
        if len(set(instance_ids)) != len(instance_ids):
            raise ValueError("instance_id values must be unique")
        frame_ids = {observation.frame_id for observation in observations}
        if len(frame_ids) != 1:
            raise ValueError("all observations must use the same frame_id")

    @classmethod
    def _build_pair_fits(
        cls,
        observations: Sequence[MetricPieceObservation],
        templates: Sequence[PieceTemplate],
    ) -> List[List[Optional[_RigidFit]]]:
        fits: List[List[Optional[_RigidFit]]] = []
        for observation in observations:
            row = []
            for template in templates:
                if len(observation.vertices_mm) != len(
                    template.vertices_local_mm
                ):
                    row.append(None)
                else:
                    row.append(
                        cls._best_cyclic_fit(
                            template.vertices_local_mm,
                            observation.vertices_mm,
                        )
                    )
            fits.append(row)
        return fits

    @classmethod
    def _best_cyclic_fit(
        cls,
        template_vertices: np.ndarray,
        observed_vertices: np.ndarray,
    ) -> _RigidFit:
        best_fit: Optional[_RigidFit] = None
        for shift in range(len(observed_vertices)):
            shifted = np.roll(observed_vertices, shift, axis=0)
            fit = cls._fit_rigid(template_vertices, shifted)
            if best_fit is None or fit.rms_mm < best_fit.rms_mm:
                best_fit = fit
        if best_fit is None:
            raise RuntimeError("polygon contains no cyclic correspondence")
        return best_fit

    @staticmethod
    def _fit_rigid(
        template_vertices: np.ndarray,
        observed_vertices: np.ndarray,
    ) -> _RigidFit:
        template_center = np.mean(template_vertices, axis=0)
        observed_center = np.mean(observed_vertices, axis=0)
        template_centered = template_vertices - template_center
        observed_centered = observed_vertices - observed_center

        covariance = template_centered.T @ observed_centered
        left_vectors, _, right_vectors_transposed = np.linalg.svd(covariance)
        rotation = right_vectors_transposed.T @ left_vectors.T
        if np.linalg.det(rotation) < 0:
            right_vectors_transposed = right_vectors_transposed.copy()
            right_vectors_transposed[-1, :] *= -1
            rotation = right_vectors_transposed.T @ left_vectors.T

        translation = observed_center - rotation @ template_center
        fitted = (
            rotation @ template_vertices.T
        ).T + translation
        residuals = observed_vertices - fitted
        rms_mm = float(
            np.sqrt(np.mean(np.sum(residuals * residuals, axis=1)))
        )
        theta_deg = float(
            np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))
        )
        return _RigidFit(theta_deg=theta_deg, rms_mm=rms_mm)

    @staticmethod
    def _best_assignment(
        fits: Sequence[Sequence[Optional[_RigidFit]]],
    ) -> Optional[Tuple[int, ...]]:
        best_assignment: Optional[Tuple[int, ...]] = None
        best_total = float("inf")
        for assignment in permutations(range(4)):
            assigned = [
                fits[observation_index][template_index]
                for observation_index, template_index in enumerate(assignment)
            ]
            if any(fit is None for fit in assigned):
                continue
            total = sum(fit.rms_mm for fit in assigned if fit is not None)
            if total < best_total:
                best_total = total
                best_assignment = assignment
        return best_assignment

    @staticmethod
    def _failure(reason: str) -> TemplateMatchingResult:
        return TemplateMatchingResult(
            success=False,
            matches=[],
            failure_reason=reason,
        )
