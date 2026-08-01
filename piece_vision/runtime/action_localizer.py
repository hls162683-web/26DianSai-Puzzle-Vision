"""Track upper-board natural anchors to recover action-time camera XY."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from piece_vision.coordinate_types import CoordinateCalibration


_ANCHOR_NAMES = ("top_left", "yellow_top", "top_right")
_MIN_MATCH_SCORE = 0.40


def _readonly_image(value: np.ndarray) -> np.ndarray:
    result = np.ascontiguousarray(value).copy()
    result.flags.writeable = False
    return result


def _finite_pair(
    value: tuple[float, float],
) -> tuple[float, float]:
    x, y = float(value[0]), float(value[1])
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("point_must_be_finite")
    return x, y


@dataclass(frozen=True)
class ActionAnchorReference:
    name: str
    center_px: tuple[float, float]
    template: np.ndarray


@dataclass(frozen=True)
class ActionLocalizationReference:
    calibration: CoordinateCalibration
    yellow_origin_x_a4_mm: float
    principal_point_px: tuple[float, float]
    anchors: tuple[ActionAnchorReference, ...]
    patch_radius_px: int
    search_radius_px: int
    consensus_tolerance_px: float


@dataclass(frozen=True)
class ActionAnchorMatch:
    name: str
    translation_px: tuple[float, float] | None
    score: float
    accepted: bool


@dataclass(frozen=True)
class ActionLocalizationResult:
    success: bool
    camera_origin_yellow_mm: tuple[float, float] | None
    translation_px: tuple[float, float] | None
    failure_reason: str | None
    anchor_matches: tuple[ActionAnchorMatch, ...]
    frame_id: int | None = None


class ActionLocalizer:
    """Estimate current camera origin without re-registering the whole A4."""

    def freeze(
        self,
        frame: np.ndarray,
        calibration: CoordinateCalibration,
        yellow_origin_x_a4_mm: float,
    ) -> ActionLocalizationReference:
        self._validate_frame(frame)
        if not isinstance(calibration, CoordinateCalibration):
            raise ValueError("calibration_must_be_CoordinateCalibration")
        yellow_origin = float(yellow_origin_x_a4_mm)
        if not math.isfinite(yellow_origin):
            raise ValueError("yellow_origin_x_a4_mm_must_be_finite")

        gradient = self._gradient_image(frame, calibration)
        corners = calibration.plane_mapping.undistorted_image_corners_px
        top_left = np.asarray(corners[0], dtype=np.float64)
        top_right = np.asarray(corners[1], dtype=np.float64)
        top_middle = 0.5 * (top_left + top_right)
        centers = (top_left, top_middle, top_right)
        top_length = float(np.linalg.norm(top_right - top_left))
        patch_radius = max(12, int(round(top_length * 0.045)))
        search_radius = max(24, int(round(top_length * 0.12)))
        consensus_tolerance = max(2.5, top_length * 0.01)

        anchors = []
        for name, center in zip(_ANCHOR_NAMES, centers):
            patch = self._crop_centered(
                gradient,
                center,
                patch_radius,
                field=f"{name}_reference",
            )
            if float(np.std(patch)) < 2.0:
                raise ValueError(f"{name}_reference_has_insufficient_texture")
            anchors.append(
                ActionAnchorReference(
                    name=name,
                    center_px=(float(center[0]), float(center[1])),
                    template=_readonly_image(patch),
                )
            )

        camera_matrix = calibration.intrinsics.camera_matrix
        return ActionLocalizationReference(
            calibration=calibration,
            yellow_origin_x_a4_mm=yellow_origin,
            principal_point_px=(
                float(camera_matrix[0, 2]),
                float(camera_matrix[1, 2]),
            ),
            anchors=tuple(anchors),
            patch_radius_px=patch_radius,
            search_radius_px=search_radius,
            consensus_tolerance_px=consensus_tolerance,
        )

    def localize(
        self,
        reference: ActionLocalizationReference,
        frame: np.ndarray,
        *,
        frame_id: int | None = None,
    ) -> ActionLocalizationResult:
        if not isinstance(reference, ActionLocalizationReference):
            raise ValueError(
                "reference_must_be_ActionLocalizationReference"
            )
        self._validate_frame(frame)
        gradient = self._gradient_image(frame, reference.calibration)
        matches = tuple(
            self._match_anchor(
                gradient,
                anchor,
                reference.patch_radius_px,
                reference.search_radius_px,
            )
            for anchor in reference.anchors
        )
        accepted = [
            match
            for match in matches
            if match.accepted and match.translation_px is not None
        ]
        if len(accepted) < 2:
            return ActionLocalizationResult(
                success=False,
                camera_origin_yellow_mm=None,
                translation_px=None,
                failure_reason="insufficient_visible_anchors",
                anchor_matches=matches,
                frame_id=frame_id,
            )

        cluster = self._largest_consensus_cluster(
            accepted,
            reference.consensus_tolerance_px,
        )
        if len(cluster) < 2:
            return ActionLocalizationResult(
                success=False,
                camera_origin_yellow_mm=None,
                translation_px=None,
                failure_reason="anchor_translation_disagreement",
                anchor_matches=matches,
                frame_id=frame_id,
            )

        translations = np.asarray(
            [match.translation_px for match in cluster],
            dtype=np.float64,
        )
        translation = np.median(translations, axis=0)
        camera_origin = self._camera_origin(
            reference,
            (float(translation[0]), float(translation[1])),
        )
        return ActionLocalizationResult(
            success=True,
            camera_origin_yellow_mm=camera_origin,
            translation_px=(
                float(translation[0]),
                float(translation[1]),
            ),
            failure_reason=None,
            anchor_matches=matches,
            frame_id=frame_id,
        )

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> None:
        if (
            not isinstance(frame, np.ndarray)
            or frame.shape != (480, 640, 3)
            or frame.dtype != np.uint8
        ):
            raise ValueError("frame_must_be_640x480_bgr_uint8")

    @staticmethod
    def _gradient_image(
        frame: np.ndarray,
        calibration: CoordinateCalibration,
    ) -> np.ndarray:
        intrinsics = calibration.intrinsics
        undistorted = cv2.undistort(
            frame,
            intrinsics.camera_matrix,
            intrinsics.dist_coeffs,
            None,
            intrinsics.camera_matrix,
        )
        gray = cv2.cvtColor(undistorted, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0.0)
        gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(gradient_x, gradient_y)
        return cv2.normalize(
            magnitude,
            None,
            0.0,
            255.0,
            cv2.NORM_MINMAX,
        ).astype(np.uint8)

    @staticmethod
    def _crop_centered(
        image: np.ndarray,
        center: np.ndarray,
        radius: int,
        *,
        field: str,
    ) -> np.ndarray:
        x = int(round(float(center[0])))
        y = int(round(float(center[1])))
        x0, x1 = x - radius, x + radius + 1
        y0, y1 = y - radius, y + radius + 1
        if x0 < 0 or y0 < 0 or x1 > image.shape[1] or y1 > image.shape[0]:
            raise ValueError(f"{field}_outside_image")
        return image[y0:y1, x0:x1]

    def _match_anchor(
        self,
        image: np.ndarray,
        anchor: ActionAnchorReference,
        patch_radius: int,
        search_radius: int,
    ) -> ActionAnchorMatch:
        center = np.asarray(anchor.center_px, dtype=np.float64)
        x = int(round(float(center[0])))
        y = int(round(float(center[1])))
        total_radius = patch_radius + search_radius
        x0 = max(0, x - total_radius)
        y0 = max(0, y - total_radius)
        x1 = min(image.shape[1], x + total_radius + 1)
        y1 = min(image.shape[0], y + total_radius + 1)
        search = image[y0:y1, x0:x1]
        template = np.asarray(anchor.template)
        if (
            search.shape[0] < template.shape[0]
            or search.shape[1] < template.shape[1]
        ):
            return ActionAnchorMatch(anchor.name, None, -1.0, False)

        response = cv2.matchTemplate(
            search,
            template,
            cv2.TM_CCOEFF_NORMED,
        )
        _, maximum, _, location = cv2.minMaxLoc(response)
        sub_x, sub_y = self._subpixel_peak(response, location)
        matched_center = np.array(
            [
                x0 + sub_x + patch_radius,
                y0 + sub_y + patch_radius,
            ],
            dtype=np.float64,
        )
        translation = matched_center - center
        accepted = bool(
            math.isfinite(maximum)
            and maximum >= _MIN_MATCH_SCORE
            and abs(float(translation[0])) <= search_radius + 1.0
            and abs(float(translation[1])) <= search_radius + 1.0
        )
        return ActionAnchorMatch(
            name=anchor.name,
            translation_px=_finite_pair(
                (float(translation[0]), float(translation[1]))
            ),
            score=float(maximum),
            accepted=accepted,
        )

    @staticmethod
    def _subpixel_peak(
        response: np.ndarray,
        location: tuple[int, int],
    ) -> tuple[float, float]:
        x, y = location

        def offset(left: float, center: float, right: float) -> float:
            denominator = left - 2.0 * center + right
            if abs(denominator) < 1e-9:
                return 0.0
            return float(np.clip(0.5 * (left - right) / denominator, -1.0, 1.0))

        dx = 0.0
        dy = 0.0
        if 0 < x < response.shape[1] - 1:
            dx = offset(
                float(response[y, x - 1]),
                float(response[y, x]),
                float(response[y, x + 1]),
            )
        if 0 < y < response.shape[0] - 1:
            dy = offset(
                float(response[y - 1, x]),
                float(response[y, x]),
                float(response[y + 1, x]),
            )
        return float(x) + dx, float(y) + dy

    @staticmethod
    def _largest_consensus_cluster(
        matches: list[ActionAnchorMatch],
        tolerance_px: float,
    ) -> list[ActionAnchorMatch]:
        best: list[ActionAnchorMatch] = []
        for candidate in matches:
            point = np.asarray(candidate.translation_px, dtype=np.float64)
            cluster = [
                match
                for match in matches
                if np.linalg.norm(
                    np.asarray(match.translation_px, dtype=np.float64) - point
                )
                <= tolerance_px
            ]
            if len(cluster) > len(best):
                best = cluster
        return best

    @staticmethod
    def _camera_origin(
        reference: ActionLocalizationReference,
        translation_px: tuple[float, float],
    ) -> tuple[float, float]:
        principal = np.asarray(
            reference.principal_point_px,
            dtype=np.float64,
        )
        translation = np.asarray(translation_px, dtype=np.float64)
        point_in_reference = principal - translation
        mapped = cv2.perspectiveTransform(
            point_in_reference.astype(np.float32).reshape(1, 1, 2),
            reference.calibration.plane_mapping.homography,
        ).reshape(2)
        if not np.isfinite(mapped).all():
            raise ValueError("action_camera_origin_mapping_failed")
        return (
            float(mapped[0] - reference.yellow_origin_x_a4_mm),
            float(mapped[1]),
        )
