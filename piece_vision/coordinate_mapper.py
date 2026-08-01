"""Stateless conversion from raw image pixels to landscape-A4 millimeters."""

from typing import Sequence

import cv2
import numpy as np

from .coordinate_types import (
    CoordinateCalibration,
    CoordinateMappingResult,
    V1_BOARD_SIZE_MM,
)
from .fixed_templates import polygon_centroid_mm
from .metric_types import MetricPieceObservation
from .types import PieceObservation


class CoordinateMapper:
    """Apply explicit camera and A4 calibration without retaining state."""

    def map_points(
        self,
        points_px: np.ndarray,
        *,
        calibration: CoordinateCalibration,
    ) -> np.ndarray:
        """Map a batch of raw pixel points through undistortion and homography."""

        if not isinstance(calibration, CoordinateCalibration):
            raise ValueError("point_mapping_failed")
        try:
            points = np.asarray(points_px, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError("point_mapping_failed") from error
        if (
            points.ndim != 2
            or points.shape[1:] != (2,)
            or not np.isfinite(points).all()
        ):
            raise ValueError("point_mapping_failed")
        if len(points) == 0:
            return np.empty((0, 2), dtype=np.float64)

        try:
            undistorted = cv2.undistortPoints(
                points.reshape(-1, 1, 2),
                calibration.intrinsics.camera_matrix,
                calibration.intrinsics.dist_coeffs,
                P=calibration.intrinsics.camera_matrix,
            )
            mapped = cv2.perspectiveTransform(
                undistorted,
                calibration.plane_mapping.homography,
            ).reshape(-1, 2)
        except (cv2.error, TypeError, ValueError) as error:
            raise ValueError("point_mapping_failed") from error
        if mapped.shape != points.shape or not np.isfinite(mapped).all():
            raise ValueError("point_mapping_failed")
        return np.asarray(mapped, dtype=np.float64)

    def map_pieces(
        self,
        pieces: Sequence[PieceObservation],
        *,
        image_size_px: tuple[int, int],
        calibration: CoordinateCalibration,
    ) -> CoordinateMappingResult:
        """Convert every piece in one frame, or return one atomic failure."""

        if not isinstance(calibration, CoordinateCalibration):
            raise ValueError("invalid_calibration")
        if image_size_px != calibration.intrinsics.image_size_px:
            return self._failure("wrong_image_size")

        observations = []
        for piece in pieces:
            if not isinstance(piece, PieceObservation):
                return self._failure("point_mapping_failed")
            try:
                vertices_mm = self.map_points(
                    piece.vertices_px,
                    calibration=calibration,
                )
            except (TypeError, ValueError):
                return self._failure("point_mapping_failed")

            if not self._points_inside_a4(vertices_mm):
                return self._failure("mapped_point_outside_a4")

            try:
                centroid_mm = polygon_centroid_mm(vertices_mm)
                grip_mm = self._grip_point_inside_polygon(
                    vertices_mm,
                    centroid_mm,
                )
                observation = MetricPieceObservation(
                    instance_id=piece.instance_id,
                    vertices_mm=vertices_mm,
                    centroid_mm=centroid_mm,
                    grip_point_mm=grip_mm,
                    frame_id=calibration.plane_mapping.frame_id,
                )
            except (cv2.error, ValueError):
                return self._failure("point_mapping_failed")
            observations.append(observation)

        return CoordinateMappingResult(
            success=True,
            observations=observations,
            failure_reason=None,
        )

    @staticmethod
    def _points_inside_a4(points_mm: np.ndarray) -> bool:
        width_mm, height_mm = V1_BOARD_SIZE_MM
        return bool(
            np.all(points_mm[:, 0] >= 0.0)
            and np.all(points_mm[:, 0] <= width_mm)
            and np.all(points_mm[:, 1] >= 0.0)
            and np.all(points_mm[:, 1] <= height_mm)
        )

    @staticmethod
    def _grip_point_inside_polygon(
        vertices_mm: np.ndarray,
        centroid_mm: tuple[float, float],
    ) -> tuple[float, float]:
        """Use the area centroid, or the deepest rasterized interior point."""

        polygon = np.asarray(vertices_mm, dtype=np.float32)
        centroid = (float(centroid_mm[0]), float(centroid_mm[1]))
        if cv2.pointPolygonTest(polygon, centroid, False) >= 0:
            return centroid

        minimum = np.min(vertices_mm, axis=0)
        maximum = np.max(vertices_mm, axis=0)
        span_mm = float(np.max(maximum - minimum))
        if not np.isfinite(span_mm) or span_mm <= 0.0:
            raise ValueError("invalid_polygon")

        # This path is only for a concave polygon whose centroid is outside.
        # About 1,024 pixels across keeps the fallback both precise and cheap.
        scale = max(8.0, min(20.0, 1024.0 / span_mm))
        padding_px = 4
        raster_vertices = np.rint(
            (vertices_mm - minimum) * scale + padding_px
        ).astype(np.int32)
        raster_size = np.max(raster_vertices, axis=0) + padding_px + 1
        mask = np.zeros((int(raster_size[1]), int(raster_size[0])), dtype=np.uint8)
        cv2.fillPoly(mask, [raster_vertices.reshape(-1, 1, 2)], 255)
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        _, maximum_distance, _, maximum_location = cv2.minMaxLoc(distance)
        if maximum_distance <= 0.0:
            raise ValueError("invalid_polygon")

        fallback = minimum + (
            np.asarray(maximum_location, dtype=np.float64) - padding_px
        ) / scale
        fallback_xy = (float(fallback[0]), float(fallback[1]))
        if cv2.pointPolygonTest(polygon, fallback_xy, False) < 0:
            raise ValueError("fallback_outside_polygon")
        return fallback_xy

    @staticmethod
    def _failure(reason: str) -> CoordinateMappingResult:
        return CoordinateMappingResult(
            success=False,
            observations=[],
            failure_reason=reason,
        )
