"""Validated values for camera-to-A4 coordinate conversion."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .metric_types import MetricPieceObservation


ImageSize = Tuple[int, int]
BoardSize = Tuple[float, float]

V1_IMAGE_SIZE: ImageSize = (640, 480)
V1_PATTERN_SIZE: ImageSize = (7, 7)
V1_SPACING_MM = 25.0
V1_BOARD_SIZE_MM: BoardSize = (297.0, 210.0)
V1_CAMERA_POSE_NAME = "highest_center"
V1_SOURCE_POINT_DOMAIN = "undistorted_pixel"
V1_FRAME_ID = "a4_landscape_top_left_mm"


def _readonly_array(value: object, field_name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid_{field_name}") from error
    if not np.isfinite(array).all():
        raise ValueError(f"invalid_{field_name}")
    result = array.copy()
    result.flags.writeable = False
    return result


def _fixed_int_pair(
    value: object,
    expected: ImageSize,
    field_name: str,
) -> ImageSize:
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 2
        or any(type(item) is not int for item in value)
        or tuple(value) != expected
    ):
        raise ValueError(f"invalid_{field_name}")
    return int(value[0]), int(value[1])


def _fixed_float_pair(
    value: object,
    expected: BoardSize,
    field_name: str,
) -> BoardSize:
    try:
        pair = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid_{field_name}") from error
    if (
        pair.shape != (2,)
        or not np.isfinite(pair).all()
        or not np.array_equal(pair, np.asarray(expected))
    ):
        raise ValueError(f"invalid_{field_name}")
    return float(pair[0]), float(pair[1])


def _nonnegative_float(value: object, field_name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid_{field_name}") from error
    if not np.isfinite(number) or number < 0:
        raise ValueError(f"invalid_{field_name}")
    return number


def _fixed_float(value: object, expected: float, field_name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid_{field_name}") from error
    if not np.isfinite(number) or number != expected:
        raise ValueError(f"invalid_{field_name}")
    return number


def _matrix_3x3(value: object, field_name: str) -> np.ndarray:
    matrix = _readonly_array(value, field_name)
    if matrix.shape != (3, 3):
        raise ValueError(f"invalid_{field_name}")
    return matrix


def _homography(value: object) -> np.ndarray:
    matrix = _matrix_3x3(value, "homography")
    try:
        is_invertible = np.linalg.matrix_rank(matrix) == 3
        if is_invertible:
            np.linalg.inv(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError("invalid_homography") from error
    if not is_invertible:
        raise ValueError("invalid_homography")
    return matrix


def _dist_coeffs(value: object) -> np.ndarray:
    array = _readonly_array(value, "dist_coeffs")
    singleton_2d = array.ndim == 2 and 1 in array.shape
    if not (array.ndim == 1 or singleton_2d) or array.size not in {
        4,
        5,
        8,
        12,
        14,
    }:
        raise ValueError("invalid_dist_coeffs")
    result = array.reshape(-1).copy()
    result.flags.writeable = False
    return result


def _corners(value: object, field_name: str) -> np.ndarray:
    points = _readonly_array(value, field_name)
    if points.shape != (4, 2):
        raise ValueError(f"invalid_{field_name}")
    return points


def _fixed_string(value: object, expected: str, field_name: str) -> str:
    if not isinstance(value, str) or value != expected:
        raise ValueError(f"invalid_{field_name}")
    return value


@dataclass(frozen=True)
class CameraIntrinsics:
    """Camera calibration valid for the fixed V1 capture mode."""

    image_size_px: ImageSize
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    pattern_size: ImageSize
    spacing_mm: float
    rms_px: float
    mean_reprojection_error_px: float
    per_image_errors_px: np.ndarray
    valid_image_count: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "image_size_px",
            _fixed_int_pair(self.image_size_px, V1_IMAGE_SIZE, "image_size_px"),
        )
        object.__setattr__(
            self,
            "camera_matrix",
            _matrix_3x3(self.camera_matrix, "camera_matrix"),
        )
        object.__setattr__(self, "dist_coeffs", _dist_coeffs(self.dist_coeffs))
        object.__setattr__(
            self,
            "pattern_size",
            _fixed_int_pair(self.pattern_size, V1_PATTERN_SIZE, "pattern_size"),
        )
        object.__setattr__(
            self,
            "spacing_mm",
            _fixed_float(self.spacing_mm, V1_SPACING_MM, "spacing_mm"),
        )
        object.__setattr__(self, "rms_px", _nonnegative_float(self.rms_px, "rms_px"))
        object.__setattr__(
            self,
            "mean_reprojection_error_px",
            _nonnegative_float(
                self.mean_reprojection_error_px,
                "mean_reprojection_error_px",
            ),
        )
        if type(self.valid_image_count) is not int or self.valid_image_count <= 0:
            raise ValueError("invalid_valid_image_count")
        errors = _readonly_array(
            self.per_image_errors_px,
            "per_image_errors_px",
        )
        if (
            errors.ndim != 1
            or len(errors) != self.valid_image_count
            or np.any(errors < 0)
        ):
            raise ValueError("invalid_per_image_errors_px")
        object.__setattr__(self, "per_image_errors_px", errors)


@dataclass(frozen=True)
class A4PlaneMapping:
    """Highest-camera-pose mapping from undistorted pixels to A4 millimeters."""

    image_size_px: ImageSize
    board_size_mm: BoardSize
    homography: np.ndarray
    raw_image_corners_px: np.ndarray
    undistorted_image_corners_px: np.ndarray
    board_corners_mm: np.ndarray
    camera_pose_name: str
    source_point_domain: str
    frame_id: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "image_size_px",
            _fixed_int_pair(self.image_size_px, V1_IMAGE_SIZE, "image_size_px"),
        )
        object.__setattr__(
            self,
            "board_size_mm",
            _fixed_float_pair(
                self.board_size_mm,
                V1_BOARD_SIZE_MM,
                "board_size_mm",
            ),
        )
        object.__setattr__(self, "homography", _homography(self.homography))
        for field_name in (
            "raw_image_corners_px",
            "undistorted_image_corners_px",
            "board_corners_mm",
        ):
            object.__setattr__(
                self,
                field_name,
                _corners(getattr(self, field_name), field_name),
            )
        object.__setattr__(
            self,
            "camera_pose_name",
            _fixed_string(
                self.camera_pose_name,
                V1_CAMERA_POSE_NAME,
                "camera_pose_name",
            ),
        )
        object.__setattr__(
            self,
            "source_point_domain",
            _fixed_string(
                self.source_point_domain,
                V1_SOURCE_POINT_DOMAIN,
                "source_point_domain",
            ),
        )
        object.__setattr__(
            self,
            "frame_id",
            _fixed_string(self.frame_id, V1_FRAME_ID, "frame_id"),
        )


@dataclass(frozen=True)
class CoordinateCalibration:
    """One internally consistent intrinsic and plane-mapping pair."""

    intrinsics: CameraIntrinsics
    plane_mapping: A4PlaneMapping

    def __post_init__(self) -> None:
        if not isinstance(self.intrinsics, CameraIntrinsics):
            raise ValueError("invalid_intrinsics")
        if not isinstance(self.plane_mapping, A4PlaneMapping):
            raise ValueError("invalid_plane_mapping")
        if self.intrinsics.image_size_px != self.plane_mapping.image_size_px:
            raise ValueError("calibration_resolution_mismatch")


@dataclass(frozen=True)
class CoordinateMappingResult:
    """An all-or-nothing conversion of one frame's detected pieces."""

    success: bool
    observations: List[MetricPieceObservation]
    failure_reason: Optional[str]

    def __post_init__(self) -> None:
        observations = list(self.observations)
        if any(
            not isinstance(observation, MetricPieceObservation)
            for observation in observations
        ):
            raise ValueError("invalid_observations")
        if self.success:
            if self.failure_reason is not None:
                raise ValueError("invalid_mapping_result")
        else:
            if observations or not isinstance(self.failure_reason, str):
                raise ValueError("invalid_mapping_result")
            if not self.failure_reason:
                raise ValueError("invalid_mapping_result")
        object.__setattr__(self, "observations", observations)
