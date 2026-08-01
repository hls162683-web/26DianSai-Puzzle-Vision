"""Offline intrinsic calibration using a 7x7 symmetric circle grid."""

import argparse
import sys
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np

from piece_vision.calibration_io import save_camera_intrinsics
from piece_vision.coordinate_types import CameraIntrinsics


PATTERN_SIZE = (7, 7)
SPACING_MM = 25.0
IMAGE_SIZE_PX = (640, 480)
MIN_VALID_IMAGES = 15
MAX_PER_IMAGE_ERROR_PX = 1.0
MAX_RMS_PX = 1.0
MAX_MEAN_REPROJECTION_ERROR_PX = 0.5
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}

Rejection = Tuple[str, str]


class CalibrationQualityError(ValueError):
    """Calibration ran, but too few observations survived quality filtering."""


def build_circle_object_points(
    pattern_size: tuple[int, int] = PATTERN_SIZE,
    spacing_mm: float = SPACING_MM,
) -> np.ndarray:
    """Return planar object points in OpenCV's column-first grid order."""

    if (
        not isinstance(pattern_size, (tuple, list))
        or len(pattern_size) != 2
        or any(type(item) is not int or item <= 0 for item in pattern_size)
    ):
        raise ValueError("invalid_pattern_size")
    try:
        spacing = float(spacing_mm)
    except (TypeError, ValueError) as error:
        raise ValueError("invalid_spacing_mm") from error
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("invalid_spacing_mm")

    columns, rows = pattern_size
    points = np.zeros((columns * rows, 3), dtype=np.float32)
    points[:, :2] = (
        np.mgrid[0:columns, 0:rows].T.reshape(-1, 2).astype(np.float32)
        * spacing
    )
    return points


def detect_circle_grid(
    image_bgr: np.ndarray,
    pattern_size: tuple[int, int] = PATTERN_SIZE,
) -> np.ndarray | None:
    """Detect all symmetric-grid centers, returning `(N, 2)` pixels."""

    if (
        not isinstance(image_bgr, np.ndarray)
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
        or image_bgr.size == 0
    ):
        return None
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_SYMMETRIC_GRID | cv2.CALIB_CB_CLUSTERING
    found, centers = cv2.findCirclesGrid(
        gray,
        pattern_size,
        flags=flags,
    )
    expected_count = pattern_size[0] * pattern_size[1]
    if not found or centers is None or len(centers) != expected_count:
        return None
    result = np.asarray(centers, dtype=np.float32).reshape(-1, 2)
    if not np.isfinite(result).all():
        return None
    return result


def _reprojection_points(value: object) -> np.ndarray:
    try:
        points = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("invalid_reprojection_points") from error
    if points.ndim == 3 and points.shape[1:] == (1, 2):
        points = points.reshape(-1, 2)
    if (
        points.ndim != 2
        or points.shape[1:] != (2,)
        or len(points) == 0
        or not np.isfinite(points).all()
    ):
        raise ValueError("invalid_reprojection_points")
    return points


def single_point_rms_px(
    observed_px: np.ndarray,
    projected_px: np.ndarray,
) -> float:
    """Compute `sqrt(mean(dx² + dy²))` for one calibration image."""

    observed = _reprojection_points(observed_px)
    projected = _reprojection_points(projected_px)
    if observed.shape != projected.shape:
        raise ValueError("invalid_reprojection_points")
    squared_distances = np.sum((observed - projected) ** 2, axis=1)
    return float(np.sqrt(np.mean(squared_distances)))


def collect_calibration_observations(
    image_paths: Iterable[Path],
) -> tuple[List[np.ndarray], List[str], List[Rejection]]:
    """Read fixed-size captures and retain only complete 49-center views."""

    image_points: List[np.ndarray] = []
    image_names: List[str] = []
    rejections: List[Rejection] = []
    for path_value in image_paths:
        path = Path(path_value)
        image = cv2.imread(str(path))
        if image is None:
            rejections.append((str(path), "unreadable_image"))
            continue
        image_size = (int(image.shape[1]), int(image.shape[0]))
        if image_size != IMAGE_SIZE_PX:
            rejections.append((str(path), "wrong_image_size"))
            continue
        centers = detect_circle_grid(image)
        if centers is None:
            rejections.append((str(path), "circle_grid_not_found"))
            continue
        image_points.append(centers.reshape(-1, 1, 2).astype(np.float32))
        image_names.append(str(path))
    return image_points, image_names, rejections


def _normalize_image_points(
    image_points: Sequence[np.ndarray],
) -> List[np.ndarray]:
    normalized: List[np.ndarray] = []
    for value in image_points:
        try:
            points = np.asarray(value, dtype=np.float32)
        except (TypeError, ValueError) as error:
            raise ValueError("invalid_image_points") from error
        if points.shape == (49, 2):
            points = points.reshape(49, 1, 2)
        if points.shape != (49, 1, 2) or not np.isfinite(points).all():
            raise ValueError("invalid_image_points")
        normalized.append(points.copy())
    return normalized


def _calibrate_once(
    image_points: Sequence[np.ndarray],
    image_size_px: tuple[int, int],
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    object_template = build_circle_object_points()
    object_points = [object_template.copy() for _ in image_points]
    try:
        (
            rms_px,
            camera_matrix,
            dist_coeffs,
            rotation_vectors,
            translation_vectors,
        ) = cv2.calibrateCamera(
            object_points,
            list(image_points),
            image_size_px,
            None,
            None,
        )
    except cv2.error as error:
        raise ValueError("camera_calibration_failed") from error

    per_image_errors = []
    for observed, rotation, translation in zip(
        image_points,
        rotation_vectors,
        translation_vectors,
    ):
        projected, _ = cv2.projectPoints(
            object_template,
            rotation,
            translation,
            camera_matrix,
            dist_coeffs,
        )
        per_image_errors.append(single_point_rms_px(observed, projected))
    return (
        float(rms_px),
        np.asarray(camera_matrix, dtype=np.float64),
        np.asarray(dist_coeffs, dtype=np.float64),
        np.asarray(per_image_errors, dtype=np.float64),
    )


def calibrate_intrinsics_from_observations(
    image_points: Sequence[np.ndarray],
    *,
    image_size_px: tuple[int, int],
    image_names: Sequence[str],
) -> tuple[CameraIntrinsics, tuple[str, ...]]:
    """Calibrate repeatedly, removing every view whose point RMS exceeds 1 px."""

    if image_size_px != IMAGE_SIZE_PX:
        raise ValueError("wrong_image_size")
    points = _normalize_image_points(image_points)
    names = [str(name) for name in image_names]
    if len(points) != len(names):
        raise ValueError("image_name_count_mismatch")
    if len(points) < MIN_VALID_IMAGES:
        raise ValueError("insufficient_valid_images")

    rejected_names: List[str] = []
    active_points = points
    active_names = names
    while True:
        rms_px, camera_matrix, dist_coeffs, errors = _calibrate_once(
            active_points,
            image_size_px,
        )
        outlier_indices = [
            index
            for index, error in enumerate(errors)
            if error > MAX_PER_IMAGE_ERROR_PX
        ]
        if not outlier_indices:
            return (
                CameraIntrinsics(
                    image_size_px=image_size_px,
                    camera_matrix=camera_matrix,
                    dist_coeffs=dist_coeffs,
                    pattern_size=PATTERN_SIZE,
                    spacing_mm=SPACING_MM,
                    rms_px=rms_px,
                    mean_reprojection_error_px=float(np.mean(errors)),
                    per_image_errors_px=errors,
                    valid_image_count=len(active_points),
                ),
                tuple(rejected_names),
            )

        outlier_set = set(outlier_indices)
        rejected_names.extend(
            name
            for index, name in enumerate(active_names)
            if index in outlier_set
        )
        active_points = [
            points_value
            for index, points_value in enumerate(active_points)
            if index not in outlier_set
        ]
        active_names = [
            name
            for index, name in enumerate(active_names)
            if index not in outlier_set
        ]
        if len(active_points) < MIN_VALID_IMAGES:
            raise CalibrationQualityError(
                "insufficient_valid_images_after_outlier_rejection"
            )


def intrinsics_meet_acceptance(intrinsics: CameraIntrinsics) -> bool:
    """Apply the three explicit V1 quality gates."""

    return (
        intrinsics.valid_image_count >= MIN_VALID_IMAGES
        and intrinsics.rms_px <= MAX_RMS_PX
        and intrinsics.mean_reprojection_error_px
        <= MAX_MEAN_REPROJECTION_ERROR_PX
    )


def _image_paths(images_dir: Path) -> List[Path]:
    if not images_dir.is_dir():
        return []
    return sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calibrate 640x480 camera intrinsics from a 7x7 circle grid."
    )
    parser.add_argument("--images-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run offline calibration without opening a camera."""

    args = _build_parser().parse_args(argv)
    paths = _image_paths(args.images_dir)
    if not paths:
        print("no calibration images found", file=sys.stderr)
        return 2

    image_points, image_names, input_rejections = (
        collect_calibration_observations(paths)
    )
    for name, reason in input_rejections:
        print(f"rejected: {name}: {reason}")
    try:
        intrinsics, outlier_names = calibrate_intrinsics_from_observations(
            image_points,
            image_size_px=IMAGE_SIZE_PX,
            image_names=image_names,
        )
    except CalibrationQualityError as error:
        print(str(error), file=sys.stderr)
        return 3
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2

    for name in outlier_names:
        print(f"rejected: {name}: reprojection_error_above_1px")
    print(f"valid images: {intrinsics.valid_image_count}")
    print(f"overall RMS: {intrinsics.rms_px:.6f} px")
    print(
        "mean single-point RMS: "
        f"{intrinsics.mean_reprojection_error_px:.6f} px"
    )
    for name, error in zip(
        (name for name in image_names if name not in set(outlier_names)),
        intrinsics.per_image_errors_px,
    ):
        print(f"image RMS: {name}: {error:.6f} px")

    if not intrinsics_meet_acceptance(intrinsics):
        print("calibration quality gates failed", file=sys.stderr)
        return 3
    save_camera_intrinsics(args.output, intrinsics)
    print(f"saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
