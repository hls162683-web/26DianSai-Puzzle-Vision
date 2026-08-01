"""Create the highest-center A4 homography from four confirmed corner clicks."""

import argparse
import sys
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from piece_vision.calibration_io import (
    load_camera_intrinsics,
    save_a4_plane_mapping,
)
from piece_vision.coordinate_types import A4PlaneMapping, CameraIntrinsics

from .manual_points import collect_points


A4_CORNERS_MM = np.array(
    [[0.0, 0.0], [297.0, 0.0], [297.0, 210.0], [0.0, 210.0]],
    dtype=np.float64,
)
A4_CORNERS_MM.flags.writeable = False
CORNER_LABELS = ("TL", "TR", "BR", "BL")
IMAGE_SIZE_PX = (640, 480)

PointCollector = Callable[..., np.ndarray | None]


def _corner_array(corners_px: np.ndarray) -> np.ndarray:
    try:
        corners = np.asarray(corners_px, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("invalid_corner_order") from error
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("invalid_corner_order")
    return corners


def validate_clicked_corner_order(corners_px: np.ndarray) -> None:
    """Require four labeled clicks to form one non-self-crossing quadrilateral."""

    corners = _corner_array(corners_px)
    if len(np.unique(corners, axis=0)) != 4:
        raise ValueError("invalid_corner_order")
    contour = corners.astype(np.float32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(contour):
        raise ValueError("invalid_corner_order")
    if cv2.contourArea(contour, oriented=True) <= 0.0:
        raise ValueError("invalid_corner_order")


def compute_a4_plane_mapping(
    raw_corners_px: np.ndarray,
    *,
    intrinsics: CameraIntrinsics,
) -> A4PlaneMapping:
    """Undistort confirmed A4 corners and fit the fixed millimeter mapping."""

    if not isinstance(intrinsics, CameraIntrinsics):
        raise ValueError("invalid_intrinsics")
    raw_corners = _corner_array(raw_corners_px)
    validate_clicked_corner_order(raw_corners)
    try:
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
    except cv2.error as error:
        raise ValueError("homography_calculation_failed") from error
    if not np.isfinite(undistorted).all() or not np.isfinite(homography).all():
        raise ValueError("homography_calculation_failed")

    return A4PlaneMapping(
        image_size_px=intrinsics.image_size_px,
        board_size_mm=(297.0, 210.0),
        homography=homography,
        raw_image_corners_px=raw_corners,
        undistorted_image_corners_px=undistorted,
        board_corners_mm=A4_CORNERS_MM,
        camera_pose_name="highest_center",
        source_point_domain="undistorted_pixel",
        frame_id="a4_landscape_top_left_mm",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Click landscape-A4 corners at the fixed highest camera pose."
    )
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--intrinsics", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    point_collector: PointCollector = collect_points,
) -> int:
    """Collect TL,TR,BR,BL, compute the plane mapping, and save it."""

    args = _build_parser().parse_args(argv)
    try:
        intrinsics = load_camera_intrinsics(args.intrinsics)
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2
    image = cv2.imread(str(args.image))
    if image is None:
        print(f"{args.image}: unreadable_image", file=sys.stderr)
        return 2
    if (image.shape[1], image.shape[0]) != IMAGE_SIZE_PX:
        print(f"{args.image}: wrong_image_size", file=sys.stderr)
        return 2

    corners = point_collector(
        image,
        labels=CORNER_LABELS,
        window_name="A4 corners: TL, TR, BR, BL",
    )
    if corners is None:
        print("corner collection cancelled", file=sys.stderr)
        return 3
    try:
        mapping = compute_a4_plane_mapping(corners, intrinsics=intrinsics)
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 3
    try:
        save_a4_plane_mapping(args.output, mapping)
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2
    print(f"saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
