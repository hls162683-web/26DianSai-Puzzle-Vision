"""Still-image frame source and reproducible offline A4 calibration."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from piece_vision.coordinate_types import (
    A4PlaneMapping,
    CameraIntrinsics,
    CoordinateCalibration,
)
from piece_vision.runtime.camera_stream import FrameSnapshot


RUNTIME_IMAGE_SIZE_PX = (640, 480)
A4_BOARD_CORNERS_MM = np.array(
    [[0.0, 0.0], [297.0, 0.0], [297.0, 210.0], [0.0, 210.0]],
    dtype=np.float64,
)


class FrameSource(Protocol):
    def latest(self, copy_frame: bool = True) -> FrameSnapshot | None:
        raise NotImplementedError


class StillImageSource:
    """Expose one immutable runtime-sized BGR image as the latest frame."""

    def __init__(self, frame: np.ndarray) -> None:
        if (
            not isinstance(frame, np.ndarray)
            or frame.shape != (480, 640, 3)
            or frame.dtype != np.uint8
        ):
            raise ValueError("frame_must_be_640x480_bgr_uint8")
        stored = np.ascontiguousarray(frame).copy()
        stored.flags.writeable = False
        self._frame = stored
        self._captured_monotonic_s = time.monotonic()

    def latest(self, copy_frame: bool = True) -> FrameSnapshot:
        frame = self._frame.copy() if copy_frame else self._frame
        return FrameSnapshot(
            frame=frame,
            frame_id=1,
            captured_monotonic_s=self._captured_monotonic_s,
        )


@dataclass(frozen=True)
class OfflineCase:
    image_path: Path
    source: StillImageSource
    calibration: CoordinateCalibration
    native_image_size_px: tuple[int, int]
    runtime_image_size_px: tuple[int, int]
    native_corners_px: np.ndarray
    runtime_corners_px: np.ndarray


class OfflineCaseLoader:
    """Load a real still image and its manually measured A4 corners."""

    def load(
        self,
        image_path: str | Path,
        corners_path: str | Path,
    ) -> OfflineCase:
        resolved_image_path = Path(image_path)
        frame_native = cv2.imread(str(resolved_image_path))
        if frame_native is None:
            raise ValueError(
                f"cannot_read_input_image:{resolved_image_path}"
            )
        native_size = (
            int(frame_native.shape[1]),
            int(frame_native.shape[0]),
        )
        fixture_size, native_corners = self._load_fixture(
            Path(corners_path),
            resolved_image_path.name,
        )
        if native_size != fixture_size:
            raise ValueError(
                "image_size_does_not_match_fixture:"
                f"{native_size}!={fixture_size}"
            )

        frame = cv2.resize(
            frame_native,
            RUNTIME_IMAGE_SIZE_PX,
            interpolation=cv2.INTER_AREA,
        )
        calibration, runtime_corners = self._build_calibration(
            native_size,
            native_corners,
        )
        native_corners.flags.writeable = False
        runtime_corners.flags.writeable = False
        return OfflineCase(
            image_path=resolved_image_path,
            source=StillImageSource(frame),
            calibration=calibration,
            native_image_size_px=native_size,
            runtime_image_size_px=RUNTIME_IMAGE_SIZE_PX,
            native_corners_px=native_corners,
            runtime_corners_px=runtime_corners,
        )

    @staticmethod
    def _load_fixture(
        corners_path: Path,
        image_name: str,
    ) -> tuple[tuple[int, int], np.ndarray]:
        try:
            with corners_path.open("r", encoding="utf-8") as stream:
                fixtures = json.load(stream)
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"cannot_read_a4_corner_fixture:{corners_path}"
            ) from error
        if not isinstance(fixtures, dict):
            raise ValueError("a4_corner_fixture_root_must_be_object")
        fixture = fixtures.get(image_name)
        if not isinstance(fixture, dict):
            raise ValueError(f"no_a4_corners_for_image:{image_name}")

        try:
            size_value = fixture["image_size_px"]
            corners = np.asarray(
                fixture["corners_px_tl_tr_br_bl"],
                dtype=np.float64,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid_a4_corners:{image_name}") from error
        if (
            not isinstance(size_value, list)
            or len(size_value) != 2
            or any(type(value) is not int for value in size_value)
            or any(value <= 0 for value in size_value)
            or corners.shape != (4, 2)
            or not np.isfinite(corners).all()
        ):
            raise ValueError(f"invalid_a4_corners:{image_name}")
        return (size_value[0], size_value[1]), corners.copy()

    @staticmethod
    def _build_calibration(
        native_size_px: tuple[int, int],
        native_corners_px: np.ndarray,
    ) -> tuple[CoordinateCalibration, np.ndarray]:
        width, height = native_size_px
        scale = np.array(
            [
                RUNTIME_IMAGE_SIZE_PX[0] / width,
                RUNTIME_IMAGE_SIZE_PX[1] / height,
            ],
            dtype=np.float64,
        )
        runtime_corners = native_corners_px * scale
        homography = cv2.getPerspectiveTransform(
            runtime_corners.astype(np.float32),
            A4_BOARD_CORNERS_MM.astype(np.float32),
        )
        intrinsics = CameraIntrinsics(
            image_size_px=RUNTIME_IMAGE_SIZE_PX,
            camera_matrix=np.array(
                [
                    [1000.0, 0.0, 320.0],
                    [0.0, 1000.0, 240.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            ),
            dist_coeffs=np.zeros(5, dtype=np.float64),
            pattern_size=(7, 7),
            spacing_mm=25.0,
            rms_px=0.0,
            mean_reprojection_error_px=0.0,
            per_image_errors_px=np.zeros(1, dtype=np.float64),
            valid_image_count=1,
        )
        mapping = A4PlaneMapping(
            image_size_px=RUNTIME_IMAGE_SIZE_PX,
            board_size_mm=(297.0, 210.0),
            homography=homography,
            raw_image_corners_px=runtime_corners,
            undistorted_image_corners_px=runtime_corners,
            board_corners_mm=A4_BOARD_CORNERS_MM,
            camera_pose_name="highest_center",
            source_point_domain="undistorted_pixel",
            frame_id="a4_landscape_top_left_mm",
        )
        return CoordinateCalibration(intrinsics, mapping), runtime_corners
