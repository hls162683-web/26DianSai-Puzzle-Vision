"""Versioned, dependency-free persistence for coordinate calibration."""

import json
from pathlib import Path
from typing import Any, Dict, Union

from .coordinate_types import (
    A4PlaneMapping,
    CameraIntrinsics,
    CoordinateCalibration,
)


PathLike = Union[str, Path]
SCHEMA_VERSION = 1
CORNER_ORDER = [
    "top_left",
    "top_right",
    "bottom_right",
    "bottom_left",
]


def _write_payload(path: PathLike, payload: Dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output_path.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except OSError as error:
        raise ValueError(f"{output_path}: write_failed") from error


def _read_payload(path: PathLike) -> tuple[Path, Dict[str, Any]]:
    input_path = Path(path)
    try:
        with input_path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except FileNotFoundError as error:
        raise ValueError(f"{input_path}: file_not_found") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"{input_path}: invalid_json") from error
    except OSError as error:
        raise ValueError(f"{input_path}: read_failed") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{input_path}: invalid_root")
    return input_path, payload


def _require(mapping: Dict[str, Any], key: str, path: Path) -> Any:
    if key not in mapping:
        raise ValueError(f"{path}: missing_{key}")
    return mapping[key]


def _validate_header(
    payload: Dict[str, Any],
    *,
    expected_kind: str,
    path: Path,
) -> None:
    version = _require(payload, "schema_version", path)
    if version != SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported_schema_version")
    kind = _require(payload, "kind", path)
    if kind != expected_kind:
        raise ValueError(f"{path}: invalid_kind")


def save_camera_intrinsics(
    path: PathLike,
    intrinsics: CameraIntrinsics,
) -> None:
    """Save accepted camera intrinsics as JSON-compatible YAML."""

    if not isinstance(intrinsics, CameraIntrinsics):
        raise ValueError("invalid_intrinsics")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": "camera_intrinsics",
        "image_size_px": list(intrinsics.image_size_px),
        "circle_grid": {
            "type": "symmetric",
            "pattern_size": list(intrinsics.pattern_size),
            "spacing_mm": intrinsics.spacing_mm,
        },
        "camera_matrix": intrinsics.camera_matrix.tolist(),
        "dist_coeffs": intrinsics.dist_coeffs.tolist(),
        "quality": {
            "valid_image_count": intrinsics.valid_image_count,
            "rms_px": intrinsics.rms_px,
            "mean_reprojection_error_px": (
                intrinsics.mean_reprojection_error_px
            ),
            "per_image_errors_px": intrinsics.per_image_errors_px.tolist(),
        },
    }
    _write_payload(path, payload)


def load_camera_intrinsics(path: PathLike) -> CameraIntrinsics:
    """Load and structurally validate a V1 camera-intrinsic file."""

    input_path, payload = _read_payload(path)
    _validate_header(
        payload,
        expected_kind="camera_intrinsics",
        path=input_path,
    )
    circle_grid = _require(payload, "circle_grid", input_path)
    quality = _require(payload, "quality", input_path)
    if not isinstance(circle_grid, dict):
        raise ValueError(f"{input_path}: invalid_circle_grid")
    if not isinstance(quality, dict):
        raise ValueError(f"{input_path}: invalid_quality")
    if _require(circle_grid, "type", input_path) != "symmetric":
        raise ValueError(f"{input_path}: invalid_circle_grid_type")
    try:
        return CameraIntrinsics(
            image_size_px=_require(payload, "image_size_px", input_path),
            camera_matrix=_require(payload, "camera_matrix", input_path),
            dist_coeffs=_require(payload, "dist_coeffs", input_path),
            pattern_size=_require(circle_grid, "pattern_size", input_path),
            spacing_mm=_require(circle_grid, "spacing_mm", input_path),
            rms_px=_require(quality, "rms_px", input_path),
            mean_reprojection_error_px=_require(
                quality,
                "mean_reprojection_error_px",
                input_path,
            ),
            per_image_errors_px=_require(
                quality,
                "per_image_errors_px",
                input_path,
            ),
            valid_image_count=_require(
                quality,
                "valid_image_count",
                input_path,
            ),
        )
    except ValueError as error:
        if str(error).startswith(f"{input_path}:"):
            raise
        raise ValueError(f"{input_path}: {error}") from error


def save_a4_plane_mapping(
    path: PathLike,
    mapping: A4PlaneMapping,
) -> None:
    """Save the fixed highest-center A4 plane mapping."""

    if not isinstance(mapping, A4PlaneMapping):
        raise ValueError("invalid_plane_mapping")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": "a4_plane_mapping",
        "camera_pose_name": mapping.camera_pose_name,
        "frame_id": mapping.frame_id,
        "source_point_domain": mapping.source_point_domain,
        "image_size_px": list(mapping.image_size_px),
        "board_size_mm": list(mapping.board_size_mm),
        "corner_order": CORNER_ORDER,
        "raw_image_corners_px": mapping.raw_image_corners_px.tolist(),
        "undistorted_image_corners_px": (
            mapping.undistorted_image_corners_px.tolist()
        ),
        "board_corners_mm": mapping.board_corners_mm.tolist(),
        "homography": mapping.homography.tolist(),
    }
    _write_payload(path, payload)


def load_a4_plane_mapping(path: PathLike) -> A4PlaneMapping:
    """Load and structurally validate a highest-center A4 mapping."""

    input_path, payload = _read_payload(path)
    _validate_header(
        payload,
        expected_kind="a4_plane_mapping",
        path=input_path,
    )
    if _require(payload, "corner_order", input_path) != CORNER_ORDER:
        raise ValueError(f"{input_path}: invalid_corner_order")
    try:
        return A4PlaneMapping(
            image_size_px=_require(payload, "image_size_px", input_path),
            board_size_mm=_require(payload, "board_size_mm", input_path),
            homography=_require(payload, "homography", input_path),
            raw_image_corners_px=_require(
                payload,
                "raw_image_corners_px",
                input_path,
            ),
            undistorted_image_corners_px=_require(
                payload,
                "undistorted_image_corners_px",
                input_path,
            ),
            board_corners_mm=_require(
                payload,
                "board_corners_mm",
                input_path,
            ),
            camera_pose_name=_require(
                payload,
                "camera_pose_name",
                input_path,
            ),
            source_point_domain=_require(
                payload,
                "source_point_domain",
                input_path,
            ),
            frame_id=_require(payload, "frame_id", input_path),
        )
    except ValueError as error:
        if str(error).startswith(f"{input_path}:"):
            raise
        raise ValueError(f"{input_path}: {error}") from error


def load_coordinate_calibration(
    intrinsics_path: PathLike,
    plane_mapping_path: PathLike,
) -> CoordinateCalibration:
    """Load the independent files and require them to form one calibration."""

    return CoordinateCalibration(
        intrinsics=load_camera_intrinsics(intrinsics_path),
        plane_mapping=load_a4_plane_mapping(plane_mapping_path),
    )
